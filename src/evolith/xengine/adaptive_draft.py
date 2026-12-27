"""Graph-bucket and cost-curve adaptive draft width synthesizer.

Mirrors vLLM `adaptive_verification.py`:
- `fit_verify_cost_model`: fits `forward_ms ~ dense_ms[tokens] + kv_ms * kv_tokens`
  so KV-read bandwidth cost is separated from per-token compute/graph cost.
- `build_cost_tables_from_curves`: step function at or below `cudagraph_limit`
  (matching captured graph padding), continuous linear interpolation strictly above
  `cudagraph_limit` (preserving the capture-limit discontinuity).
- Offline policy table synthesizer selecting `(batch_size, kv_bucket) -> optimal_draft_width`
  maximizing effective output throughput `(N + sum survival) / (T_draft + T_verify)`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION = "evolith.adaptive_draft_policy.v1"

NonEmptyStr = Annotated[str, Field(min_length=1)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegInt = Annotated[int, Field(ge=0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
EmaAlpha = Annotated[float, Field(gt=0.0, le=1.0)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class StepTimingSample(_StrictModel):
    """Profiled speculative step timing sample used to fit verify and draft cost curves."""

    num_reqs: PositiveInt
    num_target_tokens: PositiveInt
    num_kv_tokens: NonNegInt
    drafter_ms: NonNegFloat
    forward_ms: PositiveFloat
    full_cudagraph: bool = True


class DraftWidthEvaluation(_StrictModel):
    draft_width: NonNegInt
    verify_tokens: PositiveInt
    expected_tokens_per_step: PositiveFloat
    expected_acceptance_length: PositiveFloat
    draft_ms: NonNegFloat
    verify_ms: PositiveFloat
    step_ms: PositiveFloat
    effective_tps: PositiveFloat


class DraftWidthPolicyEntry(_StrictModel):
    batch_size: PositiveInt
    kv_bucket: NonNegInt
    optimal_draft_width: NonNegInt
    expected_tokens_per_step: PositiveFloat
    expected_acceptance_length: PositiveFloat
    draft_ms: NonNegFloat
    verify_ms: PositiveFloat
    effective_tps: PositiveFloat
    evaluations: list[DraftWidthEvaluation]


class AdaptiveDraftPolicyTable(_StrictModel):
    schema_version: Literal["evolith.adaptive_draft_policy.v1"] = (
        "evolith.adaptive_draft_policy.v1"
    )
    advisory_only: Literal[True] = True
    cudagraph_limit: NonNegInt
    kv_ms_per_token: NonNegFloat
    acceptance_by_position: list[Ratio]
    entries: list[DraftWidthPolicyEntry]

    def lookup(self, batch_size: int, kv_bucket: int) -> DraftWidthPolicyEntry:
        for entry in self.entries:
            if entry.batch_size == batch_size and entry.kv_bucket == kv_bucket:
                return entry
        raise KeyError(f"No draft policy entry for batch_size={batch_size}, kv_bucket={kv_bucket}")


def fit_verify_cost_model(
    samples: Iterable[StepTimingSample],
) -> tuple[list[tuple[int, float]], float]:
    """Fit `forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens`."""
    by_size: defaultdict[int, defaultdict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    sample_count = 0
    for sample in samples:
        sample_count += 1
        by_size[sample.num_target_tokens][sample.num_kv_tokens].append(sample.forward_ms)
    if sample_count == 0:
        raise ValueError("Cannot fit verify cost model from empty samples")

    slopes: list[float] = []
    for by_kv in by_size.values():
        if len(by_kv) < 2:
            continue
        lo, hi = min(by_kv), max(by_kv)
        slopes.append((float(np.median(by_kv[hi])) - float(np.median(by_kv[lo]))) / (hi - lo))
    kv_ms = max(float(np.median(slopes)), 0.0) if slopes else 0.0

    dense_curve: list[tuple[int, float]] = []
    for size, by_kv in sorted(by_size.items()):
        dense_ms = [ms - kv_ms * kv for kv, mss in by_kv.items() for ms in mss]
        dense_curve.append((size, float(np.median(dense_ms))))
    return dense_curve, kv_ms


def fit_draft_cost_curve(
    samples: Sequence[StepTimingSample],
    *,
    require_cudagraph: bool = False,
) -> list[tuple[int, float]]:
    """Build `(num_reqs, median_drafter_ms)` using graph-replay samples when available."""
    if not samples:
        raise ValueError("Cannot fit draft cost curve from empty samples")
    cg_samples = [s for s in samples if s.full_cudagraph]
    selected = cg_samples if cg_samples else ([] if require_cudagraph else list(samples))
    if not selected:
        raise ValueError("No full_cudagraph samples available to price draft cost curve")
    grouped: defaultdict[int, list[float]] = defaultdict(list)
    for sample in selected:
        grouped[sample.num_reqs].append(sample.drafter_ms)
    return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]


def build_cost_tables_from_curves(
    draft_curve: Sequence[tuple[int, float]],
    verify_curve: Sequence[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build lookup tables: step function at/below `cudagraph_limit`, linear interpolation above."""
    if not draft_curve or not verify_curve:
        raise ValueError("draft_curve and verify_curve must both be non-empty")
    if max_num_reqs <= 0 or max_batch_tokens <= 0:
        raise ValueError("max_num_reqs and max_batch_tokens must be positive")
    if cudagraph_limit < 0:
        raise ValueError("cudagraph_limit must be non-negative")

    def _build_table(limit: int, curve: Sequence[tuple[int, float]]) -> np.ndarray:
        ordered = sorted(curve, key=lambda pair: pair[0])
        xs, ys = np.asarray(ordered, dtype=np.float64).T
        if np.any(np.diff(xs) <= 0):
            raise ValueError("Curve sizes must be strictly increasing after sorting")
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1, dtype=np.float64)

        idx = np.searchsorted(xs, values, side="left")
        result = ys[np.minimum(idx, len(xs) - 1)].copy()

        # Preserve the discontinuity at cudagraph_limit: interpolate only among points above it.
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])

        if len(xs) > 1:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    draft_table = np.maximum(_build_table(max_num_reqs, draft_curve), 0.0)
    verify_table = np.maximum(_build_table(max_batch_tokens, verify_curve), 1e-6)
    return draft_table, verify_table


def _cumulative_survival_prefix_sums(acceptance_by_position: Sequence[float]) -> list[float]:
    """Return `[0.0, s_1, s_1 + s_2, ...]` where `s_j = prod_{i=0..j-1} p_i`."""
    prefix_sums = [0.0]
    survival = 1.0
    for prob in acceptance_by_position:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"Acceptance probability {prob} outside [0.0, 1.0]")
        survival *= float(prob)
        prefix_sums.append(prefix_sums[-1] + survival)
    return prefix_sums


def synthesize_adaptive_draft_policy(
    *,
    samples: Sequence[StepTimingSample],
    acceptance_by_position: Sequence[float],
    batch_sizes: Sequence[int],
    kv_buckets: Sequence[int],
    cudagraph_limit: int = 0,
    candidate_draft_widths: Sequence[int] | None = None,
    draft_cost_scales_with_width: bool = True,
) -> AdaptiveDraftPolicyTable:
    """Synthesize an offline `(batch_size, kv_bucket) -> optimal_draft_width` policy table.

    Each `kv_bucket` specifies the KV cache length per request (so total batch KV read is
    `batch_size * kv_bucket`). Objective maximized for each cell:

        effective_tps = 1000.0 * (N + N * sum_{j=1..w} survival_j) / (T_draft + T_verify)
    """
    if not batch_sizes or any(b <= 0 for b in batch_sizes):
        raise ValueError("batch_sizes must be non-empty positive integers")
    if not kv_buckets or any(k < 0 for k in kv_buckets):
        raise ValueError("kv_buckets must be non-empty non-negative integers")

    max_supported_width = len(acceptance_by_position)
    widths = (
        sorted(set(candidate_draft_widths))
        if candidate_draft_widths is not None
        else list(range(max_supported_width + 1))
    )
    if not widths or widths[0] < 0 or widths[-1] > max_supported_width:
        raise ValueError(
            f"candidate_draft_widths must lie within [0, {max_supported_width}], got {widths}"
        )

    survival_prefix = _cumulative_survival_prefix_sums(acceptance_by_position)
    draft_curve = fit_draft_cost_curve(samples)
    verify_curve, kv_ms = fit_verify_cost_model(samples)

    max_batch = max(batch_sizes)
    max_width = max(widths)
    max_verify_tokens = max_batch * (1 + max_width)
    draft_table, verify_table = build_cost_tables_from_curves(
        draft_curve=draft_curve,
        verify_curve=verify_curve,
        max_num_reqs=max_batch,
        max_batch_tokens=max_verify_tokens,
        cudagraph_limit=cudagraph_limit,
    )

    entries: list[DraftWidthPolicyEntry] = []
    for batch_size in sorted(set(batch_sizes)):
        base_draft_ms = float(draft_table[batch_size])
        for kv_bucket in sorted(set(kv_buckets)):
            total_kv_tokens = batch_size * kv_bucket
            kv_read_ms = kv_ms * total_kv_tokens
            evals: list[DraftWidthEvaluation] = []
            for width in widths:
                expected_accept_len = 1.0 + survival_prefix[width]
                expected_tokens = float(batch_size) * expected_accept_len
                verify_tokens = batch_size * (1 + width)
                if width == 0:
                    draft_ms = 0.0
                elif draft_cost_scales_with_width and max_supported_width > 0:
                    draft_ms = base_draft_ms * (width / max_supported_width)
                else:
                    draft_ms = base_draft_ms
                verify_ms = float(verify_table[verify_tokens]) + kv_read_ms
                step_ms = draft_ms + verify_ms
                effective_tps = 1000.0 * (expected_tokens / step_ms)
                evals.append(
                    DraftWidthEvaluation(
                        draft_width=width,
                        verify_tokens=verify_tokens,
                        expected_tokens_per_step=expected_tokens,
                        expected_acceptance_length=expected_accept_len,
                        draft_ms=draft_ms,
                        verify_ms=verify_ms,
                        step_ms=step_ms,
                        effective_tps=effective_tps,
                    )
                )
            best = max(evals, key=lambda item: (item.effective_tps, -item.draft_width))
            entries.append(
                DraftWidthPolicyEntry(
                    batch_size=batch_size,
                    kv_bucket=kv_bucket,
                    optimal_draft_width=best.draft_width,
                    expected_tokens_per_step=best.expected_tokens_per_step,
                    expected_acceptance_length=best.expected_acceptance_length,
                    draft_ms=best.draft_ms,
                    verify_ms=best.verify_ms,
                    effective_tps=best.effective_tps,
                    evaluations=evals,
                )
            )

    return AdaptiveDraftPolicyTable(
        cudagraph_limit=cudagraph_limit,
        kv_ms_per_token=kv_ms,
        acceptance_by_position=[float(p) for p in acceptance_by_position],
        entries=entries,
    )


def _normalize_curve_points(raw: Any, *, field_name: str) -> list[tuple[int, float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{field_name} must be a non-empty sequence of (size, ms) pairs")
    points: list[tuple[int, float]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{field_name}[{idx}] must be a 2-element (size, ms) pair")
        size, latency = item
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{field_name}[{idx}][0] must be a positive integer")
        if isinstance(latency, bool) or not isinstance(latency, (int, float)):
            raise ValueError(f"{field_name}[{idx}][1] must be a finite non-negative number")
        ms = float(latency)
        if ms < 0.0 or ms != ms or ms == float("inf"):
            raise ValueError(f"{field_name}[{idx}][1] must be finite and >= 0.0")
        points.append((size, ms))
    points.sort(key=lambda pair: pair[0])
    for prev, curr in zip(points, points[1:], strict=False):
        if curr[0] <= prev[0]:
            raise ValueError(f"{field_name} sizes must be strictly unique, duplicate {curr[0]}")
    return points


class AdaptiveDraftPolicyCell(_StrictModel):
    batch_size: PositiveInt
    kv_bucket: NonNegInt
    optimal_draft_width: NonNegInt
    expected_tokens_per_step: PositiveFloat
    expected_acceptance_length: PositiveFloat
    draft_ms: NonNegFloat
    verify_ms: PositiveFloat
    effective_tps: PositiveFloat


class AdaptiveDraftPolicyExport(_StrictModel):
    """Versioned JSON artifact consumed by XEngine's `--spec-adaptive-policy` loader."""

    schema_id: Literal["evolith.adaptive_draft_policy.v1"] = Field(
        default="evolith.adaptive_draft_policy.v1",
        alias="schema",
    )
    advisory_only: Literal[True] = True
    model: NonEmptyStr
    backend: NonEmptyStr
    hardware: NonEmptyStr
    enabled: bool = True
    max_draft_tokens: int = Field(ge=1, le=7)
    graph_buckets: list[PositiveInt]
    cudagraph_limit: NonNegInt
    dense_ms_curve: list[tuple[PositiveInt, NonNegFloat]] = Field(min_length=1)
    draft_ms_curve: list[tuple[PositiveInt, NonNegFloat]] = Field(min_length=1)
    kv_ms_per_token: NonNegFloat
    draft_kv_ms_per_token: NonNegFloat = 0.0
    max_decode_kv_tokens: NonNegInt = 0
    acceptance_by_position: list[Ratio] = Field(min_length=1, max_length=7)
    ema_alpha: EmaAlpha = 0.1
    table: list[AdaptiveDraftPolicyCell] = Field(min_length=1)

    @field_validator("dense_ms_curve", mode="before")
    @classmethod
    def _validate_dense_ms_curve(cls, value: Any) -> list[tuple[int, float]]:
        return _normalize_curve_points(value, field_name="dense_ms_curve")

    @field_validator("draft_ms_curve", mode="before")
    @classmethod
    def _validate_draft_ms_curve(cls, value: Any) -> list[tuple[int, float]]:
        return _normalize_curve_points(value, field_name="draft_ms_curve")

    @field_validator("graph_buckets")
    @classmethod
    def _validate_graph_buckets(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("graph_buckets must not contain duplicate bucket sizes")
        return sorted(value)


def export_adaptive_draft_policy_json(
    policy: AdaptiveDraftPolicyTable,
    *,
    model: str,
    backend: str,
    hardware: str,
    dense_curve: Sequence[tuple[int, float]],
    draft_curve: Sequence[tuple[int, float]],
    kv_ms_per_token: float | None = None,
    cudagraph_limit: int | None = None,
    graph_buckets: Sequence[int] | None = None,
    draft_kv_ms_per_token: float = 0.0,
    max_decode_kv_tokens: int = 0,
    ema_alpha: float = 0.1,
    enabled: bool = True,
) -> dict[str, Any]:
    """Export an `AdaptiveDraftPolicyTable` to XEngine's `--spec-adaptive-policy` JSON schema."""
    if not isinstance(policy, AdaptiveDraftPolicyTable):
        raise TypeError("policy must be an AdaptiveDraftPolicyTable instance")
    resolved_kv_ms = policy.kv_ms_per_token if kv_ms_per_token is None else kv_ms_per_token
    resolved_cg_limit = policy.cudagraph_limit if cudagraph_limit is None else cudagraph_limit
    normalized_dense = _normalize_curve_points(list(dense_curve), field_name="dense_curve")
    normalized_draft = _normalize_curve_points(list(draft_curve), field_name="draft_curve")
    if graph_buckets is None:
        resolved_buckets = [
            size for size, _ in normalized_dense if resolved_cg_limit == 0 or size <= resolved_cg_limit
        ]
    else:
        resolved_buckets = list(graph_buckets)
        for bucket in resolved_buckets:
            if isinstance(bucket, bool) or not isinstance(bucket, int) or bucket <= 0:
                raise ValueError(f"graph_buckets entries must be positive integers, got {bucket!r}")
        if len(set(resolved_buckets)) != len(resolved_buckets):
            raise ValueError("graph_buckets must not contain duplicates")
        resolved_buckets = sorted(resolved_buckets)

    artifact = AdaptiveDraftPolicyExport.model_validate(
        {
            "schema": ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION,
            "advisory_only": True,
            "model": model,
            "backend": backend,
            "hardware": hardware,
            "enabled": enabled,
            "max_draft_tokens": len(policy.acceptance_by_position),
            "graph_buckets": resolved_buckets,
            "cudagraph_limit": resolved_cg_limit,
            "dense_ms_curve": normalized_dense,
            "draft_ms_curve": normalized_draft,
            "kv_ms_per_token": resolved_kv_ms,
            "draft_kv_ms_per_token": draft_kv_ms_per_token,
            "max_decode_kv_tokens": max_decode_kv_tokens,
            "acceptance_by_position": list(policy.acceptance_by_position),
            "ema_alpha": ema_alpha,
            "table": [
                {
                    "batch_size": entry.batch_size,
                    "kv_bucket": entry.kv_bucket,
                    "optimal_draft_width": entry.optimal_draft_width,
                    "expected_tokens_per_step": entry.expected_tokens_per_step,
                    "expected_acceptance_length": entry.expected_acceptance_length,
                    "draft_ms": entry.draft_ms,
                    "verify_ms": entry.verify_ms,
                    "effective_tps": entry.effective_tps,
                }
                for entry in policy.entries
            ],
        }
    )
    return artifact.model_dump(mode="json", by_alias=True)

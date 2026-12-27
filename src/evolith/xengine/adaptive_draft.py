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

import hashlib
import json
import math
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypeVar, overload

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION = "evolith.adaptive_draft_policy.v1"
POLICY_APPROVAL_REGISTRY_SCHEMA_VERSION = "evolith.policy_approval_registry.v1"

_MAX_SAFE_INTEGER = (1 << 53) - 1
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

KvBucketUnit = Literal["per_request_mean_tokens", "batch_total_tokens"]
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


class _BucketEntry(Protocol):
    @property
    def batch_size(self) -> int: ...

    @property
    def kv_bucket(self) -> int: ...


_EntryT = TypeVar("_EntryT", bound=_BucketEntry)


def _lookup_ceiling_entry_in_range(
    entries: Sequence[_EntryT],
    batch_size: int,
    kv_tokens: int,
) -> _EntryT | None:
    """In-range ceiling-bucket lookup matching XEngine Rust's `lookup_table_draft_width`.

    1. Choose the smallest declared `batch_size >= query_batch_size`. If `batch_size`
       exceeds every declared batch size, return `None` (never silently clamp to a
       smaller batch).
    2. Within that `target_batch` (ordered by ascending `kv_bucket`), choose
       the smallest declared `kv_bucket >= kv_tokens`. If `kv_tokens` exceeds every
       declared `kv_bucket` for `target_batch`, return `None`.
    """
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(kv_tokens, bool) or kv_tokens < 0:
        raise ValueError(f"kv_tokens must be a non-negative integer, got {kv_tokens!r}")
    if not entries:
        return None
    ge_batches = [e.batch_size for e in entries if e.batch_size >= batch_size]
    if not ge_batches:
        return None
    target_batch = min(ge_batches)
    batch_entries = sorted(
        (e for e in entries if e.batch_size == target_batch),
        key=lambda e: e.kv_bucket,
    )
    for entry in batch_entries:
        if entry.kv_bucket >= kv_tokens:
            return entry
    return None


def _batch_total_to_kv_lookup_key(
    batch_size: int,
    decode_kv_tokens: int,
    kv_bucket_unit: KvBucketUnit,
) -> int:
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(decode_kv_tokens, bool) or decode_kv_tokens < 0:
        raise ValueError(
            f"decode_kv_tokens must be a non-negative integer, got {decode_kv_tokens!r}"
        )
    if kv_bucket_unit == "per_request_mean_tokens":
        return (decode_kv_tokens + batch_size - 1) // batch_size
    return decode_kv_tokens


class AdaptiveDraftPolicyTable(_StrictModel):
    schema_version: Literal["evolith.adaptive_draft_policy.v1"] = (
        "evolith.adaptive_draft_policy.v1"
    )
    advisory_only: Literal[True] = True
    kv_bucket_unit: KvBucketUnit = "per_request_mean_tokens"
    cudagraph_limit: NonNegInt
    kv_ms_per_token: NonNegFloat
    acceptance_by_position: list[Ratio]
    entries: list[DraftWidthPolicyEntry]

    def lookup_in_range(self, batch_size: int, kv_tokens: int) -> DraftWidthPolicyEntry | None:
        """In-range ceiling-bucket lookup; returns `None` when batch or KV exceeds table bounds."""
        return _lookup_ceiling_entry_in_range(self.entries, batch_size, kv_tokens)

    def lookup_batch_total_in_range(
        self, batch_size: int, decode_kv_tokens: int
    ) -> DraftWidthPolicyEntry | None:
        """In-range lookup from aggregate batch-total `decode_kv_tokens`; `None` if out of range."""
        kv_key = _batch_total_to_kv_lookup_key(
            batch_size, decode_kv_tokens, self.kv_bucket_unit
        )
        return self.lookup_in_range(batch_size, kv_key)

    def lookup(self, batch_size: int, kv_tokens: int) -> DraftWidthPolicyEntry | None:
        """In-range ceiling-bucket lookup matching XEngine Rust's `lookup_table_draft_width`.

        `kv_tokens` is interpreted in `self.kv_bucket_unit` units (default:
        `per_request_mean_tokens`). Returns `None` when `batch_size` exceeds the
        largest declared batch or `kv_tokens` exceeds the largest declared
        `kv_bucket` for the matched batch. Use `lookup_batch_total` when querying
        with aggregate `decode_kv_tokens` across all requests in the batch.
        """
        return self.lookup_in_range(batch_size, kv_tokens)

    def lookup_batch_total(
        self, batch_size: int, decode_kv_tokens: int
    ) -> DraftWidthPolicyEntry | None:
        """In-range lookup from aggregate batch-total `decode_kv_tokens`.

        For `kv_bucket_unit == "per_request_mean_tokens"`, converts via exact
        integer ceiling division `ceil(decode_kv_tokens / batch_size)` before
        performing in-range ceiling-bucket lookup. Returns `None` when out of range.
        """
        return self.lookup_batch_total_in_range(batch_size, decode_kv_tokens)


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
    kv_bucket_unit: KvBucketUnit = "per_request_mean_tokens",
) -> AdaptiveDraftPolicyTable:
    """Synthesize an offline `(batch_size, kv_bucket) -> optimal_draft_width` policy table.

    When `kv_bucket_unit == "per_request_mean_tokens"` (default), each `kv_bucket`
    specifies per-request mean KV cache length (so total batch KV read is
    `batch_size * kv_bucket`). When `kv_bucket_unit == "batch_total_tokens"`,
    each `kv_bucket` specifies total batch KV tokens directly. Objective maximized
    for each cell:

        effective_tps = 1000.0 * (N + N * sum_{j=1..w} survival_j) / (T_draft + T_verify)
    """
    if not batch_sizes or any(b <= 0 for b in batch_sizes):
        raise ValueError("batch_sizes must be non-empty positive integers")
    if not kv_buckets or any(k < 0 for k in kv_buckets):
        raise ValueError("kv_buckets must be non-empty non-negative integers")
    if kv_bucket_unit not in ("per_request_mean_tokens", "batch_total_tokens"):
        raise ValueError(f"Unsupported kv_bucket_unit {kv_bucket_unit!r}")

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
            total_kv_tokens = (
                batch_size * kv_bucket
                if kv_bucket_unit == "per_request_mean_tokens"
                else kv_bucket
            )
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
        kv_bucket_unit=kv_bucket_unit,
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


def _monotone_curve(points: Sequence[tuple[int, float]]) -> list[tuple[int, float]]:
    ordered = sorted(points, key=lambda pair: pair[0])
    out: list[tuple[int, float]] = []
    acc = 0.0
    for x, y in ordered:
        clamped = max(y, 0.0) if math.isfinite(y) else 0.0
        if clamped > acc:
            acc = clamped
        out.append((x, acc))
    return out


def _interpolate_piecewise(curve: Sequence[tuple[int, float]], x: int) -> float:
    if not curve:
        return 0.0
    if x <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:], strict=False):
        if x <= x1:
            if x1 == x0:
                return y1
            frac = float(x - x0) / float(x1 - x0)
            return y0 + frac * (y1 - y0)
    last_x, last_y = curve[-1]
    if len(curve) >= 2:
        prev_x, prev_y = curve[-2]
        if last_x > prev_x:
            slope = (last_y - prev_y) / float(last_x - prev_x)
            return max(last_y + slope * float(x - last_x), last_y)
    return last_y


def _normalize_policy_backend(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered in ("cuda", "sm120"):
        return "sm120"
    if lowered in ("ppu", "sail"):
        return "sail"
    if lowered in ("npu", "ascend"):
        return "ascend"
    if lowered in ("hip", "rocm", "dcu"):
        return "dcu"
    return lowered


def _validate_sha256_hex(value: str, *, field_name: str) -> str:
    if not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a 64-character hexadecimal SHA-256 digest")
    return value.lower()


def _format_canonical_float(value: float) -> str:
    """Serialize a finite IEEE 754 float per RFC 8785 / ECMAScript `Number::toString`."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite number cannot be serialized in RFC 8785 JSON: {value!r}")
    if value == 0.0:
        return "0"
    neg = math.copysign(1.0, value) < 0.0
    rep = repr(abs(value))
    if "e" in rep or "E" in rep:
        mantissa_str, exp_str = rep.lower().split("e", 1)
        exp10 = int(exp_str)
    else:
        mantissa_str = rep
        exp10 = 0
    if "." in mantissa_str:
        int_part, frac_part = mantissa_str.split(".", 1)
        frac_digits = len(frac_part)
        digits = int_part + frac_part
    else:
        frac_digits = 0
        digits = mantissa_str
    stripped_lead = digits.lstrip("0")
    trimmed = stripped_lead.rstrip("0")
    trimmed_zeros = len(stripped_lead) - len(trimmed)
    k = len(trimmed)
    exponent = exp10 - frac_digits + trimmed_zeros
    n = k + exponent

    if k <= n <= 21:
        body = trimmed + ("0" * (n - k))
    elif 0 < n <= 21:
        body = f"{trimmed[:n]}.{trimmed[n:]}"
    elif -6 < n <= 0:
        body = "0." + ("0" * (-n)) + trimmed
    else:
        sign_char = "+" if n > 0 else "-"
        if k > 1:
            body = f"{trimmed[0]}.{trimmed[1:]}e{sign_char}{abs(n - 1)}"
        else:
            body = f"{trimmed}e{sign_char}{abs(n - 1)}"
    return f"-{body}" if neg else body


def _canonicalize_rfc8785_into(value: Any, out: list[str]) -> None:
    if value is None:
        out.append("null")
        return
    if isinstance(value, bool):
        out.append("true" if value else "false")
        return
    if isinstance(value, int):
        if abs(value) > _MAX_SAFE_INTEGER:
            raise ValueError(
                f"Integer outside +/-(2^53 - 1) cannot be canonicalized in RFC 8785 JSON: {value}"
            )
        out.append(str(value))
        return
    if isinstance(value, float):
        out.append(_format_canonical_float(value))
        return
    if isinstance(value, str):
        out.append(json.dumps(value, ensure_ascii=False))
        return
    if isinstance(value, (list, tuple)):
        out.append("[")
        for idx, item in enumerate(value):
            if idx > 0:
                out.append(",")
            _canonicalize_rfc8785_into(item, out)
        out.append("]")
        return
    if isinstance(value, Mapping):
        keys: list[str] = []
        for key in value:
            if not isinstance(key, str):
                raise ValueError(
                    f"RFC 8785 JSON object keys must be strings, got {type(key).__name__}"
                )
            keys.append(key)
        # RFC 8785 §3.2.3: sort object keys by UTF-16 code unit sequence.
        keys.sort(key=lambda key: key.encode("utf-16-be"))
        out.append("{")
        for idx, key in enumerate(keys):
            if idx > 0:
                out.append(",")
            out.append(json.dumps(key, ensure_ascii=False))
            out.append(":")
            _canonicalize_rfc8785_into(value[key], out)
        out.append("}")
        return
    raise TypeError(f"Unsupported value type for RFC 8785 canonical JSON: {type(value).__name__}")


def _canonical_json_rfc8785(value: Any) -> bytes:
    parts: list[str] = []
    _canonicalize_rfc8785_into(value, parts)
    return "".join(parts).encode("utf-8")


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
    advisory_only: bool = True
    model: NonEmptyStr
    backend: NonEmptyStr
    hardware: NonEmptyStr
    tp_size: PositiveInt = 1
    engine_revision: str | None = None
    wheel_sha256: str | None = None
    approval_id: str | None = None
    policy_sha256: str | None = None
    enabled: bool = True
    kv_bucket_unit: KvBucketUnit = "per_request_mean_tokens"
    allow_mixed_step_adaptive: bool = False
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

    @field_validator("policy_sha256")
    @classmethod
    def _validate_policy_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_sha256_hex(value, field_name="policy_sha256")

    @model_validator(mode="after")
    def _validate_governance_and_table(self) -> AdaptiveDraftPolicyExport:
        for field_name in ("engine_revision", "wheel_sha256", "approval_id"):
            val = getattr(self, field_name)
            if val is not None and not val.strip():
                raise ValueError(f"{field_name} must be non-empty when provided")
        if not self.advisory_only and self.enabled:
            if self.approval_id is None or not self.approval_id.strip():
                raise ValueError(
                    "advisory_only=False with enabled=True requires a non-empty approval_id"
                )
        for cell in self.table:
            if cell.optimal_draft_width > self.max_draft_tokens:
                raise ValueError(
                    f"table entry optimal_draft_width ({cell.optimal_draft_width}) "
                    f"exceeds max_draft_tokens ({self.max_draft_tokens})"
                )
        return self

    def lookup_in_range(self, batch_size: int, kv_tokens: int) -> AdaptiveDraftPolicyCell | None:
        """In-range ceiling-bucket lookup; returns `None` when batch or KV exceeds table bounds."""
        return _lookup_ceiling_entry_in_range(self.table, batch_size, kv_tokens)

    def lookup_batch_total_in_range(
        self, batch_size: int, decode_kv_tokens: int
    ) -> AdaptiveDraftPolicyCell | None:
        """In-range lookup from aggregate batch-total `decode_kv_tokens`; `None` if out of range."""
        kv_key = _batch_total_to_kv_lookup_key(
            batch_size, decode_kv_tokens, self.kv_bucket_unit
        )
        return self.lookup_in_range(batch_size, kv_key)

    def lookup(self, batch_size: int, kv_tokens: int) -> AdaptiveDraftPolicyCell | None:
        """In-range ceiling-bucket lookup matching XEngine Rust's `lookup_table_draft_width`."""
        return self.lookup_in_range(batch_size, kv_tokens)

    def lookup_batch_total(
        self, batch_size: int, decode_kv_tokens: int
    ) -> AdaptiveDraftPolicyCell | None:
        """In-range ceiling-bucket lookup from aggregate batch-total `decode_kv_tokens`."""
        return self.lookup_batch_total_in_range(batch_size, decode_kv_tokens)

    def _effective_cudagraph_limit(self) -> int:
        if self.cudagraph_limit > 0:
            return self.cudagraph_limit
        return max(self.graph_buckets) if self.graph_buckets else 0

    def _bucket_tokens(self, tokens: int) -> int:
        if tokens == 0:
            return 0
        limit = self._effective_cudagraph_limit()
        if limit == 0 or tokens > limit:
            return tokens
        ge = [b for b in self.graph_buckets if b >= tokens]
        return min(ge) if ge else tokens

    def _verify_dense_ms(self, tokens: int) -> float:
        curve = _monotone_curve(self.dense_ms_curve)
        if not curve:
            return 1.0
        limit = self._effective_cudagraph_limit()
        if limit > 0 and tokens <= limit:
            padded = self._bucket_tokens(tokens)
            idx = bisect_left([x for x, _ in curve], padded)
            y = curve[min(idx, len(curve) - 1)][1]
            return max(y, 1e-6)
        if limit > 0:
            above = [(x, y) for x, y in curve if x > limit]
            if above:
                return max(_interpolate_piecewise(above, tokens), 1e-6)
        return max(_interpolate_piecewise(curve, tokens), 1e-6)

    def _verify_ms(self, tokens: int, decode_kv_tokens: int) -> float:
        return max(
            self._verify_dense_ms(tokens)
            + max(self.kv_ms_per_token, 0.0) * float(decode_kv_tokens),
            1e-6,
        )

    def _draft_ms(self, num_seqs: int, k: int, max_k: int, decode_kv_tokens: int) -> float:
        if k == 0 or num_seqs == 0:
            return 0.0
        curve = _monotone_curve(self.draft_ms_curve)
        if not curve:
            base_dense = 0.0
        else:
            limit = self._effective_cudagraph_limit()
            if limit > 0 and num_seqs <= limit:
                padded = self._bucket_tokens(num_seqs)
                idx = bisect_left([x for x, _ in curve], padded)
                base_dense = curve[min(idx, len(curve) - 1)][1]
            else:
                base_dense = _interpolate_piecewise(curve, num_seqs)
        scale = float(k) / float(max(max_k, 1))
        kv_cost = float(k) * max(self.draft_kv_ms_per_token, 0.0) * float(decode_kv_tokens)
        return max(base_dense * scale + kv_cost, 0.0)

    def _expected_emitted_tokens(self, num_seqs: int, k: int) -> float:
        if num_seqs == 0:
            return 0.0
        survival = 1.0
        extra = 0.0
        for prob in self.acceptance_by_position[:k]:
            survival *= min(max(prob, 0.0), 1.0)
            extra += survival
        return float(num_seqs) * (1.0 + extra)

    def _select_draft_width_from_curves(
        self, num_seqs: int, decode_kv_tokens: int, capped_max_k: int
    ) -> int:
        best_k = 0
        best_tps = float("-inf")
        for k in range(capped_max_k + 1):
            expected = self._expected_emitted_tokens(num_seqs, k)
            verify_tokens = num_seqs * (1 + k)
            cost_ms = self._draft_ms(
                num_seqs, k, capped_max_k, decode_kv_tokens
            ) + self._verify_ms(verify_tokens, decode_kv_tokens)
            tps = expected / max(cost_ms, 1e-6)
            if tps > best_tps + 1e-12:
                best_tps = tps
                best_k = k
        return best_k

    def select_draft_width(
        self,
        num_seqs: int,
        decode_kv_tokens: int,
        max_k: int | None = None,
        *,
        is_mixed_step: bool = False,
    ) -> int:
        """Runtime-equivalent decision matching XEngine Rust's `select_draft_width_for_step`.

        - Mixed prefill+decode steps fall back to static `max_k` unless
          `allow_mixed_step_adaptive` is True.
        - Hard `max_decode_kv_tokens` bypass returns `0`.
        - In-range table hits return `min(entry.optimal_draft_width, capped_max_k)`.
        - KV above the largest declared bucket for a matched batch caps the curve
          evaluation by the largest bucket's width.
        - Batch sizes above the largest declared batch fall back to the fitted
          step-function + piecewise-linear cost curves.
        """
        if isinstance(num_seqs, bool) or num_seqs < 0:
            raise ValueError(f"num_seqs must be a non-negative integer, got {num_seqs!r}")
        if isinstance(decode_kv_tokens, bool) or decode_kv_tokens < 0:
            raise ValueError(
                f"decode_kv_tokens must be a non-negative integer, got {decode_kv_tokens!r}"
            )
        resolved_max_k = self.max_draft_tokens if max_k is None else max_k
        if isinstance(resolved_max_k, bool) or resolved_max_k < 0:
            raise ValueError(f"max_k must be a non-negative integer, got {resolved_max_k!r}")
        if num_seqs == 0 or resolved_max_k == 0:
            return 0
        if is_mixed_step and not self.allow_mixed_step_adaptive:
            return resolved_max_k
        if self.max_decode_kv_tokens > 0 and decode_kv_tokens > self.max_decode_kv_tokens:
            return 0
        policy_cap = (
            min(resolved_max_k, self.max_draft_tokens)
            if self.max_draft_tokens > 0
            else resolved_max_k
        )
        capped_max_k = min(policy_cap, len(self.acceptance_by_position))

        ge_batches = [cell.batch_size for cell in self.table if cell.batch_size >= num_seqs]
        if not ge_batches:
            if self.table and not self.dense_ms_curve:
                return 0
            return self._select_draft_width_from_curves(
                num_seqs, decode_kv_tokens, capped_max_k
            )

        target_batch = min(ge_batches)
        query_kv = _batch_total_to_kv_lookup_key(
            num_seqs, decode_kv_tokens, self.kv_bucket_unit
        )
        batch_entries = sorted(
            (cell for cell in self.table if cell.batch_size == target_batch),
            key=lambda cell: cell.kv_bucket,
        )
        for entry in batch_entries:
            if entry.kv_bucket >= query_kv:
                return min(entry.optimal_draft_width, capped_max_k)

        largest_width = batch_entries[-1].optimal_draft_width
        cap = min(largest_width, capped_max_k)
        if not self.dense_ms_curve:
            return cap
        return min(
            self._select_draft_width_from_curves(num_seqs, decode_kv_tokens, capped_max_k),
            cap,
        )


def compute_wheel_file_sha256(path: Path) -> str:
    """Compute the lowercase 64-hex SHA-256 digest of a wheel artifact on disk."""
    wheel_path = Path(path)
    if not wheel_path.is_file():
        raise FileNotFoundError(
            f"Wheel file does not exist or is not a regular file: {wheel_path}"
        )
    digest = hashlib.sha256()
    with wheel_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def compute_adaptive_draft_policy_sha256(
    payload: Mapping[str, Any] | AdaptiveDraftPolicyExport,
) -> str:
    """Compute RFC 8785 canonical JSON SHA-256 digest of a policy payload.

    Strips ONLY the top-level `"approval_id"` and `"policy_sha256"` envelope fields,
    serializes all remaining policy fields using RFC 8785 canonical JSON (UTF-16
    code-unit key ordering and ECMAScript float formatting matching XEngine Rust's
    `canonical_json` byte-for-byte), and returns the lowercase 64-hex SHA-256 digest.
    """
    if isinstance(payload, AdaptiveDraftPolicyExport):
        raw: Mapping[str, Any] = payload.model_dump(mode="json", by_alias=True)
    elif isinstance(payload, Mapping):
        raw = payload
    else:
        raise TypeError(
            "payload must be a Mapping or AdaptiveDraftPolicyExport, "
            f"got {type(payload).__name__}"
        )
    stripped = {
        key: val
        for key, val in raw.items()
        if key not in ("approval_id", "policy_sha256")
    }
    return hashlib.sha256(_canonical_json_rfc8785(stripped)).hexdigest()


class PolicyApprovalRecord(_StrictModel):
    """Independent trusted approval record bound to a canonical policy SHA-256 digest."""

    approval_id: NonEmptyStr
    status: Literal["approved", "revoked"]
    policy_sha256: NonEmptyStr
    model: NonEmptyStr
    backend: NonEmptyStr
    hardware: NonEmptyStr
    tp_size: PositiveInt
    engine_revision: NonEmptyStr
    wheel_sha256: NonEmptyStr
    approved_by: NonEmptyStr
    issued_at: NonEmptyStr

    @field_validator("policy_sha256")
    @classmethod
    def _validate_record_policy_sha256(cls, value: str) -> str:
        return _validate_sha256_hex(value, field_name="policy_sha256")

    @field_validator("wheel_sha256")
    @classmethod
    def _validate_record_wheel_sha256(cls, value: str) -> str:
        return _validate_sha256_hex(value, field_name="wheel_sha256")

    @model_validator(mode="after")
    def _validate_non_blank_strings(self) -> PolicyApprovalRecord:
        for field_name in (
            "approval_id",
            "model",
            "backend",
            "hardware",
            "engine_revision",
            "approved_by",
            "issued_at",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        return self


class PolicyApprovalRegistry(_StrictModel):
    """Independent trusted approval registry (`evolith.policy_approval_registry.v1`)."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        populate_by_name=True,
    )

    schema_id: Literal["evolith.policy_approval_registry.v1"] = Field(
        default="evolith.policy_approval_registry.v1",
        alias="schema",
    )
    records: list[PolicyApprovalRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_approval_ids(self) -> PolicyApprovalRegistry:
        seen: set[str] = set()
        for record in self.records:
            if record.approval_id in seen:
                raise ValueError(f"Duplicate approval_id in registry: {record.approval_id!r}")
            seen.add(record.approval_id)
        return self


def issue_policy_approval_record(
    policy_payload: Mapping[str, Any] | AdaptiveDraftPolicyExport,
    *,
    approval_id: str,
    approved_by: str,
    issued_at: str | None = None,
    engine_revision: str | None = None,
    wheel_sha256: str | None = None,
) -> PolicyApprovalRecord:
    """Issue a `PolicyApprovalRecord` bound to the policy's RFC 8785 canonical SHA-256 digest."""
    if isinstance(policy_payload, AdaptiveDraftPolicyExport):
        raw = policy_payload.model_dump(mode="json", by_alias=True)
    elif isinstance(policy_payload, Mapping):
        raw = dict(policy_payload)
    else:
        raise TypeError(
            "policy_payload must be a Mapping or AdaptiveDraftPolicyExport, "
            f"got {type(policy_payload).__name__}"
        )
    if not isinstance(approval_id, str) or not approval_id.strip():
        raise ValueError("approval_id must be a non-empty string")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise ValueError("approved_by must be a non-empty string")

    validated = AdaptiveDraftPolicyExport.model_validate({**raw, "approval_id": approval_id})
    resolved_rev = (
        validated.engine_revision if engine_revision is None else engine_revision
    )
    if resolved_rev is None or not resolved_rev.strip():
        raise ValueError("engine_revision must be non-empty on the policy or provided explicitly")
    if (
        validated.engine_revision is not None
        and validated.engine_revision.strip().lower() != resolved_rev.strip().lower()
    ):
        raise ValueError(
            f"engine_revision argument {resolved_rev!r} contradicts policy engine_revision "
            f"{validated.engine_revision!r}"
        )

    resolved_wheel = validated.wheel_sha256 if wheel_sha256 is None else wheel_sha256
    if resolved_wheel is None or not resolved_wheel.strip():
        raise ValueError("wheel_sha256 must be non-empty on the policy or provided explicitly")
    resolved_wheel = _validate_sha256_hex(resolved_wheel.strip(), field_name="wheel_sha256")
    if (
        validated.wheel_sha256 is not None
        and validated.wheel_sha256.strip().lower() != resolved_wheel
    ):
        raise ValueError(
            f"wheel_sha256 argument {resolved_wheel!r} contradicts policy wheel_sha256 "
            f"{validated.wheel_sha256!r}"
        )

    resolved_issued_at = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if issued_at is None
        else issued_at
    )
    digest = compute_adaptive_draft_policy_sha256(raw)
    return PolicyApprovalRecord(
        approval_id=approval_id.strip(),
        status="approved",
        policy_sha256=digest,
        model=validated.model,
        backend=validated.backend,
        hardware=validated.hardware,
        tp_size=validated.tp_size,
        engine_revision=resolved_rev.strip(),
        wheel_sha256=resolved_wheel,
        approved_by=approved_by.strip(),
        issued_at=resolved_issued_at,
    )


@overload
def revoke_policy_approval_record(
    target: PolicyApprovalRecord,
    approval_id: None = None,
) -> PolicyApprovalRecord: ...


@overload
def revoke_policy_approval_record(
    target: PolicyApprovalRegistry,
    approval_id: str,
) -> PolicyApprovalRegistry: ...


def revoke_policy_approval_record(
    target: PolicyApprovalRecord | PolicyApprovalRegistry,
    approval_id: str | None = None,
) -> PolicyApprovalRecord | PolicyApprovalRegistry:
    """Return a revoked copy of a `PolicyApprovalRecord` or update a `PolicyApprovalRegistry`."""
    if isinstance(target, PolicyApprovalRecord):
        if approval_id is not None and approval_id != target.approval_id:
            raise ValueError(
                f"approval_id {approval_id!r} does not match record {target.approval_id!r}"
            )
        return target.model_copy(update={"status": "revoked"})
    if isinstance(target, PolicyApprovalRegistry):
        if approval_id is None or not approval_id.strip():
            raise ValueError("approval_id is required when revoking within a PolicyApprovalRegistry")
        found = False
        updated: list[PolicyApprovalRecord] = []
        for record in target.records:
            if record.approval_id == approval_id:
                updated.append(record.model_copy(update={"status": "revoked"}))
                found = True
            else:
                updated.append(record)
        if not found:
            raise KeyError(f"approval_id {approval_id!r} not found in PolicyApprovalRegistry")
        return target.model_copy(update={"records": updated})
    raise TypeError(
        "target must be a PolicyApprovalRecord or PolicyApprovalRegistry, "
        f"got {type(target).__name__}"
    )


def verify_policy_approval(
    policy_payload: Mapping[str, Any] | AdaptiveDraftPolicyExport,
    registry: PolicyApprovalRegistry,
    *,
    expected_model: str,
    expected_backend: str,
    expected_hardware: str,
    expected_tp_size: int,
    expected_engine_revision: str,
    expected_wheel_sha256: str,
    actual_wheel_sha256: str | None = None,
) -> tuple[bool, str]:
    """Fail-closed verification of a live adaptive draft policy against a trusted registry."""
    if not isinstance(registry, PolicyApprovalRegistry):
        return False, "invalid_registry: expected PolicyApprovalRegistry"

    if isinstance(policy_payload, AdaptiveDraftPolicyExport):
        raw: Mapping[str, Any] = policy_payload.model_dump(mode="json", by_alias=True)
    elif isinstance(policy_payload, Mapping):
        raw = policy_payload
    else:
        return False, f"invalid_policy_payload: expected mapping, got {type(policy_payload).__name__}"

    if not isinstance(expected_model, str) or not expected_model.strip():
        return False, "missing_runtime_identity: expected_model must be non-empty"
    if not isinstance(expected_backend, str) or not expected_backend.strip():
        return False, "missing_runtime_identity: expected_backend must be non-empty"
    if not isinstance(expected_hardware, str) or not expected_hardware.strip():
        return False, "missing_runtime_identity: expected_hardware must be non-empty"
    if isinstance(expected_tp_size, bool) or not isinstance(expected_tp_size, int) or expected_tp_size < 1:
        return False, "missing_runtime_identity: expected_tp_size must be a positive integer"
    if not isinstance(expected_engine_revision, str) or not expected_engine_revision.strip():
        return False, "missing_runtime_identity: expected_engine_revision must be non-empty"
    if not isinstance(expected_wheel_sha256, str) or not expected_wheel_sha256.strip():
        return False, "missing_runtime_identity: expected_wheel_sha256 must be non-empty"
    try:
        norm_expected_wheel = _validate_sha256_hex(
            expected_wheel_sha256.strip(), field_name="expected_wheel_sha256"
        )
    except ValueError as exc:
        return False, f"invalid_runtime_identity: {exc}"

    if actual_wheel_sha256 is None or (
        isinstance(actual_wheel_sha256, str) and not actual_wheel_sha256.strip()
    ):
        return (
            False,
            "missing_actual_wheel_sha256: active policy requires verified actual loaded "
            "wheel SHA-256; declared pin alone is insufficient",
        )
    if not isinstance(actual_wheel_sha256, str):
        return (
            False,
            "invalid_actual_wheel_sha256: actual_wheel_sha256 must be a 64-character "
            "hexadecimal SHA-256 digest",
        )
    try:
        norm_actual_wheel = _validate_sha256_hex(
            actual_wheel_sha256.strip(), field_name="actual_wheel_sha256"
        )
    except ValueError as exc:
        return False, f"invalid_actual_wheel_sha256: {exc}"
    if norm_actual_wheel != norm_expected_wheel:
        return (
            False,
            "wheel_sha256_runtime_mismatch: declared pin "
            f"{norm_expected_wheel} != actual loaded wheel {norm_actual_wheel}",
        )

    try:
        policy = AdaptiveDraftPolicyExport.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        return False, f"invalid_policy_schema: {exc}"

    if policy.advisory_only:
        return False, "advisory_only_policy: advisory_only=True cannot activate live execution"
    if not policy.enabled:
        return False, "disabled_policy: enabled=False"
    if policy.approval_id is None or not policy.approval_id.strip():
        return False, "missing_approval_id: active policy requires approval_id"
    if policy.engine_revision is None or not policy.engine_revision.strip():
        return False, "missing_policy_runtime_identity: policy missing engine_revision"
    if policy.wheel_sha256 is None or not policy.wheel_sha256.strip():
        return False, "missing_policy_runtime_identity: policy missing wheel_sha256"
    try:
        norm_policy_wheel = _validate_sha256_hex(
            policy.wheel_sha256.strip(), field_name="policy.wheel_sha256"
        )
    except ValueError as exc:
        return False, f"invalid_policy_runtime_identity: {exc}"

    approval_id = policy.approval_id.strip()
    record = next((r for r in registry.records if r.approval_id == approval_id), None)
    if record is None:
        return False, f"unknown_approval_id: {approval_id!r} not found in trusted approval registry"
    if record.status != "approved":
        return False, f"revoked_approval_id: {approval_id!r} has status {record.status!r}"

    try:
        computed_sha256 = compute_adaptive_draft_policy_sha256(raw)
    except (TypeError, ValueError) as exc:
        return False, f"canonical_digest_error: {exc}"

    if policy.policy_sha256 is not None and policy.policy_sha256.lower() != computed_sha256:
        return (
            False,
            f"policy_sha256_envelope_mismatch: envelope {policy.policy_sha256.lower()} "
            f"!= computed {computed_sha256}",
        )
    if record.policy_sha256.lower() != computed_sha256:
        return (
            False,
            f"policy_sha256_mismatch: approved {record.policy_sha256.lower()} "
            f"!= computed {computed_sha256}",
        )

    norm_exp_model = expected_model.strip().lower()
    norm_exp_backend = _normalize_policy_backend(expected_backend)
    norm_exp_hw = expected_hardware.strip().lower()
    norm_exp_rev = expected_engine_revision.strip().lower()

    identity_checks: list[tuple[str, bool, str]] = [
        (
            "model",
            policy.model.strip().lower() == norm_exp_model
            and record.model.strip().lower() == norm_exp_model,
            f"policy={policy.model!r}, record={record.model!r}, expected={expected_model!r}",
        ),
        (
            "backend",
            _normalize_policy_backend(policy.backend) == norm_exp_backend
            and _normalize_policy_backend(record.backend) == norm_exp_backend,
            f"policy={policy.backend!r}, record={record.backend!r}, expected={expected_backend!r}",
        ),
        (
            "hardware",
            policy.hardware.strip().lower() == norm_exp_hw
            and record.hardware.strip().lower() == norm_exp_hw,
            f"policy={policy.hardware!r}, record={record.hardware!r}, expected={expected_hardware!r}",
        ),
        (
            "tp_size",
            policy.tp_size == expected_tp_size and record.tp_size == expected_tp_size,
            f"policy={policy.tp_size}, record={record.tp_size}, expected={expected_tp_size}",
        ),
        (
            "engine_revision",
            policy.engine_revision.strip().lower() == norm_exp_rev
            and record.engine_revision.strip().lower() == norm_exp_rev,
            f"policy={policy.engine_revision!r}, record={record.engine_revision!r}, "
            f"expected={expected_engine_revision!r}",
        ),
        (
            "wheel_sha256",
            norm_policy_wheel
            == record.wheel_sha256.lower()
            == norm_actual_wheel
            == norm_expected_wheel,
            f"policy={norm_policy_wheel!r}, record={record.wheel_sha256.lower()!r}, "
            f"actual={norm_actual_wheel!r}, expected={norm_expected_wheel!r}",
        ),
    ]
    for field_name, matched, detail in identity_checks:
        if not matched:
            return False, f"runtime_identity_mismatch:{field_name} ({detail})"

    return True, f"verified:{record.approval_id}:{computed_sha256}"


def _convert_kv_bucket_value(
    kv_bucket: int,
    batch_size: int,
    *,
    src_unit: KvBucketUnit,
    dst_unit: KvBucketUnit,
) -> int:
    if src_unit == dst_unit:
        return kv_bucket
    if src_unit == "per_request_mean_tokens" and dst_unit == "batch_total_tokens":
        return kv_bucket * batch_size
    if src_unit == "batch_total_tokens" and dst_unit == "per_request_mean_tokens":
        if kv_bucket % batch_size != 0:
            raise ValueError(
                f"Cannot losslessly convert kv_bucket={kv_bucket} for batch_size={batch_size} "
                "from 'batch_total_tokens' to 'per_request_mean_tokens': not evenly divisible"
            )
        return kv_bucket // batch_size
    raise ValueError(f"Unsupported kv_bucket_unit conversion: {src_unit!r} -> {dst_unit!r}")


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
    advisory_only: bool = True,
    kv_bucket_unit: KvBucketUnit | None = None,
    convert_kv_buckets: bool = False,
    allow_mixed_step_adaptive: bool = False,
    tp_size: int = 1,
    engine_revision: str | None = None,
    wheel_sha256: str | None = None,
    approval_id: str | None = None,
    policy_sha256: str | None = None,
) -> dict[str, Any]:
    """Export an `AdaptiveDraftPolicyTable` to XEngine's `--spec-adaptive-policy` JSON schema."""
    if not isinstance(policy, AdaptiveDraftPolicyTable):
        raise TypeError("policy must be an AdaptiveDraftPolicyTable instance")
    resolved_kv_ms = policy.kv_ms_per_token if kv_ms_per_token is None else kv_ms_per_token
    resolved_cg_limit = policy.cudagraph_limit if cudagraph_limit is None else cudagraph_limit
    resolved_kv_unit = policy.kv_bucket_unit if kv_bucket_unit is None else kv_bucket_unit
    if resolved_kv_unit not in ("per_request_mean_tokens", "batch_total_tokens"):
        raise ValueError(f"Unsupported kv_bucket_unit {resolved_kv_unit!r}")
    if resolved_kv_unit != policy.kv_bucket_unit and not convert_kv_buckets:
        raise ValueError(
            f"Cannot override kv_bucket_unit from '{policy.kv_bucket_unit}' to "
            f"'{resolved_kv_unit}' without explicit convert_kv_buckets=True"
        )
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
            "advisory_only": advisory_only,
            "model": model,
            "backend": backend,
            "hardware": hardware,
            "tp_size": tp_size,
            "engine_revision": engine_revision,
            "wheel_sha256": wheel_sha256,
            "approval_id": approval_id,
            "policy_sha256": policy_sha256,
            "enabled": enabled,
            "kv_bucket_unit": resolved_kv_unit,
            "allow_mixed_step_adaptive": allow_mixed_step_adaptive,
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
                    "kv_bucket": _convert_kv_bucket_value(
                        entry.kv_bucket,
                        entry.batch_size,
                        src_unit=policy.kv_bucket_unit,
                        dst_unit=resolved_kv_unit,
                    ),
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

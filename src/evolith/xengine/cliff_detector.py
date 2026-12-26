"""Automatic adjacent-shape performance cliff detection for Evolith (Issue #216 P0).

Detects abrupt latency jumps and drops across adjacent batch/row sizes ``M`` under a
pinned execution context (hardware, model, library versions, precision, layout, TP
topology, operator, and weight shape).

Key guarantees:
- Strict separation between ``real_measurement`` datasets and ``synthetic_fixture``
  validation inputs, and between ``observed_real`` workload shapes and
  ``diagnostic_probe`` sweeps.
- Sample-count and noise-bound aware classification: distinguishes smooth scaling,
  confirmed performance cliffs, high-noise / under-sampled inconclusive transitions,
  and missing comparable buckets (never fabricates gains or interpolates gaps).
- Attributes transitions to observed library switches, kernel symbol switches, CUDA
  Graph bucket boundaries, Tensor Core utilization drops, DRAM throughput drops,
  workspace size changes, and TP shard layout changes.
- Generates prioritized, deterministic targeted re-measurement plans covering each
  anomaly point and its adjacent neighbors, and reconciles re-measurement results
  while preserving full evidence even when zero cliffs are found.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

CLIFF_REPORT_SCHEMA_VERSION = "evolith.perf_cliff_report.v1"


class CliffContext(BaseModel):
    """Pinned execution context shared by all adjacent-M observations in one sweep."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hardware_name: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    op_name: str = Field(min_length=1)
    weight_shape: tuple[int, int]
    precision: str = Field(min_length=1)
    layout: str = Field(default="row_major", min_length=1)
    tp_size: int = Field(default=1, ge=1)
    engine_commit: str = ""
    wheel_sha256: str = ""
    library_versions: dict[str, str] = Field(default_factory=dict)
    dataset_kind: Literal["real_measurement", "synthetic_fixture"] = "real_measurement"

    @model_validator(mode="after")
    def _validate_weight_shape(self) -> CliffContext:
        n_dim, k_dim = self.weight_shape
        if n_dim <= 0 or k_dim <= 0:
            raise ValueError(
                "[Evolith-Cliff-01] weight_shape dimensions (N, K) must be positive | "
                "non-positive matrix dimensions are invalid for GEMM/operator sweeps | "
                "Fix: pass positive (N, K) integers."
            )
        return self


class ShapeObservation(BaseModel):
    """Measured latency and hardware/dispatch metadata for one row count ``m``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    m: int = Field(ge=1)
    durations_us: tuple[float, ...] = Field(min_length=1)
    origin: Literal["observed_real", "diagnostic_probe"] = "observed_real"
    backend: str = Field(default="unknown", min_length=1)
    library: str = Field(default="unknown", min_length=1)
    kernel_symbol: str = Field(default="unknown", min_length=1)
    cuda_graph_bucket: int | None = Field(default=None, ge=1)
    tensor_core_util: float | None = Field(default=None, ge=0.0, le=1.0)
    dram_throughput_gbps: float | None = Field(default=None, ge=0.0)
    workspace_bytes: int | None = Field(default=None, ge=0)
    tp_shard_layout: str | None = None
    frequency_weight: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_durations(self) -> ShapeObservation:
        if any(not isfinite(val) or val <= 0.0 for val in self.durations_us):
            raise ValueError(
                f"[Evolith-Cliff-01] m={self.m} contains non-positive or non-finite duration_us | "
                "all latency samples must be finite and strictly positive | "
                "Fix: remove corrupted timing samples before cliff detection."
            )
        return self


class CliffDetectionConfig(BaseModel):
    """Thresholds governing cliff detection, noise filtering, and prioritization."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    min_samples: int = Field(default=5, ge=2)
    min_latency_jump_ratio: float = Field(default=1.35, gt=1.0)
    min_drop_recovery_ratio: float = Field(default=0.74, gt=0.0, lt=1.0)
    max_relative_noise_iqr: float = Field(default=0.25, gt=0.0)
    noise_separation_factor: float = Field(default=1.05, ge=1.0)
    tensor_core_drop_delta: float = Field(default=0.15, gt=0.0, le=1.0)
    dram_drop_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    require_contiguous_buckets: bool = True
    expected_buckets: tuple[int, ...] = ()
    historical_experiment_cost_gpu_s: float = Field(default=60.0, gt=0.0)


class ShapeLatencySummary(BaseModel):
    """Robust per-M latency and noise statistics."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    m: int
    origin: Literal["observed_real", "diagnostic_probe"]
    sample_count: int
    median_us: float
    q25_us: float
    q75_us: float
    iqr_us: float
    relative_noise_iqr: float
    lower_bound_us: float
    upper_bound_us: float
    us_per_row: float
    backend: str
    library: str
    kernel_symbol: str
    cuda_graph_bucket: int | None
    tensor_core_util: float | None
    dram_throughput_gbps: float | None
    workspace_bytes: int | None
    tp_shard_layout: str | None
    frequency_weight: float


TransitionStatus = Literal[
    "smooth",
    "confirmed_cliff_jump",
    "confirmed_cliff_drop",
    "noisy_inconclusive",
    "insufficient_samples",
    "missing_comparable_data",
]


class AdjacentTransitionAnalysis(BaseModel):
    """Comparison between two consecutive observed ``m`` values."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    m_prev: int
    m_next: int
    bucket_gap: int
    status: TransitionStatus
    median_prev_us: float
    median_next_us: float
    latency_ratio: float
    per_row_ratio: float
    delta_us: float
    noise_separated: bool
    triggers: tuple[str, ...] = ()
    recoverable_us_estimate: float = Field(ge=0.0)
    priority_score: float = Field(ge=0.0)
    needs_remeasurement: bool = False
    note: str = ""


class MissingBucketGap(BaseModel):
    """Explicit gap record when expected or adjacent buckets lack comparable data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    between_m: tuple[int, int] | None = None
    missing_m_values: tuple[int, ...]
    status: Literal["missing_comparable_data"] = "missing_comparable_data"
    fabricated_gain: Literal[False] = False
    reason: str


class RemeasurementTarget(BaseModel):
    """Targeted follow-up probe for an anomaly point and its neighbors."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    anchor_m: int
    probe_m_values: tuple[int, ...]
    reason: str
    priority_score: float = Field(ge=0.0)
    recommended_samples: int = Field(ge=2)


class CliffSweepInput(BaseModel):
    """Complete serializable input bundle for cliff detection."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    context: CliffContext
    observations: tuple[ShapeObservation, ...] = Field(min_length=1)
    config: CliffDetectionConfig = Field(default_factory=CliffDetectionConfig)

    @model_validator(mode="after")
    def _validate_unique_m(self) -> CliffSweepInput:
        seen = [obs.m for obs in self.observations]
        if len(seen) != len(set(seen)):
            raise ValueError(
                "[Evolith-Cliff-01] Duplicate `m` values in observations | "
                "repeated measurements for the same M must be combined into one ShapeObservation "
                "or passed to `reconcile_cliff_remeasurements` | "
                "Fix: deduplicate `m` entries before running cliff detection."
            )
        return self


class PerformanceCliffReport(BaseModel):
    """Complete deterministic output of performance cliff detection."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["evolith.perf_cliff_report.v1"] = "evolith.perf_cliff_report.v1"
    diagnostic_only: Literal[True] = True
    input_sha256: str
    context: CliffContext
    observed_real_m_values: tuple[int, ...]
    diagnostic_probe_m_values: tuple[int, ...]
    observed_m_range: tuple[int, int]
    summaries: tuple[ShapeLatencySummary, ...]
    transitions: tuple[AdjacentTransitionAnalysis, ...]
    confirmed_cliffs: tuple[AdjacentTransitionAnalysis, ...]
    inconclusive_transitions: tuple[AdjacentTransitionAnalysis, ...]
    missing_bucket_gaps: tuple[MissingBucketGap, ...]
    remeasurement_plan: tuple[RemeasurementTarget, ...]
    cliffs_found: bool


def _summarize_observation(obs: ShapeObservation) -> ShapeLatencySummary:
    arr = np.asarray(obs.durations_us, dtype=np.float64)
    med = float(median(obs.durations_us))
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    iqr = max(0.0, q75 - q25)
    rel_noise = iqr / med if med > 0.0 else 0.0
    # Use IQR-anchored envelope when sample size >= 4; otherwise full min..max span.
    if len(arr) >= 4:
        lower = max(0.0, q25)
        upper = q75
    else:
        lower = float(np.min(arr))
        upper = float(np.max(arr))
    return ShapeLatencySummary(
        m=obs.m,
        origin=obs.origin,
        sample_count=len(obs.durations_us),
        median_us=round(med, 4),
        q25_us=round(q25, 4),
        q75_us=round(q75, 4),
        iqr_us=round(iqr, 4),
        relative_noise_iqr=round(rel_noise, 6),
        lower_bound_us=round(lower, 4),
        upper_bound_us=round(upper, 4),
        us_per_row=round(med / float(obs.m), 4),
        backend=obs.backend,
        library=obs.library,
        kernel_symbol=obs.kernel_symbol,
        cuda_graph_bucket=obs.cuda_graph_bucket,
        tensor_core_util=obs.tensor_core_util,
        dram_throughput_gbps=obs.dram_throughput_gbps,
        workspace_bytes=obs.workspace_bytes,
        tp_shard_layout=obs.tp_shard_layout,
        frequency_weight=obs.frequency_weight,
    )


_MISSING_ATTRIBUTION_SENTINELS: frozenset[str] = frozenset(
    {"", "unknown", "unprofiled", "none", "n/a", "na"}
)


def _is_known_attribution(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in _MISSING_ATTRIBUTION_SENTINELS


def _detect_triggers(
    prev_s: ShapeLatencySummary,
    next_s: ShapeLatencySummary,
    cfg: CliffDetectionConfig,
) -> tuple[str, ...]:
    triggers: list[str] = []
    if (
        _is_known_attribution(prev_s.library)
        and _is_known_attribution(next_s.library)
        and prev_s.library != next_s.library
    ):
        triggers.append(f"library_switch:{prev_s.library}->{next_s.library}")
    if (
        _is_known_attribution(prev_s.backend)
        and _is_known_attribution(next_s.backend)
        and prev_s.backend != next_s.backend
    ):
        triggers.append(f"backend_switch:{prev_s.backend}->{next_s.backend}")
    if (
        _is_known_attribution(prev_s.kernel_symbol)
        and _is_known_attribution(next_s.kernel_symbol)
        and prev_s.kernel_symbol != next_s.kernel_symbol
    ):
        triggers.append(f"kernel_switch:{prev_s.kernel_symbol}->{next_s.kernel_symbol}")
    if (
        prev_s.cuda_graph_bucket is not None
        and next_s.cuda_graph_bucket is not None
        and prev_s.cuda_graph_bucket != next_s.cuda_graph_bucket
    ):
        triggers.append(
            f"cuda_graph_bucket_boundary:{prev_s.cuda_graph_bucket}->{next_s.cuda_graph_bucket}"
        )
    if (
        prev_s.tensor_core_util is not None
        and next_s.tensor_core_util is not None
        and (prev_s.tensor_core_util - next_s.tensor_core_util) >= cfg.tensor_core_drop_delta
    ):
        triggers.append(
            f"tensor_core_drop:{prev_s.tensor_core_util:.2f}->{next_s.tensor_core_util:.2f}"
        )
    if (
        prev_s.dram_throughput_gbps is not None
        and next_s.dram_throughput_gbps is not None
        and prev_s.dram_throughput_gbps > 0.0
        and (next_s.dram_throughput_gbps / prev_s.dram_throughput_gbps) <= cfg.dram_drop_ratio
    ):
        triggers.append(
            f"dram_throughput_drop:{prev_s.dram_throughput_gbps:.1f}->{next_s.dram_throughput_gbps:.1f}GB/s"
        )
    if (
        prev_s.workspace_bytes is not None
        and next_s.workspace_bytes is not None
        and prev_s.workspace_bytes != next_s.workspace_bytes
    ):
        triggers.append(f"workspace_change:{prev_s.workspace_bytes}->{next_s.workspace_bytes}B")
    if (
        _is_known_attribution(prev_s.tp_shard_layout)
        and _is_known_attribution(next_s.tp_shard_layout)
        and prev_s.tp_shard_layout != next_s.tp_shard_layout
    ):
        triggers.append(f"tp_shard_change:{prev_s.tp_shard_layout}->{next_s.tp_shard_layout}")
    return tuple(triggers)


def detect_performance_cliffs(sweep: CliffSweepInput) -> PerformanceCliffReport:
    """Analyze an adjacent-M sweep for performance cliffs without fabricating missing data."""
    cfg = sweep.config
    canonical_bytes = json.dumps(
        sweep.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    input_sha = hashlib.sha256(canonical_bytes).hexdigest()

    ordered_obs = sorted(sweep.observations, key=lambda o: o.m)
    summaries = tuple(_summarize_observation(obs) for obs in ordered_obs)
    observed_m_set = {s.m for s in summaries}

    missing_gaps: list[MissingBucketGap] = []
    if cfg.expected_buckets:
        expected_sorted = sorted(set(cfg.expected_buckets))
        missing_expected = tuple(m for m in expected_sorted if m not in observed_m_set)
        if missing_expected:
            missing_gaps.append(
                MissingBucketGap(
                    between_m=None,
                    missing_m_values=missing_expected,
                    reason=(
                        "Expected bucket(s) absent from measured sweep; recorded explicitly "
                        "without interpolating latency or fabricating gains."
                    ),
                )
            )

    transitions: list[AdjacentTransitionAnalysis] = []
    for prev_s, next_s in zip(summaries, summaries[1:], strict=False):
        gap = next_s.m - prev_s.m
        if cfg.expected_buckets:
            skipped = tuple(
                m for m in sorted(set(cfg.expected_buckets)) if prev_s.m < m < next_s.m
            )
            has_bucket_gap = len(skipped) > 0
        else:
            skipped = tuple(range(prev_s.m + 1, next_s.m)) if gap > 1 else ()
            has_bucket_gap = cfg.require_contiguous_buckets and gap > 1

        ratio = next_s.median_us / prev_s.median_us
        per_row_ratio = next_s.us_per_row / prev_s.us_per_row
        delta_us = next_s.median_us - prev_s.median_us
        triggers = _detect_triggers(prev_s, next_s, cfg)

        if has_bucket_gap and skipped:
            if not cfg.expected_buckets:
                missing_gaps.append(
                    MissingBucketGap(
                        between_m=(prev_s.m, next_s.m),
                        missing_m_values=skipped,
                        reason=(
                            f"Missing intermediate bucket(s) between m={prev_s.m} and m={next_s.m}; "
                            "transition marked missing_comparable_data without fabricating gains."
                        ),
                    )
                )
            transitions.append(
                AdjacentTransitionAnalysis(
                    m_prev=prev_s.m,
                    m_next=next_s.m,
                    bucket_gap=gap,
                    status="missing_comparable_data",
                    median_prev_us=prev_s.median_us,
                    median_next_us=next_s.median_us,
                    latency_ratio=round(ratio, 4),
                    per_row_ratio=round(per_row_ratio, 4),
                    delta_us=round(delta_us, 4),
                    noise_separated=False,
                    triggers=triggers,
                    recoverable_us_estimate=0.0,
                    priority_score=0.0,
                    needs_remeasurement=False,
                    note=(
                        f"Non-adjacent buckets ({prev_s.m}->{next_s.m}, missing {list(skipped)}); "
                        "do not infer cliff or fabricate speedup across missing buckets."
                    ),
                )
            )
            continue

        jump_separated = next_s.lower_bound_us >= prev_s.upper_bound_us * cfg.noise_separation_factor
        drop_separated = prev_s.lower_bound_us >= next_s.upper_bound_us * cfg.noise_separation_factor
        high_noise = (
            prev_s.relative_noise_iqr > cfg.max_relative_noise_iqr
            or next_s.relative_noise_iqr > cfg.max_relative_noise_iqr
        )
        under_sampled = (
            prev_s.sample_count < cfg.min_samples or next_s.sample_count < cfg.min_samples
        )

        is_jump_candidate = ratio >= cfg.min_latency_jump_ratio
        is_drop_candidate = ratio <= cfg.min_drop_recovery_ratio

        status: TransitionStatus = "smooth"
        noise_separated = False
        recoverable_us = 0.0
        needs_remeasure = False
        note = "Smooth adjacent scaling within noise bounds."

        if is_jump_candidate:
            noise_separated = jump_separated and not high_noise
            if under_sampled:
                status = "insufficient_samples"
                needs_remeasure = True
                note = (
                    f"Candidate jump {ratio:.2f}x at {prev_s.m}->{next_s.m}, but sample count "
                    f"({prev_s.sample_count}, {next_s.sample_count}) < min_samples={cfg.min_samples}."
                )
            elif not noise_separated:
                status = "noisy_inconclusive"
                needs_remeasure = True
                note = (
                    f"Apparent jump {ratio:.2f}x at {prev_s.m}->{next_s.m} overlaps noise bounds "
                    f"(rel_iqr={prev_s.relative_noise_iqr:.2f}/{next_s.relative_noise_iqr:.2f}); "
                    "requires targeted re-measurement."
                )
            else:
                status = "confirmed_cliff_jump"
                recoverable_us = max(0.0, delta_us)
                needs_remeasure = True
                note = (
                    f"Confirmed performance cliff jump {ratio:.2f}x ({prev_s.median_us:.1f}->"
                    f"{next_s.median_us:.1f} us) at m={prev_s.m}->{next_s.m}."
                )
        elif is_drop_candidate:
            noise_separated = drop_separated and not high_noise
            if under_sampled:
                status = "insufficient_samples"
                needs_remeasure = True
                note = (
                    f"Candidate drop {ratio:.2f}x at {prev_s.m}->{next_s.m}, but sample count "
                    f"< min_samples={cfg.min_samples}."
                )
            elif not noise_separated:
                status = "noisy_inconclusive"
                needs_remeasure = True
                note = (
                    f"Apparent drop {ratio:.2f}x at {prev_s.m}->{next_s.m} overlaps noise bounds; "
                    "requires targeted re-measurement."
                )
            else:
                status = "confirmed_cliff_drop"
                recoverable_us = max(0.0, prev_s.median_us - next_s.median_us)
                needs_remeasure = True
                note = (
                    f"Confirmed recovery/drop boundary {ratio:.2f}x ({prev_s.median_us:.1f}->"
                    f"{next_s.median_us:.1f} us) at m={prev_s.m}->{next_s.m}."
                )
        elif under_sampled:
            status = "insufficient_samples"
            needs_remeasure = True
            note = (
                f"Sample count ({prev_s.sample_count}, {next_s.sample_count}) < "
                f"min_samples={cfg.min_samples} at {prev_s.m}->{next_s.m}; "
                "cannot classify as smooth or cliff."
            )
        elif high_noise:
            status = "noisy_inconclusive"
            needs_remeasure = True
            note = (
                f"High measurement variance at {prev_s.m}->{next_s.m} "
                f"(rel_iqr={prev_s.relative_noise_iqr:.2f}/{next_s.relative_noise_iqr:.2f}); "
                "cannot classify as smooth or cliff."
            )

        freq_weight = (
            next_s.frequency_weight
            if status == "confirmed_cliff_jump"
            else max(prev_s.frequency_weight, next_s.frequency_weight)
        )
        eff_weight = freq_weight if freq_weight > 0.0 else 1.0
        priority = (
            (eff_weight * recoverable_us) / cfg.historical_experiment_cost_gpu_s
            if recoverable_us > 0.0
            else 0.0
        )

        transitions.append(
            AdjacentTransitionAnalysis(
                m_prev=prev_s.m,
                m_next=next_s.m,
                bucket_gap=gap,
                status=status,
                median_prev_us=prev_s.median_us,
                median_next_us=next_s.median_us,
                latency_ratio=round(ratio, 4),
                per_row_ratio=round(per_row_ratio, 4),
                delta_us=round(delta_us, 4),
                noise_separated=noise_separated,
                triggers=triggers,
                recoverable_us_estimate=round(recoverable_us, 4),
                priority_score=round(priority, 6),
                needs_remeasurement=needs_remeasure,
                note=note,
            )
        )

    confirmed = tuple(
        t for t in transitions if t.status in ("confirmed_cliff_jump", "confirmed_cliff_drop")
    )
    inconclusive = tuple(
        t for t in transitions if t.status in ("noisy_inconclusive", "insufficient_samples")
    )

    plan_by_anchor: dict[int, RemeasurementTarget] = {}
    for tr in transitions:
        if not tr.needs_remeasurement:
            continue
        anchor = tr.m_next if tr.status != "confirmed_cliff_drop" else tr.m_prev
        neighbors = tuple(sorted({max(1, anchor - 1), tr.m_prev, anchor, tr.m_next, anchor + 1}))
        rec_samples = max(cfg.min_samples * 2, 11)
        cand = RemeasurementTarget(
            anchor_m=anchor,
            probe_m_values=neighbors,
            reason=f"{tr.status} at {tr.m_prev}->{tr.m_next} (ratio={tr.latency_ratio:.2f}x)",
            priority_score=tr.priority_score,
            recommended_samples=rec_samples,
        )
        existing = plan_by_anchor.get(anchor)
        if existing is None or cand.priority_score > existing.priority_score:
            plan_by_anchor[anchor] = cand

    remeasurement_plan = tuple(
        sorted(plan_by_anchor.values(), key=lambda r: (-r.priority_score, r.anchor_m))
    )

    observed_real = tuple(s.m for s in summaries if s.origin == "observed_real")
    diagnostic_probe = tuple(s.m for s in summaries if s.origin == "diagnostic_probe")

    return PerformanceCliffReport(
        input_sha256=input_sha,
        context=sweep.context,
        observed_real_m_values=observed_real,
        diagnostic_probe_m_values=diagnostic_probe,
        observed_m_range=(summaries[0].m, summaries[-1].m),
        summaries=summaries,
        transitions=tuple(transitions),
        confirmed_cliffs=confirmed,
        inconclusive_transitions=inconclusive,
        missing_bucket_gaps=tuple(missing_gaps),
        remeasurement_plan=remeasurement_plan,
        cliffs_found=bool(confirmed),
    )


def reconcile_cliff_remeasurements(
    initial_sweep: CliffSweepInput,
    remeasurements: Sequence[ShapeObservation],
) -> PerformanceCliffReport:
    """Merge targeted neighbor re-measurements into a sweep and re-run cliff detection.

    Re-measurements replace noisy/under-sampled observations at matching ``m`` (or add
    newly probed neighbors) without mutating ``initial_sweep``.
    """
    by_m: dict[int, ShapeObservation] = {obs.m: obs for obs in initial_sweep.observations}
    for obs in remeasurements:
        by_m[obs.m] = obs
    merged = CliffSweepInput(
        context=initial_sweep.context,
        observations=tuple(by_m[m] for m in sorted(by_m)),
        config=initial_sweep.config,
    )
    return detect_performance_cliffs(merged)


def detect_cliffs_from_file(path: Path) -> PerformanceCliffReport:
    """Load a JSON ``CliffSweepInput`` from disk and run deterministic cliff detection."""
    data = CliffSweepInput.model_validate_json(path.read_bytes())
    return detect_performance_cliffs(data)


__all__ = [
    "AdjacentTransitionAnalysis",
    "CLIFF_REPORT_SCHEMA_VERSION",
    "CliffContext",
    "CliffDetectionConfig",
    "CliffSweepInput",
    "MissingBucketGap",
    "PerformanceCliffReport",
    "RemeasurementTarget",
    "ShapeLatencySummary",
    "ShapeObservation",
    "detect_cliffs_from_file",
    "detect_performance_cliffs",
    "reconcile_cliff_remeasurements",
]

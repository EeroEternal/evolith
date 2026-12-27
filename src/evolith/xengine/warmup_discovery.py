"""Automatic warmup coverage gap discovery and minimum-cost set-cover solver.

Compares a startup `WarmupCoverageManifest` against observed runtime specialization
dispatch/recompilation traces, rejects undeclared out-of-contract shapes rather than
warming unbounded shape spaces, and solves a greedy minimum-cover warmup suite
targeting `runtime_recompilations == 0` with minimal added startup latency.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
NonNegInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
ShapeBucket = int | str


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class SpecializationKey(_StrictModel):
    """Exact kernel/graph specialization identity that determines JIT/capture coverage."""

    backend: NonEmptyStr
    kernel: NonEmptyStr
    dtype: NonEmptyStr
    shape_bucket: ShapeBucket
    alignment: PositiveInt
    has_aux_save_states: bool
    mixed_step: bool
    spec_width: NonNegInt
    graph_mode: NonEmptyStr

    @field_validator("shape_bucket")
    @classmethod
    def _validate_shape_bucket(cls, value: ShapeBucket) -> ShapeBucket:
        if isinstance(value, bool):
            raise ValueError("shape_bucket cannot be a boolean")
        if isinstance(value, int):
            if value <= 0:
                raise ValueError("shape_bucket integer must be positive")
            return value
        if not value.strip():
            raise ValueError("shape_bucket string must be non-empty")
        return value

    def canonical_id(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


class WarmupContract(_StrictModel):
    """Declared finite contract bounding which specialization keys may be warmed."""

    allowed_backends: list[NonEmptyStr] = Field(min_length=1)
    allowed_kernels: list[NonEmptyStr] = Field(min_length=1)
    allowed_dtypes: list[NonEmptyStr] = Field(min_length=1)
    allowed_shape_buckets: list[ShapeBucket] = Field(min_length=1)
    allowed_alignments: list[PositiveInt] = Field(min_length=1)
    max_spec_width: NonNegInt
    allowed_graph_modes: list[NonEmptyStr] = Field(min_length=1)
    allow_aux_save_states: bool = True
    allow_mixed_step: bool = True

    def rejection_reason(self, key: SpecializationKey) -> str | None:
        if key.backend not in self.allowed_backends:
            return f"undeclared_backend:{key.backend}"
        if key.kernel not in self.allowed_kernels:
            return f"undeclared_kernel:{key.kernel}"
        if key.dtype not in self.allowed_dtypes:
            return f"undeclared_dtype:{key.dtype}"
        if key.shape_bucket not in self.allowed_shape_buckets:
            return f"out_of_contract_shape_bucket:{key.shape_bucket}"
        if key.alignment not in self.allowed_alignments:
            return f"unsupported_alignment:{key.alignment}"
        if key.spec_width > self.max_spec_width:
            return f"spec_width_exceeds_contract:{key.spec_width}>{self.max_spec_width}"
        if key.graph_mode not in self.allowed_graph_modes:
            return f"undeclared_graph_mode:{key.graph_mode}"
        if key.has_aux_save_states and not self.allow_aux_save_states:
            return "aux_save_states_not_in_contract"
        if key.mixed_step and not self.allow_mixed_step:
            return "mixed_step_not_in_contract"
        return None


class WarmupCoverageManifest(_StrictModel):
    """Startup manifest declaring warmed specializations and finite contract bounds."""

    manifest_id: NonEmptyStr
    warmed_keys: list[SpecializationKey]
    contract: WarmupContract


class RuntimeDispatchTrace(_StrictModel):
    """Observed runtime dispatch/recompilation counts for one specialization key."""

    key: SpecializationKey
    recompilation_count: NonNegInt
    dispatch_count: PositiveInt = 1
    observed_compile_ms: NonNegFloat = 0.0


class WarmupProbeSpec(_StrictModel):
    """Startup warmup probe covering one or more specialization keys."""

    probe_id: NonEmptyStr
    covers: list[SpecializationKey] = Field(min_length=1)
    estimated_startup_ms: PositiveFloat


class RejectedSpecialization(_StrictModel):
    key: SpecializationKey
    reason: NonEmptyStr
    recompilation_count: NonNegInt


class WarmupGapReport(_StrictModel):
    schema_version: Literal["evolith.warmup_gap_report.v1"] = "evolith.warmup_gap_report.v1"
    manifest_id: NonEmptyStr
    observed_unique_keys: NonNegInt
    already_warmed_keys: list[SpecializationKey]
    manifest_drift_keys: list[SpecializationKey]
    uncovered_keys: list[SpecializationKey]
    rejected_out_of_contract: list[RejectedSpecialization]
    selected_probes: list[WarmupProbeSpec]
    residual_uncovered_keys: list[SpecializationKey]
    estimated_added_startup_ms: NonNegFloat
    observed_runtime_recompilations: NonNegInt
    predicted_in_contract_recompilations: NonNegInt
    predicted_runtime_recompilations: NonNegInt


def _aggregate_traces(
    traces: Sequence[RuntimeDispatchTrace],
) -> tuple[dict[str, SpecializationKey], dict[str, int]]:
    keys_by_id: dict[str, SpecializationKey] = {}
    recompiles_by_id: dict[str, int] = {}
    for trace in traces:
        cid = trace.key.canonical_id()
        keys_by_id.setdefault(cid, trace.key)
        recompiles_by_id[cid] = recompiles_by_id.get(cid, 0) + trace.recompilation_count
    return keys_by_id, recompiles_by_id


def discover_warmup_gaps(
    manifest: WarmupCoverageManifest,
    traces: Sequence[RuntimeDispatchTrace],
    *,
    candidate_probes: Sequence[WarmupProbeSpec] = (),
    default_single_key_startup_ms: float = 50.0,
    allow_synthetic_single_key_probes: bool = True,
    max_startup_budget_ms: float | None = None,
) -> WarmupGapReport:
    """Discover uncovered specializations and compute a greedy minimum-cover warmup suite."""
    if default_single_key_startup_ms <= 0.0:
        raise ValueError("default_single_key_startup_ms must be positive")
    if max_startup_budget_ms is not None and max_startup_budget_ms < 0.0:
        raise ValueError("max_startup_budget_ms must be non-negative")

    warmed_ids = {k.canonical_id() for k in manifest.warmed_keys}
    keys_by_id, recompiles_by_id = _aggregate_traces(traces)

    already_warmed: list[SpecializationKey] = []
    manifest_drift: list[SpecializationKey] = []
    uncovered_ids: set[str] = set()
    rejected: list[RejectedSpecialization] = []

    for cid in sorted(keys_by_id):
        key = keys_by_id[cid]
        recompiles = recompiles_by_id[cid]
        if cid in warmed_ids:
            already_warmed.append(key)
            if recompiles > 0:
                manifest_drift.append(key)
            continue
        reason = manifest.contract.rejection_reason(key)
        if reason is not None:
            rejected.append(
                RejectedSpecialization(
                    key=key,
                    reason=reason,
                    recompilation_count=recompiles,
                )
            )
            continue
        uncovered_ids.add(cid)

    # Filter candidate probes so no probe can smuggle out-of-contract specializations.
    valid_probes: list[tuple[WarmupProbeSpec, set[str]]] = []
    seen_probe_ids: set[str] = set()
    for probe in candidate_probes:
        if probe.probe_id in seen_probe_ids:
            raise ValueError(f"Duplicate probe_id `{probe.probe_id}`")
        seen_probe_ids.add(probe.probe_id)
        if any(manifest.contract.rejection_reason(k) is not None for k in probe.covers):
            continue
        cover_ids = {k.canonical_id() for k in probe.covers}
        valid_probes.append((probe, cover_ids))

    if allow_synthetic_single_key_probes:
        covered_by_catalog = set().union(*(cids for _, cids in valid_probes)) if valid_probes else set()
        for cid in sorted(uncovered_ids - covered_by_catalog):
            key = keys_by_id[cid]
            probe_id = f"auto_warmup:{key.kernel}:{key.shape_bucket}:sw{key.spec_width}:{key.graph_mode}"
            suffix = 1
            while probe_id in seen_probe_ids:
                suffix += 1
                probe_id = f"{probe_id}#{suffix}"
            seen_probe_ids.add(probe_id)
            valid_probes.append(
                (
                    WarmupProbeSpec(
                        probe_id=probe_id,
                        covers=[key],
                        estimated_startup_ms=default_single_key_startup_ms,
                    ),
                    {cid},
                )
            )

    remaining = set(uncovered_ids)
    selected_probes: list[WarmupProbeSpec] = []
    spent_ms = 0.0
    used_probe_ids: set[str] = set()

    while remaining:
        best_choice: tuple[float, int, float, str, WarmupProbeSpec, set[str]] | None = None
        for probe, cover_ids in valid_probes:
            if probe.probe_id in used_probe_ids:
                continue
            if (
                max_startup_budget_ms is not None
                and spent_ms + probe.estimated_startup_ms > max_startup_budget_ms + 1e-9
            ):
                continue
            newly_covered = remaining & cover_ids
            if not newly_covered:
                continue
            cost_per_key = probe.estimated_startup_ms / len(newly_covered)
            recompiles_eliminated = sum(recompiles_by_id[cid] for cid in newly_covered)
            score = (
                cost_per_key,
                -recompiles_eliminated,
                probe.estimated_startup_ms,
                probe.probe_id,
            )
            if best_choice is None or score < best_choice[:4]:
                best_choice = (*score, probe, newly_covered)
        if best_choice is None:
            break
        _, _, _, _, chosen_probe, covered_now = best_choice
        selected_probes.append(chosen_probe)
        used_probe_ids.add(chosen_probe.probe_id)
        spent_ms += chosen_probe.estimated_startup_ms
        remaining -= covered_now

    observed_recompilations = sum(recompiles_by_id.values())
    drift_recompilations = sum(recompiles_by_id[k.canonical_id()] for k in manifest_drift)
    residual_recompilations = sum(recompiles_by_id[cid] for cid in remaining)
    rejected_recompilations = sum(item.recompilation_count for item in rejected)
    predicted_in_contract = drift_recompilations + residual_recompilations
    predicted_total = predicted_in_contract + rejected_recompilations

    return WarmupGapReport(
        manifest_id=manifest.manifest_id,
        observed_unique_keys=len(keys_by_id),
        already_warmed_keys=already_warmed,
        manifest_drift_keys=manifest_drift,
        uncovered_keys=[keys_by_id[cid] for cid in sorted(uncovered_ids)],
        rejected_out_of_contract=rejected,
        selected_probes=selected_probes,
        residual_uncovered_keys=[keys_by_id[cid] for cid in sorted(remaining)],
        estimated_added_startup_ms=round(spent_ms, 6),
        observed_runtime_recompilations=observed_recompilations,
        predicted_in_contract_recompilations=predicted_in_contract,
        predicted_runtime_recompilations=predicted_total,
    )

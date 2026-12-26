"""Hardware- & shape-aware dispatch policy generation, reproducible offline replay,
and shadow decision engine (Issue #216 P0 + Issue #215 P0/P1 bridge).

Design invariants:
- Never activates or mutates live serving policies (`shadow_only=True`).
- Strictly pins full environment provenance: workload distribution digest, exact GPU
  device name (RTX 5090 vs RTX 6000D are never conflated even though both are SM120),
  engine commit SHA, pinned EvoKernels wheel SHA-256, driver/CUDA/PyTorch/Triton/library
  versions.
- Rejects duplicate `candidate_id` values fail-closed before ranking or rule synthesis.
- Requires explicit `verified_m_values` on every candidate and generated rule so
  unmeasured gaps inside `[m_min, m_max]` NEVER match a rule and always fall back safely
  to the approved baseline.
- Mandatory HC Split-K workspace verification: any candidate targeting HC/Split-K MUST
  provide an `HCSplitKWorkspaceSpec` matching its `weight_shape` (`down_n`), `split_k`,
  and every covered `m` in `verified_m_values`, verified via `check_hc_splitk_workspace`.
- Shadow decision engine isolates drift confirmation per `regime_id` (unrelated regimes
  never combine) and enforces GPU-second budgets on BOTH fast-path approved replays and
  slow-path experiment proposals.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.xengine.decode_safety_verifier import (
    HCSplitKWorkspaceSpec,
    check_hc_splitk_workspace,
)
from evolith.xengine.execution_evidence import (
    ExpectedRegimeHit,
    PolicyExecutionVerdict,
    evaluate_policy_execution_evidence,
)

OFFLINE_REPLAY_SCHEMA_VERSION = "evolith.offline_candidate_replay.v1"
SHAPE_DISPATCH_POLICY_SCHEMA_VERSION = "evolith.shape_dispatch_policy.v1"
SHADOW_DECISION_SCHEMA_VERSION = "evolith.shadow_dispatch_decisions.v1"

MIN_SCREEN_SPEEDUP = 1.03

CandidateKind = Literal[
    "parameter_search",
    "source_evolution",
    "backend_selection",
    "math_library_selection",
    "equivalent_call_rewrite",
    "operator_fusion",
    "schedule_search",
    "dispatch_policy",
    "memory_planning",
]


def _canonical_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalized_param_key(key: str) -> str:
    return key.strip().lower().replace("_", "").replace("-", "")


def _is_hc_splitk_candidate(cand: CandidateExperimentRecord) -> bool:
    """Return True whenever a candidate targets HyperConnection Split-K or carries split_k params."""
    op_low = cand.op_name.strip().lower()
    be_low = cand.backend.strip().lower()
    if cand.hc_workspace_spec is not None:
        return True
    if any(_normalized_param_key(k) == "splitk" for k in cand.config_params):
        return True
    return any(tok in op_low or tok in be_low for tok in ("hc_", "hc_down", "splitk", "split_k"))


def _validate_unique_candidate_ids(candidates: Sequence[CandidateExperimentRecord]) -> None:
    seen: set[str] = set()
    dups: list[str] = []
    for cand in candidates:
        if cand.candidate_id in seen:
            dups.append(cand.candidate_id)
        seen.add(cand.candidate_id)
    if dups:
        raise ValueError(
            f"[Evolith-Replay-02] Duplicate candidate_id(s) {sorted(set(dups))} in candidate archive | "
            "duplicate IDs allow a failed/rejected record to collide with an eligible record during policy synthesis | "
            "Fix: assign a unique `candidate_id` to every experiment record before ranking."
        )


def _verify_candidate_hc_workspace(cand: CandidateExperimentRecord) -> list[str]:
    """Fail-closed HC Split-K workspace verification matching actual candidate params & covered M."""
    if not _is_hc_splitk_candidate(cand):
        return []
    if cand.hc_workspace_spec is None:
        return [
            "hc_workspace_spec_missing:HC/Split-K candidate requires an explicit HCSplitKWorkspaceSpec"
        ]
    ws = cand.hc_workspace_spec
    errs: list[str] = []
    expected_down_n = cand.weight_shape[0]
    if ws.down_n != expected_down_n:
        errs.append(
            f"hc_workspace_down_n_mismatch:spec={ws.down_n}!=weight_shape[0]={expected_down_n}"
        )
    for raw_key, raw_val in sorted(cand.config_params.items()):
        norm = _normalized_param_key(raw_key)
        if norm == "splitk":
            if raw_key != "split_k":
                errs.append(
                    f"hc_workspace_noncanonical_split_k_alias:{raw_key!r} (use canonical 'split_k')"
                )
            if isinstance(raw_val, bool) or not isinstance(raw_val, int) or ws.split_k != raw_val:
                errs.append(
                    f"hc_workspace_split_k_mismatch:spec={ws.split_k}!=config_params[{raw_key!r}]={raw_val!r}"
                )
        elif norm == "downn":
            if raw_key != "down_n":
                errs.append(
                    f"hc_workspace_noncanonical_down_n_alias:{raw_key!r} (use canonical 'down_n')"
                )
            if isinstance(raw_val, bool) or not isinstance(raw_val, int) or ws.down_n != raw_val:
                errs.append(
                    f"hc_workspace_down_n_param_mismatch:spec={ws.down_n}!=config_params[{raw_key!r}]={raw_val!r}"
                )

    # Check the workspace spec itself AND every covered M value (especially min and max M).
    m_to_check = sorted({ws.rows, *cand.effective_verified_m_values})
    for m_val in m_to_check:
        row_spec = ws.model_copy(update={"rows": m_val})
        res = check_hc_splitk_workspace(row_spec)
        if not res.passed:
            errs.append(f"hc_workspace_unsafe(rows={m_val}):" + "; ".join(res.violations))
            break
    return errs


class OfflineReplayEnvironment(BaseModel):
    """Exact environment & workload fingerprint required for reproducible offline replay."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    hardware_name: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    tp_size: int = Field(default=1, ge=1)
    model_id: str = Field(min_length=1)
    precision: str = Field(min_length=1)
    engine_commit: str = Field(min_length=7)
    evokernels_wheel_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    driver_version: str = Field(min_length=1)
    library_versions: dict[str, str] = Field(default_factory=dict)
    workload_distribution: dict[str, float] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_distribution(self) -> OfflineReplayEnvironment:
        total = 0.0
        for bucket, weight in self.workload_distribution.items():
            if not bucket.strip():
                raise ValueError("[Evolith-Replay-01] Blank bucket key in workload_distribution")
            if not isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"[Evolith-Replay-01] Invalid workload weight {weight!r} for `{bucket}`"
                )
            total += weight
        if total <= 0.0:
            raise ValueError(
                "[Evolith-Replay-01] workload_distribution must have positive total weight"
            )
        return self

    def environment_digest(self) -> str:
        return _canonical_sha256(self.model_dump(mode="json"))

    def execution_digest(self) -> str:
        return _canonical_sha256(self.model_dump(mode="json", exclude={"workload_distribution"}))


class ShapeTiming(BaseModel):
    """Paired diagnostic measurements for one exact row count."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    m: int = Field(gt=0)
    baseline_us: tuple[float, ...] = Field(min_length=2)
    candidate_us: tuple[float, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_pairs(self) -> ShapeTiming:
        if len(self.baseline_us) != len(self.candidate_us) or min(
            *self.baseline_us, *self.candidate_us
        ) <= 0:
            raise ValueError("Expected positive, paired baseline and candidate durations")
        return self

    @property
    def paired_floor(self) -> float:
        return min(a / b for a, b in zip(self.baseline_us, self.candidate_us, strict=True))


class CandidateExperimentRecord(BaseModel):
    """Archived or proposed candidate record preserving type, provenance, and exact covered M."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    op_name: str = Field(min_length=1)
    candidate_kind: CandidateKind
    source_origin: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    hardware_name: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    precision: str = Field(min_length=1)
    tp_size: int = Field(default=1, ge=1)
    weight_shape: tuple[int, int]
    m_min: int = Field(ge=1)
    m_max: int = Field(ge=1)
    verified_m_values: tuple[int, ...] = ()
    timings: tuple[ShapeTiming, ...] = ()
    measurement_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    measured: bool = True
    baseline_median_us: float | None = Field(default=None, gt=0.0)
    candidate_median_us: float | None = Field(default=None, gt=0.0)
    lower_bound_speedup: float | None = Field(default=None, gt=0.0)
    correctness_passed: bool | None = None
    cuda_graph_verified: bool | None = None
    extra_alloc_bytes: int | None = Field(default=None, ge=0)
    experiment_cost_gpu_s: float = Field(gt=0.0)
    hc_workspace_spec: HCSplitKWorkspaceSpec | None = None
    config_params: dict[str, int | float | str | bool] = Field(default_factory=dict)
    status: Literal["approved", "candidate", "rejected", "failed"] = "candidate"
    failure_reason: str = ""

    @model_validator(mode="after")
    def _validate_range_and_coverage(self) -> CandidateExperimentRecord:
        if self.m_max < self.m_min:
            raise ValueError(
                f"[Evolith-Replay-01] Candidate `{self.candidate_id}` has m_max={self.m_max} < m_min={self.m_min}"
            )
        if self.weight_shape[0] <= 0 or self.weight_shape[1] <= 0:
            raise ValueError(
                f"[Evolith-Replay-01] Candidate `{self.candidate_id}` has non-positive weight_shape"
            )
        if self.timings and not self.measured:
            raise ValueError("Unmeasured records cannot carry paired timings")
        if self.measured:
            if (
                self.baseline_median_us is None
                or self.candidate_median_us is None
                or self.lower_bound_speedup is None
            ):
                raise ValueError(
                    f"[Evolith-Replay-04] Measured candidate `{self.candidate_id}` must provide "
                    "positive `baseline_median_us`, `candidate_median_us`, and `lower_bound_speedup` | "
                    "Fix: populate measured timing fields or set `measured=False` for unexecuted candidates."
                )
        else:
            if self.candidate_median_us is not None or self.lower_bound_speedup is not None:
                raise ValueError(
                    f"[Evolith-Replay-04] Unmeasured candidate `{self.candidate_id}` (`measured=False`) "
                    "must NOT carry fabricated `candidate_median_us` or `lower_bound_speedup` | "
                    "Fix: set `candidate_median_us=None` and `lower_bound_speedup=None`."
                )
            if self.correctness_passed is True or self.cuda_graph_verified is True:
                raise ValueError(
                    f"[Evolith-Replay-04] Unmeasured candidate `{self.candidate_id}` (`measured=False`) "
                    "must set `correctness_passed=False` and `cuda_graph_verified=False` | "
                    "an unexecuted candidate cannot claim correctness or CUDA Graph verification | "
                    "Fix: set both flags to False."
                )
            if self.extra_alloc_bytes is not None:
                raise ValueError(
                    f"[Evolith-Replay-04] Unmeasured candidate `{self.candidate_id}` (`measured=False`) "
                    "must set `extra_alloc_bytes=None` | "
                    "an unexecuted candidate has no measured replay allocation evidence | "
                    "Fix: set `extra_alloc_bytes=None`."
                )
            if self.status not in ("rejected", "failed"):
                raise ValueError(
                    f"[Evolith-Replay-04] Unmeasured candidate `{self.candidate_id}` cannot have "
                    f"status={self.status!r} | Fix: set `status='rejected'` or `status='failed'`."
                )
        if self.verified_m_values:
            if any(m < self.m_min or m > self.m_max for m in self.verified_m_values):
                raise ValueError(
                    f"[Evolith-Replay-01] Candidate `{self.candidate_id}` has verified_m_values "
                    f"outside [m_min={self.m_min}, m_max={self.m_max}]"
                )
            if list(self.verified_m_values) != sorted(set(self.verified_m_values)):
                raise ValueError(
                    f"[Evolith-Replay-01] Candidate `{self.candidate_id}` verified_m_values "
                    "must be strictly ascending and deduplicated"
                )
        elif self.m_max > self.m_min:
            raise ValueError(
                f"[Evolith-Replay-03] Candidate `{self.candidate_id}` spans multi-M interval "
                f"[{self.m_min}, {self.m_max}] without explicit `verified_m_values` | "
                "implicit interval coverage allows unmeasured gaps inside [m_min, m_max] to bypass baseline fallback | "
                "Fix: populate `verified_m_values` with the exact measured M values."
            )
        return self

    def measurement_digest(self, environment: OfflineReplayEnvironment, incumbent: str) -> str:
        return _canonical_sha256({
            "execution": environment.execution_digest(),
            "incumbent": incumbent,
            "record": self.model_dump(mode="json", exclude={"measurement_sha256"}),
        })

    @property
    def effective_verified_m_values(self) -> tuple[int, ...]:
        return self.verified_m_values if self.verified_m_values else (self.m_min,)


class RankedCandidateEntry(BaseModel):
    """Deterministic offline replay rank entry for one candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rank: int | None
    candidate_id: str
    op_name: str
    candidate_kind: CandidateKind
    source_origin: str
    backend: str
    eligible: bool
    rejection_reasons: tuple[str, ...] = ()
    measured: bool = True
    measured_speedup: float | None = None
    lower_bound_speedup: float | None = None
    matched_workload_weight: float
    weighted_saved_us: float
    score: float


class OfflineCandidateReplayReport(BaseModel):
    """Bit-for-bit reproducible offline candidate ranking snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["evolith.offline_candidate_replay.v1"] = (
        "evolith.offline_candidate_replay.v1"
    )
    shadow_only: Literal[True] = True
    environment: OfflineReplayEnvironment
    environment_sha256: str
    archive_sha256: str
    min_lower_bound_speedup: float
    ranked_candidates: tuple[RankedCandidateEntry, ...]
    selected_candidate_ids: tuple[str, ...]
    rejected_candidate_ids: tuple[str, ...]
    replay_digest_sha256: str


def _matched_weight_for_verified_m(
    workload_distribution: Mapping[str, float],
    verified_m_values: tuple[int, ...],
) -> float:
    total = sum(workload_distribution.values())
    if total <= 0.0:
        return 0.0
    covered = set(verified_m_values)
    matched = 0.0
    for key, weight in workload_distribution.items():
        clean = key.strip().lower()
        if clean.startswith("m="):
            clean = clean[2:]
        try:
            m_val = int(clean)
        except ValueError:
            continue
        if m_val in covered:
            matched += weight
    return matched / total


def replay_candidate_ranking(
    environment: OfflineReplayEnvironment,
    candidates: Sequence[CandidateExperimentRecord],
    *,
    min_lower_bound_speedup: float = MIN_SCREEN_SPEEDUP,
    approved_baseline_by_op: Mapping[str, str],
    allow_zero_workload_weight: bool = False,
) -> OfflineCandidateReplayReport:
    """Reproducibly rank candidates against a pinned environment and workload distribution."""
    if not isfinite(min_lower_bound_speedup) or min_lower_bound_speedup < MIN_SCREEN_SPEEDUP:
        raise ValueError("Screening threshold must be finite and at least 1.03")
    _validate_unique_candidate_ids(candidates)
    ordered_input = sorted(candidates, key=lambda c: c.candidate_id)
    archive_sha = _canonical_sha256([c.model_dump(mode="json") for c in ordered_input])
    env_sha = environment.environment_digest()

    eligible_rows: list[tuple[tuple[float, float, str], RankedCandidateEntry]] = []
    rejected_rows: list[RankedCandidateEntry] = []

    for cand in ordered_input:
        reasons: list[str] = []
        if cand.hardware_name != environment.hardware_name:
            reasons.append(
                f"hardware_mismatch:{cand.hardware_name}!={environment.hardware_name}"
            )
        if cand.gpu_arch.lower() != environment.gpu_arch.lower():
            reasons.append(f"arch_mismatch:{cand.gpu_arch}!={environment.gpu_arch}")
        if cand.precision.lower() != environment.precision.lower():
            reasons.append(f"precision_mismatch:{cand.precision}!={environment.precision}")
        if cand.tp_size != environment.tp_size:
            reasons.append(f"tp_mismatch:{cand.tp_size}!={environment.tp_size}")
        if cand.status in ("rejected", "failed"):
            reasons.append(
                f"archived_{cand.status}:{cand.failure_reason or 'prior_rejection'}"
            )
        if cand.status in ("candidate", "approved"):
            incumbent = approved_baseline_by_op.get(cand.op_name)
            if not incumbent or not incumbent.strip():
                reasons.append("missing_incumbent")
            elif cand.measurement_sha256 != cand.measurement_digest(environment, incumbent):
                reasons.append("measurement_provenance_mismatch")
            if tuple(t.m for t in cand.timings) != cand.effective_verified_m_values:
                reasons.append("missing_or_mismatched_shape_evidence")
        if not cand.measured:
            reasons.append("unmeasured_prelaunch_rejected")
        if cand.correctness_passed is None:
            reasons.append("correctness_evidence_missing")
        elif not cand.correctness_passed:
            reasons.append("correctness_failed")
        if cand.cuda_graph_verified is None:
            reasons.append("cuda_graph_evidence_missing")
        elif not cand.cuda_graph_verified:
            reasons.append("cuda_graph_unverified")
        if cand.extra_alloc_bytes is None:
            if cand.measured:
                reasons.append("alloc_evidence_missing")
        elif cand.extra_alloc_bytes > 0:
            reasons.append(f"steady_state_alloc:{cand.extra_alloc_bytes}B")
        reasons.extend(_verify_candidate_hc_workspace(cand))

        speedup: float | None = None
        lb_speedup: float | None = None
        weighted_saved = 0.0
        if (
            cand.measured
            and cand.baseline_median_us is not None
            and cand.candidate_median_us is not None
            and cand.lower_bound_speedup is not None
        ):
            speedup = cand.baseline_median_us / cand.candidate_median_us
            lb_val = cand.lower_bound_speedup
            lb_speedup = lb_val
            if lb_val > speedup + 1e-4:
                reasons.append(
                    f"contradictory_speedup_bound:{lb_val:.4f}>{speedup:.4f}"
                )
            if speedup <= min_lower_bound_speedup:
                reasons.append(
                    f"measured_speedup_below_bar:{speedup:.4f}<={min_lower_bound_speedup:.4f}"
                )
            if lb_val <= min_lower_bound_speedup:
                reasons.append(
                    f"below_admission_bar:{lb_val:.4f}<={min_lower_bound_speedup:.4f}"
                )
            if cand.timings:
                floor = lb_val
                for timing in cand.timings:
                    baseline = median(timing.baseline_us)
                    candidate = median(timing.candidate_us)
                    floor = min(floor, timing.paired_floor, baseline / candidate)
                    if floor <= min_lower_bound_speedup:
                        reasons.append(f"shape_below_screen:m={timing.m}")
                        break
                    weight = _matched_weight_for_verified_m(
                        environment.workload_distribution, (timing.m,)
                    )
                    weighted_saved += weight * (baseline - candidate)
                lb_speedup = floor

        matched_w = _matched_weight_for_verified_m(
            environment.workload_distribution, cand.effective_verified_m_values
        )
        if matched_w <= 0.0 and not allow_zero_workload_weight:
            reasons.append("uncovered_by_workload_distribution")

        if reasons:
            weighted_saved = 0.0
        score = weighted_saved / cand.experiment_cost_gpu_s if not reasons else 0.0

        if reasons:
            rejected_rows.append(
                RankedCandidateEntry(
                    rank=None,
                    candidate_id=cand.candidate_id,
                    op_name=cand.op_name,
                    candidate_kind=cand.candidate_kind,
                    source_origin=cand.source_origin,
                    backend=cand.backend,
                    eligible=False,
                    rejection_reasons=tuple(reasons),
                    measured=cand.measured,
                    measured_speedup=round(speedup, 4) if speedup is not None else None,
                    lower_bound_speedup=round(lb_speedup, 4) if lb_speedup is not None else None,
                    matched_workload_weight=round(matched_w, 6),
                    weighted_saved_us=round(weighted_saved, 4),
                    score=0.0,
                )
            )
        else:
            assert speedup is not None and lb_speedup is not None
            entry = RankedCandidateEntry(
                rank=0,
                candidate_id=cand.candidate_id,
                op_name=cand.op_name,
                candidate_kind=cand.candidate_kind,
                source_origin=cand.source_origin,
                backend=cand.backend,
                eligible=True,
                rejection_reasons=(),
                measured=True,
                measured_speedup=round(speedup, 4),
                lower_bound_speedup=round(lb_speedup, 4),
                matched_workload_weight=round(matched_w, 6),
                weighted_saved_us=round(weighted_saved, 4),
                score=round(score, 6),
            )
            eligible_rows.append(((-score, -speedup, cand.candidate_id), entry))

    eligible_rows.sort(key=lambda item: item[0])
    ranked_eligible = [
        entry.model_copy(update={"rank": idx})
        for idx, (_, entry) in enumerate(eligible_rows, start=1)
    ]
    all_ranked = tuple(ranked_eligible + rejected_rows)
    selected_ids = tuple(e.candidate_id for e in ranked_eligible)
    rejected_ids = tuple(e.candidate_id for e in rejected_rows)

    digest_payload = {
        "environment_sha256": env_sha,
        "archive_sha256": archive_sha,
        "incumbents": dict(approved_baseline_by_op),
        "min_lower_bound_speedup": min_lower_bound_speedup,
        "ranked_candidates": [r.model_dump(mode="json") for r in all_ranked],
    }
    return OfflineCandidateReplayReport(
        environment=environment,
        environment_sha256=env_sha,
        archive_sha256=archive_sha,
        min_lower_bound_speedup=min_lower_bound_speedup,
        ranked_candidates=all_ranked,
        selected_candidate_ids=selected_ids,
        rejected_candidate_ids=rejected_ids,
        replay_digest_sha256=_canonical_sha256(digest_payload),
    )


class ShapeDispatchRule(BaseModel):
    """One shape-scoped execution strategy rule matching ONLY explicitly verified M values."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rule_id: str = Field(min_length=1)
    op_name: str = Field(min_length=1)
    weight_shape: tuple[int, int]
    m_min: int = Field(ge=1)
    m_max: int = Field(ge=1)
    verified_m_values: tuple[int, ...] = Field(min_length=1)
    selected_backend: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    candidate_kind: CandidateKind
    lower_bound_speedup: float = Field(gt=MIN_SCREEN_SPEEDUP)
    config_params: dict[str, int | float | str | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_verified_m(self) -> ShapeDispatchRule:
        if list(self.verified_m_values) != sorted(set(self.verified_m_values)):
            raise ValueError(
                f"[Evolith-Replay-03] Rule `{self.rule_id}` verified_m_values must be sorted and unique"
            )
        if any(m < self.m_min or m > self.m_max for m in self.verified_m_values):
            raise ValueError(
                f"[Evolith-Replay-03] Rule `{self.rule_id}` verified_m_values outside [m_min, m_max]"
            )
        return self


class ShapeDispatchPolicy(BaseModel):
    """Hardware- & shape-aware dispatch policy with explicit safe fallback to baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["evolith.shape_dispatch_policy.v1"] = (
        "evolith.shape_dispatch_policy.v1"
    )
    policy_id: str = Field(min_length=1)
    hardware_name: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    precision: str = Field(min_length=1)
    tp_size: int = Field(ge=1)
    engine_commit: str = Field(min_length=7)
    evokernels_wheel_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved_baseline_by_op: dict[str, str] = Field(min_length=1)
    rules: tuple[ShapeDispatchRule, ...] = ()
    rejected_candidates: tuple[str, ...] = ()
    replay_digest_sha256: str
    policy_sha256: str

    def digest_matches(self) -> bool:
        body = self.model_dump(
            mode="json", exclude={"schema_version", "rejected_candidates", "policy_sha256"}
        )
        return self.policy_sha256 == _canonical_sha256(body)


class DispatchResolution(BaseModel):
    """Result of resolving one runtime shape against a ``ShapeDispatchPolicy``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    op_name: str
    weight_shape: tuple[int, int]
    m: int
    selected_backend: str
    rule_matched: bool
    matched_rule_id: str | None = None
    fallback: bool
    fallback_reason: str = ""
    config_params: dict[str, int | float | str | bool] = Field(default_factory=dict)


def generate_shape_dispatch_policy(
    *,
    policy_id: str,
    environment: OfflineReplayEnvironment,
    candidates: Sequence[CandidateExperimentRecord],
    approved_baseline_by_op: Mapping[str, str],
    min_lower_bound_speedup: float = MIN_SCREEN_SPEEDUP,
) -> tuple[ShapeDispatchPolicy, OfflineCandidateReplayReport]:
    """Generate a non-overlapping, hardware-pinned shape dispatch policy with safe fallback."""
    _validate_unique_candidate_ids(candidates)
    replay = replay_candidate_ranking(
        environment,
        candidates,
        min_lower_bound_speedup=min_lower_bound_speedup,
        approved_baseline_by_op=approved_baseline_by_op,
        allow_zero_workload_weight=False,
    )
    by_id = {c.candidate_id: c for c in candidates}
    selected_rules: list[ShapeDispatchRule] = []
    occupied_m: dict[tuple[str, tuple[int, int]], set[int]] = {}

    for entry in replay.ranked_candidates:
        if not entry.eligible:
            continue
        cand = by_id[entry.candidate_id]
        if cand.op_name not in approved_baseline_by_op:
            continue
        key = (cand.op_name, cand.weight_shape)
        verified_sorted = tuple(t.m for t in cand.timings)
        covered_set = set(verified_sorted)
        existing_set = occupied_m.setdefault(key, set())
        if existing_set & covered_set:
            continue
        existing_set.update(covered_set)
        assert cand.lower_bound_speedup is not None
        selected_rules.append(
            ShapeDispatchRule(
                rule_id=f"{cand.op_name}:{cand.weight_shape[0]}x{cand.weight_shape[1]}:m{verified_sorted[0]}_{verified_sorted[-1]}",
                op_name=cand.op_name,
                weight_shape=cand.weight_shape,
                m_min=verified_sorted[0],
                m_max=verified_sorted[-1],
                verified_m_values=verified_sorted,
                selected_backend=cand.backend,
                candidate_id=cand.candidate_id,
                candidate_kind=cand.candidate_kind,
                lower_bound_speedup=min(
                    cand.lower_bound_speedup, *(t.paired_floor for t in cand.timings)
                ),
                config_params=dict(cand.config_params),
            )
        )

    ordered_rules = tuple(
        sorted(
            selected_rules,
            key=lambda r: (r.op_name, r.weight_shape, r.m_min, r.m_max, r.rule_id),
        )
    )
    baselines = dict(sorted(approved_baseline_by_op.items()))
    body_for_hash = {
        "policy_id": policy_id,
        "hardware_name": environment.hardware_name,
        "gpu_arch": environment.gpu_arch,
        "precision": environment.precision,
        "tp_size": environment.tp_size,
        "engine_commit": environment.engine_commit,
        "evokernels_wheel_sha256": environment.evokernels_wheel_sha256,
        "execution_sha256": environment.execution_digest(),
        "approved_baseline_by_op": baselines,
        "rules": [r.model_dump(mode="json") for r in ordered_rules],
        "replay_digest_sha256": replay.replay_digest_sha256,
    }
    policy = ShapeDispatchPolicy(
        policy_id=policy_id,
        hardware_name=environment.hardware_name,
        gpu_arch=environment.gpu_arch,
        precision=environment.precision,
        tp_size=environment.tp_size,
        engine_commit=environment.engine_commit,
        evokernels_wheel_sha256=environment.evokernels_wheel_sha256,
        execution_sha256=environment.execution_digest(),
        approved_baseline_by_op=baselines,
        rules=ordered_rules,
        rejected_candidates=replay.rejected_candidate_ids,
        replay_digest_sha256=replay.replay_digest_sha256,
        policy_sha256=_canonical_sha256(body_for_hash),
    )
    return policy, replay


def resolve_shape_dispatch(
    policy: ShapeDispatchPolicy,
    *,
    environment: OfflineReplayEnvironment,
    incumbent: str,
    op_name: str,
    weight_shape: tuple[int, int],
    m: int,
) -> DispatchResolution:
    """Resolve runtime dispatch with guaranteed safe fallback on any unverified M or mismatch."""
    baseline = incumbent
    reason = ""
    if not policy.digest_matches():
        reason = "policy_digest_mismatch"
    elif environment.hardware_name != policy.hardware_name:
        reason = "hardware_mismatch"
    elif environment.execution_digest() != policy.execution_sha256:
        reason = "execution_environment_mismatch"
    elif policy.approved_baseline_by_op.get(op_name) != incumbent:
        reason = "incumbent_mismatch"
    if reason:
        return DispatchResolution(
            op_name=op_name,
            weight_shape=weight_shape,
            m=m,
            selected_backend=baseline,
            rule_matched=False,
            fallback=True,
            fallback_reason=reason,
        )

    for rule in policy.rules:
        if (
            rule.op_name == op_name
            and rule.weight_shape == weight_shape
            and m in rule.verified_m_values
        ):
            return DispatchResolution(
                op_name=op_name,
                weight_shape=weight_shape,
                m=m,
                selected_backend=rule.selected_backend,
                rule_matched=True,
                matched_rule_id=rule.rule_id,
                fallback=False,
                config_params=dict(rule.config_params),
            )

    return DispatchResolution(
        op_name=op_name,
        weight_shape=weight_shape,
        m=m,
        selected_backend=baseline,
        rule_matched=False,
        fallback=True,
        fallback_reason=f"uncovered_shape:{op_name}[{weight_shape[0]}x{weight_shape[1]}],m={m}",
    )


def verify_shape_dispatch_execution_evidence(
    policy: ShapeDispatchPolicy,
    merged_audit: Mapping[str, Any],
    *,
    expected_world_size: int,
    expected_regime_hits: Sequence[ExpectedRegimeHit] = (),
) -> PolicyExecutionVerdict:
    """Verify serving-stage execution counters for a generated ``ShapeDispatchPolicy``."""
    target_ops = sorted({r.op_name for r in policy.rules})
    return evaluate_policy_execution_evidence(
        merged_audit,
        expected_world_size=expected_world_size,
        target_ops=target_ops,
        expected_policy_id=policy.policy_id,
        expected_regimes=expected_regime_hits,
    )


ShadowAction = Literal[
    "continue_observe",
    "fast_path_replay_approved",
    "slow_path_propose_experiment",
    "record_capability_gap",
    "defer_budget_exhausted",
]


class ShadowWindowObservation(BaseModel):
    """One time window of workload drift and bottleneck telemetry for shadow decision replay."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    window_id: str = Field(min_length=1)
    regime_id: str = Field(min_length=1)
    dominant_op: str = Field(min_length=1)
    drift_score: float = Field(ge=0.0)
    evidence_complete: bool = True
    missing_signals: tuple[str, ...] = ()
    bottleneck_supported: bool = True
    approved_policy_id: str | None = None
    success_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    savings_gpu_s_per_s: float | None = Field(default=None, ge=0.0)
    remaining_applicable_s: float | None = Field(default=None, ge=0.0)
    search_cost_gpu_s: float | None = Field(default=None, ge=0.0)
    verify_cost_gpu_s: float | None = Field(default=None, ge=0.0)
    switch_cost_gpu_s: float | None = Field(default=None, ge=0.0)


class ShadowDecisionConfig(BaseModel):
    """Hysteresis, confirmation, cooldown, and GPU budget controls (#215)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    drift_trigger_threshold: float = Field(default=0.25, gt=0.0)
    drift_release_threshold: float = Field(default=0.12, ge=0.0)
    consecutive_windows_required: int = Field(default=2, ge=1)
    cooldown_windows: int = Field(default=2, ge=0)
    available_gpu_budget_s: float = Field(default=3600.0, ge=0.0)
    min_positive_net_savings_gpu_s: float = Field(default=30.0, ge=0.0)


class ShadowWindowDecision(BaseModel):
    """Auditable shadow decision record for one workload window."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    window_id: str
    regime_id: str
    action: ShadowAction
    reason: str
    shadow_only: Literal[True] = True
    expected_net_savings_gpu_s: float | None = None
    expected_cost_gpu_s: float | None = None
    remaining_budget_gpu_s: float
    suggested_policy_id: str | None = None
    counterfactual_status: Literal["unverified"] = "unverified"


class ShadowDecisionReport(BaseModel):
    """Deterministic sequence of shadow decisions with budget accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["evolith.shadow_dispatch_decisions.v1"] = (
        "evolith.shadow_dispatch_decisions.v1"
    )
    shadow_only: Literal[True] = True
    environment_sha256: str
    decisions: tuple[ShadowWindowDecision, ...]
    initial_budget_gpu_s: float
    remaining_budget_gpu_s: float
    replay_digest_sha256: str


def evaluate_shadow_dispatch_decisions(
    environment: OfflineReplayEnvironment,
    windows: Sequence[ShadowWindowObservation],
    config: ShadowDecisionConfig | None = None,
) -> ShadowDecisionReport:
    """Replay shadow policy / experiment trigger decisions deterministically (#215 / #216).

    Implements per-regime consecutive-window confirmation (unrelated regimes never combine),
    hysteresis, cooldown, missing-cost fail-closed behavior (missing cost never defaults to
    zero), capability-gap logging, and GPU-second budget enforcement on both fast-path
    approved replays and slow-path experiment proposals.
    """
    cfg = config if config is not None else ShadowDecisionConfig()
    env_sha = environment.environment_digest()
    decisions: list[ShadowWindowDecision] = []
    remaining_budget = float(cfg.available_gpu_budget_s)
    consecutive_drift = 0
    consecutive_drift_regime: str | None = None
    cooldown_left = 0

    for win in windows:
        if cooldown_left > 0:
            cooldown_left -= 1
            consecutive_drift = 0
            consecutive_drift_regime = None
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="continue_observe",
                    reason="cooldown_active",
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        if not win.evidence_complete or win.missing_signals:
            consecutive_drift = 0
            consecutive_drift_regime = None
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="continue_observe",
                    reason=(
                        "insufficient_evidence:"
                        + (",".join(win.missing_signals) if win.missing_signals else "incomplete")
                    ),
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        if consecutive_drift_regime is not None and win.regime_id != consecutive_drift_regime:
            consecutive_drift = 0
            consecutive_drift_regime = None

        if win.drift_score >= cfg.drift_trigger_threshold:
            consecutive_drift += 1
            consecutive_drift_regime = win.regime_id
        elif win.drift_score <= cfg.drift_release_threshold:
            consecutive_drift = 0
            consecutive_drift_regime = None

        if consecutive_drift < cfg.consecutive_windows_required:
            reason = (
                "transient_spike_unconfirmed"
                if win.drift_score >= cfg.drift_trigger_threshold
                else "stable_workload"
            )
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="continue_observe",
                    reason=reason,
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        if not win.bottleneck_supported:
            consecutive_drift = 0
            consecutive_drift_regime = None
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="record_capability_gap",
                    reason=f"unsupported_bottleneck:{win.dominant_op}",
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        if win.approved_policy_id:
            if win.switch_cost_gpu_s is None:
                decisions.append(
                    ShadowWindowDecision(
                        window_id=win.window_id,
                        regime_id=win.regime_id,
                        action="continue_observe",
                        reason="missing_switch_cost",
                        remaining_budget_gpu_s=round(remaining_budget, 4),
                    )
                )
                continue
            if (
                win.success_probability is None
                or win.savings_gpu_s_per_s is None
                or win.remaining_applicable_s is None
            ):
                decisions.append(
                    ShadowWindowDecision(
                        window_id=win.window_id,
                        regime_id=win.regime_id,
                        action="continue_observe",
                        reason="missing_savings_estimate",
                        remaining_budget_gpu_s=round(remaining_budget, 4),
                    )
                )
                continue
            net = (
                win.success_probability
                * win.savings_gpu_s_per_s
                * win.remaining_applicable_s
                - win.switch_cost_gpu_s
            )
            if win.switch_cost_gpu_s > remaining_budget:
                decisions.append(
                    ShadowWindowDecision(
                        window_id=win.window_id,
                        regime_id=win.regime_id,
                        action="defer_budget_exhausted",
                        reason=(
                            f"switch_cost_{win.switch_cost_gpu_s:.1f}_exceeds_"
                            f"budget_{remaining_budget:.1f}"
                        ),
                        expected_net_savings_gpu_s=round(net, 4),
                        expected_cost_gpu_s=round(win.switch_cost_gpu_s, 4),
                        remaining_budget_gpu_s=round(remaining_budget, 4),
                    )
                )
                continue
            if net > cfg.min_positive_net_savings_gpu_s:
                remaining_budget -= win.switch_cost_gpu_s
                cooldown_left = cfg.cooldown_windows
                consecutive_drift = 0
                consecutive_drift_regime = None
                decisions.append(
                    ShadowWindowDecision(
                        window_id=win.window_id,
                        regime_id=win.regime_id,
                        action="fast_path_replay_approved",
                        reason=f"approved_policy_positive_net_savings:{net:.2f}gpu_s",
                        expected_net_savings_gpu_s=round(net, 4),
                        expected_cost_gpu_s=round(win.switch_cost_gpu_s, 4),
                        remaining_budget_gpu_s=round(remaining_budget, 4),
                        suggested_policy_id=win.approved_policy_id,
                    )
                )
            else:
                decisions.append(
                    ShadowWindowDecision(
                        window_id=win.window_id,
                        regime_id=win.regime_id,
                        action="continue_observe",
                        reason=f"approved_policy_net_savings_too_small:{net:.2f}gpu_s",
                        expected_net_savings_gpu_s=round(net, 4),
                        expected_cost_gpu_s=round(win.switch_cost_gpu_s, 4),
                        remaining_budget_gpu_s=round(remaining_budget, 4),
                    )
                )
            continue

        # Slow path: propose bounded source/config experiment only if all costs are known & positive net savings.
        if (
            win.success_probability is None
            or win.savings_gpu_s_per_s is None
            or win.remaining_applicable_s is None
            or win.search_cost_gpu_s is None
            or win.verify_cost_gpu_s is None
            or win.switch_cost_gpu_s is None
        ):
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="continue_observe",
                    reason="missing_cost_or_benefit_inputs",
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        total_cost = win.search_cost_gpu_s + win.verify_cost_gpu_s + win.switch_cost_gpu_s
        net_savings = (
            win.success_probability * win.savings_gpu_s_per_s * win.remaining_applicable_s
            - total_cost
        )
        if total_cost > remaining_budget:
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="defer_budget_exhausted",
                    reason=f"cost_{total_cost:.1f}_exceeds_budget_{remaining_budget:.1f}",
                    expected_net_savings_gpu_s=round(net_savings, 4),
                    expected_cost_gpu_s=round(total_cost, 4),
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        if net_savings <= cfg.min_positive_net_savings_gpu_s:
            decisions.append(
                ShadowWindowDecision(
                    window_id=win.window_id,
                    regime_id=win.regime_id,
                    action="continue_observe",
                    reason=f"non_positive_net_savings:{net_savings:.2f}gpu_s",
                    expected_net_savings_gpu_s=round(net_savings, 4),
                    expected_cost_gpu_s=round(total_cost, 4),
                    remaining_budget_gpu_s=round(remaining_budget, 4),
                )
            )
            continue

        remaining_budget -= total_cost
        cooldown_left = cfg.cooldown_windows
        consecutive_drift = 0
        consecutive_drift_regime = None
        decisions.append(
            ShadowWindowDecision(
                window_id=win.window_id,
                regime_id=win.regime_id,
                action="slow_path_propose_experiment",
                reason=f"sustained_drift_positive_net_savings:{net_savings:.2f}gpu_s",
                expected_net_savings_gpu_s=round(net_savings, 4),
                expected_cost_gpu_s=round(total_cost, 4),
                remaining_budget_gpu_s=round(remaining_budget, 4),
            )
        )

    digest_payload = {
        "environment_sha256": env_sha,
        "config": cfg.model_dump(mode="json"),
        "decisions": [d.model_dump(mode="json") for d in decisions],
    }
    return ShadowDecisionReport(
        environment_sha256=env_sha,
        decisions=tuple(decisions),
        initial_budget_gpu_s=round(float(cfg.available_gpu_budget_s), 4),
        remaining_budget_gpu_s=round(remaining_budget, 4),
        replay_digest_sha256=_canonical_sha256(digest_payload),
    )


class ShapeDispatchBundleInput(BaseModel):
    """CLI input bundle for offline replay + shape dispatch policy generation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    policy_id: str = Field(min_length=1)
    environment: OfflineReplayEnvironment
    candidates: tuple[CandidateExperimentRecord, ...] = ()
    approved_baseline_by_op: dict[str, str] = Field(min_length=1)
    min_lower_bound_speedup: float = Field(default=MIN_SCREEN_SPEEDUP, ge=MIN_SCREEN_SPEEDUP)
    shadow_windows: tuple[ShadowWindowObservation, ...] = ()
    shadow_config: ShadowDecisionConfig = Field(default_factory=ShadowDecisionConfig)

    @model_validator(mode="after")
    def _validate_unique_candidates(self) -> ShapeDispatchBundleInput:
        _validate_unique_candidate_ids(self.candidates)
        return self


def run_shape_dispatch_bundle(path: Path) -> dict[str, Any]:
    """Execute offline replay, policy generation, and optional shadow decision replay."""
    bundle = ShapeDispatchBundleInput.model_validate_json(path.read_bytes())
    policy, replay = generate_shape_dispatch_policy(
        policy_id=bundle.policy_id,
        environment=bundle.environment,
        candidates=bundle.candidates,
        approved_baseline_by_op=bundle.approved_baseline_by_op,
        min_lower_bound_speedup=bundle.min_lower_bound_speedup,
    )
    out: dict[str, Any] = {
        "replay": replay.model_dump(mode="json"),
        "policy": policy.model_dump(mode="json"),
    }
    if bundle.shadow_windows:
        shadow = evaluate_shadow_dispatch_decisions(
            bundle.environment,
            bundle.shadow_windows,
            bundle.shadow_config,
        )
        out["shadow_decisions"] = shadow.model_dump(mode="json")
    return out


__all__ = [
    "CandidateExperimentRecord",
    "CandidateKind",
    "DispatchResolution",
    "OFFLINE_REPLAY_SCHEMA_VERSION",
    "OfflineCandidateReplayReport",
    "OfflineReplayEnvironment",
    "RankedCandidateEntry",
    "SHADOW_DECISION_SCHEMA_VERSION",
    "SHAPE_DISPATCH_POLICY_SCHEMA_VERSION",
    "ShadowAction",
    "ShadowDecisionConfig",
    "ShadowDecisionReport",
    "ShadowWindowDecision",
    "ShadowWindowObservation",
    "ShapeDispatchBundleInput",
    "ShapeDispatchPolicy",
    "ShapeDispatchRule",
    "ShapeTiming",
    "evaluate_shadow_dispatch_decisions",
    "generate_shape_dispatch_policy",
    "replay_candidate_ranking",
    "resolve_shape_dispatch",
    "run_shape_dispatch_bundle",
    "verify_shape_dispatch_execution_evidence",
]

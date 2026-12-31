from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evolith.core.topology import PrecisionTrack
from evolith.formal.ptx_safety import (
    format_canonical_output_param_grant,
    is_output_param_grant_subsumed,
)
from evolith.xengine.forced_replay import (
    validate_forced_replay_spec_monotonicity,
)
from evolith.xengine.task import (
    TierMetric,
    XEngineRSITask,
)


def _expected_tier_labels(tier_spec: str) -> tuple[str, ...]:
    labels: list[str] = []
    for item in tier_spec.split(";"):
        part = item.strip()
        if not part:
            continue
        label = part.split(":", 1)[0].strip()
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def build_gate_contract(task: XEngineRSITask) -> tuple[dict[str, object], str]:
    """Build a canonical immutable gate-threshold contract and its SHA256 digest before measurement."""
    contract: dict[str, object] = {
        "repeats": task.repeats,
        "screen_tiers": task.screen_tiers,
        "verify_tiers": task.verify_tiers,
        "min_geomean_gain": task.min_geomean_gain,
        "max_tier_throughput_regression": task.max_tier_throughput_regression,
        "max_ttft_regression": task.max_ttft_regression,
        "max_tpot_regression": task.max_tpot_regression,
        "max_p99_itl_regression": task.max_p99_itl_regression,
        "max_vram_used_mib": task.max_vram_used_mib,
        "max_p99_itl_ms": task.max_p99_itl_ms,
        "max_ttft_ms": task.max_ttft_ms,
        "max_tier_cv": task.max_tier_cv,
        "min_paired_se_z": task.min_paired_se_z,
        "complexity_free_lines": task.complexity_free_lines,
        "complexity_penalty_weight": task.complexity_penalty_weight,
        "max_changed_lines": task.max_changed_lines,
        "precision_track": task.precision_track.value,
        "max_cross_mode_logit_drift": task.max_cross_mode_logit_drift,
        "allowed_output_params": (
            sorted({format_canonical_output_param_grant(p) for p in task.allowed_output_params})
            if task.allowed_output_params is not None
            else None
        ),
        "max_reduction_depth": task.max_reduction_depth,
        "secondary_benchmark_profiles": list(task.secondary_benchmark_profiles),
        "lossy_quality_gate": (
            task.lossy_quality_gate.model_dump() if task.lossy_quality_gate is not None else None
        ),
        "stall_gate_contract_sha256": (
            hashlib.sha256(task.stall_gate_contract_path.read_bytes()).hexdigest()
            if task.stall_gate_contract_path is not None
            and task.stall_gate_contract_path.is_file()
            else None
        ),
        "require_policy_execution_evidence": task.require_policy_execution_evidence,
        "forced_replay_spec": (
            task.forced_replay_spec.model_dump() if task.forced_replay_spec is not None else None
        ),
    }
    if task.stock_noise_floor_path is not None:
        contract["stock_noise_floor_sha256"] = hashlib.sha256(
            task.stock_noise_floor_path.read_bytes()
        ).hexdigest()
        contract["stock_noise_max_drift"] = STOCK_MAX_DRIFT
        contract["stock_noise_max_cv"] = STOCK_MAX_CV
    if task.fa4_execution is not None:
        contract["fa4_execution"] = {**task.fa4_execution.model_dump(mode="json", exclude_defaults=True), "image": task.image}
    if task.fa4_inputs_sha256 is not None:
        contract["fa4_inputs_sha256"] = task.fa4_inputs_sha256
    if task.agent_replay_contract is not None:
        contract["agent_replay_contract"] = task.agent_replay_contract.model_dump(mode="json")
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return contract, digest


def write_gate_contract(task: XEngineRSITask, evidence_dir: Path) -> str:
    """Persist the pre-measurement gate contract and SHA256 into `evidence_dir/gate-contract.json`."""
    contract, digest = build_gate_contract(task)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "gate-contract.json").write_text(
        json.dumps({"sha256": digest, "contract": contract}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return digest


def verify_gate_contract(
    task: XEngineRSITask,
    evidence_dir: Path,
    *,
    expected_sha256: str = "",
) -> str:
    """Verify that the active task gate thresholds match the pre-measurement locked contract."""
    contract_path = evidence_dir / "gate-contract.json"
    if not contract_path.is_file():
        raise RuntimeError(f"locked gate contract missing at {contract_path}")
    try:
        payload = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"locked gate contract malformed JSON: {exc}") from exc
    saved_sha = str(payload.get("sha256") or "")
    saved_contract = payload.get("contract")
    if not saved_sha or not isinstance(saved_contract, dict):
        raise RuntimeError("locked gate contract missing sha256 or contract object")
    rehashed = hashlib.sha256(
        json.dumps(saved_contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if rehashed != saved_sha:
        raise RuntimeError("locked gate contract file was modified (sha256 mismatch)")
    if expected_sha256 and saved_sha != expected_sha256:
        raise RuntimeError(
            f"locked gate contract sha256 {saved_sha[:12]} does not match archive record {expected_sha256[:12]}"
        )
    _, active_sha = build_gate_contract(task)
    if active_sha != saved_sha:
        raise RuntimeError(
            f"active gate thresholds ({active_sha[:12]}) do not match pre-measurement locked "
            f"gate contract ({saved_sha[:12]})"
        )
    return active_sha


def _contract_float(value: object, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Gate contract field `{key}` must be numeric, got {type(value).__name__}")
    return float(value)


def validate_monotonic_gate_contract(
    previous_contract: dict[str, object],
    next_contract: dict[str, object],
) -> tuple[bool, list[str]]:
    """
    Verify that trusted admission gate thresholds only tighten (never relax) across
    incumbent evolution unless explicitly overridden by a human operator.
    """
    violations: list[str] = []
    if not previous_contract:
        return True, violations

    # Lower-bounded thresholds (must not decrease)
    for key in ("repeats", "min_geomean_gain", "min_paired_se_z"):
        if key in previous_contract and key in next_contract:
            prev_v = _contract_float(previous_contract[key], key=key)
            next_v = _contract_float(next_contract[key], key=key)
            if next_v < prev_v:
                violations.append(f"gate relaxed `{key}` from {prev_v} to {next_v}")

    # Upper-bounded thresholds (must not increase)
    for key in (
        "max_tier_throughput_regression",
        "max_ttft_regression",
        "max_tpot_regression",
        "max_p99_itl_regression",
        "max_tier_cv",
        "max_cross_mode_logit_drift",
    ):
        if key in previous_contract and key in next_contract:
            prev_v = _contract_float(previous_contract[key], key=key)
            next_v = _contract_float(next_contract[key], key=key)
            if next_v > prev_v:
                violations.append(f"gate relaxed `{key}` from {prev_v} to {next_v}")

    if previous_contract.get("stock_noise_floor_sha256") and not next_contract.get("stock_noise_floor_sha256"):
        violations.append("gate removed stock A/A calibration")

    # Optional hard ceilings (once set, cannot be removed or raised)
    for key in (
        "max_vram_used_mib", "max_p99_itl_ms", "max_ttft_ms", "max_reduction_depth",
        "stock_noise_max_drift", "stock_noise_max_cv",
    ):
        prev_raw = previous_contract.get(key)
        next_raw = next_contract.get(key)
        if prev_raw is not None:
            if next_raw is None:
                violations.append(f"gate removed hard ceiling `{key}` (was {prev_raw})")
            elif _contract_float(next_raw, key=key) > _contract_float(prev_raw, key=key):
                violations.append(f"gate relaxed hard ceiling `{key}` from {prev_raw} to {next_raw}")

    execution = previous_contract.get("fa4_execution")
    if execution is not None and next_contract.get("fa4_execution") != execution:
        violations.append("gate changed or removed trusted `fa4_execution`")
    pinned = previous_contract.get("fa4_inputs_sha256")
    if pinned is not None and next_contract.get("fa4_inputs_sha256") != pinned:
        violations.append("gate changed or removed pinned `fa4_inputs_sha256`")

    prev_out_params = previous_contract.get("allowed_output_params")
    next_out_params = next_contract.get("allowed_output_params")
    if prev_out_params is not None:
        if not isinstance(prev_out_params, (list, tuple)):
            raise TypeError(
                f"Gate contract field `allowed_output_params` must be list/tuple, got {type(prev_out_params).__name__}"
            )
        prev_out_set = {format_canonical_output_param_grant(str(p)) for p in prev_out_params}
        if next_out_params is None:
            violations.append(
                f"gate removed `allowed_output_params` write-confinement whitelist (was {sorted(prev_out_set)})"
            )
        elif not isinstance(next_out_params, (list, tuple)):
            raise TypeError(
                f"Gate contract field `allowed_output_params` must be list/tuple, got {type(next_out_params).__name__}"
            )
        else:
            next_out_set = {format_canonical_output_param_grant(str(p)) for p in next_out_params}
            widened_out = sorted(
                p for p in next_out_set if not is_output_param_grant_subsumed(p, prev_out_set)
            )
            if widened_out:
                violations.append(
                    f"gate widened `allowed_output_params` with {widened_out} (was {sorted(prev_out_set)})"
                )

    prev_track = str(previous_contract.get("precision_track") or "").strip().lower()
    next_track = str(next_contract.get("precision_track") or "").strip().lower()
    if prev_track == PrecisionTrack.LOSSLESS.value and next_track == PrecisionTrack.CALIBRATED_LOSSY.value:
        violations.append("gate weakened `precision_track` from lossless to calibrated_lossy")

    prev_stall_sha = previous_contract.get("stall_gate_contract_sha256")
    next_stall_sha = next_contract.get("stall_gate_contract_sha256")
    if prev_stall_sha is not None and next_stall_sha != prev_stall_sha:
        violations.append(
            f"gate removed or altered locked `stall_gate_contract_sha256` ({prev_stall_sha} -> {next_stall_sha})"
        )
    if bool(previous_contract.get("require_policy_execution_evidence")) and not bool(
        next_contract.get("require_policy_execution_evidence")
    ):
        violations.append("gate disabled `require_policy_execution_evidence`")

    previous_replay = previous_contract.get("agent_replay_contract")
    if previous_replay is not None and next_contract.get("agent_replay_contract") != previous_replay:
        violations.append("Registered replay contract removed or changed")
    prev_fr = previous_contract.get("forced_replay_spec")
    next_fr = next_contract.get("forced_replay_spec")
    if isinstance(prev_fr, dict):
        violations.extend(
            validate_forced_replay_spec_monotonicity(
                prev_fr,
                next_fr if isinstance(next_fr, dict) else None,
            )
        )

    return not violations, violations




STOCK_MAX_DRIFT = 0.015
STOCK_MAX_CV = 0.05


class StockNoiseFloorReport(BaseModel):
    """Result of a `stock vs stock` (A vs A) baseline noise calibration gate (Issue #150 Phase A)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    passed: bool
    shared_tiers: tuple[str, ...]
    max_abs_drift_ratio: float
    geomean_drift_ratio: float
    max_observed_cv: float
    per_tier_drift: dict[str, float]
    reasons: tuple[str, ...] = ()

    def admission_errors(self) -> list[str]:
        """Independently check a claimed pass, including mutable per-tier data."""
        errors = []
        tiers = set(self.shared_tiers)
        if not tiers or len(tiers) != len(self.shared_tiers) or tiers != self.per_tier_drift.keys():
            errors.append("inconsistent tier coverage")
        if self.reasons:
            errors.append("passing report contains rejection reasons")
        if not 0 <= self.max_observed_cv <= STOCK_MAX_CV:
            errors.append("CV outside calibration budget")
        values = tuple(self.per_tier_drift.values())
        if not values or any(not math.isfinite(v) or abs(v) > STOCK_MAX_DRIFT for v in values):
            errors.append("invalid or excessive tier drift")
        else:
            if self.max_abs_drift_ratio != max(map(abs, values)):
                errors.append("maximum drift disagrees with tiers")
            geometric = math.expm1(statistics.mean(math.log1p(v) for v in values))
            # The producer rounds the individual and aggregate ratios separately to six decimals.
            if not math.isclose(self.geomean_drift_ratio, geometric, rel_tol=0, abs_tol=1.01e-6):
                errors.append("geomean drift disagrees with tiers")
        if not errors:
            return []
        return [
            f"[Evolith-Noise-06] {', '.join(errors)} | inconsistent A/A evidence cannot authorize "
            "promotion | Fix: regenerate calibration from paired stock runs."
        ]


def evaluate_stock_noise_floor(
    arm_a: dict[str, list[TierMetric]],
    arm_b: dict[str, list[TierMetric]],
    *,
    max_abs_drift_ratio: float = STOCK_MAX_DRIFT,
    max_tier_cv: float = STOCK_MAX_CV,
    min_repeats: int = 2,
) -> StockNoiseFloorReport:
    """Measure host/harness noise floor from an identical-source `stock vs stock` A/A run.

    Fails closed on unmatched tiers, non-positive/non-finite throughput samples,
    unequal arm sample counts, or fewer than `min_repeats` valid samples per arm.
    """
    keys_a = set(arm_a)
    keys_b = set(arm_b)
    shared = tuple(sorted(keys_a & keys_b))
    missing_in_b = sorted(keys_a - keys_b)
    missing_in_a = sorted(keys_b - keys_a)
    reasons: list[str] = []
    if missing_in_b:
        reasons.append(
            f"[Evolith-Noise-01] stock-vs-stock tier mismatch: missing in arm_b={missing_in_b} | "
            "unmatched tiers cannot be silently discarded during noise calibration | "
            "Fix: run identical tier suites on both arms."
        )
    if missing_in_a:
        reasons.append(
            f"[Evolith-Noise-01] stock-vs-stock tier mismatch: missing in arm_a={missing_in_a} | "
            "unmatched tiers cannot be silently discarded during noise calibration | "
            "Fix: run identical tier suites on both arms."
        )
    if not shared:
        reasons.append(
            "[Evolith-Noise-01] stock-vs-stock calibration has 0 shared tiers | "
            "cannot bound measurement noise floor without paired tiers | "
            "Fix: run identical tier labels on both arms."
        )
        return StockNoiseFloorReport(
            passed=False,
            shared_tiers=(),
            max_abs_drift_ratio=1.0,
            geomean_drift_ratio=1.0,
            max_observed_cv=1.0,
            per_tier_drift={},
            reasons=tuple(reasons),
        )

    req_repeats = max(2, int(min_repeats))
    per_tier: dict[str, float] = {}
    ratios: list[float] = []
    max_cv = 0.0

    for label in shared:
        reps_a = [m.repeat for m in arm_a[label]]
        reps_b = [m.repeat for m in arm_b[label]]
        if len(set(reps_a)) != len(reps_a) or len(set(reps_b)) != len(reps_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` contains duplicate repeat IDs "
                f"(arm_a={reps_a}, arm_b={reps_b}) | duplicated repeats distort median/CV calibration | "
                "Fix: ensure every repeat index is unique per arm."
            )
            continue
        if set(reps_a) != set(reps_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` repeat IDs do not match across arms "
                f"(arm_a={sorted(reps_a)}, arm_b={sorted(reps_b)}) | "
                "unpaired repeats cannot establish an A/A noise floor | "
                "Fix: pair identical repeat indices across both arms."
            )
            continue
        raw_a = [m.output_throughput_tok_s for m in arm_a[label]]
        raw_b = [m.output_throughput_tok_s for m in arm_b[label]]
        invalid_a = [v for v in raw_a if not math.isfinite(v) or v <= 0.0]
        invalid_b = [v for v in raw_b if not math.isfinite(v) or v <= 0.0]
        if invalid_a or invalid_b:
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` contains non-positive or non-finite "
                f"throughput samples (arm_a_invalid={len(invalid_a)}, arm_b_invalid={len(invalid_b)}) | "
                "invalid samples cannot be silently dropped | "
                "Fix: investigate failed benchmark repeats before calibration."
            )
            continue
        if len(raw_a) < req_repeats or len(raw_b) < req_repeats or len(raw_a) != len(raw_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` has insufficient or unbalanced "
                f"repeats (arm_a={len(raw_a)}, arm_b={len(raw_b)}, required>={req_repeats}) | "
                "cannot estimate CV or paired drift reliably | "
                f"Fix: collect at least {req_repeats} equal repeats per arm."
            )
            continue

        med_a = statistics.median(raw_a)
        med_b = statistics.median(raw_b)
        drift = (med_b - med_a) / med_a
        per_tier[label] = round(drift, 6)
        ratios.append(med_b / med_a)

        for tag, vals in (("arm_a", raw_a), ("arm_b", raw_b)):
            mean_v = statistics.mean(vals)
            cv = statistics.pstdev(vals) / mean_v if mean_v > 0.0 else 0.0
            max_cv = max(max_cv, cv)
            if cv > max_tier_cv:
                reasons.append(
                    f"[Evolith-Noise-02] stock-vs-stock tier `{label}` {tag} CV={cv:.2%} > {max_tier_cv:.2%} | "
                    "host jitter exceeds calibration budget | "
                    "Fix: check thermal throttling, background jobs, or clock locks."
                )
        if abs(drift) > max_abs_drift_ratio:
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` drift={drift:+.2%} exceeds "
                f"+/-{max_abs_drift_ratio:.2%} | identical builds drifted beyond noise floor | "
                "Fix: stabilize host environment before accepting candidate speedups."
            )

    max_abs = max((abs(v) for v in per_tier.values()), default=1.0)
    geomean_drift = (
        math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0 if ratios else 1.0
    )
    return StockNoiseFloorReport(
        passed=not reasons,
        shared_tiers=shared,
        max_abs_drift_ratio=round(max_abs, 6),
        geomean_drift_ratio=round(geomean_drift, 6),
        max_observed_cv=round(max_cv, 6),
        per_tier_drift=per_tier,
        reasons=tuple(reasons),
    )


class PhysicalCeilingBreakdown(BaseModel):
    """SpecPilot-style 3-factor physical ceiling breakdown (Issue #150 Phase A)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_step_us: float
    compute_floor_us: float
    memory_floor_us: float
    comm_floor_us: float
    physical_floor_us: float
    overhead_us: float
    remaining_headroom_pct: float
    dominant_factor: Literal["compute", "memory", "communication"]
    modeled_kernel_coverage: float = 1.0
    coverage_sufficient: bool = True
    physical_wall_reached: bool


def compute_three_factor_ceiling(
    *,
    observed_step_us: float,
    compute_floor_us: float,
    memory_floor_us: float,
    comm_floor_us: float = 0.0,
    wall_headroom_threshold: float = 0.03,
    modeled_kernel_coverage: float = 1.0,
    min_coverage_for_wall: float = 0.5,
) -> PhysicalCeilingBreakdown:
    """Decompose observed latency into compute / memory / communication floors and remaining headroom."""
    obs = max(1e-6, float(observed_step_us))
    comp = max(0.0, float(compute_floor_us))
    mem = max(0.0, float(memory_floor_us))
    comm = max(0.0, float(comm_floor_us))
    cov = min(1.0, max(0.0, float(modeled_kernel_coverage)))
    cov_ok = cov >= max(0.0, float(min_coverage_for_wall))
    factors: tuple[tuple[Literal["compute", "memory", "communication"], float], ...] = (
        ("compute", comp),
        ("memory", mem),
        ("communication", comm),
    )
    dominant_name, floor_us = max(factors, key=lambda kv: kv[1])
    overhead = max(0.0, obs - floor_us)
    headroom = overhead / obs
    return PhysicalCeilingBreakdown(
        observed_step_us=round(obs, 3),
        compute_floor_us=round(comp, 3),
        memory_floor_us=round(mem, 3),
        comm_floor_us=round(comm, 3),
        physical_floor_us=round(floor_us, 3),
        overhead_us=round(overhead, 3),
        remaining_headroom_pct=round(headroom, 6),
        dominant_factor=dominant_name,
        modeled_kernel_coverage=round(cov, 4),
        coverage_sufficient=cov_ok,
        physical_wall_reached=cov_ok and (headroom < max(0.0, float(wall_headroom_threshold))),
    )

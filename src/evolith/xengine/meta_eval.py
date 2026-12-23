"""Attributable Equal-Budget Harness Ablation Evaluator (Issue #122 P1).

Answers the meta-RSI question: *Under an identical base model, frozen source
baseline, hardware profile, and GPU-hour budget, does a newer / fuller Evolith
harness outperform a bare proposer on unseen tasks?*

Enforces strict comparability checks (failing closed if base model, source SHA,
hardware, or budget drift across arms, or if unrecorded manual interventions
occur), counts failed/screening GPU-hours honestly (missing cost is rejected
rather than treated as zero), and reports paired A/B/C/D attribution deltas.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.archive import XEngineArchive, compute_patch_stack_hash
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    evaluate_self_hosting_flywheel,
)
from evolith.xengine.stage_costs import summarize_stage_costs
from evolith.xengine.task import XEngineRSITask
from evolith.xengine.tier0_prescreen import HotScreenAgreementLedger

HarnessArm = Literal[
    "A_bare",
    "B_failure_memory",
    "C_knowledge_packs",
    "D_full_adaptive",
]

MetaEvalVerdict = Literal[
    "PROVEN_HARNESS_GAIN",
    "NO_SIGNIFICANT_GAIN",
    "REGRESSION",
    "INVALID_COMPARISON",
]


class MetaEvalTrialReceipt(BaseModel):
    """Immutable receipt for one equal-budget ablation trial on a single `(task_id, seed, arm)`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    arm: HarnessArm
    seed: int = 0
    base_model: str
    source_sha: str
    hardware_profile: str
    budget_gpu_hours: float = Field(..., gt=0.0)
    used_gpu_hours: float = Field(..., gt=0.0)
    net_geomean_gain: float = 0.0
    worst_tier_regression: float = 0.0
    accepted: bool = False
    unseen_task: bool = True
    manual_interventions: int = Field(default=0, ge=0)


class HarnessArmSummary(BaseModel):
    """Aggregated equal-budget performance summary for one ablation arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: HarnessArm
    trial_count: int
    accepted_count: int
    accept_rate: float
    mean_net_gain: float
    median_net_gain: float
    total_gpu_hours: float
    net_gain_per_gpu_hour: float
    worst_tier_regression: float


class MetaEvalComparisonReport(BaseModel):
    """Auditable A/B/C/D harness ablation report (Issue #122 P1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.meta_eval_ablation.v1"] = "evolith.meta_eval_ablation.v1"
    verdict: MetaEvalVerdict
    unseen_only: bool
    paired_task_seeds: int
    arm_summaries: dict[str, HarnessArmSummary] = Field(default_factory=dict)
    d_minus_a_mean_gain: float | None = None
    d_minus_a_paired_se: float | None = None
    d_minus_a_lcb_2se: float | None = None
    b_minus_a_mean_gain: float | None = None
    c_minus_b_mean_gain: float | None = None
    d_minus_c_mean_gain: float | None = None
    comparability_errors: tuple[str, ...] = ()
    summary: str = ""


def build_ablation_task_variant(
    base_task: XEngineRSITask,
    arm: HarnessArm,
    *,
    run_root: Path | None = None,
    task_id: str = "default",
    seed: int = 0,
) -> XEngineRSITask:
    """Map an A/B/C/D ablation arm onto a physically isolated `XEngineRSITask` configuration.

    Each `(arm, task_id, seed)` receives its own `state_dir_override` so arms never share
    `archive.sqlite3`, distilled `knowledge/`, or evidence directories.
    """
    root = run_root if run_root is not None else (base_task.state_dir / "ablation")
    safe_task = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in task_id.strip()) or "default"
    isolated_state_dir = root / arm / f"{safe_task}_s{int(seed)}"

    if arm == "A_bare":
        return base_task.model_copy(
            update={
                "state_dir_override": isolated_state_dir,
                "enable_lineage_memory": False,
                "enable_knowledge_packs": False,
                "enable_second_order_distillation": False,
                "enable_tree_search": False,
                "enable_scout_probe": False,
                "divide_and_conquer": False,
                "premise_strike_limit": 99,
                "campaign": "none",
            }
        )
    if arm == "B_failure_memory":
        return base_task.model_copy(
            update={
                "state_dir_override": isolated_state_dir,
                "enable_lineage_memory": True,
                "enable_knowledge_packs": False,
                "enable_second_order_distillation": False,
                "enable_tree_search": False,
                "enable_scout_probe": False,
                "divide_and_conquer": False,
                "campaign": "none",
            }
        )
    if arm == "C_knowledge_packs":
        return base_task.model_copy(
            update={
                "state_dir_override": isolated_state_dir,
                "enable_lineage_memory": True,
                "enable_knowledge_packs": True,
                "enable_second_order_distillation": True,
                "enable_tree_search": False,
                "enable_scout_probe": False,
                "divide_and_conquer": False,
                "campaign": "none",
            }
        )
    return base_task.model_copy(
        update={
            "state_dir_override": isolated_state_dir,
            "enable_lineage_memory": True,
            "enable_knowledge_packs": True,
            "enable_second_order_distillation": True,
            "enable_tree_search": True,
            "enable_scout_probe": True,
            "campaign": "auto",
        }
    )


def _verified_net_gain(trial: MetaEvalTrialReceipt) -> float:
    """Only independently accepted trials contribute verified net gain; rejected trials yield 0.0."""
    return trial.net_geomean_gain if trial.accepted else 0.0


def _paired_deltas(
    by_arm_key: dict[HarnessArm, dict[tuple[str, int], MetaEvalTrialReceipt]],
    left: HarnessArm,
    right: HarnessArm,
) -> list[float]:
    left_map = by_arm_key.get(left, {})
    right_map = by_arm_key.get(right, {})
    if left_map.keys() != right_map.keys():
        return []
    shared_keys = sorted(left_map)
    return [
        _verified_net_gain(left_map[k]) - _verified_net_gain(right_map[k])
        for k in shared_keys
    ]


def evaluate_harness_ablation(
    trials: Sequence[MetaEvalTrialReceipt],
    *,
    unseen_only: bool = True,
    require_zero_manual: bool = True,
    min_d_vs_a_gain: float = 0.005,
) -> MetaEvalComparisonReport:
    """Evaluate equal-budget A/B/C/D harness trials with strict comparability and paired stats."""
    filtered = [t for t in trials if (t.unseen_task or not unseen_only)]
    if not filtered:
        return MetaEvalComparisonReport(
            verdict="INVALID_COMPARISON",
            unseen_only=unseen_only,
            paired_task_seeds=0,
            comparability_errors=("No eligible ablation trials after filtering.",),
            summary="No eligible trials.",
        )

    errors: list[str] = []
    # Check comparability per `(task_id, seed)` across arms.
    by_key: dict[tuple[str, int], list[MetaEvalTrialReceipt]] = {}
    by_arm_key: dict[HarnessArm, dict[tuple[str, int], MetaEvalTrialReceipt]] = {}
    by_arm: dict[HarnessArm, list[MetaEvalTrialReceipt]] = {}
    for t in filtered:
        key = (t.task_id, t.seed)
        by_key.setdefault(key, []).append(t)
        by_arm.setdefault(t.arm, []).append(t)
        arm_map = by_arm_key.setdefault(t.arm, {})
        if key in arm_map:
            errors.append(f"Duplicate trial for arm={t.arm}, task={t.task_id}, seed={t.seed}")
        arm_map[key] = t
        if require_zero_manual and t.manual_interventions > 0:
            errors.append(
                f"Trial ({t.arm}, {t.task_id}, seed={t.seed}) had {t.manual_interventions} "
                "manual intervention(s); cannot claim autonomous RSI gain"
            )
        if t.used_gpu_hours > t.budget_gpu_hours + 1e-9:
            errors.append(
                f"Trial ({t.arm}, {t.task_id}, seed={t.seed}) exceeded equal-budget cap "
                f"({t.used_gpu_hours:.4f} > {t.budget_gpu_hours:.4f} GPU-h)"
            )

    arms = set(by_arm_key)
    for (task_id, seed), group in sorted(by_key.items()):
        missing = arms.difference(t.arm for t in group)
        if missing:
            errors.append(
                f"Unpaired trials for task={task_id}, seed={seed}: missing arms {sorted(missing)}"
            )
        models = {t.base_model for t in group}
        shas = {t.source_sha for t in group}
        hws = {t.hardware_profile for t in group}
        budgets = {round(t.budget_gpu_hours, 4) for t in group}
        if len(models) > 1 or len(shas) > 1 or len(hws) > 1 or len(budgets) > 1:
            errors.append(
                f"Incomparable arms on ({task_id}, seed={seed}): "
                f"models={sorted(models)}, shas={sorted(shas)}, hws={sorted(hws)}, budgets={sorted(budgets)}"
            )

    summaries: dict[str, HarnessArmSummary] = {}
    for arm, items in sorted(by_arm.items()):
        gains = [_verified_net_gain(i) for i in items]
        total_gpu_h = sum(i.used_gpu_hours for i in items)
        accepted_cnt = sum(1 for i in items if i.accepted)
        worst_reg = min((i.worst_tier_regression for i in items), default=0.0)
        summaries[arm] = HarnessArmSummary(
            arm=arm,
            trial_count=len(items),
            accepted_count=accepted_cnt,
            accept_rate=round(accepted_cnt / len(items), 4),
            mean_net_gain=round(statistics.mean(gains), 6),
            median_net_gain=round(statistics.median(gains), 6),
            total_gpu_hours=round(total_gpu_h, 6),
            net_gain_per_gpu_hour=round(sum(gains) / max(1e-6, total_gpu_h), 6),
            worst_tier_regression=round(worst_reg, 6),
        )

    da_deltas = _paired_deltas(by_arm_key, "D_full_adaptive", "A_bare")
    ba_deltas = _paired_deltas(by_arm_key, "B_failure_memory", "A_bare")
    cb_deltas = _paired_deltas(by_arm_key, "C_knowledge_packs", "B_failure_memory")
    dc_deltas = _paired_deltas(by_arm_key, "D_full_adaptive", "C_knowledge_packs")

    da_mean = round(statistics.mean(da_deltas), 6) if da_deltas else None
    da_se: float | None = None
    da_lcb: float | None = None
    if len(da_deltas) >= 2:
        da_se = round(statistics.stdev(da_deltas) / math.sqrt(len(da_deltas)), 6)
        da_lcb = round(da_mean - 2.0 * da_se, 6) if da_mean is not None else None

    if errors or not da_deltas:
        if not da_deltas:
            errors.append("No paired (task_id, seed) trials between D_full_adaptive and A_bare.")
        return MetaEvalComparisonReport(
            verdict="INVALID_COMPARISON",
            unseen_only=unseen_only,
            paired_task_seeds=len(da_deltas),
            arm_summaries=summaries,
            d_minus_a_mean_gain=da_mean,
            d_minus_a_paired_se=da_se,
            d_minus_a_lcb_2se=da_lcb,
            b_minus_a_mean_gain=round(statistics.mean(ba_deltas), 6) if ba_deltas else None,
            c_minus_b_mean_gain=round(statistics.mean(cb_deltas), 6) if cb_deltas else None,
            d_minus_c_mean_gain=round(statistics.mean(dc_deltas), 6) if dc_deltas else None,
            comparability_errors=tuple(errors),
            summary="; ".join(errors),
        )

    assert da_mean is not None
    if da_mean < -min_d_vs_a_gain:
        verdict: MetaEvalVerdict = "REGRESSION"
    elif (
        len(da_deltas) >= 2
        and da_mean >= min_d_vs_a_gain
        and da_lcb is not None
        and da_lcb > 0.0
    ):
        verdict = "PROVEN_HARNESS_GAIN"
    else:
        verdict = "NO_SIGNIFICANT_GAIN"

    return MetaEvalComparisonReport(
        verdict=verdict,
        unseen_only=unseen_only,
        paired_task_seeds=len(da_deltas),
        arm_summaries=summaries,
        d_minus_a_mean_gain=da_mean,
        d_minus_a_paired_se=da_se,
        d_minus_a_lcb_2se=da_lcb,
        b_minus_a_mean_gain=round(statistics.mean(ba_deltas), 6) if ba_deltas else None,
        c_minus_b_mean_gain=round(statistics.mean(cb_deltas), 6) if cb_deltas else None,
        d_minus_c_mean_gain=round(statistics.mean(dc_deltas), 6) if dc_deltas else None,
        summary=(
            f"verdict={verdict}, paired={len(da_deltas)}, "
            f"D-A={da_mean:+.2%}" + (f" (lcb_2se={da_lcb:+.2%})" if da_lcb is not None else "")
        ),
    )


class StagePruningHint(BaseModel):
    """Actionable evidence-backed hint to prune or streamline a low-ROI pipeline stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: str
    wall_share: float = Field(ge=0.0, le=1.0)
    gpu_hours: float = Field(ge=0.0)
    reason: str
    recommendation: str


class ServingEpochRsiMetrics(BaseModel):
    """Per-serving-engine-version RSI throughput, cost, and success-rate telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    serving_engine: str
    engine_version_id: str
    verified_self_hosted: bool
    session_count: int = Field(default=0, ge=0)
    candidate_count: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    accept_rate: float = Field(ge=0.0, le=1.0)
    valid_verifications: int = Field(ge=0)
    total_wall_s: float = Field(ge=0.0)
    total_gpu_hours: float = Field(ge=0.0)
    experiments_per_hour: float | None = None
    valid_verifications_per_gpu_hour: float | None = None
    mean_propose_wall_s: float | None = None
    median_propose_decode_tok_s: float | None = None
    median_propose_ttft_ms: float | None = None


class RsiFlywheelSummary(BaseModel):
    """Per-epoch RSI self-hosting & acceleration scorecard (P0/P1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.rsi_flywheel_metrics.v1"] = "evolith.rsi_flywheel_metrics.v1"
    total_sessions: int = Field(ge=0)
    verified_self_hosted_sessions: int = Field(ge=0)
    unverified_openai_sessions: int = Field(default=0, ge=0)
    legacy_unknown_sessions: int = Field(default=0, ge=0)
    failed_sessions: int = Field(default=0, ge=0)
    verified_self_hosted_ratio: float = Field(ge=0.0, le=1.0)
    target_self_hosted_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    meets_self_hosting_target: bool = False
    rollout_count: int = Field(default=0, ge=0)
    successful_rollout_count: int = Field(default=0, ge=0)
    rollback_count: int = Field(default=0, ge=0)
    rollback_failed_count: int = Field(default=0, ge=0)
    verified_self_hosted_epochs: int = Field(default=0, ge=0)
    decode_tok_s_acceleration_ratio: float | None = None
    experiments_per_hour_acceleration_ratio: float | None = None
    epochs: tuple[ServingEpochRsiMetrics, ...] = ()


class HarnessRoiReport(BaseModel):
    """Closed-loop ROI report unifying `stage-costs.json`, archive outcomes, and Tier-0 agreement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.harness_roi.v1"] = "evolith.harness_roi.v1"
    candidates_evaluated: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    valid_verifications: int = Field(ge=0)
    total_gpu_hours: float = Field(ge=0.0)
    candidates_with_stage_ledger: int = Field(default=0, ge=0)
    candidates_missing_stage_ledger: int = Field(default=0, ge=0)
    gpu_stage_candidates_missing_cost: int = Field(default=0, ge=0)
    cost_candidates_missing_baseline: int = Field(default=0, ge=0)
    observed_baseline_shas: tuple[str, ...] = ()
    cost_evidence_complete: bool = False
    net_accepted_geomean_gain: float | None = None
    net_gain_comparable: bool = True
    net_gain_incomparability_reason: str = ""
    accepted_lineage_ids: tuple[str, ...] = ()
    accepted_speedup_per_gpu_hour: float | None = None
    valid_verifications_per_gpu_hour: float | None = None
    tier0_paired_count: int = Field(default=0, ge=0)
    tier0_hot_pass_audited: int = Field(default=0, ge=0)
    tier0_hot_reject_audited: int = Field(default=0, ge=0)
    tier0_total_rejections_observed: int = Field(default=0, ge=0)
    tier0_tp: int = Field(default=0, ge=0)
    tier0_fp: int = Field(default=0, ge=0)
    tier0_fn: int = Field(default=0, ge=0)
    tier0_tn: int = Field(default=0, ge=0)
    tier0_verdict: str = "insufficient_evidence"
    tier0_circuit_broken: bool = False
    tier0_rate_scope: Literal[
        "unmeasured", "hot_pass_only", "sampled_rejections_only", "full_audit"
    ] = "unmeasured"
    tier0_winner_agreement_rate: float | None = None
    tier0_false_discovery_rate: float | None = None
    tier0_false_omission_rate: float | None = None
    tier0_false_positive_rate: float | None = None
    tier0_false_negative_rate: float | None = None
    tier0_rejection_audit_coverage: float | None = None
    tier0_correctness_disagreements: int = Field(default=0, ge=0)
    wall_share_by_stage: dict[str, float] = Field(default_factory=dict)
    gpu_hours_by_stage: dict[str, float] = Field(default_factory=dict)
    unmeasured_substage_counts: dict[str, int] = Field(default_factory=dict)
    prune_candidates: tuple[StagePruningHint, ...] = ()
    rsi_flywheel: RsiFlywheelSummary | None = None


_GPU_REACHED_STATUSES: frozenset[str] = frozenset(
    {"accepted", "verify_rejected", "screen_rejected"}
)
_GPU_REACHED_STAGES: frozenset[str] = frozenset({"baseline_screen", "screen", "verify"})


def _reconcile_candidate_gpu_hours(
    archive: XEngineArchive,
) -> tuple[
    float,
    dict[str, float],
    dict[str, object],
    int,
    int,
    int,
    frozenset[str],
    int,
    tuple[str, ...],
]:
    """Reconcile GPU-hours per candidate across `stage-costs.json` and `archive.sqlite3`.

    For each candidate, takes `max(stage_ledger_gpu_hours, archive_gpu_hours)` so a
    partial stage-ledger omission on candidate B can never be hidden by a higher
    ledger value on candidate A. Also collects all observed `upstream_sha` baselines
    across cost-bearing/archived candidates and incumbents so cross-baseline cost
    mixing fails closed.
    """
    candidates = archive.list_candidates()
    incumbents = archive.list_incumbents()
    evidence_dirs_set: dict[Path, None] = {}
    for ev_dir in archive.list_evidence_dirs():
        evidence_dirs_set[ev_dir.resolve()] = None
    for row in candidates:
        raw_ev = str(row.get("evidence_dir") or "").strip()
        if raw_ev:
            p_ev = Path(raw_ev)
            if p_ev.is_dir():
                evidence_dirs_set[p_ev.resolve()] = None
    evidence_dirs = list(evidence_dirs_set.keys())
    stage_summary = summarize_stage_costs(evidence_dirs)

    ledger_gpu_by_cid: dict[str, float] = {}
    gpu_hours_by_stage: dict[str, float] = {}
    tier0_rejections_from_evidence: set[str] = set()
    for ev_dir in evidence_dirs:
        rej_file = ev_dir / "tier0-rejection.json"
        if rej_file.is_file():
            try:
                rej_obj = json.loads(rej_file.read_text(encoding="utf-8"))
                rej_cid = str(rej_obj.get("candidate_id") or ev_dir.name).strip()
                if rej_cid:
                    tier0_rejections_from_evidence.add(rej_cid)
            except (OSError, ValueError):
                tier0_rejections_from_evidence.add(ev_dir.name)
        p = ev_dir / "stage-costs.json"
        if not p.is_file():
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        cid = str(payload.get("candidate_id") or ev_dir.name).strip()
        raw_total = payload.get("total_gpu_hours")
        if cid and isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool):
            val = max(0.0, float(raw_total))
            ledger_gpu_by_cid[cid] = max(ledger_gpu_by_cid.get(cid, 0.0), val)
        for entry in payload.get("stages") or ():
            if not isinstance(entry, dict):
                continue
            st_name = str(entry.get("stage") or "").strip()
            gh = float(entry.get("gpu_hours") or 0.0)
            if st_name:
                gpu_hours_by_stage[st_name] = round(gpu_hours_by_stage.get(st_name, 0.0) + gh, 6)

    archive_gpu_by_cid: dict[str, float] = {}
    sha_by_cid: dict[str, str] = {}
    status_by_cid: dict[str, str] = {}
    gpu_reached_cids: set[str] = set()
    observed_shas: set[str] = set()
    for inc in incumbents:
        inc_sha = str(inc.get("upstream_sha") or "").strip()
        if inc_sha:
            observed_shas.add(inc_sha)
    for row in candidates:
        cid = str(row.get("candidate_id") or "").strip()
        if not cid:
            continue
        raw_gh = row.get("gpu_hours")
        if isinstance(raw_gh, (int, float)) and not isinstance(raw_gh, bool):
            archive_gpu_by_cid[cid] = max(0.0, float(raw_gh))
        else:
            archive_gpu_by_cid[cid] = 0.0
        st = str(row.get("status") or "").strip().lower()
        status_by_cid[cid] = st
        stage = str(row.get("stage") or "").strip().lower()
        row_sha = str(row.get("upstream_sha") or "").strip()
        sha_by_cid[cid] = row_sha
        if row_sha:
            observed_shas.add(row_sha)
        if st in _GPU_REACHED_STATUSES or stage in _GPU_REACHED_STAGES:
            gpu_reached_cids.add(cid)
        if str(row.get("metric_delta") or "").startswith("tier0["):
            tier0_rejections_from_evidence.add(cid)

    all_cids = sorted(set(archive_gpu_by_cid) | set(ledger_gpu_by_cid))
    total_gpu_hours = 0.0
    with_ledger = 0
    missing_ledger = 0
    gpu_missing_cost = 0
    cost_missing_baseline = 0
    for cid in all_cids:
        has_ledger = cid in ledger_gpu_by_cid
        if has_ledger:
            with_ledger += 1
        else:
            missing_ledger += 1
        reconciled = max(ledger_gpu_by_cid.get(cid, 0.0), archive_gpu_by_cid.get(cid, 0.0))
        total_gpu_hours += reconciled
        if cid in gpu_reached_cids and reconciled <= 0.0:
            gpu_missing_cost += 1
        if (reconciled > 0.0 or status_by_cid.get(cid) == "accepted") and not sha_by_cid.get(
            cid, ""
        ):
            cost_missing_baseline += 1

    return (
        round(total_gpu_hours, 6),
        gpu_hours_by_stage,
        stage_summary,
        with_ledger,
        missing_ledger,
        gpu_missing_cost,
        frozenset(tier0_rejections_from_evidence),
        cost_missing_baseline,
        tuple(sorted(observed_shas)),
    )


def _compute_lineage_compounded_net_gain(
    archive: XEngineArchive,
    *,
    observed_baseline_shas: tuple[str, ...],
    cost_candidates_missing_baseline: int,
) -> tuple[float | None, bool, str, tuple[str, ...]]:
    """Compute exact compounded net gain `prod(1 + g_i) - 1` along the active incumbent lineage.

    Fails closed (`comparable=False`) when the archive contains baseline rebases/overrides,
    multiple `upstream_sha` values across ANY candidates or incumbents, missing baselines
    mixed with known baselines, patch-stack hash mismatch between walked lineage and the
    active incumbent record, gate-contract changes, broken parent links, or cycles.
    """
    overrides = archive.list_baseline_overrides()
    incumbents = archive.list_incumbents()
    has_rebase = any(str(inc.get("event_kind") or "") == "rebase" for inc in incumbents)
    if overrides or has_rebase:
        return (
            None,
            False,
            "Archive contains baseline override/rebase; net gain across changed baselines is not comparable.",
            (),
        )
    if len(observed_baseline_shas) > 1:
        return (
            None,
            False,
            f"Archive mixes multiple upstream_sha baselines ({list(observed_baseline_shas)}) across candidates/incumbents.",
            (),
        )
    if cost_candidates_missing_baseline > 0:
        detail = (
            f" while baseline `{observed_baseline_shas[0]}` is recorded"
            if observed_baseline_shas
            else " (no verified baseline recorded)"
        )
        return (
            None,
            False,
            f"{cost_candidates_missing_baseline} cost-bearing/accepted candidate(s) lack upstream_sha{detail}.",
            (),
        )
    gate_contracts = {
        str(inc.get("gate_contract_sha256") or "").strip()
        for inc in incumbents
        if str(inc.get("gate_contract_sha256") or "").strip()
    }
    if len(gate_contracts) > 1:
        return (
            None,
            False,
            f"Incumbent lineage spans multiple gate contracts ({sorted(gate_contracts)}).",
            (),
        )
    unverified_promotions = [
        str(inc.get("candidate_id") or inc.get("incumbent_id") or "")
        for inc in incumbents
        if str(inc.get("event_kind") or "") == "promotion"
        and not bool(inc.get("verified_vs_previous", 1))
    ]
    if unverified_promotions:
        return (
            None,
            False,
            f"Incumbent lineage contains unverified promotion(s): {unverified_promotions}.",
            (),
        )

    candidates = archive.list_candidates()
    by_id: dict[str, dict[str, object]] = {
        str(c.get("candidate_id") or ""): c for c in candidates if str(c.get("candidate_id") or "")
    }
    accepted = [c for c in candidates if str(c.get("status") or "") == "accepted"]
    if not accepted:
        return 0.0, True, "", ()

    def _walk_chain(tip_id: str) -> tuple[float | None, tuple[str, ...], str]:
        chain: list[str] = []
        visited: set[str] = set()
        compound = 1.0
        cur_id: str | None = tip_id
        while cur_id is not None:
            if cur_id in visited:
                return None, (), f"Cycle detected in accepted lineage at `{cur_id}`."
            visited.add(cur_id)
            row = by_id.get(cur_id)
            if row is None:
                return None, (), f"Broken accepted lineage: ancestor `{cur_id}` missing from archive."
            if str(row.get("status") or "") != "accepted":
                return (
                    None,
                    (),
                    f"Broken accepted lineage: ancestor `{cur_id}` has status `{row.get('status')}`.",
                )
            raw_gain = row.get("geomean_gain")
            if not isinstance(raw_gain, (int, float)) or isinstance(raw_gain, bool):
                return None, (), f"Missing numeric geomean_gain on accepted ancestor `{cur_id}`."
            gain_f = float(raw_gain)
            if not math.isfinite(gain_f) or gain_f <= -1.0:
                return None, (), f"Invalid geomean_gain={gain_f} on accepted ancestor `{cur_id}`."
            compound *= 1.0 + gain_f
            chain.append(cur_id)
            raw_parent = row.get("parent_id")
            cur_id = str(raw_parent).strip() if raw_parent is not None and str(raw_parent).strip() else None
        chain.reverse()
        return round(compound - 1.0, 6), tuple(chain), ""

    def _lineage_patch_stack_hash(lineage_ids: tuple[str, ...]) -> str:
        patches: list[bytes] = []
        for cid in lineage_ids:
            raw_patch = by_id[cid].get("patch")
            patches.append(bytes(raw_patch) if isinstance(raw_patch, (bytes, bytearray, memoryview)) else b"")
        return compute_patch_stack_hash(patches)

    cur_inc = archive.current_incumbent()
    if cur_inc is not None:
        inc_cid = str(cur_inc.get("candidate_id") or "").strip()
        inc_kind = str(cur_inc.get("event_kind") or "").strip().lower()
        recorded_stack_hash = str(cur_inc.get("patch_stack_hash") or "").strip()
        if inc_kind == "rollback" and not inc_cid:
            empty_hash = compute_patch_stack_hash([])
            if recorded_stack_hash != empty_hash:
                return (
                    None,
                    False,
                    f"Anchor rollback incumbent patch_stack_hash `{recorded_stack_hash[:12]}` "
                    f"mismatches empty patch stack `{empty_hash[:12]}`.",
                    (),
                )
            return 0.0, True, "", ()
        if inc_cid:
            if inc_cid not in by_id:
                return None, False, f"Active incumbent `{inc_cid}` not found in candidates table.", ()
            gain, lineage, err = _walk_chain(inc_cid)
            if err:
                return None, False, err, ()
            expected_stack_hash = _lineage_patch_stack_hash(lineage)
            if not recorded_stack_hash or recorded_stack_hash != expected_stack_hash:
                return (
                    None,
                    False,
                    f"Active incumbent `{inc_cid}` patch_stack_hash `{recorded_stack_hash[:12]}` "
                    f"does not match walked lineage {list(lineage)} patch stack "
                    f"`{expected_stack_hash[:12]}`.",
                    (),
                )
            return gain, True, "", lineage

    accepted_parents = {
        str(c.get("parent_id") or "").strip()
        for c in accepted
        if c.get("parent_id") is not None and str(c.get("parent_id") or "").strip()
    }
    leaves = [
        str(c.get("candidate_id") or "")
        for c in accepted
        if str(c.get("candidate_id") or "") not in accepted_parents
    ]
    if not leaves:
        return None, False, "Cycle detected: no terminal leaf among accepted candidates.", ()

    if len(leaves) > 1:
        return (
            None,
            False,
            f"Ambiguous accepted lineage: multiple terminal branches {sorted(leaves)} with no active incumbent pointer.",
            (),
        )

    gain, lineage, err = _walk_chain(leaves[0])
    if err:
        return None, False, err, ()
    return gain, True, "", lineage


def build_rsi_flywheel_summary(
    archive: XEngineArchive,
    *,
    target_self_hosted_ratio: float = 0.70,
) -> RsiFlywheelSummary:
    """Measure per-serving-engine-epoch RSI experiment throughput, cost, success rate & speedup."""
    sessions = archive.list_proposer_attestations()
    flywheel = evaluate_self_hosting_flywheel(sessions, target_ratio=target_self_hosted_ratio)
    rollouts = archive.list_self_host_rollouts()
    successful_rollouts = sum(1 for r in rollouts if str(r.get("status") or "") == "rolled_out")
    rollback_failed_count = sum(
        1 for r in rollouts if str(r.get("status") or "") == "rollback_failed"
    )
    rollback_count = sum(
        1
        for r in rollouts
        if str(r.get("status") or "") in {"rolled_back", "rollback_failed"}
        or bool(r.get("rollback_executed"))
    )

    candidates = archive.list_candidates()
    cand_by_id = {
        str(c.get("candidate_id") or ""): c
        for c in candidates
        if str(c.get("candidate_id") or "")
    }
    wall_by_cid: dict[str, float] = {}
    gpu_by_cid: dict[str, float] = {}
    for row in candidates:
        cid = str(row.get("candidate_id") or "").strip()
        if not cid:
            continue
        raw_gh = row.get("gpu_hours")
        gpu_by_cid[cid] = (
            max(0.0, float(raw_gh))
            if isinstance(raw_gh, (int, float)) and not isinstance(raw_gh, bool)
            else 0.0
        )
        ev_raw = str(row.get("evidence_dir") or "").strip()
        if ev_raw:
            cost_file = Path(ev_raw) / "stage-costs.json"
            if cost_file.is_file():
                try:
                    payload = json.loads(cost_file.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        tw = payload.get("total_wall_s")
                        if isinstance(tw, (int, float)) and not isinstance(tw, bool) and tw >= 0:
                            wall_by_cid[cid] = float(tw)
                        tg = payload.get("total_gpu_hours")
                        if isinstance(tg, (int, float)) and not isinstance(tg, bool) and tg >= 0:
                            gpu_by_cid[cid] = max(gpu_by_cid[cid], float(tg))
                except (OSError, ValueError):
                    pass

    epoch_order: list[tuple[str, str, bool]] = []
    epoch_buckets: dict[tuple[str, str, bool], list[ProposerSessionAttestation]] = {}
    for sess in sessions:
        eng = (sess.serving_engine or sess.proposer_backend or "unknown").strip().lower()
        ver = sess.engine_version_id if sess.is_verified_self_hosted else "unverified"
        key = (eng, ver, sess.is_verified_self_hosted)
        if key not in epoch_buckets:
            epoch_order.append(key)
            epoch_buckets[key] = []
        epoch_buckets[key].append(sess)

    epochs: list[ServingEpochRsiMetrics] = []
    for eng, ver, verified in epoch_order:
        items = epoch_buckets[(eng, ver, verified)]
        sess_count = len(items)
        distinct_cids: list[str] = []
        seen_cids: set[str] = set()
        prop_walls: list[float] = []
        tok_rates: list[float] = []
        ttfts: list[float] = []
        unattributed_wall = 0.0
        for s in items:
            if s.candidate_id and s.candidate_id not in seen_cids:
                seen_cids.add(s.candidate_id)
                distinct_cids.append(s.candidate_id)
            elif not s.candidate_id and s.propose_wall_s > 0.0:
                unattributed_wall += s.propose_wall_s
            if s.propose_wall_s > 0.0:
                prop_walls.append(s.propose_wall_s)
            if s.decode_tok_s is not None and s.decode_tok_s > 0.0:
                tok_rates.append(s.decode_tok_s)
            if s.ttft_ms is not None and s.ttft_ms >= 0.0:
                ttfts.append(s.ttft_ms)

        c_count = len(distinct_cids)
        acc_count = 0
        valid_verifs = 0
        total_wall = unattributed_wall
        total_gpu_h = 0.0
        for cid in distinct_cids:
            row = cand_by_id.get(cid, {})
            st = str(row.get("status") or "").strip().lower()
            if st == "accepted":
                acc_count += 1
            if st in {"accepted", "verify_rejected"}:
                valid_verifs += 1
            total_gpu_h += gpu_by_cid.get(cid, 0.0)
            cand_wall = wall_by_cid.get(cid, 0.0)
            if cand_wall <= 0.0:
                cand_wall = sum(s.propose_wall_s for s in items if s.candidate_id == cid)
            total_wall += cand_wall

        epochs.append(
            ServingEpochRsiMetrics(
                serving_engine=eng,
                engine_version_id=ver,
                verified_self_hosted=verified,
                session_count=sess_count,
                candidate_count=c_count,
                accepted_count=acc_count,
                accept_rate=round(acc_count / c_count, 4) if c_count > 0 else 0.0,
                valid_verifications=valid_verifs,
                total_wall_s=round(total_wall, 4),
                total_gpu_hours=round(total_gpu_h, 6),
                experiments_per_hour=(
                    round(c_count / (total_wall / 3600.0), 4)
                    if total_wall > 0.0 and c_count > 0
                    else None
                ),
                valid_verifications_per_gpu_hour=(
                    round(valid_verifs / total_gpu_h, 4) if total_gpu_h > 0.0 else None
                ),
                mean_propose_wall_s=(
                    round(statistics.mean(prop_walls), 4) if prop_walls else None
                ),
                median_propose_decode_tok_s=(
                    round(statistics.median(tok_rates), 4) if tok_rates else None
                ),
                median_propose_ttft_ms=(
                    round(statistics.median(ttfts), 4) if ttfts else None
                ),
            )
        )

    verified_epochs = [e for e in epochs if e.verified_self_hosted]
    tok_accel: float | None = None
    exp_accel: float | None = None
    verified_tok = [
        e.median_propose_decode_tok_s
        for e in verified_epochs
        if e.median_propose_decode_tok_s is not None and e.median_propose_decode_tok_s > 0.0
    ]
    if len(verified_tok) >= 2:
        tok_accel = round(verified_tok[-1] / verified_tok[0], 4)
    verified_exp = [
        e.experiments_per_hour
        for e in verified_epochs
        if e.experiments_per_hour is not None and e.experiments_per_hour > 0.0
    ]
    if len(verified_exp) >= 2:
        exp_accel = round(verified_exp[-1] / verified_exp[0], 4)

    return RsiFlywheelSummary(
        total_sessions=flywheel.total_sessions,
        verified_self_hosted_sessions=flywheel.self_hosted_sessions,
        unverified_openai_sessions=flywheel.unverified_openai_sessions,
        legacy_unknown_sessions=flywheel.legacy_unknown_sessions,
        failed_sessions=flywheel.failed_sessions,
        verified_self_hosted_ratio=round(flywheel.self_hosted_ratio, 4),
        target_self_hosted_ratio=target_self_hosted_ratio,
        meets_self_hosting_target=flywheel.meets_target,
        rollout_count=len(rollouts),
        successful_rollout_count=successful_rollouts,
        rollback_count=rollback_count,
        rollback_failed_count=rollback_failed_count,
        verified_self_hosted_epochs=len(verified_epochs),
        decode_tok_s_acceleration_ratio=tok_accel,
        experiments_per_hour_acceleration_ratio=exp_accel,
        epochs=tuple(epochs),
    )


def build_harness_roi_report(
    archive: XEngineArchive,
    *,
    hot_screen_agreement_path: Path | None = None,
    high_cost_stage_share: float = 0.25,
) -> HarnessRoiReport:
    """Summarize lineage-compounded speedup per GPU-hour, Tier-0 agreement/rates, and stage pruning hints."""
    candidates = archive.list_candidates()
    (
        total_gpu_hours,
        gpu_hours_by_stage,
        stage_summary,
        with_ledger,
        missing_ledger,
        gpu_missing_cost,
        tier0_rejected_cids,
        cost_missing_baseline,
        observed_baseline_shas,
    ) = _reconcile_candidate_gpu_hours(archive)

    accepted_rows = [c for c in candidates if str(c.get("status") or "") == "accepted"]
    net_gain, net_comparable, incomp_reason, lineage_ids = _compute_lineage_compounded_net_gain(
        archive,
        observed_baseline_shas=observed_baseline_shas,
        cost_candidates_missing_baseline=cost_missing_baseline,
    )
    raw_valid_verifs = stage_summary.get("valid_verifications")
    ledger_valid_verifs = (
        int(raw_valid_verifs)
        if isinstance(raw_valid_verifs, (int, float)) and not isinstance(raw_valid_verifs, bool)
        else 0
    )
    valid_verifications = max(
        ledger_valid_verifs,
        sum(
            1
            for c in candidates
            if str(c.get("status") or "") in {"accepted", "verify_rejected"}
        ),
    )

    t0_paired = 0
    t0_hot_pass_audited = 0
    t0_hot_reject_audited = 0
    t0_tp = 0
    t0_fp = 0
    t0_fn = 0
    t0_tn = 0
    t0_verdict = "insufficient_evidence"
    t0_broken = False
    t0_agreement_rate: float | None = None
    t0_fdr: float | None = None
    t0_for: float | None = None
    t0_fp_rate: float | None = None
    t0_fn_rate: float | None = None
    t0_disagreements = 0
    audited_reject_cids: set[str] = set()
    if hot_screen_agreement_path is not None and hot_screen_agreement_path.is_file():
        ledger = HotScreenAgreementLedger(hot_screen_agreement_path)
        raw_entries = ledger.load_entries()
        status = ledger.status()
        t0_verdict = status.verdict
        t0_broken = status.circuit_broken
        # Deduplicate by candidate_id so repeated ledger lines cannot inflate
        # audited counts or fabricate full_audit rejection coverage.
        dedup_by_cid: dict[str, object] = {}
        dedup_entries = []
        for idx, entry in enumerate(raw_entries):
            key = entry.candidate_id.strip() or f"__unnamed_{idx}"
            dedup_by_cid[key] = entry
        for entry in raw_entries:
            key = entry.candidate_id.strip()
            if key and dedup_by_cid.get(key) is entry:
                dedup_entries.append(entry)
            elif not key:
                dedup_entries.append(entry)
        t0_paired = len(dedup_entries)
        if dedup_entries:
            t0_tp = sum(
                1 for e in dedup_entries if e.hot_screen_winner and e.cold_validation_winner
            )
            t0_fp = sum(
                1 for e in dedup_entries if e.hot_screen_winner and not e.cold_validation_winner
            )
            t0_fn = sum(
                1 for e in dedup_entries if not e.hot_screen_winner and e.cold_validation_winner
            )
            t0_tn = sum(
                1
                for e in dedup_entries
                if not e.hot_screen_winner and not e.cold_validation_winner
            )
            t0_agreement_rate = round((t0_tp + t0_tn) / len(dedup_entries), 4)
            t0_disagreements = sum(1 for e in dedup_entries if not e.correctness_agreed)
            t0_hot_pass_audited = t0_tp + t0_fp
            t0_hot_reject_audited = t0_fn + t0_tn
            audited_reject_cids = {
                e.candidate_id.strip()
                for e in dedup_entries
                if not e.hot_screen_winner and e.candidate_id.strip()
            }
            if t0_hot_pass_audited > 0:
                t0_fdr = round(t0_fp / t0_hot_pass_audited, 4)
            if t0_hot_reject_audited > 0:
                t0_for = round(t0_fn / t0_hot_reject_audited, 4)

    all_observed_reject_cids = set(tier0_rejected_cids) | audited_reject_cids
    total_rejections_denom = len(all_observed_reject_cids)
    t0_rejection_coverage = (
        round(len(audited_reject_cids) / total_rejections_denom, 4)
        if total_rejections_denom > 0
        else None
    )

    t0_rate_scope: Literal[
        "unmeasured", "hot_pass_only", "sampled_rejections_only", "full_audit"
    ]
    if t0_paired == 0:
        t0_rate_scope = "unmeasured"
    elif t0_hot_reject_audited == 0:
        t0_rate_scope = "hot_pass_only"
    elif bool(all_observed_reject_cids) and all_observed_reject_cids.issubset(audited_reject_cids):
        t0_rate_scope = "full_audit"
        if (t0_fp + t0_tn) > 0:
            t0_fp_rate = round(t0_fp / (t0_fp + t0_tn), 4)
        if (t0_tp + t0_fn) > 0:
            t0_fn_rate = round(t0_fn / (t0_tp + t0_fn), 4)
    else:
        t0_rate_scope = "sampled_rejections_only"

    raw_wall_shares = stage_summary.get("wall_share_by_stage")
    wall_shares = (
        {str(k): float(v) for k, v in raw_wall_shares.items()}
        if isinstance(raw_wall_shares, dict)
        else {}
    )
    raw_unmeasured = stage_summary.get("unmeasured_substage_counts")
    unmeasured_counts = (
        {str(k): int(v) for k, v in raw_unmeasured.items()}
        if isinstance(raw_unmeasured, dict)
        else {}
    )

    prune_hints: list[StagePruningHint] = []
    if t0_broken:
        prune_hints.append(
            StagePruningHint(
                stage="tier0_prescreen",
                wall_share=wall_shares.get("tier0_prescreen", 0.0),
                gpu_hours=gpu_hours_by_stage.get("tier0_prescreen", 0.0),
                reason=(
                    f"Tier-0 agreement verdict={t0_verdict} "
                    f"(scope={t0_rate_scope}, agreement={t0_agreement_rate}, "
                    f"fdr={t0_fdr}, for={t0_for}, fpr={t0_fp_rate}, fnr={t0_fn_rate}, "
                    f"correctness_disagreements={t0_disagreements})"
                ),
                recommendation="Disable Tier-0 hot pruning until parity and cold-court agreement >= 80%.",
            )
        )
    for st_name, share in sorted(wall_shares.items()):
        if st_name in {"cold_verify", "verify"}:
            continue
        if share >= high_cost_stage_share and (
            st_name in {"hot_prescreen", "gpu_smoke", "tier0_prescreen", "screen"}
            and len(accepted_rows) == 0
            and len(candidates) >= 3
        ):
            prune_hints.append(
                StagePruningHint(
                    stage=st_name,
                    wall_share=share,
                    gpu_hours=gpu_hours_by_stage.get(st_name, 0.0),
                    reason=f"Stage `{st_name}` consumed {share:.1%} of wall time with 0 accepted promotions across {len(candidates)} trials.",
                    recommendation=f"Ablate or tighten `{st_name}` via `xengine-meta-eval` before running further campaigns.",
                )
            )

    speedup_per_gpu_h = (
        round(net_gain / total_gpu_hours, 6)
        if net_comparable and net_gain is not None and total_gpu_hours > 0.0
        else None
    )
    return HarnessRoiReport(
        candidates_evaluated=len(candidates),
        accepted_count=len(accepted_rows),
        valid_verifications=valid_verifications,
        total_gpu_hours=total_gpu_hours,
        candidates_with_stage_ledger=with_ledger,
        candidates_missing_stage_ledger=missing_ledger,
        gpu_stage_candidates_missing_cost=gpu_missing_cost,
        cost_candidates_missing_baseline=cost_missing_baseline,
        observed_baseline_shas=observed_baseline_shas,
        cost_evidence_complete=(
            missing_ledger == 0
            and gpu_missing_cost == 0
            and len(observed_baseline_shas) <= 1
            and cost_missing_baseline == 0
            and len(candidates) > 0
        ),
        net_accepted_geomean_gain=net_gain,
        net_gain_comparable=net_comparable,
        net_gain_incomparability_reason=incomp_reason,
        accepted_lineage_ids=lineage_ids,
        accepted_speedup_per_gpu_hour=speedup_per_gpu_h,
        valid_verifications_per_gpu_hour=(
            round(valid_verifications / total_gpu_hours, 4) if total_gpu_hours > 0.0 else None
        ),
        tier0_paired_count=t0_paired,
        tier0_hot_pass_audited=t0_hot_pass_audited,
        tier0_hot_reject_audited=t0_hot_reject_audited,
        tier0_total_rejections_observed=total_rejections_denom,
        tier0_tp=t0_tp,
        tier0_fp=t0_fp,
        tier0_fn=t0_fn,
        tier0_tn=t0_tn,
        tier0_verdict=t0_verdict,
        tier0_circuit_broken=t0_broken,
        tier0_rate_scope=t0_rate_scope,
        tier0_winner_agreement_rate=t0_agreement_rate,
        tier0_false_discovery_rate=t0_fdr,
        tier0_false_omission_rate=t0_for,
        tier0_false_positive_rate=t0_fp_rate,
        tier0_false_negative_rate=t0_fn_rate,
        tier0_rejection_audit_coverage=t0_rejection_coverage,
        tier0_correctness_disagreements=t0_disagreements,
        wall_share_by_stage=wall_shares,
        gpu_hours_by_stage=dict(sorted(gpu_hours_by_stage.items())),
        unmeasured_substage_counts=unmeasured_counts,
        prune_candidates=tuple(prune_hints),
        rsi_flywheel=build_rsi_flywheel_summary(archive),
    )


def export_archive_as_meta_eval_receipt(
    archive: XEngineArchive,
    *,
    task_id: str,
    arm: HarnessArm,
    seed: int = 0,
    base_model: str,
    source_sha: str,
    hardware_profile: str,
    budget_gpu_hours: float,
    unseen_task: bool = True,
    manual_interventions: int = 0,
) -> MetaEvalTrialReceipt:
    """Export one isolated ablation arm's archive + stage-costs into an honest `MetaEvalTrialReceipt`.

    Uses the exact same per-candidate reconciled GPU-hours and lineage-compounded net gain
    as `build_harness_roi_report`, failing closed on unmeasured GPU-stage cost, missing or
    mixed candidate baselines, `source_sha` mismatch, patch-stack hash mismatch, or
    incomparable/rebased lineage.
    """
    roi = build_harness_roi_report(archive)
    if roi.total_gpu_hours <= 0.0:
        raise ValueError(
            "Cannot export MetaEvalTrialReceipt without measured GPU-hours in archive or stage-costs.json."
        )
    if roi.gpu_stage_candidates_missing_cost > 0:
        raise ValueError(
            f"Cannot export MetaEvalTrialReceipt: {roi.gpu_stage_candidates_missing_cost} GPU-stage "
            "candidate(s) have zero recorded GPU-hours in both stage-costs.json and archive.sqlite3."
        )
    if not roi.net_gain_comparable or roi.net_accepted_geomean_gain is None:
        raise ValueError(
            f"Cannot export MetaEvalTrialReceipt with incomparable net gain: "
            f"{roi.net_gain_incomparability_reason}"
        )
    clean_source_sha = source_sha.strip()
    if roi.cost_candidates_missing_baseline > 0 or len(roi.observed_baseline_shas) != 1:
        raise ValueError(
            "Cannot export MetaEvalTrialReceipt without a single verified upstream_sha baseline "
            f"across all cost-bearing candidates (observed={list(roi.observed_baseline_shas)}, "
            f"missing={roi.cost_candidates_missing_baseline})."
        )
    archive_sha = roi.observed_baseline_shas[0]
    if clean_source_sha != archive_sha:
        raise ValueError(
            f"Cannot export MetaEvalTrialReceipt: requested source_sha `{clean_source_sha}` "
            f"does not match verified archive baseline `{archive_sha}`."
        )
    return MetaEvalTrialReceipt(
        task_id=task_id,
        arm=arm,
        seed=seed,
        base_model=base_model,
        source_sha=clean_source_sha,
        hardware_profile=hardware_profile,
        budget_gpu_hours=budget_gpu_hours,
        used_gpu_hours=roi.total_gpu_hours,
        net_geomean_gain=roi.net_accepted_geomean_gain,
        accepted=bool(roi.accepted_lineage_ids),
        unseen_task=unseen_task,
        manual_interventions=manual_interventions,
    )

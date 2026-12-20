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

from collections.abc import Sequence
import math
from pathlib import Path
import statistics
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.task import XEngineRSITask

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

"""Expected-value optimization opportunity ranker with critical-path weighting.

Evaluates whether to continue observing, reuse a previously approved policy matching
the 3-layer cache identity, or launch a new optimization experiment based on:

    expected_value = p_success * delta_goodput * horizon_hours
                     - experiment_cost
                     - transition_cost

All decisions are advisory recommendations; admission and rollout remain gated
by Evolith's independent verifiers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.cache_identity import (
    ExecutionFingerprint,
    PerformanceFingerprint,
    compare_identities,
)
from evolith.xengine.observation import (
    IdleFilterConfig,
    InferenceObservationV1,
    ObservationSignalAssessment,
    assess_observation_signal,
)

NonEmptyStr = Annotated[str, Field(min_length=1)]
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
SpeedupFraction = Annotated[float, Field(ge=0.0, lt=1.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]

DecisionAction = Literal[
    "CONTINUE_OBSERVE",
    "REUSE_APPROVED_POLICY",
    "LAUNCH_EXPERIMENT",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class CostNormalization(_StrictModel):
    """Converts goodput gains, experiment GPU-hours, and transition downtime to one unit."""

    goodput_value_per_qps_hour: PositiveFloat = 1.0
    cost_per_gpu_hour: PositiveFloat = 1.0


class OptimizationOpportunity(_StrictModel):
    """Candidate optimization target scored by critical-path impact and expected value."""

    opportunity_id: NonEmptyStr
    target_op: NonEmptyStr
    p_success: Ratio
    critical_path_fraction: Ratio
    local_speedup_fraction: SpeedupFraction
    experiment_gpu_hours: NonNegFloat
    transition_switch_seconds: NonNegFloat = 0.0
    transition_cache_recovery_seconds: NonNegFloat = 0.0
    transition_fixed_cost: NonNegFloat = 0.0
    naive_kernel_share: Ratio | None = None
    description: str = ""


class ApprovedPolicyRecord(_StrictModel):
    """Previously approved policy eligible for zero-experiment reuse when identity matches."""

    policy_id: NonEmptyStr
    execution: ExecutionFingerprint
    performance: PerformanceFingerprint
    verified_goodput_gain_ratio: NonNegFloat
    transition_switch_seconds: NonNegFloat = 0.0
    transition_cache_recovery_seconds: NonNegFloat = 0.0
    transition_fixed_cost: NonNegFloat = 0.0
    approved: bool = True


class RankedOpportunity(_StrictModel):
    opportunity_id: NonEmptyStr
    target_op: NonEmptyStr
    p_success: Ratio
    critical_path_fraction: Ratio
    effective_step_reduction: float
    delta_goodput_qps: float
    delta_goodput_value_per_hour: float
    horizon_hours: PositiveFloat
    gross_expected_benefit: float
    experiment_cost: float
    transition_cost: float
    expected_value: float
    rationale: str


class OptimizationDecision(_StrictModel):
    schema_version: Literal["evolith.optimization_decision.v1"] = "evolith.optimization_decision.v1"
    advisory_only: Literal[True] = True
    action: DecisionAction
    selected_policy_id: str | None = None
    selected_opportunity_id: str | None = None
    expected_value: float
    signal_assessment: ObservationSignalAssessment
    ranked_opportunities: list[RankedOpportunity] = Field(default_factory=list)
    rejected_policy_reasons: dict[str, str] = Field(default_factory=dict)
    rationale: str


def _transition_cost(
    *,
    switch_seconds: float,
    cache_recovery_seconds: float,
    fixed_cost: float,
    baseline_goodput_qps: float,
    normalization: CostNormalization,
) -> float:
    downtime_hours = (switch_seconds + cache_recovery_seconds) / 3600.0
    lost_goodput_value = (
        downtime_hours * baseline_goodput_qps * normalization.goodput_value_per_qps_hour
    )
    return lost_goodput_value + fixed_cost


def score_opportunity(
    opportunity: OptimizationOpportunity,
    *,
    baseline_goodput_qps: float,
    horizon_hours: float,
    normalization: CostNormalization | None = None,
) -> RankedOpportunity:
    """Compute critical-path-weighted expected value in unified normalized cost units."""
    if baseline_goodput_qps <= 0.0:
        raise ValueError("baseline_goodput_qps must be positive")
    if horizon_hours <= 0.0:
        raise ValueError("horizon_hours must be positive")
    norm = normalization or CostNormalization()

    # Critical-path Amdahl weighting prevents overlapped non-critical kernels from inflating gain.
    effective_reduction = opportunity.critical_path_fraction * opportunity.local_speedup_fraction
    goodput_gain_ratio = effective_reduction / (1.0 - effective_reduction)
    delta_goodput_qps = baseline_goodput_qps * goodput_gain_ratio
    delta_goodput_value_per_hour = delta_goodput_qps * norm.goodput_value_per_qps_hour

    gross_benefit = opportunity.p_success * delta_goodput_value_per_hour * horizon_hours
    experiment_cost = opportunity.experiment_gpu_hours * norm.cost_per_gpu_hour
    transition_cost = _transition_cost(
        switch_seconds=opportunity.transition_switch_seconds,
        cache_recovery_seconds=opportunity.transition_cache_recovery_seconds,
        fixed_cost=opportunity.transition_fixed_cost,
        baseline_goodput_qps=baseline_goodput_qps,
        normalization=norm,
    )
    expected_value = gross_benefit - experiment_cost - transition_cost

    naive_note = ""
    if (
        opportunity.naive_kernel_share is not None
        and opportunity.naive_kernel_share > opportunity.critical_path_fraction
    ):
        naive_note = (
            f"; critical-path fraction {opportunity.critical_path_fraction:.2%} discounts "
            f"naive kernel share {opportunity.naive_kernel_share:.2%}"
        )
    rationale = (
        f"op={opportunity.target_op}: EV={expected_value:.4f} "
        f"(p={opportunity.p_success:.2f} * delta_val/h={delta_goodput_value_per_hour:.4f} "
        f"* H={horizon_hours:.2f}h - exp={experiment_cost:.4f} - trans={transition_cost:.4f}"
        f"{naive_note})"
    )
    return RankedOpportunity(
        opportunity_id=opportunity.opportunity_id,
        target_op=opportunity.target_op,
        p_success=opportunity.p_success,
        critical_path_fraction=opportunity.critical_path_fraction,
        effective_step_reduction=effective_reduction,
        delta_goodput_qps=delta_goodput_qps,
        delta_goodput_value_per_hour=delta_goodput_value_per_hour,
        horizon_hours=horizon_hours,
        gross_expected_benefit=gross_benefit,
        experiment_cost=experiment_cost,
        transition_cost=transition_cost,
        expected_value=expected_value,
        rationale=rationale,
    )


def rank_optimization_opportunities(
    observation: InferenceObservationV1,
    opportunities: Sequence[OptimizationOpportunity],
    *,
    horizon_hours: float,
    current_execution: ExecutionFingerprint | None = None,
    current_performance: PerformanceFingerprint | None = None,
    approved_policies: Sequence[ApprovedPolicyRecord] = (),
    baseline_goodput_qps: float | None = None,
    idle_filter: IdleFilterConfig | None = None,
    normalization: CostNormalization | None = None,
    min_expected_value: float = 0.0,
) -> OptimizationDecision:
    """Rank opportunities with idle suppression, approved-policy reuse, and EV gating."""
    if horizon_hours <= 0.0:
        raise ValueError("horizon_hours must be positive")
    if min_expected_value < 0.0:
        raise ValueError("min_expected_value must be non-negative")

    norm = normalization or CostNormalization()
    assessment = assess_observation_signal(observation, config=idle_filter)
    if not assessment.actionable:
        return OptimizationDecision(
            action="CONTINUE_OBSERVE",
            expected_value=0.0,
            signal_assessment=assessment,
            rationale=f"Suppressed optimization: {assessment.reason} ({assessment.detail})",
        )

    effective_baseline_qps = (
        baseline_goodput_qps
        if baseline_goodput_qps is not None
        else observation.service.goodput_qps
    )
    if effective_baseline_qps is None or effective_baseline_qps <= 0.0:
        return OptimizationDecision(
            action="CONTINUE_OBSERVE",
            expected_value=0.0,
            signal_assessment=assessment,
            rationale=(
                "Missing positive baseline goodput_qps in observation; "
                "refusing to fabricate throughput baseline for expected-value ranking."
            ),
        )

    rejected_policies: dict[str, str] = {}
    best_reuse: tuple[float, ApprovedPolicyRecord] | None = None
    if approved_policies:
        if current_execution is None or current_performance is None:
            for policy in approved_policies:
                rejected_policies[policy.policy_id] = "missing_current_identity_for_reuse_check"
        else:
            for policy in approved_policies:
                if not policy.approved:
                    rejected_policies[policy.policy_id] = "policy_not_approved"
                    continue
                compat = compare_identities(
                    current_execution=current_execution,
                    current_performance=current_performance,
                    cached_execution=policy.execution,
                    cached_performance=policy.performance,
                )
                if not compat.executable:
                    fields = ",".join(compat.invalidated_execution_fields)
                    rejected_policies[policy.policy_id] = f"execution_mismatch:{fields}"
                    continue
                if not compat.performance_reusable:
                    fields = ",".join(compat.changed_performance_fields)
                    rejected_policies[policy.policy_id] = f"performance_mismatch:{fields}"
                    continue
                delta_qps = effective_baseline_qps * policy.verified_goodput_gain_ratio
                delta_val_per_hour = delta_qps * norm.goodput_value_per_qps_hour
                trans_cost = _transition_cost(
                    switch_seconds=policy.transition_switch_seconds,
                    cache_recovery_seconds=policy.transition_cache_recovery_seconds,
                    fixed_cost=policy.transition_fixed_cost,
                    baseline_goodput_qps=effective_baseline_qps,
                    normalization=norm,
                )
                net_ev = delta_val_per_hour * horizon_hours - trans_cost
                if net_ev <= min_expected_value:
                    rejected_policies[policy.policy_id] = (
                        f"insufficient_net_value:{net_ev:.4f}<=min:{min_expected_value:.4f}"
                    )
                    continue
                if best_reuse is None or (net_ev, policy.policy_id) > (
                    best_reuse[0],
                    best_reuse[1].policy_id,
                ):
                    best_reuse = (net_ev, policy)

    if best_reuse is not None:
        reuse_ev, chosen_policy = best_reuse
        return OptimizationDecision(
            action="REUSE_APPROVED_POLICY",
            selected_policy_id=chosen_policy.policy_id,
            expected_value=reuse_ev,
            signal_assessment=assessment,
            rejected_policy_reasons=rejected_policies,
            rationale=(
                f"Reusing approved policy `{chosen_policy.policy_id}` matching both "
                f"ExecutionFingerprint and PerformanceFingerprint with net EV={reuse_ev:.4f} "
                f"over {horizon_hours:.2f}h (zero experiment cost)."
            ),
        )

    ranked = sorted(
        (
            score_opportunity(
                opp,
                baseline_goodput_qps=effective_baseline_qps,
                horizon_hours=horizon_hours,
                normalization=norm,
            )
            for opp in opportunities
        ),
        key=lambda item: (-item.expected_value, item.opportunity_id),
    )

    if not ranked:
        return OptimizationDecision(
            action="CONTINUE_OBSERVE",
            expected_value=0.0,
            signal_assessment=assessment,
            rejected_policy_reasons=rejected_policies,
            rationale="No candidate opportunities provided for actionable window.",
        )

    top = ranked[0]
    if top.expected_value > min_expected_value:
        return OptimizationDecision(
            action="LAUNCH_EXPERIMENT",
            selected_opportunity_id=top.opportunity_id,
            expected_value=top.expected_value,
            signal_assessment=assessment,
            ranked_opportunities=ranked,
            rejected_policy_reasons=rejected_policies,
            rationale=(
                f"Launching experiment `{top.opportunity_id}` ({top.rationale}); "
                f"net EV {top.expected_value:.4f} exceeds threshold {min_expected_value:.4f}."
            ),
        )

    return OptimizationDecision(
        action="CONTINUE_OBSERVE",
        expected_value=top.expected_value,
        signal_assessment=assessment,
        ranked_opportunities=ranked,
        rejected_policy_reasons=rejected_policies,
        rationale=(
            f"Best candidate `{top.opportunity_id}` has EV={top.expected_value:.4f} "
            f"<= threshold {min_expected_value:.4f}; continuing observation."
        ),
    )

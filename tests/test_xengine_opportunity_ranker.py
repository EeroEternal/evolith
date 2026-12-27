"""Unit tests for expected-value optimization opportunity ranker."""

from __future__ import annotations

import pytest

from evolith.xengine.cache_identity import ExecutionFingerprint, PerformanceFingerprint
from evolith.xengine.observation import (
    IdleFilterConfig,
    InferenceObservationV1,
    ObservationIdentity,
    ObservationService,
    ObservationWindow,
    ObservationWorkload,
)
from evolith.xengine.opportunity_ranker import (
    ApprovedPolicyRecord,
    CostNormalization,
    OptimizationOpportunity,
    rank_optimization_opportunities,
    score_opportunity,
)


def _exec_fp(*, wheel_sha: str = "a" * 64, render_fp: str = "render-v1") -> ExecutionFingerprint:
    return ExecutionFingerprint(
        model="Qwen3-Next",
        dtype="bf16",
        backend="sm120",
        abi="cuda12.8-sm120-cp312",
        wheel_sha256=wheel_sha,
        dispatch_path="fused_moe_v2",
        topology="tp8",
        render_fingerprint=render_fp,
    )


def _perf_fp(*, batch_bucket: int = 16) -> PerformanceFingerprint:
    return PerformanceFingerprint(
        batch_bucket=batch_bucket,
        ctx_bucket=32768,
        graph_mode="full_cudagraph",
        spec_width=3,
        comm_backend="nccl",
        device_arch="sm120",
    )


def _obs(
    *,
    busy_ms: float | None = 45_000.0,
    duration_ms: float = 60_000.0,
    goodput_qps: float | None = 20.0,
    running_requests: int | None = 8,
) -> InferenceObservationV1:
    return InferenceObservationV1(
        identity=ObservationIdentity(model="Qwen3-Next"),
        window=ObservationWindow(duration_ms=duration_ms, busy_ms=busy_ms),
        workload=ObservationWorkload(running_requests=running_requests, waiting_requests=2),
        service=ObservationService(goodput_qps=goodput_qps),
    )


def test_expected_value_formula_and_critical_path_weighting() -> None:
    norm = CostNormalization(goodput_value_per_qps_hour=2.0, cost_per_gpu_hour=10.0)
    # High naive kernel time (50%), but overlapped off critical path (only 5% critical path).
    off_critical = OptimizationOpportunity(
        opportunity_id="off_critical_aux",
        target_op="aux_cast",
        p_success=0.8,
        critical_path_fraction=0.05,
        local_speedup_fraction=0.40,
        experiment_gpu_hours=2.0,
        transition_switch_seconds=30.0,
        transition_cache_recovery_seconds=60.0,
        naive_kernel_share=0.50,
    )
    # Smaller naive kernel share (30%), but 100% on the critical path.
    on_critical = OptimizationOpportunity(
        opportunity_id="on_critical_moe",
        target_op="fused_moe",
        p_success=0.6,
        critical_path_fraction=0.30,
        local_speedup_fraction=0.30,
        experiment_gpu_hours=2.0,
        transition_switch_seconds=30.0,
        transition_cache_recovery_seconds=60.0,
        naive_kernel_share=0.30,
    )

    scored_off = score_opportunity(
        off_critical, baseline_goodput_qps=20.0, horizon_hours=24.0, normalization=norm
    )
    scored_on = score_opportunity(
        on_critical, baseline_goodput_qps=20.0, horizon_hours=24.0, normalization=norm
    )
    assert scored_on.expected_value > scored_off.expected_value
    assert "discounts naive kernel share" in scored_off.rationale

    # Verify exact algebraic identity: EV = p_success * delta_val_per_hour * horizon - exp - trans.
    expected_reduction = 0.30 * 0.30
    expected_delta_qps = 20.0 * (expected_reduction / (1.0 - expected_reduction))
    expected_delta_val = expected_delta_qps * 2.0
    expected_trans = ((30.0 + 60.0) / 3600.0) * 20.0 * 2.0
    expected_ev = 0.6 * expected_delta_val * 24.0 - (2.0 * 10.0) - expected_trans
    assert scored_on.expected_value == pytest.approx(expected_ev)

    # Zero critical-path fraction yields zero goodput gain.
    zero_cp = OptimizationOpportunity(
        opportunity_id="pure_overlap",
        target_op="overlapped_copy",
        p_success=1.0,
        critical_path_fraction=0.0,
        local_speedup_fraction=0.9,
        experiment_gpu_hours=0.5,
    )
    scored_zero = score_opportunity(
        zero_cp, baseline_goodput_qps=20.0, horizon_hours=24.0, normalization=norm
    )
    assert scored_zero.delta_goodput_qps == 0.0
    assert scored_zero.expected_value < 0.0


def test_idle_window_and_missing_goodput_suppress_experiments() -> None:
    opp = OptimizationOpportunity(
        opportunity_id="high_ev",
        target_op="fused_moe",
        p_success=0.9,
        critical_path_fraction=0.4,
        local_speedup_fraction=0.3,
        experiment_gpu_hours=1.0,
    )
    idle_decision = rank_optimization_opportunities(
        _obs(busy_ms=2_000.0, duration_ms=60_000.0),
        [opp],
        horizon_hours=24.0,
        idle_filter=IdleFilterConfig(min_busy_ratio=0.15),
    )
    assert idle_decision.action == "CONTINUE_OBSERVE"
    assert idle_decision.advisory_only is True
    assert idle_decision.signal_assessment.reason == "below_busy_ratio_threshold"

    missing_qps = rank_optimization_opportunities(
        _obs(goodput_qps=None),
        [opp],
        horizon_hours=24.0,
    )
    assert missing_qps.action == "CONTINUE_OBSERVE"
    assert "goodput_qps" in missing_qps.rationale


def test_reuse_approved_policy_checked_before_launching_new_experiment() -> None:
    exec_fp = _exec_fp()
    perf_fp = _perf_fp()
    matching_policy = ApprovedPolicyRecord(
        policy_id="pol-sm120-b16",
        execution=exec_fp,
        performance=perf_fp,
        verified_goodput_gain_ratio=0.12,
        transition_switch_seconds=15.0,
        transition_cache_recovery_seconds=30.0,
    )
    stale_wheel_policy = ApprovedPolicyRecord(
        policy_id="pol-old-wheel",
        execution=_exec_fp(wheel_sha="b" * 64),
        performance=perf_fp,
        verified_goodput_gain_ratio=0.50,
    )
    candidate_opp = OptimizationOpportunity(
        opportunity_id="new_exp",
        target_op="fused_moe",
        p_success=0.9,
        critical_path_fraction=0.4,
        local_speedup_fraction=0.3,
        experiment_gpu_hours=1.0,
    )

    decision = rank_optimization_opportunities(
        _obs(),
        [candidate_opp],
        horizon_hours=12.0,
        current_execution=exec_fp,
        current_performance=perf_fp,
        approved_policies=[stale_wheel_policy, matching_policy],
    )
    assert decision.action == "REUSE_APPROVED_POLICY"
    assert decision.selected_policy_id == "pol-sm120-b16"
    assert decision.rejected_policy_reasons["pol-old-wheel"] == "execution_mismatch:wheel_sha256"

    # If only the stale wheel policy exists, fall through to LAUNCH_EXPERIMENT.
    fallback = rank_optimization_opportunities(
        _obs(),
        [candidate_opp],
        horizon_hours=12.0,
        current_execution=exec_fp,
        current_performance=perf_fp,
        approved_policies=[stale_wheel_policy],
    )
    assert fallback.action == "LAUNCH_EXPERIMENT"
    assert fallback.selected_opportunity_id == "new_exp"
    assert fallback.expected_value > 0.0
    assert fallback.rejected_policy_reasons["pol-old-wheel"] == "execution_mismatch:wheel_sha256"


def test_negative_ev_candidates_continue_observing() -> None:
    expensive = OptimizationOpportunity(
        opportunity_id="too_expensive",
        target_op="small_epilogue",
        p_success=0.2,
        critical_path_fraction=0.05,
        local_speedup_fraction=0.10,
        experiment_gpu_hours=50.0,
    )
    decision = rank_optimization_opportunities(
        _obs(),
        [expensive],
        horizon_hours=4.0,
    )
    assert decision.action == "CONTINUE_OBSERVE"
    assert decision.selected_opportunity_id is None
    assert decision.expected_value < 0.0
    assert len(decision.ranked_opportunities) == 1

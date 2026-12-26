"""Unit & independent synthetic fixture tests for Issue #216 P0/P1 deliverables.

Covers:
1. Performance Cliff Detection (`evolith.xengine.cliff_detector`) using synthetic fixtures
   explicitly tagged `dataset_kind="synthetic_fixture"` (strictly isolated from real GPU data):
   - Smooth scaling (zero false positives)
   - Real cliff jump + recovery drop (e.g. M=16->17 jump, M=31->32 drop) with trigger
     attributions (kernel/library switch, CUDA Graph bucket, Tensor Core/DRAM/workspace)
   - Noisy measurements and under-sampled anomalies (inconclusive + targeted neighbor re-measurement)
   - Missing comparable buckets (explicit gap records, zero fabricated gains)
   - Targeted re-measurement reconciliation
2. Reproducible Offline Replay, Hardware/Shape-Aware Dispatch Policy Generation, Safe Fallback,
   Execution Evidence Counters, and Shadow Decision Engine (`evolith.xengine.shape_dispatch`).
3. Deterministic Safety & Invariant Verifiers (`evolith.xengine.decode_safety_verifier`):
   - HC Split-K FP32 partial-sum buffer formula `align_offset + 2 * split_k * rows * down_n`
     explicitly rejecting `down_n=260, split_k=16` on 8192-BF16 scratch, non-contiguous tensors,
     and odd BF16 storage offsets
   - Warmup isolation (real request digest preservation + cross-cache-group warmup block ban)
   - KV cache ownership (shared prefix write ban + QSA Null Block recurrent read ban + disjoint ownership)
   - Buffer aliasing detection (read-read allowed, unapproved write overlap rejected)
   - CUDA Graph replay consistency (digest drift, input mutation, steady-state alloc, zero counter)
4. Reusable Upstream Research Knowledge Pack (`knowledge_packs/upstream/vllm/0.36.0/`).
5. CLI wiring (`xengine-detect-cliffs`, `xengine-shape-dispatch`, `xengine-verify-decode-safety`,
   `knowledge upstream-list`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.upstream_knowledge import (
    load_upstream_research_entries,
    verify_upstream_research_packs,
)
from evolith.xengine.cliff_detector import (
    CliffContext,
    CliffDetectionConfig,
    CliffSweepInput,
    ShapeObservation,
    detect_performance_cliffs,
    reconcile_cliff_remeasurements,
)
from evolith.xengine.decode_safety_verifier import (
    BufferAliasingSpec,
    BufferRegion,
    CUDAGraphReplaySample,
    CUDAGraphReplaySpec,
    DecodeSafetySuiteInput,
    HCSplitKWorkspaceSpec,
    KVBlockAccess,
    KVCacheOwnershipSpec,
    TensorLayoutSpec,
    WarmupIsolationSpec,
    check_buffer_aliasing,
    check_cuda_graph_replay_consistency,
    check_hc_splitk_workspace,
    check_kv_cache_ownership,
    check_warmup_isolation,
    run_decode_safety_suite,
)
from evolith.xengine.execution_evidence import ExpectedRegimeHit
from evolith.xengine.shape_dispatch import (
    CandidateExperimentRecord,
    OfflineReplayEnvironment,
    ShadowDecisionConfig,
    ShadowWindowObservation,
    ShapeDispatchBundleInput,
    ShapeTiming,
    evaluate_shadow_dispatch_decisions,
    generate_shape_dispatch_policy,
    replay_candidate_ranking,
    resolve_shape_dispatch,
    verify_shape_dispatch_execution_evidence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_ctx(op_name: str = "lm_head", weight_shape: tuple[int, int] = (248320, 2048)) -> CliffContext:
    return CliffContext(
        hardware_name="SYNTHETIC_SM120_FIXTURE",
        gpu_arch="sm120",
        model_id="SyntheticQwen4",
        op_name=op_name,
        weight_shape=weight_shape,
        precision="bf16",
        layout="row_major",
        tp_size=1,
        engine_commit="9573c34",
        wheel_sha256="a" * 64,
        library_versions={"cuda": "13.2", "pytorch": "2.14.0", "triton": "3.8.0"},
        dataset_kind="synthetic_fixture",
    )


# ---------------------------------------------------------------------------
# 1. Performance Cliff Detection (Independent Synthetic Fixtures)
# ---------------------------------------------------------------------------


def test_cliff_detector_smooth_scaling_has_zero_cliffs() -> None:
    obs = tuple(
        ShapeObservation(
            m=m,
            durations_us=(700.0 + m * 3.0, 701.0 + m * 3.0, 702.0 + m * 3.0, 699.5 + m * 3.0, 700.5 + m * 3.0),
            origin="observed_real",
            backend="cublas_matmul",
            library="cublas",
            kernel_symbol="nvjet_sm120_bf16_gemm_a",
            cuda_graph_bucket=16,
            tensor_core_util=0.62,
            dram_throughput_gbps=1420.0,
            workspace_bytes=0,
            frequency_weight=0.1,
        )
        for m in (14, 15, 16, 17, 18)
    )
    report = detect_performance_cliffs(CliffSweepInput(context=_synthetic_ctx(), observations=obs))
    assert report.diagnostic_only is True
    assert report.context.dataset_kind == "synthetic_fixture"
    assert report.cliffs_found is False
    assert report.confirmed_cliffs == ()
    assert report.inconclusive_transitions == ()
    assert report.missing_bucket_gaps == ()
    assert report.remeasurement_plan == ()
    assert report.observed_m_range == (14, 18)
    assert all(tr.status == "smooth" for tr in report.transitions)


def test_cliff_detector_detects_real_jump_drop_triggers_and_remeasure_plan() -> None:
    obs = (
        ShapeObservation(
            m=15,
            durations_us=(708.0, 710.0, 711.0, 709.0, 710.0),
            origin="observed_real",
            backend="cublas_matmul",
            library="cublas",
            kernel_symbol="nvjet_fast_m16",
            cuda_graph_bucket=16,
            tensor_core_util=0.72,
            dram_throughput_gbps=1450.0,
            workspace_bytes=0,
            frequency_weight=0.05,
        ),
        ShapeObservation(
            m=16,
            durations_us=(718.0, 720.0, 721.0, 719.0, 720.0),
            origin="observed_real",
            backend="cublas_matmul",
            library="cublas",
            kernel_symbol="nvjet_fast_m16",
            cuda_graph_bucket=16,
            tensor_core_util=0.71,
            dram_throughput_gbps=1430.0,
            workspace_bytes=0,
            frequency_weight=0.10,
        ),
        ShapeObservation(
            m=17,
            durations_us=(2005.0, 2010.0, 2015.0, 2008.0, 2012.0),
            origin="observed_real",
            backend="cublas_matmul",
            library="cublas_fallback",
            kernel_symbol="ampere_bf16_slow_gemm",
            cuda_graph_bucket=32,
            tensor_core_util=0.35,
            dram_throughput_gbps=520.0,
            workspace_bytes=4_194_304,
            frequency_weight=0.40,
        ),
        ShapeObservation(
            m=18,
            durations_us=(2045.0, 2050.0, 2055.0, 2048.0, 2052.0),
            origin="diagnostic_probe",
            backend="cublas_matmul",
            library="cublas_fallback",
            kernel_symbol="ampere_bf16_slow_gemm",
            cuda_graph_bucket=32,
            tensor_core_util=0.36,
            dram_throughput_gbps=530.0,
            workspace_bytes=4_194_304,
            frequency_weight=0.20,
        ),
        ShapeObservation(
            m=19,
            durations_us=(745.0, 750.0, 752.0, 748.0, 751.0),
            origin="diagnostic_probe",
            backend="cublaslt_zero_bias",
            library="cublaslt",
            kernel_symbol="nvjet_cublaslt_fast",
            cuda_graph_bucket=32,
            tensor_core_util=0.74,
            dram_throughput_gbps=1410.0,
            workspace_bytes=33_554_432,
            frequency_weight=0.15,
        ),
    )
    report = detect_performance_cliffs(CliffSweepInput(context=_synthetic_ctx(), observations=obs))
    assert report.cliffs_found is True
    assert report.observed_real_m_values == (15, 16, 17)
    assert report.diagnostic_probe_m_values == (18, 19)
    assert len(report.confirmed_cliffs) == 2

    jump = report.confirmed_cliffs[0]
    assert jump.m_prev == 16 and jump.m_next == 17
    assert jump.status == "confirmed_cliff_jump"
    assert jump.latency_ratio == pytest.approx(2010.0 / 720.0, rel=1e-3)
    assert any(t.startswith("library_switch:") for t in jump.triggers)
    assert any(t.startswith("kernel_switch:") for t in jump.triggers)
    assert any(t.startswith("cuda_graph_bucket_boundary:") for t in jump.triggers)
    assert any(t.startswith("tensor_core_drop:") for t in jump.triggers)
    assert any(t.startswith("dram_throughput_drop:") for t in jump.triggers)
    assert any(t.startswith("workspace_change:") for t in jump.triggers)
    assert jump.recoverable_us_estimate > 1200.0

    drop = report.confirmed_cliffs[1]
    assert drop.m_prev == 18 and drop.m_next == 19
    assert drop.status == "confirmed_cliff_drop"

    # Re-measurement plan covers anomaly point 17 and neighbors (16, 17, 18)
    assert any(t.anchor_m == 17 and set((16, 17, 18)).issubset(t.probe_m_values) for t in report.remeasurement_plan)


def test_cliff_detector_flags_noisy_and_undersampled_and_reconciles() -> None:
    noisy_sweep = CliffSweepInput(
        context=_synthetic_ctx(),
        observations=(
            ShapeObservation(m=16, durations_us=(500.0, 720.0, 950.0, 1200.0, 1400.0)),
            ShapeObservation(m=17, durations_us=(600.0, 1100.0, 1500.0, 1900.0, 2100.0)),
            ShapeObservation(m=18, durations_us=(2000.0, 2010.0, 2005.0)),  # under-sampled (<5)
        ),
        config=CliffDetectionConfig(min_samples=5),
    )
    report = detect_performance_cliffs(noisy_sweep)
    assert report.cliffs_found is False
    assert len(report.inconclusive_transitions) == 2
    assert report.transitions[0].status == "noisy_inconclusive"
    assert report.transitions[1].status == "insufficient_samples"
    assert len(report.remeasurement_plan) >= 1

    # Re-measure with clean low-noise samples -> confirms jump at 16->17
    reconciled = reconcile_cliff_remeasurements(
        noisy_sweep,
        (
            ShapeObservation(m=16, durations_us=(720.0, 721.0, 719.0, 720.5, 719.5, 720.2)),
            ShapeObservation(m=17, durations_us=(2010.0, 2012.0, 2008.0, 2011.0, 2009.0, 2010.5)),
            ShapeObservation(m=18, durations_us=(2050.0, 2051.0, 2049.0, 2050.5, 2049.5, 2050.2)),
        ),
    )
    assert reconciled.cliffs_found is True
    assert len(reconciled.confirmed_cliffs) == 1
    assert reconciled.confirmed_cliffs[0].m_prev == 16
    assert reconciled.confirmed_cliffs[0].m_next == 17


def test_cliff_detector_missing_buckets_never_fabricate_gains() -> None:
    sweep = CliffSweepInput(
        context=_synthetic_ctx(),
        observations=(
            ShapeObservation(m=16, durations_us=(720.0, 721.0, 719.0, 720.0, 720.5)),
            ShapeObservation(m=32, durations_us=(2100.0, 2105.0, 2098.0, 2102.0, 2101.0)),
        ),
        config=CliffDetectionConfig(
            require_contiguous_buckets=True,
            expected_buckets=(16, 17, 24, 31, 32),
        ),
    )
    report = detect_performance_cliffs(sweep)
    assert report.cliffs_found is False
    assert len(report.missing_bucket_gaps) == 1
    assert report.missing_bucket_gaps[0].missing_m_values == (17, 24, 31)
    assert report.missing_bucket_gaps[0].fabricated_gain is False
    assert report.transitions[0].status == "missing_comparable_data"
    assert report.transitions[0].recoverable_us_estimate == 0.0
    assert report.transitions[0].priority_score == 0.0


# ---------------------------------------------------------------------------
# 2. Offline Replay, Shape Dispatch Policy, Safe Fallback & Shadow Decisions
# ---------------------------------------------------------------------------


def _sample_env(hardware_name: str = "NVIDIA GeForce RTX 5090") -> OfflineReplayEnvironment:
    return OfflineReplayEnvironment(
        hardware_name=hardware_name,
        gpu_arch="sm120",
        tp_size=1,
        model_id="Qwen4-35B-A3B",
        precision="bf16",
        engine_commit="ffa029c",
        evokernels_wheel_sha256="b" * 64,
        driver_version="580.95.05",
        library_versions={"cuda": "13.2", "pytorch": "2.14.0+cu132", "triton": "3.8.0"},
        workload_distribution={"m=1": 0.20, "m=8": 0.25, "m=17": 0.35, "m=24": 0.20},
    )


def _with_fixture_timings(cand: CandidateExperimentRecord) -> CandidateExperimentRecord:
    assert cand.baseline_median_us and cand.candidate_median_us
    timings = tuple(
        ShapeTiming(m=m, baseline_us=(cand.baseline_median_us,) * 2,
                    candidate_us=(cand.candidate_median_us,) * 2)
        for m in cand.verified_m_values
    )
    record = cand.model_copy(update={"timings": timings})
    digest = record.measurement_digest(_sample_env(), "torch_matmul")
    return record.model_copy(update={"measurement_sha256": digest})


def test_offline_replay_is_reproducible_and_rejects_cross_sku_and_unsafe_hc() -> None:
    env_5090 = _sample_env("NVIDIA GeForce RTX 5090")
    candidates = [
        CandidateExperimentRecord(
            candidate_id="lm_head_zero_bias_m17_31",
            op_name="lm_head",
            candidate_kind="equivalent_call_rewrite",
            source_origin="upstream/vllm/0.36.0/lm_head_dispatch",
            backend="f_linear_zero_bias_cublaslt",
            hardware_name="NVIDIA GeForce RTX 5090",
            gpu_arch="sm120",
            precision="bf16",
            tp_size=1,
            weight_shape=(248320, 2048),
            m_min=17,
            m_max=31,
            verified_m_values=(17, 24, 31),
            baseline_median_us=2010.0,
            candidate_median_us=710.0,
            lower_bound_speedup=2.75,
            correctness_passed=True,
            cuda_graph_verified=True,
            extra_alloc_bytes=0,
            experiment_cost_gpu_s=120.0,
            config_params={"zero_bias_preallocated": True},
        ),
        CandidateExperimentRecord(
            candidate_id="skinny_triton_m2_16",
            op_name="gdn_qkvz_proj",
            candidate_kind="backend_selection",
            source_origin="evokernels/0.2.9/skinny_linear",
            backend="evokernels_skinny_linear",
            hardware_name="NVIDIA GeForce RTX 5090",
            gpu_arch="sm120",
            precision="bf16",
            tp_size=1,
            weight_shape=(12288, 2048),
            m_min=2,
            m_max=16,
            verified_m_values=(2, 4, 8, 12, 16),
            baseline_median_us=82.0,
            candidate_median_us=45.0,
            lower_bound_speedup=1.78,
            correctness_passed=True,
            cuda_graph_verified=True,
            extra_alloc_bytes=0,
            experiment_cost_gpu_s=60.0,
        ),
        # Must be rejected: measured on RTX 6000D, must NEVER mix into RTX 5090 policy!
        CandidateExperimentRecord(
            candidate_id="rtx6000d_wrong_sku",
            op_name="lm_head",
            candidate_kind="math_library_selection",
            source_origin="rtx6000d_sweep",
            backend="cublaslt_custom",
            hardware_name="NVIDIA RTX 6000D",
            gpu_arch="sm120",
            precision="bf16",
            tp_size=1,
            weight_shape=(248320, 2048),
            m_min=17,
            m_max=31,
            verified_m_values=(17, 24, 31),
            baseline_median_us=2000.0,
            candidate_median_us=650.0,
            lower_bound_speedup=3.0,
            correctness_passed=True,
            cuda_graph_verified=True,
            extra_alloc_bytes=0,
            experiment_cost_gpu_s=60.0,
        ),
        # Must be rejected: HC Split-K workspace overflow (down_n=260, split_k=16 > 8192)
        CandidateExperimentRecord(
            candidate_id="hc_splitk16_overflow",
            op_name="hc_down_silu",
            candidate_kind="parameter_search",
            source_origin="hc_splitk_search",
            backend="triton_hc_splitk",
            hardware_name="NVIDIA GeForce RTX 5090",
            gpu_arch="sm120",
            precision="bf16",
            tp_size=1,
            weight_shape=(260, 8192),
            m_min=17,
            m_max=32,
            verified_m_values=(17, 24, 32),
            baseline_median_us=42.0,
            candidate_median_us=34.0,
            lower_bound_speedup=1.20,
            correctness_passed=True,
            cuda_graph_verified=True,
            extra_alloc_bytes=0,
            experiment_cost_gpu_s=40.0,
            hc_workspace_spec=HCSplitKWorkspaceSpec(
                rows=17, down_n=260, split_k=16, scratch_bf16_per_row=8192
            ),
        ),
    ]

    candidates[:2] = [_with_fixture_timings(c) for c in candidates[:2]]
    baselines = {"lm_head": "torch_matmul", "gdn_qkvz_proj": "torch_matmul",
                 "hc_down_silu": "evokernels_hc_splitk8"}
    rep1 = replay_candidate_ranking(env_5090, candidates, approved_baseline_by_op=baselines)
    rep2 = replay_candidate_ranking(env_5090, list(reversed(candidates)), approved_baseline_by_op=baselines)
    assert rep1.replay_digest_sha256 == rep2.replay_digest_sha256
    assert rep1.selected_candidate_ids == ("lm_head_zero_bias_m17_31", "skinny_triton_m2_16")
    assert set(rep1.rejected_candidate_ids) == {"rtx6000d_wrong_sku", "hc_splitk16_overflow"}

    # Generate policy and verify safe fallback on uncovered shapes & cross-SKU hardware
    policy, _ = generate_shape_dispatch_policy(
        policy_id="sm120-5090-issue216-v1",
        environment=env_5090,
        candidates=candidates,
        approved_baseline_by_op={
            "lm_head": "torch_matmul",
            "gdn_qkvz_proj": "torch_matmul",
            "hc_down_silu": "evokernels_hc_splitk8",
        },
    )
    env = env_5090
    hit = resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="lm_head",
        weight_shape=(248320, 2048),
        m=24,
    )
    assert hit.rule_matched is True
    assert hit.fallback is False
    assert hit.selected_backend == "f_linear_zero_bias_cublaslt"

    # Uncovered M=128 MUST fall back safely to approved baseline
    fb_m = resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="lm_head",
        weight_shape=(248320, 2048),
        m=128,
    )
    assert fb_m.rule_matched is False
    assert fb_m.fallback is True
    assert fb_m.selected_backend == "torch_matmul"
    assert "uncovered_shape" in fb_m.fallback_reason

    # RTX 6000D MUST fall back safely even on M=24!
    fb_sku = resolve_shape_dispatch(
        policy,
        environment=env.model_copy(update={"hardware_name": "NVIDIA RTX 6000D"}),
        incumbent="torch_matmul",
        op_name="lm_head",
        weight_shape=(248320, 2048),
        m=24,
    )
    assert fb_sku.fallback is True
    assert fb_sku.selected_backend == "torch_matmul"
    assert "hardware_mismatch" in fb_sku.fallback_reason

    # Execution evidence counter verification (positive + negative control)
    good_audit = {
        "schema_version": "xengine.exec_audit.merged.v2",
        "world_size": 1,
        "ranks_merged": [0],
        "rank_coverage_complete": True,
        "policy_audit": {"policy_id": "sm120-5090-issue216-v1", "applied": True},
        "policy_audit_consistent": True,
        "policy_resolutions": [
            {
                "op_name": "lm_head",
                "stage": "serving",
                "regime": "decode_m24",
                "calls": 120,
                "calls_by_rank": {"0": 120},
                "resolved_backend": "f_linear_zero_bias_cublaslt",
                "default_backend": "torch_matmul",
                "executed_backend": "f_linear_zero_bias_cublaslt",
                "rule_matched": True,
                "ranks": [0],
            },
            {
                "op_name": "gdn_qkvz_proj",
                "stage": "serving",
                "regime": "decode_m8",
                "calls": 480,
                "calls_by_rank": {"0": 480},
                "resolved_backend": "evokernels_skinny_linear",
                "default_backend": "torch_matmul",
                "executed_backend": "evokernels_skinny_linear",
                "rule_matched": True,
                "ranks": [0],
            },
        ],
    }
    verdict = verify_shape_dispatch_execution_evidence(
        policy,
        good_audit,
        expected_world_size=1,
        expected_regime_hits=(
            ExpectedRegimeHit(
                op_name="lm_head",
                regime="decode_m24",
                expected_backend="f_linear_zero_bias_cublaslt",
            ),
        ),
    )
    assert verdict.verdict == "verified"
    assert verdict.promotable is True

    # Negative control: policy resolved cublaslt but actually executed torch_matmul
    bad_audit = json.loads(json.dumps(good_audit))
    bad_audit["policy_resolutions"][0]["executed_backend"] = "torch_matmul"
    bad_verdict = verify_shape_dispatch_execution_evidence(policy, bad_audit, expected_world_size=1)
    assert bad_verdict.verdict == "unverified"
    assert bad_verdict.promotable is False


def test_shadow_decision_engine_covers_all_issue215_regimes() -> None:
    env = _sample_env()
    windows = (
        # 1. Stable workload -> observe
        ShadowWindowObservation(window_id="w1", regime_id="short_chat", dominant_op="lm_head", drift_score=0.05),
        # 2. Short transient spike (only 1 window) -> unconfirmed observe
        ShadowWindowObservation(window_id="w2", regime_id="burst", dominant_op="lm_head", drift_score=0.40),
        # 3. Return to stable -> hysteresis reset
        ShadowWindowObservation(window_id="w3", regime_id="short_chat", dominant_op="lm_head", drift_score=0.04),
        # 4. Insufficient evidence -> observe
        ShadowWindowObservation(
            window_id="w4",
            regime_id="agent_code",
            dominant_op="lm_head",
            drift_score=0.50,
            evidence_complete=False,
            missing_signals=("p95_ttft",),
        ),
        # 5-6. Sustained drift + approved policy -> fast path replay
        ShadowWindowObservation(window_id="w5", regime_id="agent_code", dominant_op="lm_head", drift_score=0.35),
        ShadowWindowObservation(
            window_id="w6",
            regime_id="agent_code",
            dominant_op="lm_head",
            drift_score=0.42,
            approved_policy_id="sm120-5090-issue216-v1",
            success_probability=0.95,
            savings_gpu_s_per_s=0.12,
            remaining_applicable_s=3600.0,
            switch_cost_gpu_s=15.0,
        ),
        # 7. Cooldown window -> observe
        ShadowWindowObservation(window_id="w7", regime_id="agent_code", dominant_op="lm_head", drift_score=0.45),
        # 8-9. Sustained drift + unsupported bottleneck -> capability gap
        ShadowWindowObservation(window_id="w8", regime_id="longctx", dominant_op="mixed_kv", drift_score=0.55),
        ShadowWindowObservation(
            window_id="w9",
            regime_id="longctx",
            dominant_op="mixed_kv",
            drift_score=0.60,
            bottleneck_supported=False,
        ),
        # 10-11. Sustained drift + missing cost -> fail-closed observe (never assume zero cost)
        ShadowWindowObservation(window_id="w10", regime_id="mtp_verify", dominant_op="hc_down_silu", drift_score=0.45),
        ShadowWindowObservation(
            window_id="w11",
            regime_id="mtp_verify",
            dominant_op="hc_down_silu",
            drift_score=0.48,
            success_probability=0.6,
            savings_gpu_s_per_s=0.15,
            remaining_applicable_s=7200.0,
            search_cost_gpu_s=None,
            verify_cost_gpu_s=120.0,
            switch_cost_gpu_s=10.0,
        ),
        # 12. Valid positive net savings slow-path proposal -> spends 200 gpu_s
        ShadowWindowObservation(
            window_id="w12",
            regime_id="mtp_verify",
            dominant_op="hc_down_silu",
            drift_score=0.50,
            success_probability=0.6,
            savings_gpu_s_per_s=0.20,
            remaining_applicable_s=7200.0,
            search_cost_gpu_s=120.0,
            verify_cost_gpu_s=70.0,
            switch_cost_gpu_s=10.0,
        ),
        # 13. Cooldown
        ShadowWindowObservation(window_id="w13", regime_id="mtp_verify", dominant_op="hc_down_silu", drift_score=0.50),
        # 14-15. Budget exhausted (only 50 gpu_s left, cost 200) -> defer_budget_exhausted
        ShadowWindowObservation(window_id="w14", regime_id="new_regime", dominant_op="grouped_moe", drift_score=0.50),
        ShadowWindowObservation(
            window_id="w15",
            regime_id="new_regime",
            dominant_op="grouped_moe",
            drift_score=0.52,
            success_probability=0.7,
            savings_gpu_s_per_s=0.25,
            remaining_applicable_s=7200.0,
            search_cost_gpu_s=150.0,
            verify_cost_gpu_s=40.0,
            switch_cost_gpu_s=10.0,
        ),
    )
    cfg = ShadowDecisionConfig(
        consecutive_windows_required=2,
        cooldown_windows=1,
        available_gpu_budget_s=250.0,
    )
    r1 = evaluate_shadow_dispatch_decisions(env, windows, cfg)
    r2 = evaluate_shadow_dispatch_decisions(env, windows, cfg)
    assert r1.replay_digest_sha256 == r2.replay_digest_sha256
    assert r1.shadow_only is True
    actions = {d.window_id: d.action for d in r1.decisions}
    assert actions["w1"] == "continue_observe"
    assert actions["w2"] == "continue_observe"
    assert actions["w4"] == "continue_observe"
    assert actions["w6"] == "fast_path_replay_approved"
    assert actions["w7"] == "continue_observe"
    assert actions["w9"] == "record_capability_gap"
    assert actions["w11"] == "continue_observe"
    assert actions["w12"] == "slow_path_propose_experiment"
    assert actions["w15"] == "defer_budget_exhausted"
    # Budget started at 250.0, fast-path replay at w6 spent 15.0, slow-path at w12 spent 200.0 -> 35.0 left
    assert r1.remaining_budget_gpu_s == pytest.approx(35.0)


# ---------------------------------------------------------------------------
# 3. Deterministic Safety & Invariant Checks
# ---------------------------------------------------------------------------


def test_hc_splitk_workspace_rejects_overflow_noncontig_and_odd_offset() -> None:
    # Legal: down_n=260, split_k=8 -> 2 * 8 * 260 = 4160 <= 8192
    ok = check_hc_splitk_workspace(
        HCSplitKWorkspaceSpec(
            rows=16,
            down_n=260,
            split_k=8,
            scratch_bf16_per_row=8192,
            tensors=(
                TensorLayoutSpec(name="h_norm", shape=(16, 8192), strides=(8192, 1), storage_offset_elements=0),
                TensorLayoutSpec(name="up_buf", shape=(16, 8192), strides=(8192, 1), storage_offset_elements=0),
            ),
        )
    )
    assert ok.passed is True
    assert ok.metrics["required_per_row_bf16"] == 4160

    # Illegal overflow explicitly cited in Issue #216: down_n=260, split_k=16 -> 8320 > 8192
    overflow = check_hc_splitk_workspace(
        HCSplitKWorkspaceSpec(rows=16, down_n=260, split_k=16, scratch_bf16_per_row=8192)
    )
    assert overflow.passed is False
    assert any("[Evolith-DecodeSafety-01]" in v and "8320" in v for v in overflow.violations)

    # Legal boundary: down_n=256, split_k=16, align_offset=0 -> 8192 == 8192
    exact_fit = check_hc_splitk_workspace(
        HCSplitKWorkspaceSpec(rows=16, down_n=256, split_k=16, scratch_bf16_per_row=8192, align_offset_bf16=0)
    )
    assert exact_fit.passed is True

    # Illegal with alignment offset pushing over capacity: align_offset=2 -> 2 + 16*8192 > 16*8192
    align_overflow = check_hc_splitk_workspace(
        HCSplitKWorkspaceSpec(rows=16, down_n=256, split_k=16, scratch_bf16_per_row=8192, align_offset_bf16=2)
    )
    assert align_overflow.passed is False
    assert any("[Evolith-DecodeSafety-01]" in v for v in align_overflow.violations)

    # Illegal non-contiguous tensor & odd storage offset
    bad_layout = check_hc_splitk_workspace(
        HCSplitKWorkspaceSpec(
            rows=8,
            down_n=260,
            split_k=4,
            scratch_bf16_per_row=8192,
            tensors=(
                TensorLayoutSpec(name="h_norm", shape=(8, 8192), strides=(16384, 1)),
                TensorLayoutSpec(name="up_buf", shape=(8, 8192), strides=(8192, 1), storage_offset_elements=1),
            ),
        )
    )
    assert bad_layout.passed is False
    assert any("non-contiguous" in v for v in bad_layout.violations)
    assert any("odd BF16 storage_offset" in v for v in bad_layout.violations)


def test_warmup_kv_aliasing_and_cuda_graph_replay_verifiers() -> None:
    # Warmup isolation: fail when live request digest mutates or cache groups share warmup blocks
    bad_warmup = check_warmup_isolation(
        WarmupIsolationSpec(
            pre_warmup_request_digests={"req-1": "aaa"},
            post_warmup_request_digests={"req-1": "bbb"},
            live_request_blocks=(10, 11),
            warmup_written_blocks=(0, 11),
            designated_null_blocks=(0,),
            warmup_blocks_by_cache_group={"full_attn": (0,), "gdn_state": (0,)},
        )
    )
    assert bad_warmup.passed is False
    assert len(bad_warmup.violations) >= 3

    # KV ownership: catch shared-prefix write AND QSA Null Block recurrent read
    bad_kv = check_kv_cache_ownership(
        KVCacheOwnershipSpec(
            null_blocks=(0,),
            accesses=(
                KVBlockAccess(
                    request_id="req-1",
                    cache_group="qsa",
                    owned_writable_blocks=(10,),
                    shared_readonly_blocks=(5,),
                    written_blocks=(5, 10),
                    recurrent_read_blocks=(0,),
                ),
            ),
        )
    )
    assert bad_kv.passed is False
    assert any("shared read-only prefix" in v for v in bad_kv.violations)
    assert any("Null Block" in v for v in bad_kv.violations)

    # Buffer aliasing: read+read overlap OK, unapproved write overlap REJECTED
    ok_alias = check_buffer_aliasing(
        BufferAliasingSpec(
            regions=(
                BufferRegion(name="w_a", data_ptr=4096, nbytes=1024, access_mode="read"),
                BufferRegion(name="w_b", data_ptr=4096, nbytes=1024, access_mode="read"),
                BufferRegion(name="out", data_ptr=8192, nbytes=1024, access_mode="write"),
            )
        )
    )
    assert ok_alias.passed is True

    bad_alias = check_buffer_aliasing(
        BufferAliasingSpec(
            regions=(
                BufferRegion(name="up_buf", data_ptr=4096, nbytes=4096, access_mode="read_write"),
                BufferRegion(name="mixed_out", data_ptr=6144, nbytes=2048, access_mode="write"),
            )
        )
    )
    assert bad_alias.passed is False
    assert any("[Evolith-DecodeSafety-05]" in v for v in bad_alias.violations)

    # CUDA Graph replay consistency: positive + negative controls
    ok_replay = check_cuda_graph_replay_consistency(
        CUDAGraphReplaySpec(
            replays=(
                CUDAGraphReplaySample(replay_index=0, output_digest="deadbeef", execution_counter_delta=1,
                    max_abs_diff_vs_first=0.0, inputs_unchanged=True, alloc_delta_bytes=0),
                CUDAGraphReplaySample(replay_index=1, output_digest="deadbeef", execution_counter_delta=1,
                    max_abs_diff_vs_first=0.0, inputs_unchanged=True, alloc_delta_bytes=0),
            )
        )
    )
    assert ok_replay.passed is True

    bad_replay = check_cuda_graph_replay_consistency(
        CUDAGraphReplaySpec(
            replays=(
                CUDAGraphReplaySample(replay_index=0, output_digest="deadbeef", execution_counter_delta=1,
                    max_abs_diff_vs_first=0.0, inputs_unchanged=True, alloc_delta_bytes=0),
                CUDAGraphReplaySample(
                    replay_index=1,
                    output_digest="cafebabe",
                    max_abs_diff_vs_first=0.05,
                    inputs_unchanged=False,
                    alloc_delta_bytes=65536,
                    execution_counter_delta=0,
                ),
            )
        )
    )
    assert bad_replay.passed is False
    assert len(bad_replay.violations) == 5

    # Empty suite fails closed
    empty_rep = run_decode_safety_suite(DecodeSafetySuiteInput())
    assert empty_rep.passed is False


# ---------------------------------------------------------------------------
# 4. Upstream Research Knowledge Pack (`knowledge_packs/upstream/vllm/0.36.0/`)
# ---------------------------------------------------------------------------


def test_upstream_vllm_036_knowledge_pack_valid_and_complete() -> None:
    violations = verify_upstream_research_packs(REPO_ROOT)
    assert violations == [], f"Upstream knowledge pack violations: {violations}"

    entries = load_upstream_research_entries(REPO_ROOT, source="vllm", version="0.36.0")
    entry_ids = {e.entry_id for e in entries}
    expected = {
        "skinny_gemm",
        "hc_splitk",
        "lm_head_dispatch",
        "grouped_moe",
        "persistent_decode",
        "mixed_kv",
        "exact_sampling",
    }
    assert entry_ids == expected
    for entry in entries:
        assert entry.upstream_refs
        assert entry.failure_conditions
        assert entry.verification_recipes


# ---------------------------------------------------------------------------
# 5. CLI Integration Tests
# ---------------------------------------------------------------------------


def test_issue216_cli_commands_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. knowledge upstream-list
    res_up = runner.invoke(app, ["knowledge", "upstream-list", "--project-root", str(REPO_ROOT)])
    assert res_up.exit_code == 0, res_up.output
    assert "skinny_gemm" in res_up.output
    assert "hc_splitk" in res_up.output

    # 2. xengine-detect-cliffs
    sweep_path = tmp_path / "sweep.json"
    sweep_out = tmp_path / "cliff_report.json"
    sweep_path.write_text(
        CliffSweepInput(
            context=_synthetic_ctx(),
            observations=(
                ShapeObservation(m=16, durations_us=(720.0, 721.0, 719.0, 720.0, 720.5)),
                ShapeObservation(m=17, durations_us=(2010.0, 2012.0, 2008.0, 2011.0, 2009.0)),
            ),
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    res_cliff = runner.invoke(
        app, ["xengine-detect-cliffs", "--sweep", str(sweep_path), "--out", str(sweep_out)]
    )
    assert res_cliff.exit_code == 0, res_cliff.output
    assert sweep_out.is_file()
    assert json.loads(sweep_out.read_text(encoding="utf-8"))["cliffs_found"] is True

    # 3. xengine-verify-decode-safety (fail-closed exit code 1 on overflow)
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        DecodeSafetySuiteInput(
            hc_splitk_checks=(
                HCSplitKWorkspaceSpec(rows=16, down_n=260, split_k=16, scratch_bf16_per_row=8192),
            )
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    res_safe = runner.invoke(app, ["xengine-verify-decode-safety", "--suite", str(suite_path)])
    assert res_safe.exit_code == 1
    assert "Evolith-DecodeSafety-01" in res_safe.output

    # 4. xengine-shape-dispatch
    bundle_path = tmp_path / "bundle.json"
    bundle_out = tmp_path / "dispatch_out.json"
    bundle_payload = {
        "policy_id": "cli-test-v1",
        "environment": _sample_env().model_dump(mode="json"),
        "approved_baseline_by_op": {"lm_head": "torch_matmul"},
        "candidates": [
            _with_fixture_timings(CandidateExperimentRecord(
                candidate_id="lm_zb",
                op_name="lm_head",
                candidate_kind="equivalent_call_rewrite",
                source_origin="synthetic_cli_test",
                backend="f_linear_zero_bias_cublaslt",
                hardware_name="NVIDIA GeForce RTX 5090",
                gpu_arch="sm120",
                precision="bf16",
                tp_size=1,
                weight_shape=(248320, 2048),
                m_min=17,
                m_max=31,
                verified_m_values=(17, 24, 31),
                baseline_median_us=2010.0,
                candidate_median_us=710.0,
                lower_bound_speedup=2.70,
                correctness_passed=True,
                cuda_graph_verified=True,
                extra_alloc_bytes=0,
                experiment_cost_gpu_s=100.0,
            )).model_dump(mode="json")
        ],
    }
    bundle_path.write_text(json.dumps(bundle_payload, indent=2), encoding="utf-8")
    res_disp = runner.invoke(
        app, ["xengine-shape-dispatch", "--bundle", str(bundle_path), "--out", str(bundle_out)]
    )
    assert res_disp.exit_code == 0, res_disp.output
    assert bundle_out.is_file()
    parsed = json.loads(bundle_out.read_text(encoding="utf-8"))
    assert len(parsed["policy"]["rules"]) == 1


def test_archived_sm120_rtx5090_evidence_is_valid_privacy_clean_and_non_conflated() -> None:
    from evolith.core.knowledge import scan_privacy_leaks
    from evolith.xengine.shape_dispatch import ShapeDispatchPolicy

    ev_path = REPO_ROOT / "docs/benchmarks/sm120_5090_issue216_20261226/sm120_5090_cliff_and_hc_evidence.json"
    assert ev_path.is_file()
    raw_text = ev_path.read_text(encoding="utf-8")
    assert scan_privacy_leaks(raw_text, ev_path.as_posix()) == []

    data = json.loads(raw_text)
    assert data["diagnostic_only"] is True
    assert data["deployment_approved"] is False
    assert data["hardware"]["device_name"] == "NVIDIA GeForce RTX 5090"
    assert data["evokernels_wheel_filename"] == "evokernels-0.2.9-py3-none-any.whl"
    assert len(data["evokernels_wheel_sha256"]) == 64
    assert data["evokernels_wheel_sha256"] != data["evokernels_dist_record_sha256"]
    assert data["deterministic_safety_suite_positive"]["passed"] is True
    assert data["deterministic_safety_negative_overflow"]["passed"] is False

    # Mandatory Section 7A M grid must be present across EVERY GEMM sweep (incl. M=3, 6, 12)
    mandatory_m = {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 128}
    sweeps = data["cold_l2_gemm_sweeps"]
    assert len(sweeps) == 7
    for op_name, op_data in sweeps.items():
        observed_ms = {row["m"] for row in op_data["rows"]}
        assert mandatory_m.issubset(observed_ms), f"{op_name} missing {sorted(mandatory_m - observed_ms)}"

    # Targeted neighbor re-measurements must be archived with full paired durations & zero steady allocs
    remeas = data["targeted_neighbor_remeasurements"]
    assert "attn_out_proj" in remeas and "gdn_qkvz_proj" in remeas
    assert all(len(row["backends"]["torch_matmul"]["durations_us"]) >= 11 for row in remeas["attn_out_proj"]["rows"])
    for op_data in sweeps.values():
        for row in op_data["rows"]:
            for bdata in row["backends"].values():
                assert bdata["steady_alloc_delta_bytes"] == 0
    for op_data in remeas.values():
        for row in op_data["rows"]:
            for bdata in row["backends"].values():
                assert bdata["steady_alloc_delta_bytes"] == 0
    for hc_variant in data["cold_l2_hc_splitk_sweeps"].values():
        for row in hc_variant["rows"]:
            for cfg in row["configs"].values():
                assert cfg["steady_alloc_delta_bytes"] == 0
                assert cfg["replay_max_abs_diff"] == 0.0

    # Zero `unprofiled` / `unknown` bogus kernel_switch triggers across all archived cliff reports
    for rep_group in (data["cold_l2_cliff_reports"], data["reconciled_cliff_reports"]):
        for rep in rep_group.values():
            for tr in rep["transitions"]:
                for trig in tr["triggers"]:
                    assert "unprofiled" not in trig.lower(), f"Unsupported attribution leaked: {trig}"
                    assert "unknown" not in trig.lower(), f"Unsupported attribution leaked: {trig}"

    # Pre-launch rejected overflow candidate MUST NOT fabricate performance or verification claims
    replay_in = data["offline_replay_inputs"]
    overflow_cand = next(
        c for c in replay_in["candidates"] if c["candidate_id"] == "rtx5090_hc_down260_sk16_rejected_overflow"
    )
    assert overflow_cand["measured"] is False
    assert overflow_cand["candidate_median_us"] is None
    assert overflow_cand["lower_bound_speedup"] is None
    assert overflow_cand["correctness_passed"] is False
    assert overflow_cand["cuda_graph_verified"] is False
    assert overflow_cand["extra_alloc_bytes"] is None

    # Exact offline replay reproducibility from archived `offline_replay_inputs`
    replay_in = data["offline_replay_inputs"]
    env = OfflineReplayEnvironment.model_validate(replay_in["environment"])
    assert env.evokernels_wheel_sha256 == data["evokernels_wheel_sha256"]
    cands = [CandidateExperimentRecord.model_validate(c) for c in replay_in["candidates"]]
    regen_policy, regen_replay = generate_shape_dispatch_policy(
        policy_id=replay_in["policy_id"],
        environment=env,
        candidates=cands,
        approved_baseline_by_op=replay_in["approved_baseline_by_op"],
        min_lower_bound_speedup=replay_in["min_lower_bound_speedup"],
    )
    assert regen_replay.replay_digest_sha256 == data["offline_replay"]["replay_digest_sha256"]
    assert regen_policy.policy_sha256 == data["synthesized_diagnostic_policy"]["policy_sha256"]

    policy = ShapeDispatchPolicy.model_validate(data["synthesized_diagnostic_policy"])
    # Verified M=8 hits skinny_linear; unmeasured gap M=10 inside [2, 13] MUST fall back to baseline
    hit_m8 = resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="attn_out_proj",
        weight_shape=(2048, 4096),
        m=8,
    )
    assert hit_m8.rule_matched is True and hit_m8.selected_backend == "evokernels_skinny_linear"

    gap_m10 = resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="attn_out_proj",
        weight_shape=(2048, 4096),
        m=10,
    )
    assert gap_m10.fallback is True
    assert gap_m10.selected_backend == "torch_matmul"
    assert "uncovered_shape" in gap_m10.fallback_reason

    # Cross-SKU separation: RTX 5090 policy must fall back on RTX 6000D even on verified M=8
    rtx6000d_fb = resolve_shape_dispatch(
        policy,
        environment=env.model_copy(update={"hardware_name": "NVIDIA RTX 6000D"}),
        incumbent="torch_matmul",
        op_name="attn_out_proj",
        weight_shape=(2048, 4096),
        m=8,
    )
    assert rtx6000d_fb.fallback is True
    assert rtx6000d_fb.selected_backend == "torch_matmul"
    assert "hardware_mismatch" in rtx6000d_fb.fallback_reason


# ---------------------------------------------------------------------------
# 6. Revision-Round Regression Tests (PR Reviewer Findings)
# ---------------------------------------------------------------------------


def test_regression_hc_candidate_without_or_mismatched_workspace_spec_is_rejected() -> None:
    env = _sample_env()

    # 1. Omitting hc_workspace_spec on an HC Split-K candidate (down_n=260, split_k=16) MUST fail closed
    missing_ws = CandidateExperimentRecord(
        candidate_id="hc_no_ws_spec",
        op_name="hc_down_silu",
        candidate_kind="parameter_search",
        source_origin="hc_search",
        backend="triton_hc_splitk",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(260, 8192),
        m_min=17,
        m_max=17,
        verified_m_values=(17,),
        baseline_median_us=46.0,
        candidate_median_us=38.0,
        lower_bound_speedup=1.15,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=30.0,
        config_params={"split_k": 16, "down_n": 260},
        hc_workspace_spec=None,
    )
    rep1 = replay_candidate_ranking(env, [missing_ws], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep1.selected_candidate_ids == ()
    assert "hc_no_ws_spec" in rep1.rejected_candidate_ids
    assert any("hc_workspace_spec_missing" in r for r in rep1.ranked_candidates[0].rejection_reasons)

    # 2. Mismatched split_k or down_n between candidate params and hc_workspace_spec MUST fail closed
    mismatched_ws = CandidateExperimentRecord(
        candidate_id="hc_mismatched_ws",
        op_name="hc_down_silu",
        candidate_kind="parameter_search",
        source_origin="hc_search",
        backend="triton_hc_splitk",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(260, 8192),
        m_min=17,
        m_max=17,
        verified_m_values=(17,),
        baseline_median_us=46.0,
        candidate_median_us=38.0,
        lower_bound_speedup=1.15,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=30.0,
        config_params={"split_k": 16, "down_n": 260},
        hc_workspace_spec=HCSplitKWorkspaceSpec(rows=17, down_n=256, split_k=8, scratch_bf16_per_row=8192),
    )
    rep2 = replay_candidate_ranking(env, [mismatched_ws], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep2.selected_candidate_ids == ()
    reasons2 = rep2.ranked_candidates[0].rejection_reasons
    assert any("hc_workspace_down_n_mismatch" in r for r in reasons2)
    assert any("hc_workspace_split_k_mismatch" in r for r in reasons2)

    # 3. Fixed total workspace passing at rows=8 but overflowing at covered m=17 MUST fail closed
    fixed_buf_overflow = CandidateExperimentRecord(
        candidate_id="hc_fixed_buf_overflow_m17",
        op_name="hc_down_silu",
        candidate_kind="parameter_search",
        source_origin="hc_search",
        backend="triton_hc_splitk",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(260, 8192),
        m_min=8,
        m_max=17,
        verified_m_values=(8, 17),
        baseline_median_us=46.0,
        candidate_median_us=38.0,
        lower_bound_speedup=1.15,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=30.0,
        config_params={"split_k": 8},
        hc_workspace_spec=HCSplitKWorkspaceSpec(
            rows=8,
            down_n=260,
            split_k=8,
            scratch_bf16_per_row=8192,
            scratch_total_bf16_elements=8 * 8192,
        ),
    )
    rep3 = replay_candidate_ranking(env, [fixed_buf_overflow], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep3.selected_candidate_ids == ()
    assert any("hc_workspace_unsafe(rows=17)" in r for r in rep3.ranked_candidates[0].rejection_reasons)


def test_regression_duplicate_candidate_ids_rejected_fail_closed() -> None:
    env = _sample_env()
    good = CandidateExperimentRecord(
        candidate_id="dup_id",
        op_name="lm_head",
        candidate_kind="equivalent_call_rewrite",
        source_origin="good_run",
        backend="good_backend",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(248320, 2048),
        m_min=17,
        m_max=17,
        verified_m_values=(17,),
        baseline_median_us=2000.0,
        candidate_median_us=700.0,
        lower_bound_speedup=2.5,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=60.0,
        status="candidate",
    )
    failed = good.model_copy(
        update={
            "backend": "failed_backend",
            "status": "failed",
            "failure_reason": "illegal_memory_access",
        }
    )
    with pytest.raises(ValueError, match="Evolith-Replay-02"):
        replay_candidate_ranking(env, [good, failed], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    with pytest.raises(ValueError, match="Evolith-Replay-02"):
        generate_shape_dispatch_policy(
            policy_id="dup-test",
            environment=env,
            candidates=[good, failed],
            approved_baseline_by_op={"lm_head": "torch_matmul"},
        )


def test_regression_unmeasured_gap_inside_m_interval_falls_back_to_baseline() -> None:
    env = _sample_env()
    # Multi-M interval without explicit verified_m_values MUST be rejected at construction
    with pytest.raises(ValueError, match="Evolith-Replay-03"):
        CandidateExperimentRecord(
            candidate_id="implicit_range",
            op_name="attn_out_proj",
            candidate_kind="backend_selection",
            source_origin="sweep",
            backend="evokernels_skinny_linear",
            hardware_name="NVIDIA GeForce RTX 5090",
            gpu_arch="sm120",
            precision="bf16",
            tp_size=1,
            weight_shape=(2048, 4096),
            m_min=8,
            m_max=12,
            baseline_median_us=42.0,
            candidate_median_us=28.0,
            lower_bound_speedup=1.35,
            experiment_cost_gpu_s=40.0,
        )

    cand = CandidateExperimentRecord(
        candidate_id="attn_m8_12_exact",
        op_name="attn_out_proj",
        candidate_kind="backend_selection",
        source_origin="sweep",
        backend="evokernels_skinny_linear",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(2048, 4096),
        m_min=8,
        m_max=12,
        verified_m_values=(8, 12),
        baseline_median_us=42.0,
        candidate_median_us=28.0,
        lower_bound_speedup=1.35,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=40.0,
    )
    policy, _ = generate_shape_dispatch_policy(
        policy_id="exact-m-test",
        environment=env,
        candidates=[_with_fixture_timings(cand)],
        approved_baseline_by_op={"attn_out_proj": "torch_matmul"},
    )
    # Verified M=8 and M=12 match
    assert resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="attn_out_proj",
        weight_shape=(2048, 4096),
        m=8,
    ).selected_backend == "evokernels_skinny_linear"
    # Unmeasured gap M=10 inside [8, 12] MUST fall back safely to baseline
    gap_res = resolve_shape_dispatch(
        policy,
        environment=env,
        incumbent="torch_matmul",
        op_name="attn_out_proj",
        weight_shape=(2048, 4096),
        m=10,
    )
    assert gap_res.rule_matched is False
    assert gap_res.fallback is True
    assert gap_res.selected_backend == "torch_matmul"
    assert "uncovered_shape" in gap_res.fallback_reason


def test_regression_cross_request_kv_shared_readonly_write_is_rejected() -> None:
    # Request A holds block 7 in shared_readonly_blocks; Request B claims & writes block 7 -> REJECT
    res = check_kv_cache_ownership(
        KVCacheOwnershipSpec(
            null_blocks=(0,),
            accesses=(
                KVBlockAccess(
                    request_id="req-A",
                    cache_group="full_attn",
                    owned_writable_blocks=(10,),
                    shared_readonly_blocks=(7,),
                    written_blocks=(10,),
                ),
                KVBlockAccess(
                    request_id="req-B",
                    cache_group="full_attn",
                    owned_writable_blocks=(7,),
                    shared_readonly_blocks=(),
                    written_blocks=(7,),
                ),
            ),
        )
    )
    assert res.passed is False
    assert any("block 7" in v and "req-A" in v for v in res.violations)

    # Request A reads block 9 as recurrent state; Request B writes block 9 -> REJECT
    res_rec = check_kv_cache_ownership(
        KVCacheOwnershipSpec(
            null_blocks=(0,),
            accesses=(
                KVBlockAccess(
                    request_id="req-A",
                    cache_group="qsa",
                    owned_writable_blocks=(11,),
                    recurrent_read_blocks=(9,),
                ),
                KVBlockAccess(
                    request_id="req-B",
                    cache_group="qsa",
                    owned_writable_blocks=(9,),
                    written_blocks=(9,),
                ),
            ),
        )
    )
    assert res_rec.passed is False
    assert any("concurrently read as recurrent state" in v for v in res_rec.violations)


def test_regression_shadow_decisions_isolate_regimes_and_enforce_fast_path_budget() -> None:
    env = _sample_env()

    # 1. Unrelated regimes MUST NOT combine drift confirmations
    cross_regime_windows = (
        ShadowWindowObservation(
            window_id="w1",
            regime_id="regime_A",
            dominant_op="lm_head",
            drift_score=0.50,
            approved_policy_id="pol-A",
            success_probability=0.9,
            savings_gpu_s_per_s=0.2,
            remaining_applicable_s=3600.0,
            switch_cost_gpu_s=50.0,
        ),
        ShadowWindowObservation(
            window_id="w2",
            regime_id="regime_B",
            dominant_op="lm_head",
            drift_score=0.50,
            approved_policy_id="pol-B",
            success_probability=0.9,
            savings_gpu_s_per_s=0.2,
            remaining_applicable_s=3600.0,
            switch_cost_gpu_s=50.0,
        ),
    )
    rep_cross = evaluate_shadow_dispatch_decisions(
        env,
        cross_regime_windows,
        ShadowDecisionConfig(consecutive_windows_required=2, available_gpu_budget_s=1000.0),
    )
    assert all(d.action == "continue_observe" for d in rep_cross.decisions)

    # 2. Fast-path approved replay costing 50 GPU-s with 0 available budget MUST defer_budget_exhausted
    same_regime_zero_budget = (
        ShadowWindowObservation(
            window_id="w1",
            regime_id="regime_A",
            dominant_op="lm_head",
            drift_score=0.50,
        ),
        ShadowWindowObservation(
            window_id="w2",
            regime_id="regime_A",
            dominant_op="lm_head",
            drift_score=0.50,
            approved_policy_id="pol-A",
            success_probability=0.95,
            savings_gpu_s_per_s=0.2,
            remaining_applicable_s=3600.0,
            switch_cost_gpu_s=50.0,
        ),
    )
    rep_zero = evaluate_shadow_dispatch_decisions(
        env,
        same_regime_zero_budget,
        ShadowDecisionConfig(consecutive_windows_required=2, available_gpu_budget_s=0.0),
    )
    assert rep_zero.decisions[1].action == "defer_budget_exhausted"
    assert rep_zero.remaining_budget_gpu_s == 0.0


def test_regression_splitk_alias_cannot_bypass_hc_workspace_check() -> None:
    env = _sample_env()
    # Non-canonical alias `splitk=16` with workspace spec declaring `split_k=8` MUST be rejected
    alias_bypass = CandidateExperimentRecord(
        candidate_id="hc_splitk_alias_bypass",
        op_name="hc_down_silu",
        candidate_kind="parameter_search",
        source_origin="hc_search",
        backend="triton_hc_splitk",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(260, 8192),
        m_min=17,
        m_max=17,
        verified_m_values=(17,),
        baseline_median_us=46.0,
        candidate_median_us=38.0,
        lower_bound_speedup=1.15,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=30.0,
        config_params={"splitk": 16, "down_n": 260},
        hc_workspace_spec=HCSplitKWorkspaceSpec(rows=17, down_n=260, split_k=8, scratch_bf16_per_row=8192),
    )
    rep1 = replay_candidate_ranking(env, [alias_bypass], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep1.selected_candidate_ids == ()
    reasons1 = rep1.ranked_candidates[0].rejection_reasons
    assert any("hc_workspace_noncanonical_split_k_alias" in r for r in reasons1)
    assert any("hc_workspace_split_k_mismatch" in r for r in reasons1)

    # Conflicting canonical + alias keys (`split_k=8`, `splitk=16`) MUST also be rejected
    conflicting = alias_bypass.model_copy(
        update={
            "candidate_id": "hc_splitk_conflict",
            "config_params": {"split_k": 8, "splitk": 16, "downN": 260},
        }
    )
    rep2 = replay_candidate_ranking(env, [conflicting], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep2.selected_candidate_ids == ()
    reasons2 = rep2.ranked_candidates[0].rejection_reasons
    assert any("hc_workspace_noncanonical_split_k_alias" in r for r in reasons2)
    assert any("hc_workspace_noncanonical_down_n_alias" in r for r in reasons2)


def test_regression_unmeasured_candidate_forbids_fabricated_metrics_or_verification() -> None:
    env = _sample_env()
    base_kwargs = dict(
        candidate_id="hc_unmeasured_overflow",
        op_name="hc_down_silu",
        candidate_kind="parameter_search",
        source_origin="hc_search",
        backend="triton_hc_splitk16",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(260, 8192),
        m_min=17,
        m_max=17,
        verified_m_values=(17,),
        experiment_cost_gpu_s=1.0,
        config_params={"split_k": 16, "down_n": 260},
        hc_workspace_spec=HCSplitKWorkspaceSpec(rows=17, down_n=260, split_k=16, scratch_bf16_per_row=8192),
        measured=False,
        baseline_median_us=None,
        candidate_median_us=None,
        lower_bound_speedup=None,
        correctness_passed=False,
        cuda_graph_verified=False,
        status="rejected",
        failure_reason="Pre-launch workspace overflow",
    )
    # Fabricated candidate_median_us / speedup / correctness / graph flags must raise [Evolith-Replay-04]
    for bad_override in (
        {"candidate_median_us": 40.0},
        {"lower_bound_speedup": 1.1},
        {"correctness_passed": True},
        {"cuda_graph_verified": True},
        {"extra_alloc_bytes": 0},
        {"status": "candidate"},
    ):
        with pytest.raises(ValueError, match="Evolith-Replay-04"):
            CandidateExperimentRecord(**{**base_kwargs, **bad_override})

    # Honest unmeasured record is accepted by schema and cleanly ranked as rejected without fabricated speedup
    valid_unmeasured = CandidateExperimentRecord(**base_kwargs)
    rep = replay_candidate_ranking(env, [valid_unmeasured], approved_baseline_by_op={"hc_down_silu": "evokernels_hc_splitk8"})
    assert rep.selected_candidate_ids == ()
    assert rep.rejected_candidate_ids == ("hc_unmeasured_overflow",)
    entry = rep.ranked_candidates[0]
    assert entry.measured is False
    assert entry.measured_speedup is None
    assert entry.lower_bound_speedup is None
    assert "unmeasured_prelaunch_rejected" in entry.rejection_reasons


def test_regression_cliff_detector_suppresses_unprofiled_kernel_switch_while_keeping_cliff() -> None:
    sweep = CliffSweepInput(
        context=_synthetic_ctx(),
        observations=(
            ShapeObservation(
                m=16,
                durations_us=(718.0, 720.0, 721.0, 719.0, 720.0),
                backend="torch_matmul",
                library="cublas",
                kernel_symbol="cutlass_80_wmma_bf16_16x16",
                dram_throughput_gbps=1450.0,
            ),
            ShapeObservation(
                m=17,
                durations_us=(2005.0, 2010.0, 2015.0, 2008.0, 2012.0),
                backend="torch_matmul",
                library="cublas",
                kernel_symbol="unprofiled",
                dram_throughput_gbps=520.0,
            ),
            ShapeObservation(
                m=18,
                durations_us=(2045.0, 2050.0, 2055.0, 2048.0, 2052.0),
                backend="torch_matmul",
                library="cublas",
                kernel_symbol="unknown",
                dram_throughput_gbps=515.0,
            ),
        ),
    )
    rep = detect_performance_cliffs(sweep)
    # Independently measured latency cliff at 16->17 is STILL detected
    assert rep.cliffs_found is True
    assert len(rep.confirmed_cliffs) == 1
    cl = rep.confirmed_cliffs[0]
    assert cl.m_prev == 16 and cl.m_next == 17
    assert any(t.startswith("dram_throughput_drop:") for t in cl.triggers)
    # Zero unsupported `kernel_switch` triggers involving `unprofiled` or `unknown`
    for tr in rep.transitions:
        assert not any(t.startswith("kernel_switch:") for t in tr.triggers)


def test_regression_missing_verification_evidence_fails_closed() -> None:
    env = _sample_env()
    # Deleting correctness_passed, cuda_graph_verified, and extra_alloc_bytes MUST NOT default to passing
    incomplete = CandidateExperimentRecord.model_validate(
        {
            "candidate_id": "missing_evidence_cand",
            "op_name": "attn_out_proj",
            "candidate_kind": "backend_selection",
            "source_origin": "sweep",
            "backend": "evokernels_skinny_linear",
            "hardware_name": "NVIDIA GeForce RTX 5090",
            "gpu_arch": "sm120",
            "precision": "bf16",
            "tp_size": 1,
            "weight_shape": [2048, 4096],
            "m_min": 8,
            "m_max": 8,
            "verified_m_values": [8],
            "baseline_median_us": 40.0,
            "candidate_median_us": 24.0,
            "lower_bound_speedup": 1.5,
            "experiment_cost_gpu_s": 40.0,
        }
    )
    policy, rep = generate_shape_dispatch_policy(
        policy_id="missing-evidence-test",
        environment=env,
        candidates=[incomplete],
        approved_baseline_by_op={"attn_out_proj": "torch_matmul"},
    )
    assert policy.rules == ()
    assert rep.selected_candidate_ids == ()
    reasons = rep.ranked_candidates[0].rejection_reasons
    assert "correctness_evidence_missing" in reasons
    assert "cuda_graph_evidence_missing" in reasons
    assert "alloc_evidence_missing" in reasons


def test_regression_contradictory_speedup_and_regression_rejected() -> None:
    env = _sample_env()
    # Measured regression (20 / 27 = 0.7407x) claiming lower_bound_speedup=1.4015 MUST fail closed
    contradictory = CandidateExperimentRecord(
        candidate_id="contradictory_regression",
        op_name="attn_out_proj",
        candidate_kind="backend_selection",
        source_origin="tampered_sweep",
        backend="evokernels_skinny_linear",
        hardware_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        precision="bf16",
        tp_size=1,
        weight_shape=(2048, 4096),
        m_min=8,
        m_max=8,
        verified_m_values=(8,),
        baseline_median_us=20.0,
        candidate_median_us=27.0,
        lower_bound_speedup=1.4015,
        correctness_passed=True,
        cuda_graph_verified=True,
        extra_alloc_bytes=0,
        experiment_cost_gpu_s=40.0,
    )
    policy, rep = generate_shape_dispatch_policy(
        policy_id="contradictory-test",
        environment=env,
        candidates=[contradictory],
        approved_baseline_by_op={"attn_out_proj": "torch_matmul"},
    )
    assert policy.rules == ()
    assert rep.selected_candidate_ids == ()
    reasons = rep.ranked_candidates[0].rejection_reasons
    assert any(r.startswith("contradictory_speedup_bound:") for r in reasons)
    assert any(r.startswith("measured_speedup_below_bar:") for r in reasons)


def test_archived_rtx5090_readme_and_knowledge_pack_match_evidence_json() -> None:
    ev_path = REPO_ROOT / "docs/benchmarks/sm120_5090_issue216_20261226/sm120_5090_cliff_and_hc_evidence.json"
    readme_path = REPO_ROOT / "docs/benchmarks/sm120_5090_issue216_20261226/README.md"
    lm_kp_path = REPO_ROOT / "knowledge_packs/upstream/vllm/0.36.0/lm_head_dispatch.json"
    hc_kp_path = REPO_ROOT / "knowledge_packs/upstream/vllm/0.36.0/hc_splitk.json"

    data = json.loads(ev_path.read_text(encoding="utf-8"))
    readme = readme_path.read_text(encoding="utf-8")
    lm_kp = json.loads(lm_kp_path.read_text(encoding="utf-8"))
    hc_kp = json.loads(hc_kp_path.read_text(encoding="utf-8"))

    # 1. Exact replay & policy digests match README
    assert data["offline_replay"]["replay_digest_sha256"] in readme
    assert data["synthesized_diagnostic_policy"]["policy_sha256"] in readme

    # 2. Exact LM Head M=64 timings match README & lm_head_dispatch.json
    lm64 = next(
        r["backends"] for r in data["cold_l2_gemm_sweeps"]["lm_head"]["rows"] if r["m"] == 64
    )
    mm64 = f"{lm64['torch_matmul']['median_us']:.2f}"
    nc64 = f"{lm64['f_linear_zero_bias_nocopy']['median_us']:.2f}"
    assert mm64 in readme and nc64 in readme
    lm_rtx5090_summary = next(
        o["summary"]
        for o in lm_kp["project_outcomes"]
        if o["experiment_id"] == "issue216-rtx5090-lm-head-zero-bias-cuda132"
    )
    assert mm64 in lm_rtx5090_summary and nc64 in lm_rtx5090_summary

    # 3. Exact initial & reconciled cliff transitions for attn_out_proj and gdn_qkvz_proj appear in README
    for cl in data["cold_l2_cliff_reports"]["attn_out_proj"]["confirmed_cliffs"]:
        assert f"M={cl['m_prev']}→{cl['m_next']}" in readme
    for cl in data["reconciled_cliff_reports"]["gdn_qkvz_proj"]["confirmed_cliffs"]:
        assert f"M={cl['m_prev']}→{cl['m_next']}" in readme

    # 4. Exact HC max_abs_diff_vs_fp32 ceiling & count match README & hc_splitk.json (never claim <= 0.001)
    hc_errs = [
        cfg["max_abs_diff_vs_fp32"]
        for vinfo in data["cold_l2_hc_splitk_sweeps"].values()
        for r in vinfo["rows"]
        for cfg in r["configs"].values()
    ]
    hc_max_str = f"{max(hc_errs):.6f}"
    assert hc_max_str in readme
    assert f"{sum(1 for e in hc_errs if e > 0.001)}/{len(hc_errs)}" in readme
    assert "max_abs_diff_vs_fp32 <= 0.001" not in readme
    hc_rtx5090_summary = next(
        o["summary"]
        for o in hc_kp["project_outcomes"]
        if o["experiment_id"] == "issue216-rtx5090-hc-splitk-boundaries"
    )
    assert hc_max_str in hc_rtx5090_summary


def test_replay_requires_independent_explicit_evidence() -> None:
    sample = CUDAGraphReplaySample(
        replay_index=0, output_digest="digest", max_abs_diff_vs_first=0.0,
        inputs_unchanged=True, alloc_delta_bytes=0, execution_counter_delta=1,
    )
    for field in ("max_abs_diff_vs_first", "inputs_unchanged", "alloc_delta_bytes",
                  "execution_counter_delta"):
        with pytest.raises(ValueError, match=field):
            CUDAGraphReplaySample.model_validate(sample.model_dump(exclude={field}))
    duplicate = CUDAGraphReplaySpec(replays=(sample, sample))
    assert not check_cuda_graph_replay_consistency(duplicate).passed


def _archive_bundle() -> ShapeDispatchBundleInput:
    path = next((REPO_ROOT / "docs/benchmarks").glob("sm120_5090_issue216_*/*.json"))
    data = json.loads(path.read_text())
    bundle = ShapeDispatchBundleInput.model_validate(data["offline_replay_inputs"])
    for cand in bundle.candidates:
        if cand.status != "candidate":
            continue
        rows = data["targeted_neighbor_remeasurements"][cand.op_name]["rows"]
        measured = {row["m"]: row["backends"] for row in rows}
        incumbent = bundle.approved_baseline_by_op[cand.op_name]
        for timing in cand.timings:
            assert list(timing.baseline_us) == measured[timing.m][incumbent]["durations_us"]
            assert list(timing.candidate_us) == measured[timing.m][cand.backend]["durations_us"]
    return bundle


def test_per_shape_ranking_and_missing_measurements() -> None:
    bundle = _archive_bundle()
    env = bundle.environment
    cand = bundle.candidates[0]
    baselines = bundle.approved_baseline_by_op
    replay = replay_candidate_ranking(env, [cand], approved_baseline_by_op=baselines)
    assert replay.ranked_candidates[0].weighted_saved_us == pytest.approx(4.8288)
    for change in (
        {"verified_m_values": (2, 8, 9, 10, 11, 12, 13)},
        {"timings": ()},
        {"timings": (cand.timings[0],) + cand.timings[:-1]},
        {"lower_bound_speedup": 1.03},
        {"timings": cand.timings[:-1] + (ShapeTiming(
            m=13, baseline_us=(103, 103), candidate_us=(100, 100)
        ),)},
    ):
        altered = cand.model_copy(update=change)
        digest = altered.measurement_digest(env, baselines[cand.op_name])
        altered = altered.model_copy(update={"measurement_sha256": digest})
        policy, report = generate_shape_dispatch_policy(
            policy_id="negative", environment=env, candidates=[altered],
            approved_baseline_by_op=baselines,
        )
        assert not policy.rules and not report.selected_candidate_ids
    for threshold in (0.8, 1.0, 1.029, float("nan")):
        with pytest.raises(ValueError):
            replay_candidate_ranking(env, [cand], approved_baseline_by_op=baselines,
                                     min_lower_bound_speedup=threshold)
        with pytest.raises(ValueError):
            ShapeDispatchBundleInput.model_validate(
                {**bundle.model_dump(), "min_lower_bound_speedup": threshold}
            )


def test_replay_and_resolution_pin_execution_environment_and_incumbent() -> None:
    bundle = _archive_bundle()
    env = bundle.environment
    cand = bundle.candidates[0]
    baselines = bundle.approved_baseline_by_op
    policy, _ = generate_shape_dispatch_policy(
        policy_id="pin", environment=env, candidates=[cand], approved_baseline_by_op=baselines
    )
    assert len(policy.rules) == 1
    for change in (
        {"engine_commit": "abcdef0"},
        {"evokernels_wheel_sha256": "a" * 64},
        {"driver_version": "new"},
        {"library_versions": {"cuda": "other"}},
        {"model_id": "changed"},
        {},
    ):
        runtime = env.model_copy(update=change)
        incumbent = baselines[cand.op_name] if change else "new_baseline"
        result = replay_candidate_ranking(
            runtime, [cand], approved_baseline_by_op={cand.op_name: incumbent}
        )
        assert "measurement_provenance_mismatch" in result.ranked_candidates[0].rejection_reasons
        resolution = resolve_shape_dispatch(
            policy, environment=runtime, incumbent=incumbent,
            op_name=cand.op_name, weight_shape=cand.weight_shape, m=8,
        )
        assert resolution.fallback and resolution.selected_backend == incumbent
    changed = cand.model_copy(update={"backend": "other"})
    result = replay_candidate_ranking(env, [changed], approved_baseline_by_op=baselines)
    assert not result.selected_candidate_ids

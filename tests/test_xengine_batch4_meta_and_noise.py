from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.xengine.gates import (
    StockNoiseFloorReport,
    TierMetric,
    compute_three_factor_ceiling,
    evaluate_candidate,
    evaluate_stock_noise_floor,
)
from evolith.xengine.meta_eval import (
    MetaEvalTrialReceipt,
    build_ablation_task_variant,
    evaluate_harness_ablation,
)
from evolith.xengine.task import XEngineRSITask


def _tier_rows(label: str, values: list[float]) -> list[TierMetric]:
    return [
        TierMetric(
            label=label,
            repeat=idx,
            output_throughput_tok_s=v,
            median_ttft_ms=100.0,
            mean_tpot_ms=10.0,
            p99_itl_ms=20.0,
        )
        for idx, v in enumerate(values)
    ]


def test_stock_noise_floor_passes_stable_aa_and_rejects_drifted_or_noisy_host() -> None:
    stable_a = {"in512_c16": _tier_rows("in512_c16", [1000.0, 1002.0, 999.0])}
    stable_b = {"in512_c16": _tier_rows("in512_c16", [1004.0, 1001.0, 1003.0])}
    ok = evaluate_stock_noise_floor(stable_a, stable_b, max_abs_drift_ratio=0.015)
    assert ok.passed is True
    assert ok.max_abs_drift_ratio < 0.01

    drifted_b = {"in512_c16": _tier_rows("in512_c16", [1040.0, 1038.0, 1042.0])}
    bad_drift = evaluate_stock_noise_floor(stable_a, drifted_b, max_abs_drift_ratio=0.015)
    assert bad_drift.passed is False
    assert any("[Evolith-Noise-01]" in r for r in bad_drift.reasons)

    jitter_b = {"in512_c16": _tier_rows("in512_c16", [800.0, 1000.0, 1200.0])}
    bad_cv = evaluate_stock_noise_floor(stable_a, jitter_b, max_tier_cv=0.05)
    assert bad_cv.passed is False
    assert any("[Evolith-Noise-02]" in r for r in bad_cv.reasons)


def test_three_factor_physical_ceiling_identifies_dominant_factor_and_wall() -> None:
    mem_bound = compute_three_factor_ceiling(
        observed_step_us=1000.0,
        compute_floor_us=400.0,
        memory_floor_us=700.0,
        comm_floor_us=250.0,
    )
    assert mem_bound.dominant_factor == "memory"
    assert mem_bound.physical_floor_us == 700.0
    assert mem_bound.overhead_us == 300.0
    assert mem_bound.remaining_headroom_pct == pytest.approx(0.30)
    assert mem_bound.physical_wall_reached is False

    walled = compute_three_factor_ceiling(
        observed_step_us=1000.0,
        compute_floor_us=980.0,
        memory_floor_us=500.0,
        comm_floor_us=100.0,
    )
    assert walled.dominant_factor == "compute"
    assert walled.physical_wall_reached is True


def test_meta_eval_ablation_task_variants_and_strict_comparability(tmp_path: Path) -> None:
    base = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "repo",
    )
    arm_a = build_ablation_task_variant(base, "A_bare")
    arm_b = build_ablation_task_variant(base, "B_failure_memory")
    arm_c = build_ablation_task_variant(base, "C_knowledge_packs")
    arm_d = build_ablation_task_variant(base, "D_full_adaptive")
    assert arm_a.enable_second_order_distillation is False
    assert arm_a.premise_strike_limit == 99
    assert arm_b.premise_strike_limit == base.premise_strike_limit
    assert arm_c.enable_second_order_distillation is True and arm_c.enable_tree_search is False
    assert arm_d.enable_second_order_distillation is True
    assert arm_d.enable_tree_search is True
    assert arm_d.campaign == "auto"

    # Valid equal-budget paired unseen trials showing monotonic A < B < C < D (only accepted gains count).
    trials = []
    for seed, (ga, gb, gc, gd) in enumerate(
        [(0.00, 0.031, 0.042, 0.058), (0.005, 0.033, 0.045, 0.062), (0.002, 0.030, 0.040, 0.055)]
    ):
        for arm, gain in (
            ("A_bare", ga),
            ("B_failure_memory", gb),
            ("C_knowledge_packs", gc),
            ("D_full_adaptive", gd),
        ):
            trials.append(
                MetaEvalTrialReceipt(
                    task_id="unseen-qwen4-longctx",
                    arm=arm,
                    seed=seed,
                    base_model="kimi-k2",
                    source_sha="a829a4e",
                    hardware_profile="sm120-8x6000d-tp8",
                    budget_gpu_hours=8.0,
                    used_gpu_hours=7.5,
                    net_geomean_gain=gain,
                    accepted=(gain >= 0.03),
                    unseen_task=True,
                )
            )
    rep = evaluate_harness_ablation(trials, unseen_only=True)
    assert rep.verdict == "PROVEN_HARNESS_GAIN"
    assert rep.paired_task_seeds == 3
    assert rep.d_minus_a_mean_gain is not None and rep.d_minus_a_mean_gain > 0.04
    assert rep.d_minus_a_lcb_2se is not None and rep.d_minus_a_lcb_2se > 0.0
    assert rep.b_minus_a_mean_gain is not None and rep.b_minus_a_mean_gain > 0.0
    assert rep.c_minus_b_mean_gain is not None and rep.c_minus_b_mean_gain > 0.0
    assert rep.d_minus_c_mean_gain is not None and rep.d_minus_c_mean_gain > 0.0

    # Swapping base_model on arm D must fail comparability (cannot claim RSI from stronger model).
    invalid_trials = [
        MetaEvalTrialReceipt(
            task_id="unseen-1",
            arm="A_bare",
            seed=0,
            base_model="model-v1",
            source_sha="a829a4e",
            hardware_profile="sm120-8x6000d-tp8",
            budget_gpu_hours=8.0,
            used_gpu_hours=7.0,
            net_geomean_gain=0.01,
        ),
        MetaEvalTrialReceipt(
            task_id="unseen-1",
            arm="D_full_adaptive",
            seed=0,
            base_model="model-v2",
            source_sha="a829a4e",
            hardware_profile="sm120-8x6000d-tp8",
            budget_gpu_hours=8.0,
            used_gpu_hours=7.0,
            net_geomean_gain=0.08,
            accepted=True,
        ),
    ]
    bad_rep = evaluate_harness_ablation(invalid_trials)
    assert bad_rep.verdict == "INVALID_COMPARISON"
    assert any("Incomparable arms" in err for err in bad_rep.comparability_errors)

    # Manual interventions must also invalidate autonomous RSI claims.
    manual_trials = [
        invalid_trials[0],
        invalid_trials[1].model_copy(update={"base_model": "model-v1", "manual_interventions": 1}),
    ]
    manual_rep = evaluate_harness_ablation(manual_trials, require_zero_manual=True)
    assert manual_rep.verdict == "INVALID_COMPARISON"
    assert any("manual intervention" in err for err in manual_rep.comparability_errors)


def test_negative_controls_for_all_5_pr184_findings(tmp_path: Path) -> None:
    # 1. P1: Rejected trials MUST count as 0.0 verified gain (cannot yield PROVEN_HARNESS_GAIN).
    rejected_trials = []
    for seed in (0, 1, 2):
        rejected_trials.append(
            MetaEvalTrialReceipt(
                task_id="unseen-t",
                arm="A_bare",
                seed=seed,
                base_model="m1",
                source_sha="a829a4e",
                hardware_profile="sm120",
                budget_gpu_hours=8.0,
                used_gpu_hours=8.0,
                net_geomean_gain=0.0,
                accepted=False,
            )
        )
        rejected_trials.append(
            MetaEvalTrialReceipt(
                task_id="unseen-t",
                arm="D_full_adaptive",
                seed=seed,
                base_model="m1",
                source_sha="a829a4e",
                hardware_profile="sm120",
                budget_gpu_hours=8.0,
                used_gpu_hours=8.0,
                net_geomean_gain=0.10,
                accepted=False,
            )
        )
    rej_rep = evaluate_harness_ablation(rejected_trials)
    assert rej_rep.verdict == "NO_SIGNIFICANT_GAIN"
    assert rej_rep.d_minus_a_mean_gain == 0.0
    assert rej_rep.arm_summaries["D_full_adaptive"].mean_net_gain == 0.0

    # 2. P1: Ablation arms MUST have physically isolated state_dir & distinct memory/pack flags.
    base = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "repo")
    va = build_ablation_task_variant(base, "A_bare", task_id="t1", seed=0)
    vb = build_ablation_task_variant(base, "B_failure_memory", task_id="t1", seed=0)
    vc = build_ablation_task_variant(base, "C_knowledge_packs", task_id="t1", seed=0)
    vd = build_ablation_task_variant(base, "D_full_adaptive", task_id="t1", seed=0)
    assert len({va.state_dir, vb.state_dir, vc.state_dir, vd.state_dir}) == 4
    assert va.enable_lineage_memory is False and va.enable_knowledge_packs is False
    assert vb.enable_lineage_memory is True and vb.enable_knowledge_packs is False
    assert vc.enable_lineage_memory is True and vc.enable_knowledge_packs is True

    # 3. P1: Stock noise floor gate fails closed on unmatched tiers, zero throughput, or <2 samples.
    unmatched_a = {
        "in512_c16": _tier_rows("in512_c16", [1000.0, 1001.0]),
        "in512_c128": _tier_rows("in512_c128", [1000.0, 1001.0]),
    }
    unmatched_b = {"in512_c16": _tier_rows("in512_c16", [1000.0, 1001.0])}
    assert evaluate_stock_noise_floor(unmatched_a, unmatched_b).passed is False

    zero_sample_b = {"in512_c16": _tier_rows("in512_c16", [0.0, 1000.0])}
    assert evaluate_stock_noise_floor(unmatched_b, zero_sample_b).passed is False

    single_a = {"in512_c16": _tier_rows("in512_c16", [1000.0])}
    single_b = {"in512_c16": _tier_rows("in512_c16", [1000.0])}
    assert evaluate_stock_noise_floor(single_a, single_b).passed is False

    # 4. P1: evaluate_candidate integrates stock_noise_floor and rejects unstable hosts.
    parity = tmp_path / "parity.json"
    parity.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    eval_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "repo",
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
    )
    failed_noise = evaluate_stock_noise_floor(unmatched_a, unmatched_b)
    dec = evaluate_candidate(
        {"in512_c128": _tier_rows("in512_c128", [1000.0, 1000.0, 1000.0, 1000.0])},
        {"in512_c128": _tier_rows("in512_c128", [1100.0, 1100.0, 1100.0, 1100.0])},
        parity,
        eval_task,
        stock_noise_floor=failed_noise,
    )
    assert dec.accepted is False
    assert any("[Evolith-Noise-01]" in r for r in dec.reasons)

    # 5. P2: 4% budget overrun (104% of budget) MUST be rejected as INVALID_COMPARISON.
    overrun_trials = [
        MetaEvalTrialReceipt(
            task_id="unseen-t",
            arm="A_bare",
            seed=0,
            base_model="m1",
            source_sha="a829a4e",
            hardware_profile="sm120",
            budget_gpu_hours=10.0,
            used_gpu_hours=10.0,
            net_geomean_gain=0.0,
            accepted=False,
        ),
        MetaEvalTrialReceipt(
            task_id="unseen-t",
            arm="D_full_adaptive",
            seed=0,
            base_model="m1",
            source_sha="a829a4e",
            hardware_profile="sm120",
            budget_gpu_hours=10.0,
            used_gpu_hours=10.4,
            net_geomean_gain=0.08,
            accepted=True,
        ),
    ]
    overrun_rep = evaluate_harness_ablation(overrun_trials)
    assert overrun_rep.verdict == "INVALID_COMPARISON"
    assert any("exceeded equal-budget cap" in e for e in overrun_rep.comparability_errors)


def test_second_round_p1_negative_controls_noise_bypasses_and_bare_arm(tmp_path: Path) -> None:
    parity = tmp_path / "parity.json"
    parity.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    eval_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "repo",
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
    )
    base_metrics = {"in512_c128": _tier_rows("in512_c128", [1000.0, 1000.0, 1000.0, 1000.0])}
    cand_metrics = {"in512_c128": _tier_rows("in512_c128", [1100.0, 1100.0, 1100.0, 1100.0])}

    # 1a. passed=False with empty reasons MUST still reject candidate.
    empty_reason_fail = StockNoiseFloorReport(
        passed=False,
        shared_tiers=("in512_c128",),
        max_abs_drift_ratio=0.05,
        geomean_drift_ratio=0.05,
        max_observed_cv=0.02,
        per_tier_drift={"in512_c128": 0.05},
        reasons=(),
    )
    dec_empty = evaluate_candidate(
        base_metrics, cand_metrics, parity, eval_task, stock_noise_floor=empty_reason_fail
    )
    assert dec_empty.accepted is False
    assert any("[Evolith-Noise-01]" in r for r in dec_empty.reasons)

    # 1b. Calibrated tier unrelated to verify_tiers MUST reject candidate.
    wrong_tier_noise = StockNoiseFloorReport(
        passed=True,
        shared_tiers=("in512_c16",),
        max_abs_drift_ratio=0.002,
        geomean_drift_ratio=0.002,
        max_observed_cv=0.001,
        per_tier_drift={"in512_c16": 0.002},
        reasons=(),
    )
    dec_wrong_tier = evaluate_candidate(
        base_metrics, cand_metrics, parity, eval_task, stock_noise_floor=wrong_tier_noise
    )
    assert dec_wrong_tier.accepted is False
    assert any("[Evolith-Noise-04]" in r for r in dec_wrong_tier.reasons)

    # 1c. Duplicate repeat IDs MUST fail noise floor calibration.
    dup_a = {
        "in512_c128": [
            TierMetric(
                label="in512_c128",
                repeat=0,
                output_throughput_tok_s=1000.0,
                median_ttft_ms=100.0,
                mean_tpot_ms=10.0,
                p99_itl_ms=20.0,
            ),
            TierMetric(
                label="in512_c128",
                repeat=0,
                output_throughput_tok_s=1001.0,
                median_ttft_ms=100.0,
                mean_tpot_ms=10.0,
                p99_itl_ms=20.0,
            ),
        ]
    }
    dup_b = {
        "in512_c128": [
            TierMetric(
                label="in512_c128",
                repeat=0,
                output_throughput_tok_s=1000.0,
                median_ttft_ms=100.0,
                mean_tpot_ms=10.0,
                p99_itl_ms=20.0,
            ),
            TierMetric(
                label="in512_c128",
                repeat=1,
                output_throughput_tok_s=1001.0,
                median_ttft_ms=100.0,
                mean_tpot_ms=10.0,
                p99_itl_ms=20.0,
            ),
        ]
    }
    dup_rep = evaluate_stock_noise_floor(dup_a, dup_b)
    assert dup_rep.passed is False
    assert any("duplicate repeat IDs" in r for r in dup_rep.reasons)

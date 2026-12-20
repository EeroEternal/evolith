from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gates import (
    StockNoiseFloorReport,
    TierMetric,
    compute_three_factor_ceiling,
    evaluate_candidate,
    evaluate_stock_noise_floor,
)
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.profiling import (
    attach_step_ceiling_model,
    build_step_phase_map,
)
from evolith.xengine.meta_eval import (
    MetaEvalTrialReceipt,
    build_ablation_task_variant,
    evaluate_harness_ablation,
)
from evolith.xengine.task import CandidateStatus, XEngineRSITask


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


def test_loop_emits_physical_ceiling_from_roofline_workloads_and_collectives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    rel_path = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    (repo / rel_path).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel_path).write_text("VALUE = 1\n", encoding="utf-8")

    # Provide a measured step_phase_map.json + step_roofline_workloads.json with `collectives` & `moe_gemm`.
    bench_dir = repo / "docs" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "step_phase_map.json").write_text(
        json.dumps(
            {
                "total_step_ms": 5.0,
                "phases": [
                    {"phase_id": "moe_gemm", "duration_ms": 3.0},
                    {"phase_id": "collectives", "duration_ms": 1.2},
                    {"phase_id": "mla_attention", "duration_ms": 0.8},
                ],
            }
        ),
        encoding="utf-8",
    )
    (bench_dir / "step_roofline_workloads.json").write_text(
        json.dumps(
            {
                "phases": [
                    {"phase_id": "moe_gemm", "bytes_moved": 4.0e8, "flops": 2.0e11},
                    {"phase_id": "collectives", "bytes_moved": 2.0e8, "flops": 0.0},
                    {"phase_id": "mla_attention", "bytes_moved": 3.0e8, "flops": 2.0e10},
                ]
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()

    class _StubProposer:
        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            (candidate_dir / rel_path).write_text("VALUE = 2\n", encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Optimize MoE", '
                '"niche_key": "(plane=l1_kernel,focus=moe)", '
                '"patch_summary": "VALUE 1->2"}\n'
            )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        baseline_sha=sha,
        allowed_roots=(rel_path,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=1,
        propose_only=True,
        enable_tree_search=False,
    )
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(task, archive=archive, proposer=_StubProposer())
        loop.run()
        rows = archive.list_candidates()
        assert len(rows) == 1
        ev_dir = Path(str(rows[0]["evidence_dir"]))
        ceiling_path = ev_dir / "physical-ceiling.json"
        assert ceiling_path.is_file()
        ceiling = json.loads(ceiling_path.read_text(encoding="utf-8"))
        assert ceiling["observed_step_us"] == pytest.approx(5000.0)
        assert ceiling["compute_floor_us"] > 0.0
        assert ceiling["memory_floor_us"] > 0.0
        assert ceiling["comm_floor_us"] > 0.0
        assert ceiling["physical_floor_us"] < ceiling["observed_step_us"]
        assert ceiling["coverage_sufficient"] is True

    # Missing workload coverage must mark coverage_sufficient=False and never claim physical_wall_reached.
    low_cov = compute_three_factor_ceiling(
        observed_step_us=1000.0,
        compute_floor_us=990.0,
        memory_floor_us=100.0,
        modeled_kernel_coverage=0.0,
    )
    assert low_cov.coverage_sufficient is False
    assert low_cov.physical_wall_reached is False


def test_dimensionless_multi_regime_profile_does_not_attach_ceiling_model(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    # Multi-regime profile with dimensionless cost_share only (no measured step wall time).
    (cache_dir / "multi-regime-profile.json").write_text(
        json.dumps(
            {
                "regimes": [{"regime_id": "short_batch", "weight": 1.0}],
                "entries": [
                    {"regime_id": "short_batch", "operator_name": "moe_gemm", "cost_share": 0.65},
                    {"regime_id": "short_batch", "operator_name": "allreduce", "cost_share": 0.35},
                ],
            }
        ),
        encoding="utf-8",
    )
    pm = build_step_phase_map(tmp_path, baseline_cache_dir=cache_dir)
    assert pm is not None
    assert pm.source == "multi_regime_profile"
    assert pm.ceiling_model is None


def test_attach_step_ceiling_model_recomputes_when_observed_tau_changes(tmp_path: Path) -> None:
    bench_dir = tmp_path / "docs" / "benchmarks"
    bench_dir.mkdir(parents=True)
    (bench_dir / "step_phase_map.json").write_text(
        json.dumps(
            {
                "total_step_ms": 5.0,
                "phases": [
                    {"phase_id": "moe_gemm", "duration_ms": 3.0},
                    {"phase_id": "mla_attention", "duration_ms": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    (bench_dir / "step_roofline_workloads.json").write_text(
        json.dumps(
            {
                "target_tau": 3.0,
                "phases": [
                    {"phase_id": "moe_gemm", "bytes_moved": 4.0e8, "flops": 2.0e11},
                    {"phase_id": "mla_attention", "bytes_moved": 3.0e8, "flops": 2.0e10},
                ],
            }
        ),
        encoding="utf-8",
    )
    # First build caches observed_tau=1.0 (algorithm_factor=3.0).
    pm_initial = build_step_phase_map(tmp_path, hardware_arch="sm120")
    assert pm_initial is not None and pm_initial.ceiling_model is not None
    assert pm_initial.ceiling_model.algorithm_factor == pytest.approx(3.0)

    # Updating with measured observed_tau=2.50 MUST recompute algorithm_factor=3.0/2.5=1.20.
    pm_updated = attach_step_ceiling_model(
        pm_initial, tmp_path, hardware_arch="sm120", observed_tau=2.50
    )
    assert pm_updated.ceiling_model is not None
    assert pm_updated.ceiling_model.observed_tau == pytest.approx(2.50)
    assert pm_updated.ceiling_model.algorithm_factor == pytest.approx(1.20)


def test_persisted_phase_map_uses_measured_tau_and_a_bare_blocks_historical_candidate_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    rel_path = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    (repo / rel_path).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel_path).write_text("VALUE = 1\n", encoding="utf-8")

    bench_dir = repo / "docs" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "step_phase_map.json").write_text(
        json.dumps(
            {
                "total_step_ms": 5.0,
                "phases": [
                    {"phase_id": "moe_gemm", "duration_ms": 3.0},
                    {"phase_id": "mla_attention", "duration_ms": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    (bench_dir / "step_roofline_workloads.json").write_text(
        json.dumps(
            {
                "target_tau": 3.0,
                "phases": [
                    {"phase_id": "moe_gemm", "bytes_moved": 4.0e8, "flops": 2.0e11},
                    {"phase_id": "mla_attention", "bytes_moved": 3.0e8, "flops": 2.0e10},
                ],
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()

    # 1. P2 check: build_step_phase_map with baseline_screen_metrics (tau=2.50) persists tau=2.50 / 1.20x immediately.
    base_screen = tmp_path / "base-screen.json"
    base_screen.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c16",
                        "repeat": 0,
                        "output_throughput_tok_s": 1000.0,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                        "mean_acceptance_length": 2.50,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pm_calibrated = build_step_phase_map(
        repo, baseline_screen_metrics=base_screen, hardware_arch="sm120"
    )
    assert pm_calibrated is not None and pm_calibrated.ceiling_model is not None
    assert pm_calibrated.ceiling_model.observed_tau == pytest.approx(2.50)
    assert pm_calibrated.ceiling_model.algorithm_factor == pytest.approx(1.20)

    # 2. P1 check: A_bare (enable_lineage_memory=False) must NOT leak historical candidate_screen_metrics
    #    (e.g. tau=2.7 stagnation advice) into the prompt.
    base_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        baseline_sha=sha,
        allowed_roots=(rel_path,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=1,
        propose_only=True,
    )
    bare_task = build_ablation_task_variant(base_task, "A_bare", task_id="tau-leak", seed=0)
    bare_task.baseline_cache_dir.mkdir(parents=True, exist_ok=True)
    (bare_task.baseline_cache_dir / "base-screen.json").write_text(
        base_screen.read_text(encoding="utf-8"), encoding="utf-8"
    )
    hist_ev = bare_task.state_dir / "evidence" / "g0001-hist"
    hist_ev.mkdir(parents=True, exist_ok=True)
    (hist_ev / "screen-metrics.json").write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c16",
                        "repeat": 0,
                        "output_throughput_tok_s": 990.0,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                        "mean_acceptance_length": 2.70,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    seen_prompts: list[str] = []

    class _CaptureProposer:
        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            seen_prompts.append(prompt)
            (candidate_dir / rel_path).write_text("VALUE = 2\n", encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Bare test", '
                '"niche_key": "(plane=l1_kernel,focus=bare)", '
                '"patch_summary": "VALUE 1->2"}\n'
            )

    with XEngineArchive(bare_task.state_dir / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0001-hist",
            1,
            None,
            b"diff --git a/a b/a\n",
            "histsha",
            evidence_dir=str(hist_ev),
            upstream_sha=sha,
        )
        archive.finish_candidate("g0001-hist", CandidateStatus.SCREEN_REJECTED, str(hist_ev), "miss")
        loop = XEngineRSILoop(bare_task, archive=archive, proposer=_CaptureProposer())
        loop.run()

    assert seen_prompts
    assert "tau=2.70" not in seen_prompts[0]
    assert "high_tau_stalled" not in seen_prompts[0]
    assert "Latest Candidate Screen" not in seen_prompts[0]


def test_multi_baseline_cache_keeps_persisted_phase_map_and_prompt_tau_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    rel_path = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    (repo / rel_path).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel_path).write_text("VALUE = 1\n", encoding="utf-8")

    bench_dir = repo / "docs" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "step_phase_map.json").write_text(
        json.dumps(
            {
                "total_step_ms": 5.0,
                "phases": [
                    {"phase_id": "moe_gemm", "duration_ms": 3.0},
                    {"phase_id": "mla_attention", "duration_ms": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    (bench_dir / "step_roofline_workloads.json").write_text(
        json.dumps(
            {
                "target_tau": 3.0,
                "phases": [
                    {"phase_id": "moe_gemm", "bytes_moved": 4.0e8, "flops": 2.0e11},
                    {"phase_id": "mla_attention", "bytes_moved": 3.0e8, "flops": 2.0e10},
                ],
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        baseline_sha=sha,
        allowed_roots=(rel_path,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=1,
        propose_only=True,
        enable_tree_search=False,
    )
    seen_prompts: list[str] = []

    class _Proposer:
        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            seen_prompts.append(prompt)
            (candidate_dir / rel_path).write_text("VALUE = 2\n", encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Multi-baseline tau test", '
                '"niche_key": "(plane=l1_kernel,focus=tau)", '
                '"patch_summary": "VALUE 1->2"}\n'
            )

    def _screen_payload(tau_val: float) -> str:
        return json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c16",
                        "repeat": 0,
                        "output_throughput_tok_s": 1000.0,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                        "mean_acceptance_length": tau_val,
                    }
                ]
            }
        )

    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(task, archive=archive, proposer=_Proposer())
        # Intercept freeze_source to plant BOTH the exact current baseline cache (tau=2.50)
        # AND a newer-mtime unrelated baseline cache (tau=1.50).
        orig_freeze = loop.workspace.freeze_source

        def _freeze_and_seed(src_dir: Path, out_archive: Path) -> Path:
            res = orig_freeze(src_dir, out_archive)
            if out_archive.name == "baseline.tar.gz":
                bhash = hashlib.sha256(res.read_bytes()).hexdigest()
                task.baseline_cache_dir.mkdir(parents=True, exist_ok=True)
                exact_cache = task.baseline_cache_dir / f"{bhash[:16]}-screen-metrics.json"
                other_cache = task.baseline_cache_dir / "deadbeef12345678-screen-metrics.json"
                exact_cache.write_text(_screen_payload(2.50), encoding="utf-8")
                other_cache.write_text(_screen_payload(1.50), encoding="utf-8")
                os.utime(exact_cache, (1_700_000_000, 1_700_000_000))
                os.utime(other_cache, (1_800_000_000, 1_800_000_000))
            return res

        monkeypatch.setattr(loop.workspace, "freeze_source", _freeze_and_seed)
        loop.run()

        rows = archive.list_candidates()
        assert len(rows) == 1
        ev_dir = Path(str(rows[0]["evidence_dir"]))
        persisted = json.loads((ev_dir / "step-phase-map.json").read_text(encoding="utf-8"))
        assert persisted["ceiling_model"]["observed_tau"] == pytest.approx(2.50)
        assert persisted["ceiling_model"]["algorithm_factor"] == pytest.approx(1.20)
        assert seen_prompts and "1.20" in seen_prompts[0]
        assert "2.00×" not in seen_prompts[0]

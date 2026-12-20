from __future__ import annotations

import json

import pytest

from evolith.xengine.gates import (
    build_gate_contract,
    evaluate_candidate,
    evaluate_stock_noise_floor,
    validate_monotonic_gate_contract,
    verify_gate_contract,
    write_gate_contract,
)
from evolith.xengine.meta_eval import MetaEvalTrialReceipt, evaluate_harness_ablation
from evolith.xengine.task import TierMetric, XEngineRSITask


def _rows(tps):
    return {"verify": [
        TierMetric(
            label="verify", repeat=i, output_throughput_tok_s=tps,
            median_ttft_ms=100, mean_tpot_ms=10, p99_itl_ms=20,
        )
        for i in range(4)
    ]}


def _task(root):
    return XEngineRSITask(
        project_root=root, source_repo=root, screen_tiers="screen", verify_tiers="verify",
        stock_noise_floor_path=root / "calibration.json",
    )


def _evaluate(task, digest):
    parity = task.project_root / "parity.json"
    case = {f"{mode}_match": {"exact_token_match_rate": 1.0}
            for mode in ("single", "batched", "chunked")}
    parity.write_text(json.dumps({
        "triton_recompilations": 0, "cases": [{"name": "prime_squares_table", **case}],
        "all_matched": True, "batched_vs_single_exact_match": True,
        "chunked_vs_unchunked_exact_match": True,
    }))
    return evaluate_candidate(
        _rows(1000), _rows(1050), parity, task, stock_noise_floor_sha256=digest,
    )


def test_noise_gate_binds_snapshot_and_cannot_be_removed(tmp_path):
    task = _task(tmp_path)
    unconfigured = task.model_copy(update={"stock_noise_floor_path": None})
    report = evaluate_stock_noise_floor(_rows(1000), _rows(1002))
    path = task.stock_noise_floor_path
    path.write_text(report.model_dump_json())
    contract, sha = build_gate_contract(task)
    assert write_gate_contract(task, tmp_path) == sha
    assert verify_gate_contract(task, tmp_path, expected_sha256=sha) == sha
    digest = contract["stock_noise_floor_sha256"]
    assert _evaluate(task, digest).accepted
    assert not _evaluate(task, None).accepted
    assert not validate_monotonic_gate_contract(contract, build_gate_contract(unconfigured)[0])[0]
    with pytest.raises(RuntimeError, match="do not match"):
        verify_gate_contract(unconfigured, tmp_path, expected_sha256=sha)
    path.write_text(evaluate_stock_noise_floor(_rows(1000), _rows(1001)).model_dump_json())
    assert build_gate_contract(task)[1] != sha
    with pytest.raises(RuntimeError, match="do not match"):
        verify_gate_contract(task, tmp_path, expected_sha256=sha)
    assert not _evaluate(task, digest).accepted
    path.unlink()
    assert not _evaluate(task, digest).accepted


@pytest.mark.parametrize("changes", [
    {"per_tier_drift": {"verify": 0.20}, "max_abs_drift_ratio": 0,
     "geomean_drift_ratio": 0.20, "max_observed_cv": 0.40},
    {"max_abs_drift_ratio": 0},
    {"geomean_drift_ratio": 0.012},
    {"max_observed_cv": 0.051},
    {"max_observed_cv": -0.1},
    {"max_observed_cv": float("nan")},
    {"per_tier_drift": {"verify": -0.02}, "max_abs_drift_ratio": 0.02,
     "geomean_drift_ratio": -0.02},
    {"shared_tiers": ["verify", "verify"]},
    {"per_tier_drift": {"other": 0.002}},
    {"reasons": ["unresolved drift"]},
])
def test_passing_flag_cannot_override_inconsistent_evidence(tmp_path, changes):
    task = _task(tmp_path)
    report = evaluate_stock_noise_floor(_rows(1000), _rows(1002))
    task.stock_noise_floor_path.write_text(json.dumps({**report.model_dump(), **changes}))
    contract, _ = build_gate_contract(task)
    decision = _evaluate(task, contract["stock_noise_floor_sha256"])
    assert not decision.accepted
    assert any("Evolith-Noise-" in reason for reason in decision.reasons)


@pytest.mark.parametrize("omitted", ["A_bare", "D_full_adaptive", "B_failure_memory", "C_knowledge_packs"])
def test_incomplete_arms_invalidate_comparison(omitted):
    trials = [
        MetaEvalTrialReceipt(
            task_id="ds", seed=i, arm=arm, base_model="m", source_sha="abcdef0",
            hardware_profile="sm120", budget_gpu_hours=1, used_gpu_hours=1,
            accepted=True, net_geomean_gain=gain,
        )
        for i in range(3)
        for arm, gain in (("A_bare", 0.04), ("B_failure_memory", 0.045),
                          ("C_knowledge_packs", 0.05), ("D_full_adaptive", 0.06))
    ]
    assert evaluate_harness_ablation(trials).verdict == "PROVEN_HARNESS_GAIN"
    incomplete = [t for t in trials if t.seed != 2 or t.arm != omitted]
    result = evaluate_harness_ablation(incomplete)
    assert result.verdict == "INVALID_COMPARISON"
    assert any(omitted in e and "seed=2" in e for e in result.comparability_errors)
    if omitted in {"A_bare", "D_full_adaptive"}:
        assert result.d_minus_a_mean_gain is None

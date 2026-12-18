"""Issue #7 tests: INF-1 Parallel Topology Seed Evaluation & INF-2 Mixed-Batch Invariance Gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.gates import (
    diagnose_parity_report,
    evaluate_heterogeneous_batch_invariance,
)
from evolith.xengine.perf_model import (
    TopologySpec,
    default_sm120_topology_seeds,
    evaluate_parallel_topology,
    rank_parallel_topology_seeds,
)


def test_inf1_topology_spec_validation_and_sm120_prefill_vs_decode_ranking() -> None:
    """INF-1: Prefill PP=2xTP=4 beats TP=8 on PCIe/PXB 8-GPU; Decode favors non-PP."""
    with pytest.raises(ValueError, match="must equal world_size"):
        TopologySpec(name="bad_pp", world_size=8, tp_size=8, pp_size=2)

    seeds = default_sm120_topology_seeds(8)
    assert [s.name for s in seeds] == ["tp8", "ep2_tp4", "pp2_tp4_prefill"]

    # Prefill with pipelined microbatches: PP=2xTP=4 halves per-stage sync AllReduces
    # (40 vs 80), doubles MoE GEMM width (I=576 vs I=288), and beats TP=8.
    prefill_ranked = rank_parallel_topology_seeds(
        phase="prefill",
        batch_tokens=1024,
        microbatches=8,
    )
    by_name_prefill = {r.topology.name: r for r in prefill_ranked}
    assert by_name_prefill["pp2_tp4_prefill"].sync_allreduce_count == 40
    assert by_name_prefill["tp8"].sync_allreduce_count == 80
    assert by_name_prefill["pp2_tp4_prefill"].moe_width_per_gpu == 576
    assert by_name_prefill["tp8"].moe_width_per_gpu == 288
    assert by_name_prefill["pp2_tp4_prefill"].total_step_ms < by_name_prefill["tp8"].total_step_ms

    # Decode single-step: pipeline bubble penalizes PP=2xTP=4 so TP=8 or EP=2xTP=4 wins.
    decode_ranked = rank_parallel_topology_seeds(
        phase="decode",
        batch_tokens=16,
        microbatches=1,
    )
    assert decode_ranked[0].topology.pp_size == 1

    # Async Copy-Engine handoff strictly reduces comm_ms vs serialized handoff on microbatched prefill.
    sync_pp = TopologySpec(
        name="pp2_tp4_sync", world_size=8, tp_size=4, pp_size=2, async_pp_handoff=False
    )
    async_pp = TopologySpec(
        name="pp2_tp4_async", world_size=8, tp_size=4, pp_size=2, async_pp_handoff=True
    )
    res_sync = evaluate_parallel_topology(sync_pp, phase="prefill", batch_tokens=1024, microbatches=8)
    res_async = evaluate_parallel_topology(async_pp, phase="prefill", batch_tokens=1024, microbatches=8)
    assert res_async.comm_ms < res_sync.comm_ms


def _base_parity_payload() -> dict[str, object]:
    return {
        "triton_recompilations": 0,
        "chunked_schedule": {
            "chunked_prefill_steps": 4,
            "decode_steps_with_partial_prefill": 3,
        },
        "cases": [
            {
                "name": "prime_squares_table",
                "single_match": {"exact_token_match_rate": 1.0},
                "batched_match": {"exact_token_match_rate": 1.0},
                "chunked_match": {"exact_token_match_rate": 1.0},
                "single_vs_batched_first_mismatch": None,
                "batched_vs_chunked_first_mismatch": None,
            }
        ],
    }


def test_inf2_heterogeneous_mixed_batch_invariance_canary_and_debug_cli(tmp_path: Path) -> None:
    """INF-2: Mixed-batch canary catches exposure, token drift, logit drift, and powers xengine-debug-parity."""
    # 1. Backward compatible when omitted unless require_present=True
    legacy = _base_parity_payload()
    assert evaluate_heterogeneous_batch_invariance(legacy, require_present=False).passed is True
    missing = evaluate_heterogeneous_batch_invariance(legacy, require_present=True)
    assert missing.passed is False
    assert any("Evolith-INF2-01" in r for r in missing.reasons)

    # 2. Clean mixed-batch canary (APC chunk + short Decode + spec verify) passes
    clean_payload = _base_parity_payload()
    clean_payload["heterogeneous_mixed_batch"] = {
        "apc_chunked_tokens": 512,
        "decode_requests": 12,
        "spec_verify_tokens": 24,
        "exact_token_match_rate": 1.0,
        "max_logit_drift": 0.45,
        "first_mismatch": None,
    }
    clean_rep = evaluate_heterogeneous_batch_invariance(
        clean_payload, max_logit_drift=8.0, require_present=True, require_spec_verify=True
    )
    assert clean_rep.passed is True

    # 3. Drifting mixed-batch canary fails with actionable INF2-01 diagnostics
    bad_payload = _base_parity_payload()
    bad_payload["heterogeneous_mixed_batch"] = {
        "apc_chunked_tokens": 512,
        "decode_requests": 8,
        "spec_verify_tokens": 0,
        "exact_token_match_rate": 0.9375,
        "max_logit_drift": 12.4,
        "first_mismatch": {"token_index": 7, "isolated_token": 102, "mixed_token": 888},
    }
    bad_rep = evaluate_heterogeneous_batch_invariance(
        bad_payload, max_logit_drift=8.0, require_present=True, require_spec_verify=True
    )
    assert bad_rep.passed is False
    assert len(bad_rep.reasons) >= 3

    # 4. diagnose_parity_report + `xengine-debug-parity` CLI exit codes & JSON output
    clean_path = tmp_path / "parity_clean.json"
    clean_path.write_text(json.dumps(clean_payload), encoding="utf-8")
    diag_clean = diagnose_parity_report(clean_path, require_mixed_canary=True)
    assert diag_clean["passed"] is True

    bad_path = tmp_path / "parity_bad.json"
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    runner = CliRunner()
    res_ok = runner.invoke(app, ["xengine-debug-parity", str(clean_path), "--require-mixed-canary", "--json"])
    assert res_ok.exit_code == 0
    assert json.loads(res_ok.stdout)["passed"] is True

    res_fail = runner.invoke(app, ["xengine-debug-parity", str(bad_path), "--require-mixed-canary"])
    assert res_fail.exit_code == 1
    assert "Evolith-INF2-01" in res_fail.stdout

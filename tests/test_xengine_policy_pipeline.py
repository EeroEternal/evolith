from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.regime import (
    BackendCellMeasurement,
    WorkloadRegime,
)
from evolith.core.topology import PrecisionTrack
from evolith.xengine.campaigns import select_campaign
from evolith.xengine.policy_pipeline import (
    XENGINE_POLICY_SCHEMA_VERSION,
    PolicyFingerprintSpec,
    audit_xengine_execution_path,
    load_regime_entries_from_sail_observer,
    rank_multi_regime_workload,
    synthesize_xengine_policy_artifact,
)


def _sample_exec_audit_payload() -> dict[str, object]:
    return {
        "schema_version": "xengine.exec_audit.v1",
        "rank": 0,
        "world_size": 8,
        "environment": {
            "model": "deepseek_v4",
            "precision": "mxfp4_bfloat16",
            "device": "PPU-ZW810E",
            "topology": {"world_size": 8, "interconnect": "icn_p2p"},
            "runtime": {"sdk": "2.2.1", "compiler": "13.3"},
            "source_fingerprint": "src-0123456789abcdef",
        },
        "policy_audit": {
            "policy_path": "/tmp/policy.json",
            "policy_id": "dsv41-810e-tp8",
            "applied": True,
            "fallback_reason": "",
        },
        "graph_audit": {
            "captured_buckets": [1, 2, 4, 8, 16, 32, 64],
            "total_steps": 100,
            "graph_hits": 70,
            "eager_fallbacks": 30,
            "graph_hit_rate": 0.7,
            "eager_fallback_reasons": {"longctx_exceeds_graph_tier": 30},
        },
        "bypassed_optimizations": [
            {
                "op_name": "engram_compressor_indexer",
                "configured_tactic": "fused_hggc_ozaki_tc",
                "executed_tactic": "eager_py",
                "fallback_reason": "hggc_symbol_unavailable",
                "calls": 12,
            }
        ],
        "dispatch_observations": [
            {
                "op_name": "sparse_attn_tp8",
                "selected_tactic": "triton_splitk_fast",
                "is_fallback_route": False,
                "calls": 100,
            },
            {
                "op_name": "engram_compressor_indexer",
                "selected_tactic": "eager_py",
                "is_fallback_route": True,
                "fallback_reason": "hggc_symbol_unavailable",
                "calls": 12,
            },
        ],
    }


def test_audit_xengine_execution_path_detects_bypass_and_feeds_campaign_selector() -> None:
    summary, obs = audit_xengine_execution_path(_sample_exec_audit_payload())
    assert summary.dispatch_report.total_audited_ops == 2
    assert summary.dispatch_report.optimal_hits == 1
    assert summary.dispatch_report.hit_rate == 0.5
    assert summary.graph_hit_rate == 0.7
    assert summary.eager_fallbacks == 30
    assert len(summary.bypassed_optimizations) == 1
    assert "engram_lookup" in summary.derived_bottleneck_keys
    assert "dispatch_buckets" in summary.derived_bottleneck_keys

    # Observations directly drive select_campaign("auto")
    decision = select_campaign("auto", observations=obs)
    assert decision.selected is not None
    assert decision.selected.campaign_id in ("t1-1-device-decode", "t1-2-dispatch-buckets")


def test_multi_regime_ledger_pipeline_ranks_across_sail_observers() -> None:
    reg_c1 = WorkloadRegime(regime_id="c1_decode", phase="decode", batch_tokens=1, seq_len=1024, weight=0.4)
    reg_c64 = WorkloadRegime(regime_id="c64_decode", phase="decode", batch_tokens=64, seq_len=4096, weight=0.6)

    obs_c1 = {
        "total_observed_us": 1000.0,
        "families": {
            "icn_allreduce": {"estimated_total_us": 420.0},
            "sparse_attn_tp8": {"estimated_total_us": 310.0},
            "mxfp4_moe_decode": {"estimated_total_us": 270.0},
        },
    }
    obs_c64 = {
        "total_observed_us": 2000.0,
        "families": {
            "icn_allreduce": {"estimated_total_us": 300.0},
            "sparse_attn_tp8": {"estimated_total_us": 500.0},
            "mxfp4_moe_decode": {"estimated_total_us": 1200.0},
        },
    }
    entries = [
        *load_regime_entries_from_sail_observer(reg_c1, obs_c1),
        *load_regime_entries_from_sail_observer(reg_c64, obs_c64),
    ]
    mr_summary, obs = rank_multi_regime_workload([reg_c1, reg_c64], entries)
    assert mr_summary.supported_targets
    assert mr_summary.supported_targets[0].op_name == "mxfp4_moe_decode"
    assert obs[0].bottleneck_key == "dispatch_buckets"

    decision = select_campaign("auto", observations=obs)
    assert decision.selected is not None
    assert decision.selected.campaign_id == "t1-2-dispatch-buckets"


def test_synthesize_xengine_policy_artifact_emits_fingerprinted_piecewise_policy() -> None:
    fp = PolicyFingerprintSpec(
        model="deepseek_v4",
        precision="mxfp4_bfloat16",
        device="PPU-ZW810E",
        world_size=8,
        interconnect="icn_p2p",
        runtime_sdk="2.2.1",
        compiler_version="13.3",
        source_fingerprint="src-0123456789abcdef",
    )
    measurements = {
        "sparse_attn_tp8": [
            BackendCellMeasurement(
                backend_id="triton_tp8",
                phase="decode",
                batch_tokens=1,
                seq_len=2048,
                latency_us=120.0,
            ),
            BackendCellMeasurement(
                backend_id="triton_splitk_fast",
                phase="decode",
                batch_tokens=1,
                seq_len=2048,
                latency_us=95.0,
            ),
            # Lossy candidate must be rejected on LOSSLESS track
            BackendCellMeasurement(
                backend_id="lossy_experimental",
                phase="decode",
                batch_tokens=1,
                seq_len=2048,
                latency_us=70.0,
                precision_track=PrecisionTrack.CALIBRATED_LOSSY,
            ),
            BackendCellMeasurement(
                backend_id="triton_tp8",
                phase="decode",
                batch_tokens=64,
                seq_len=2048,
                latency_us=420.0,
            ),
            BackendCellMeasurement(
                backend_id="hggc_tp8",
                phase="decode",
                batch_tokens=64,
                seq_len=2048,
                latency_us=360.0,
            ),
        ]
    }
    artifact, plans = synthesize_xengine_policy_artifact(
        policy_id="dsv41-810e-tp8-auto",
        target_backend="sail",
        fingerprint=fp,
        base_policy={
            "ar_algo": "ring4_icn",
            "qkv_fusion_mode": "fused_epilogue_exact",
            "engram_indexer_backend": "fused_hggc_ozaki_tc",
        },
        op_measurements=measurements,
        incumbent_by_op={"sparse_attn_tp8": "triton_tp8"},
        allowed_track=PrecisionTrack.LOSSLESS,
    )
    assert artifact["schema_version"] == XENGINE_POLICY_SCHEMA_VERSION
    assert artifact["fingerprint"]["model"] == "deepseek_v4"
    assert artifact["fingerprint"]["topology"]["world_size"] == 8
    assert artifact["policy"]["ar_algo"] == "ring4_icn"
    assert len(artifact["piecewise_rules"]) == 2
    assert plans["sparse_attn_tp8"].resolve(phase="decode", batch_tokens=1, seq_len=2048) == "triton_splitk_fast"
    assert plans["sparse_attn_tp8"].resolve(phase="decode", batch_tokens=64, seq_len=2048) == "hggc_tp8"
    assert any("lossy_track_blocked" in r for r in plans["sparse_attn_tp8"].rejected_candidates)


def test_cli_xengine_audit_and_synthesize_policy(tmp_path: Path) -> None:
    runner = CliRunner()

    audit_in = tmp_path / "exec_audit.rank0.json"
    audit_in.write_text(json.dumps(_sample_exec_audit_payload()), encoding="utf-8")
    audit_out = tmp_path / "audit_summary.json"
    res = runner.invoke(app, ["xengine-audit-exec", str(audit_in), "--out", str(audit_out)])
    assert res.exit_code == 0, res.output
    assert audit_out.is_file()
    parsed = json.loads(audit_out.read_text(encoding="utf-8"))
    assert parsed["summary"]["graph_hit_rate"] == 0.7

    spec_path = tmp_path / "synth_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "policy_id": "cli-test-policy",
                "target_backend": "sail",
                "fingerprint": {
                    "model": "qwen4_exp",
                    "precision": "bfloat16",
                    "device": "PPU-ZW810E",
                    "world_size": 8,
                    "interconnect": "icn_p2p",
                    "runtime_sdk": "2.2.1",
                    "source_fingerprint": "src-test1234",
                },
                "base_policy": {"ar_algo": "ring4_icn", "ar_blocks": 64},
                "incumbent_by_op": {"icn_allreduce": "flat"},
                "op_measurements": {
                    "icn_allreduce": [
                        {
                            "backend_id": "flat",
                            "phase": "decode",
                            "batch_tokens": 16,
                            "seq_len": 1024,
                            "latency_us": 100.0,
                        },
                        {
                            "backend_id": "ring4_icn",
                            "phase": "decode",
                            "batch_tokens": 16,
                            "seq_len": 1024,
                            "latency_us": 82.0,
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    policy_out = tmp_path / "policy.v1.json"
    res2 = runner.invoke(
        app,
        ["xengine-synthesize-policy", "--spec", str(spec_path), "--out", str(policy_out)],
    )
    assert res2.exit_code == 0, res2.output
    assert policy_out.is_file()
    pol = json.loads(policy_out.read_text(encoding="utf-8"))
    assert pol["schema_version"] == XENGINE_POLICY_SCHEMA_VERSION
    assert pol["policy_id"] == "cli-test-policy"
    assert pol["piecewise_rules"][0]["selected_backend"] == "ring4_icn"

"""Deterministic Unit & Integration Tests for Phase 2 (`P2-1` + `P2-2` + `P2-3`).

Covers:
1. `P2-1`: Asymmetric disaggregated Prefill-Decode (`DP=2xTP=4` + `TP=8`) co-evaluation
   with KV-cache transport latency/bandwidth physics, Nebula L3 short-prompt PD bypass,
   KV-link saturation rejection, and `MultiRegimeLedger.rank_targets_by_island()`.
2. `P2-2`: Full-workload Kineto CUDA Graph coverage attribution + Python AST graph-break
   pinpointing (`xengine-audit-graph`) and register-contract-enforced `Triton` / `CuTe-DSL` /
   `TileLang` kernel evolution templates (`[Evolith-DSL-01..03]`).
3. `P2-3`: Per-layer KL sensitivity probe & mixed-precision `CALIBRATED_LOSSY` navigator
   (mechanically protecting `lm_head` / `router_gate` and KL outliers) plus archive-backed
   `xengine -> vLLM / SGLang` verified lossless kernel backport exporter (`[Evolith-BP-01]`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core import (
    BUILTIN_KERNEL_DSL_TEMPLATES,
    DisaggregatedRegimeSample,
    GraphBreakCause,
    IslandTopologySpec,
    KvTransferChannelSpec,
    LayerKlMeasurement,
    LossyQualityGateSpec,
    MultiRegimeLedger,
    NebulaRoutingPolicySpec,
    PrecisionTrack,
    RegimeOperatorShare,
    TopologySpec,
    WorkloadRegime,
    analyze_kineto_graph_coverage,
    evaluate_disaggregated_pd_topology,
    scan_source_graph_breaks,
    synthesize_mixed_precision_plan,
    validate_candidate_against_dsl_template,
)
from evolith.models import EvolutionPlane
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.backport import BackportTargetEngine, export_verified_kernel_backport
from evolith.xengine.task import CandidateStatus


def test_p2_1_disaggregated_pd_topology_and_island_ledger() -> None:
    topo = TopologySpec(
        prefill_island=IslandTopologySpec(
            island_id="prefill_pool", role="prefill", dp_size=2, tp_size=4
        ),
        decode_island=IslandTopologySpec(
            island_id="decode_pool", role="decode", dp_size=1, tp_size=8
        ),
        kv_transfer_transport="rdma_rc",
        kv_transfer_gbps=400.0,
    )
    channel = KvTransferChannelSpec(
        transport="rdma_rc",
        effective_gbps=400.0,
        per_transfer_setup_us=40.0,
        kv_bytes_per_token=65536,
        overlap_with_prefill_tail_ratio=0.60,
    )
    routing = NebulaRoutingPolicySpec(
        prefix_affinity_weight=0.80,
        short_prompt_bypass_max_tokens=256,
        max_kv_link_utilization=0.85,
    )
    samples = (
        DisaggregatedRegimeSample(
            regime_id="short_chat_128",
            prompt_tokens=128,
            cached_prefix_tokens=0,
            output_tokens=128,
            request_rate_qps=12.0,
            colocated_ttft_ms=28.0,
            colocated_tpot_ms=9.5,
            colocated_goodput_tok_s=1800.0,
            prefill_island_compute_ms=22.0,
            decode_island_tpot_ms=8.2,
            decode_island_goodput_tok_s=2150.0,
        ),
        DisaggregatedRegimeSample(
            regime_id="agent_long_16k",
            prompt_tokens=16384,
            cached_prefix_tokens=12288,
            output_tokens=256,
            request_rate_qps=4.0,
            colocated_ttft_ms=340.0,
            colocated_tpot_ms=14.0,
            colocated_goodput_tok_s=2400.0,
            prefill_island_compute_ms=245.0,
            decode_island_tpot_ms=9.0,
            decode_island_goodput_tok_s=3100.0,
        ),
    )

    verdict = evaluate_disaggregated_pd_topology(topo, channel, routing, samples)
    assert verdict.accepted is True
    assert verdict.geomean_goodput_gain > 0.18
    assert verdict.outcomes[0].route_selected == "decode_island_short_bypass"
    assert verdict.outcomes[1].route_selected == "pd_disaggregated"
    assert verdict.peak_kv_link_utilization < 0.85

    # Saturate KV transport link on a slow 10 Gbps host link -> must reject!
    slow_channel = KvTransferChannelSpec(transport="host_dram_ring", effective_gbps=10.0)
    bad_verdict = evaluate_disaggregated_pd_topology(topo, slow_channel, routing, samples)
    assert bad_verdict.accepted is False
    assert any("KV transfer link utilization" in r for r in bad_verdict.reasons)

    # Island-partitioned MultiRegimeLedger ranks Prefill vs Decode bottlenecks independently
    regimes = [
        WorkloadRegime(regime_id="p_16k", phase="prefill", batch_tokens=16384, island_role="prefill"),
        WorkloadRegime(regime_id="d_c64", phase="decode", batch_tokens=64, island_role="decode"),
    ]
    entries = [
        RegimeOperatorShare(
            regime_id="p_16k",
            op_name="fmha_prefill_tbo",
            plane=EvolutionPlane.L1_KERNEL,
            step_us=700.0,
            total_regime_step_us=1000.0,
        ),
        RegimeOperatorShare(
            regime_id="d_c64",
            op_name="grouped_moe_decode",
            plane=EvolutionPlane.L1_KERNEL,
            step_us=600.0,
            total_regime_step_us=900.0,
        ),
    ]
    by_island = MultiRegimeLedger(regimes, entries).rank_targets_by_island()
    assert by_island["prefill"][0][0].op_name == "fmha_prefill_tbo"
    assert by_island["decode"][0][0].op_name == "grouped_moe_decode"


def test_p2_2_graph_coverage_probe_and_dsl_register_templates(tmp_path: Path) -> None:
    trace = {
        "traceEvents": [
            {"ph": "X", "name": "cudaGraphLaunch", "cat": "cuda_runtime", "ts": 100.0, "dur": 9000.0},
            {"ph": "X", "name": "fused_decode_step", "cat": "kernel", "ts": 150.0, "dur": 8800.0},
            {"ph": "X", "name": "eager_fallback_topk", "cat": "kernel", "ts": 9500.0, "dur": 2500.0},
            {"ph": "X", "name": "cudaStreamSynchronize", "cat": "cuda_runtime", "ts": 12100.0, "dur": 500.0},
        ]
    }
    low_cov = analyze_kineto_graph_coverage(trace, min_required_coverage=0.85)
    assert low_cov.passed is False
    assert 0.70 <= low_cov.graph_coverage_ratio <= 0.76
    assert low_cov.breaks[0].op_or_symbol == "eager_fallback_topk"

    py_src = (
        "import torch\n\n"
        "@torch._dynamo.disable\n"
        "def broken_step(x, stats_cpu):\n"
        "    n = x.sum().item()\n"
        "    ok_host = stats_cpu.item()\n"
        "    idx = torch.nonzero(x)\n"
        "    return n + ok_host, idx\n"
    )
    src_breaks = scan_source_graph_breaks(py_src, file_path="model.py")
    causes = {b.cause for b in src_breaks}
    assert causes == {
        GraphBreakCause.EXPLICIT_COMPILER_DISABLE,
        GraphBreakCause.HOST_SYNC_CALL,
        GraphBreakCause.DATA_DEPENDENT_DYNAMIC_SHAPE,
    }
    # Host buffer `stats_cpu.item()` was NOT flagged; only device `x.sum().item()`!
    assert len([b for b in src_breaks if b.cause == GraphBreakCause.HOST_SYNC_CALL]) == 1

    # CLI `xengine-audit-graph` check
    trace_path = tmp_path / "trace.json"
    src_path = tmp_path / "model.py"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    src_path.write_text(py_src, encoding="utf-8")
    cli_res = CliRunner().invoke(
        app,
        [
            "xengine-audit-graph",
            "--trace-json",
            str(trace_path),
            "--source-py",
            str(src_path),
            "--min-coverage",
            "0.70",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.stdout
    parsed_cli = json.loads(cli_res.stdout)
    assert parsed_cli["trace_coverage"]["passed"] is True
    assert len(parsed_cli["source_breaks"]) == 3

    # DSL Templates: Triton, CuTe-DSL, TileLang + ptxas register/spill enforcement
    assert {
        "sm120_decode_epilogue_triton",
        "sm120_fp8_mla_tile_cute_dsl",
        "sm120_grouped_moe_tilelang",
    }.issubset(BUILTIN_KERNEL_DSL_TEMPLATES)
    cute_tpl = BUILTIN_KERNEL_DSL_TEMPLATES["sm120_fp8_mla_tile_cute_dsl"]
    good_ptxas = (
        "ptxas info    : Compiling entry function 'sm120_fp8_mla_subtile_kernel' for 'sm_120a'\n"
        "ptxas info    : Function properties for sm120_fp8_mla_subtile_kernel\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 168 registers, 65536 bytes smem\n"
    )
    ok_dsl, ok_reasons = validate_candidate_against_dsl_template(
        cute_tpl, cute_tpl.skeleton_code, ptxas_log=good_ptxas
    )
    assert ok_dsl is True and ok_reasons == ()

    bad_ptxas = (
        "ptxas info    : Compiling entry function 'sm120_fp8_mla_subtile_kernel' for 'sm_120a'\n"
        "ptxas info    : Function properties for sm120_fp8_mla_subtile_kernel\n"
        "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
        "ptxas info    : Used 255 registers, 65536 bytes smem\n"
    )
    bad_dsl, bad_reasons = validate_candidate_against_dsl_template(
        cute_tpl,
        cute_tpl.skeleton_code + "\n@triton.autotune\n",
        ptxas_log=bad_ptxas,
    )
    assert bad_dsl is False
    assert any("[Evolith-DSL-02]" in r for r in bad_reasons)
    assert any("regs/thread > template cap 240" in r for r in bad_reasons)


def test_p2_3_lossy_kl_navigator_and_cross_engine_backport_exporter(tmp_path: Path) -> None:
    gate = LossyQualityGateSpec(max_top1_kl_divergence=0.020, max_ppl_delta=0.050)
    layers = [
        LayerKlMeasurement(
            layer_idx=0,
            module_kind="mla_qkv",
            single_layer_top1_kl=0.0085,  # > 0.25 * 0.020 = 0.005 outlier!
            single_layer_ppl_delta=0.015,
            vram_saved_mib=600.0,
        ),
        LayerKlMeasurement(
            layer_idx=1,
            module_kind="moe_routed_experts",
            single_layer_top1_kl=0.0030,
            single_layer_ppl_delta=0.008,
            vram_saved_mib=2400.0,
            speedup_estimate_pct=6.0,
        ),
        LayerKlMeasurement(
            layer_idx=2,
            module_kind="moe_routed_experts",
            single_layer_top1_kl=0.0035,
            single_layer_ppl_delta=0.009,
            vram_saved_mib=2400.0,
            speedup_estimate_pct=6.0,
        ),
        LayerKlMeasurement(
            layer_idx=60,
            module_kind="lm_head",
            single_layer_top1_kl=0.0010,
            single_layer_ppl_delta=0.002,
            vram_saved_mib=900.0,
        ),
    ]
    plan = synthesize_mixed_precision_plan(layers, gate=gate, kl_safety_factor=0.80)
    assert plan.precision_track == PrecisionTrack.CALIBRATED_LOSSY
    assert plan.requires_full_cold_lossy_gate is True
    assert [m.layer_idx for m in plan.quantized_layers] == [1, 2]
    assert plan.total_vram_saved_mib == 4800.0
    assert plan.predicted_additive_kl <= plan.effective_kl_budget
    protected_dict = {(idx, kind): why for idx, kind, why in plan.protected_high_precision_layers}
    assert protected_dict[(60, "lm_head")] == "pinned_sensitive_module"
    assert "kl_outlier" in protected_dict[(0, "mla_qkv")]

    # Cross-Engine Verified Lossless Kernel Backport (`xengine -> vLLM / SGLang`)
    ev_good = tmp_path / "ev_good"
    ev_good.mkdir()
    (ev_good / "parity.json").write_text(
        json.dumps(
            {
                "precision_track": "lossless",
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
    ev_lossy = tmp_path / "ev_lossy"
    ev_lossy.mkdir()
    (ev_lossy / "parity.json").write_text(
        json.dumps(
            {
                "precision_track": "calibrated_lossy",
                "triton_recompilations": 0,
                "cases": [{"name": "c", "single_match": {"exact_token_match_rate": 1.0}}],
            }
        ),
        encoding="utf-8",
    )

    kernel_patch = (
        b"diff --git a/worker/xengine_worker/kernels_sm120/shm_allreduce.py "
        b"b/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        b"--- a/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        b"+++ b/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        b"@@ -1 +1 @@\n-BLOCKS = 8\n+BLOCKS = 16\n"
    )
    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0003-goodkern",
            3,
            None,
            kernel_patch,
            "sha3",
            changed_lines=2,
            changed_files=("worker/xengine_worker/kernels_sm120/shm_allreduce.py",),
            upstream_sha="2bea5a1",
        )
        archive.accept_candidate("g0003-goodkern", str(ev_good), 0.0567)

        archive.start_candidate(
            "g0004-nearmiss",
            4,
            "g0003-goodkern",
            kernel_patch,
            "sha4",
            changed_lines=2,
            changed_files=("worker/xengine_worker/kernels_sm120/shm_allreduce.py",),
        )
        archive.finish_candidate(
            "g0004-nearmiss",
            CandidateStatus.VERIFY_REJECTED,
            str(ev_good),
            "below min",
            geomean_gain=0.025,
        )

        archive.start_candidate(
            "g0005-lossy",
            5,
            "g0003-goodkern",
            kernel_patch,
            "sha5",
            changed_lines=2,
            changed_files=("worker/xengine_worker/kernels_sm120/shm_allreduce.py",),
        )
        archive.accept_candidate("g0005-lossy", str(ev_lossy), 0.12)

        out_vllm = tmp_path / "dist_vllm"
        bundle_vllm = export_verified_kernel_backport(
            archive,
            "g0003-goodkern",
            target_engine=BackportTargetEngine.VLLM,
            output_dir=out_vllm,
        )
        assert bundle_vllm.precision_track == "lossless"
        assert bundle_vllm.verified_geomean_gain_pct == pytest.approx(5.67)
        assert (out_vllm / "backport-manifest.json").is_file()
        assert (out_vllm / "kernel.patch").read_bytes() == kernel_patch
        assert (out_vllm / "vllm_custom_op_adapter.py").is_file()

        out_sgl = tmp_path / "dist_sglang"
        bundle_sgl = export_verified_kernel_backport(
            archive,
            "g0003-goodkern",
            target_engine=BackportTargetEngine.SGLANG,
            output_dir=out_sgl,
        )
        assert bundle_sgl.target_engine == BackportTargetEngine.SGLANG
        assert (out_sgl / "sglang_kernel_adapter.py").is_file()

        # Unaccepted stepping-stone candidate MUST fail closed!
        with pytest.raises(ValueError, match=r"\[Evolith-BP-01\]"):
            export_verified_kernel_backport(archive, "g0004-nearmiss")

        # Lossy candidate MUST fail closed from lossless cross-engine backport!
        with pytest.raises(ValueError, match=r"\[Evolith-BP-01\].*non-lossless"):
            export_verified_kernel_backport(archive, "g0005-lossy")

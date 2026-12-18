"""Tests for uSmith-inspired P0-1 (CTA Critical Path), P0-2 (Online Frontier Calibration), and P1 (Static Graph IR)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.xengine.critical_path import (
    CTAPhaseKey,
    CTAPhaseStamp,
    CrossRankLink,
    compare_cta_critical_paths,
    fit_rank_clock_offsets_ns,
    format_cta_critical_path_card,
    parse_cta_critical_path_payload,
    validate_proposal_against_critical_path,
    walk_cta_critical_path,
)
from evolith.xengine.graph_ir import (
    GraphMutationOp,
    KernelNode,
    StepGraphIR,
    TensorSpec,
    compose_graph_mutations,
    derive_data_edges,
    emit_cuda_graph_builder_cpp,
    mutate_add_defer_edge,
    mutate_fuse_nodes,
    mutate_inline_comm,
    mutate_remove_defer_edge,
    mutate_set_edge_pdl,
    plan_arena_memory,
    verify_step_graph,
)
from evolith.xengine.perf_model import (
    DeploymentConfig,
    FrontierPoint,
    OnlineFrontierPredictor,
    TopologySpec,
    compute_pareto_frontier,
    default_sm120_topology_seeds,
    dominates_or_extends_frontier,
)
from evolith.xengine.profiling import build_hardware_reflection_card
from evolith.xengine.proposer import parse_proposal_metadata


# ---------------------------------------------------------------------------
# P0-1: CTA Critical-Path Attribution & Proposal Validation
# ---------------------------------------------------------------------------


def test_multi_gpu_clock_alignment_cancels_wire_latency() -> None:
    # Rank 1 clock is +500 ns ahead of Rank 0; true wire latency is 200 ns.
    # Forward (0 -> 1): send_0=1000, recv_1=1000 + 200 + 500 = 1700
    # Reverse (1 -> 0): send_1=3000 + 500 = 3500, recv_0=3000 + 200 = 3200
    links = [
        CrossRankLink(src_rank=0, dst_rank=1, send_ns=1000.0, recv_ns=1700.0),
        CrossRankLink(src_rank=1, dst_rank=0, send_ns=3500.0, recv_ns=3200.0),
    ]
    offsets = fit_rank_clock_offsets_ns([0, 1], links)
    assert offsets[0] == pytest.approx(0.0)
    assert offsets[1] == pytest.approx(-500.0)


def test_cta_critical_path_walk_splits_compute_producer_wait_and_handoff() -> None:
    stamps = [
        CTAPhaseStamp(
            rank=0,
            kernel_id="qkv_gemm",
            cta_id=0,
            phase="matmul",
            start_ns=0.0,
            end_ns=10_000.0,
        ),
        CTAPhaseStamp(
            rank=0,
            kernel_id="mla_attn",
            cta_id=0,
            phase="decode",
            wait_start_ns=7_000.0,  # waited 3 us while qkv_gemm was still computing
            start_ns=12_000.0,  # plus 2 us handoff gap after qkv_gemm finished
            end_ns=20_000.0,
            depends_on=(CTAPhaseKey(rank=0, kernel_id="qkv_gemm", cta_id=0, phase="matmul"),),
        ),
    ]
    cta_map = walk_cta_critical_path(stamps, step_label="dsv41_decode")
    assert cta_map.compute_us == pytest.approx(18.0)
    assert cta_map.producer_wait_us == pytest.approx(3.0)
    assert cta_map.handoff_wait_us == pytest.approx(2.0)
    assert cta_map.total_path_us == pytest.approx(23.0)

    # Validate proposal targeting an active critical-path segment vs off-path segment
    good = validate_proposal_against_critical_path(
        target_segment="mla_attn:decode:handoff_wait",
        expected_cut_us=1.5,
        theoretical_floor_us=0.2,
        cta_map=cta_map,
    )
    assert good.valid
    assert good.matched_segment_us == pytest.approx(2.0)

    bad_floor = validate_proposal_against_critical_path(
        target_segment="mla_attn:decode:handoff_wait",
        expected_cut_us=1.9,
        theoretical_floor_us=0.5,
        cta_map=cta_map,
    )
    assert not bad_floor.valid
    assert any("theoretical floor" in r for r in bad_floor.reasons)

    off_path = validate_proposal_against_critical_path(
        target_segment="nonexistent_kernel",
        expected_cut_us=1.0,
        theoretical_floor_us=0.0,
        cta_map=cta_map,
    )
    assert not off_path.valid

    # Compare baseline vs improved candidate
    improved_stamps = [
        stamps[0],
        stamps[1].model_copy(update={"start_ns": 10_500.0, "end_ns": 18_500.0}),
    ]
    cand_map = walk_cta_critical_path(improved_stamps, step_label="dsv41_decode")
    diff = compare_cta_critical_paths(cta_map, cand_map)
    assert diff.delta_handoff_wait_us == pytest.approx(-1.5)
    card = format_cta_critical_path_card(cand_map, diff=diff)
    assert "[CTA Critical-Path Attribution]" in card
    assert "handoff_wait" in card


def test_reflection_card_and_proposer_integrate_cta_critical_path(tmp_path: Path) -> None:
    bench_dir = tmp_path / "docs/benchmarks"
    bench_dir.mkdir(parents=True)
    payload = {
        "step_label": "dsv41_b1",
        "stamps": [
            {
                "rank": 0,
                "kernel_id": "moe_up",
                "cta_id": 0,
                "phase": "gemm",
                "start_ns": 0.0,
                "end_ns": 20_000.0,
            },
            {
                "rank": 0,
                "kernel_id": "moe_down",
                "cta_id": 0,
                "phase": "gemm",
                "start_ns": 25_000.0,
                "end_ns": 40_000.0,
                "depends_on": [
                    {"rank": 0, "kernel_id": "moe_up", "cta_id": 0, "phase": "gemm"}
                ],
            },
        ],
    }
    (bench_dir / "cta_critical_path.json").write_text(json.dumps(payload), encoding="utf-8")
    parsed = parse_cta_critical_path_payload(payload)
    assert parsed.handoff_wait_us == pytest.approx(5.0)

    card = build_hardware_reflection_card(tmp_path)
    assert "[CTA Critical-Path Attribution]" in card
    assert "moe_down:gemm:handoff_wait" in card

    raw_output = (
        'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Enable PDL on moe_up->moe_down", '
        '"niche_key": "(plane=l1_kernel,focus=moe_pdl)", '
        '"patch_summary": "pdl edge", '
        '"target_segment": "moe_down:gemm:handoff_wait", '
        '"expected_cut_us": 4.0, "theoretical_floor_us": 0.5}\n'
    )
    meta = parse_proposal_metadata(raw_output)
    assert meta.target_segment == "moe_down:gemm:handoff_wait"
    assert meta.expected_cut_us == pytest.approx(4.0)
    assert meta.theoretical_floor_us == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# P0-2: Online Residual-Calibrated Pareto Frontier Predictor
# ---------------------------------------------------------------------------


def test_pareto_frontier_and_ttft_gate() -> None:
    tp8 = TopologySpec(name="tp8", world_size=8, tp_size=8)
    p1 = FrontierPoint(
        config=DeploymentConfig(topology=tp8, concurrency=1),
        interactivity_tok_s_per_user=400.0,
        throughput_tok_s_per_gpu=5_000.0,
        p90_ttft_ms=800.0,
        p90_e2el_ms=2_000.0,
        is_measured=True,
    )
    p2 = FrontierPoint(
        config=DeploymentConfig(topology=tp8, concurrency=16),
        interactivity_tok_s_per_user=200.0,
        throughput_tok_s_per_gpu=40_000.0,
        p90_ttft_ms=1_500.0,
        p90_e2el_ms=4_000.0,
        is_measured=True,
    )
    dominated = FrontierPoint(
        config=DeploymentConfig(topology=tp8, concurrency=8),
        interactivity_tok_s_per_user=250.0,
        throughput_tok_s_per_gpu=4_000.0,
        p90_ttft_ms=1_200.0,
        p90_e2el_ms=3_000.0,
        is_measured=True,
    )
    frontier = compute_pareto_frontier([p1, p2, dominated])
    assert [p.config.concurrency for p in frontier] == [16, 1]

    # Candidate beats frontier throughput at interactivity=300, but violates max_ttft_ms=2000
    ttft_violator = FrontierPoint(
        config=DeploymentConfig(topology=tp8, concurrency=8),
        interactivity_tok_s_per_user=300.0,
        throughput_tok_s_per_gpu=35_000.0,
        p90_ttft_ms=5_000.0,
        p90_e2el_ms=7_000.0,
    )
    assert dominates_or_extends_frontier(ttft_violator, frontier)
    assert not dominates_or_extends_frontier(ttft_violator, frontier, max_ttft_ms=2_000.0)


def test_online_frontier_predictor_filters_and_calibrates_residuals() -> None:
    predictor = OnlineFrontierPredictor()
    tp8, ep2_tp4, _ = default_sm120_topology_seeds(8)

    candidates = [
        DeploymentConfig(topology=tp8, concurrency=1, pd_uncached_threshold_tokens=None),
        DeploymentConfig(topology=tp8, concurrency=16, pd_uncached_threshold_tokens=None),
        DeploymentConfig(
            topology=ep2_tp4,
            concurrency=32,
            pd_uncached_threshold_tokens=512,
            prefill_gpus=4,
            decode_gpus=8,
            draft_tokens=3,
            acceptance_length=3.0,
        ),
    ]
    selected = predictor.select_frontier_beating_candidates(
        candidates, current_frontier=[], max_ttft_ms=10_000.0, top_k=3
    )
    assert len(selected) >= 1

    # Simulate a real hardware measurement where decode was 1.6x slower than predicted.
    pred0 = predictor.predict_deployment(candidates[0])
    actual0 = FrontierPoint(
        config=candidates[0],
        interactivity_tok_s_per_user=pred0.interactivity_tok_s_per_user / 1.6,
        throughput_tok_s_per_gpu=pred0.throughput_tok_s_per_gpu / 1.4,
        p90_ttft_ms=pred0.p90_ttft_ms * 1.02,
        p90_e2el_ms=pred0.p90_e2el_ms * 1.5,
        is_measured=True,
    )
    res1 = predictor.record_measurement_and_calibrate(pred0, actual0, learning_rate=0.8)
    assert res1.dominant_error_source == "decode_step"
    assert predictor.decode_scale > 1.2

    # Next prediction should be strictly closer to actual0.
    pred1 = predictor.predict_deployment(candidates[0])
    err_before = abs(pred0.interactivity_tok_s_per_user - actual0.interactivity_tok_s_per_user)
    err_after = abs(pred1.interactivity_tok_s_per_user - actual0.interactivity_tok_s_per_user)
    assert err_after < err_before


# ---------------------------------------------------------------------------
# P1: Explicit Static Step Graph IR, Arena Planner & Structured Mutations
# ---------------------------------------------------------------------------


def _build_sample_decode_graph() -> StepGraphIR:
    tensors = {
        "x_in": TensorSpec(name="x_in", shape=(1, 5120), nbytes=10_240, is_persistent=True),
        "norm_out": TensorSpec(name="norm_out", shape=(1, 5120), nbytes=10_240),
        "qkv_out": TensorSpec(name="qkv_out", shape=(1, 8192), nbytes=16_384),
        "attn_out": TensorSpec(name="attn_out", shape=(1, 5120), nbytes=10_240),
        "oproj_out": TensorSpec(name="oproj_out", shape=(1, 5120), nbytes=10_240),
        "ar_out": TensorSpec(name="ar_out", shape=(1, 5120), nbytes=10_240),
        "peer_buf": TensorSpec(
            name="peer_buf", shape=(1, 5120), nbytes=10_240, is_persistent=True, is_peer_mapped=True
        ),
        "mhc_out": TensorSpec(name="mhc_out", shape=(1, 5120), nbytes=4_096),
    }
    nodes = {
        "rmsnorm": KernelNode(
            node_id="rmsnorm",
            op_kind="epilogue",
            kernel_source_ref="kernels/rmsnorm.cu",
            reads=("x_in",),
            writes=("norm_out",),
            estimated_us=4.0,
            sm_occupancy_class="light",
            triggers_pdl=True,
        ),
        "qkv": KernelNode(
            node_id="qkv",
            op_kind="compute",
            kernel_source_ref="kernels/qkv_gemm.cu",
            reads=("norm_out",),
            writes=("qkv_out",),
            estimated_us=18.0,
            sm_occupancy_class="heavy",
            supports_pdl=True,
            triggers_pdl=True,
        ),
        "mhc": KernelNode(
            node_id="mhc",
            op_kind="epilogue",
            kernel_source_ref="kernels/mhc.cu",
            reads=("x_in",),
            writes=("mhc_out",),
            estimated_us=3.0,
            sm_occupancy_class="light",
        ),
        "attn": KernelNode(
            node_id="attn",
            op_kind="compute",
            kernel_source_ref="kernels/mla_attn.cu",
            reads=("qkv_out",),
            writes=("attn_out",),
            estimated_us=22.0,
            sm_occupancy_class="heavy",
            supports_pdl=True,
            triggers_pdl=True,
        ),
        "o_proj": KernelNode(
            node_id="o_proj",
            op_kind="compute",
            kernel_source_ref="kernels/o_proj.cu",
            reads=("attn_out",),
            writes=("oproj_out",),
            estimated_us=15.0,
            sm_occupancy_class="heavy",
            supports_pdl=True,
            can_inline_comm=True,
        ),
        "allreduce": KernelNode(
            node_id="allreduce",
            op_kind="collective",
            kernel_source_ref="kernels/shm_allreduce.cu",
            reads=("oproj_out",),
            writes=("ar_out",),
            estimated_us=12.0,
            sm_occupancy_class="comm",
        ),
    }
    base = StepGraphIR(step_name="dsv41_layer0", batch_size=1, tensors=tensors, nodes=nodes)
    return derive_data_edges(base)


def test_graph_ir_verifier_and_zero_side_effect_arena_planner() -> None:
    graph = _build_sample_decode_graph()
    report = verify_step_graph(graph)
    assert report.valid
    assert report.topological_order.index("rmsnorm") < report.topological_order.index("qkv")

    plan_comp = plan_arena_memory(graph)
    assert plan_comp.reused_slot_count >= 1
    assert plan_comp.total_arena_bytes < plan_comp.peak_without_reuse_bytes

    # Switching rmsnorm -> qkv to programmatic (PDL) means qkv overlaps with rmsnorm,
    # so norm_out MUST NOT be reused by qkv_out while qkv is running.
    pdl_graph, _ = mutate_set_edge_pdl(graph, "rmsnorm", "qkv", enable_pdl=True)
    plan_pdl = plan_arena_memory(pdl_graph)
    assert plan_pdl.allocations["qkv_out"].offset_bytes != plan_pdl.allocations["norm_out"].offset_bytes


def test_graph_ir_four_structured_mutations_and_orthogonal_compose() -> None:
    graph = _build_sample_decode_graph()

    # 1. PDL rejected when targeting standalone collective
    with pytest.raises(ValueError, match="PDL"):
        mutate_set_edge_pdl(graph, "o_proj", "allreduce", enable_pdl=True)

    # 2. Local fusion drops internal scratch tensor `norm_out`
    fused_graph, fuse_rec = mutate_fuse_nodes(graph, "rmsnorm", "qkv", fused_id="norm_qkv")
    assert "norm_out" in fuse_rec.eliminated_tensors
    assert "norm_out" not in fused_graph.tensors
    assert verify_step_graph(fused_graph).valid

    # 3. Inline communication replaces o_proj + allreduce with fused_compute_comm
    inlined_graph, comm_rec = mutate_inline_comm(
        graph, "o_proj", "allreduce", peer_buffer_tensor="peer_buf"
    )
    assert "allreduce" not in inlined_graph.nodes
    assert inlined_graph.nodes["o_proj_peer_write"].op_kind == "fused_compute_comm"
    assert "oproj_out" in comm_rec.eliminated_tensors

    # 4. SM-contention deferral edge + removal
    deferred_graph, _ = mutate_add_defer_edge(graph, "qkv", "mhc")
    assert any(e.src == "qkv" and e.dst == "mhc" and e.kind == "defer" for e in deferred_graph.edges)
    restored_graph, _ = mutate_remove_defer_edge(deferred_graph, "qkv", "mhc")
    assert not any(e.kind == "defer" for e in restored_graph.edges)

    # 5. Orthogonal zero-token composition across disjoint subgraphs:
    #    (rmsnorm -> qkv PDL) + (o_proj + allreduce inline_comm) + (attn -> mhc defer)
    ops = [
        GraphMutationOp(kind="set_edge_pdl", src="rmsnorm", dst="qkv", enable_pdl=True),
        GraphMutationOp(
            kind="inline_comm",
            src="o_proj",
            dst="allreduce",
            peer_buffer_tensor="peer_buf",
        ),
        GraphMutationOp(kind="add_defer_edge", src="attn", dst="mhc"),
    ]
    composed = compose_graph_mutations(graph, ops)
    assert composed.verification.valid
    assert len(composed.applied_records) == 3

    # Non-orthogonal ops touching the same node must fail closed
    with pytest.raises(ValueError, match="Non-orthogonal"):
        compose_graph_mutations(
            graph,
            [
                GraphMutationOp(kind="set_edge_pdl", src="rmsnorm", dst="qkv", enable_pdl=True),
                GraphMutationOp(kind="add_defer_edge", src="qkv", dst="mhc"),
            ],
        )

    # 6. Direct CUDA Graph API C++ emission uses programmatic edge data, never stream capture
    cpp = emit_cuda_graph_builder_cpp(composed.composed_graph, composed.memory_plan)
    assert "cudaGraphCreate" in cpp
    assert "cudaGraphDependencyTypeProgrammatic" in cpp
    assert "cudaStreamBeginCapture" not in cpp

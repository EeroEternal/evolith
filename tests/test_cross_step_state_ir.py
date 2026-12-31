"""Unit and boundary tests for Evolith P0 cross-step persistent state StepGraphIR."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evolith.xengine.graph_ir import (
    CrossStepGraphProgram,
    GraphEdge,
    KernelNode,
    PersistentStateSpec,
    StepGraphIR,
    TensorSpec,
    derive_data_edges,
    emit_cuda_graph_builder_cpp,
    mutate_fuse_nodes,
    mutate_program_fuse_nodes,
    mutate_set_edge_pdl,
    plan_arena_memory,
    verify_cross_step_program,
    verify_step_graph,
)


def _build_hybrid_states() -> dict[str, PersistentStateSpec]:
    """Seven distinct state kinds including separate GDN and additive linear_summary."""
    return {
        "kv_l0": PersistentStateSpec(
            state_id="kv_l0",
            tensor_name="kv_pool_l0",
            kind="kv_history",
            update_rule="append_paged",
            lifecycle="prefix_cacheable",
            reset_policy="slot_reclaim",
            rollback_policy="truncate_cursor",
            shape=(64, 16, 8, 128),
            dtype="bf16",
            prefill_writers=("pf_kv_write",),
            decode_readers=("dec_paged_attn",),
            decode_writers=("dec_kv_append",),
            verify_readers=("ver_paged_attn",),
            verify_writers=("ver_kv_append",),
        ),
        "mla_l1": PersistentStateSpec(
            state_id="mla_l1",
            tensor_name="mla_latent_l1",
            kind="latent_kv",
            update_rule="append_paged",
            lifecycle="prefix_cacheable",
            reset_policy="slot_reclaim",
            rollback_policy="truncate_cursor",
            shape=(64, 16, 576),
            dtype="bf16",
            prefill_writers=("pf_mla_write",),
            decode_readers=("dec_mla_attn",),
            decode_writers=("dec_mla_write",),
            verify_readers=("ver_mla_attn",),
            verify_writers=("ver_mla_write",),
        ),
        "conv_l2": PersistentStateSpec(
            state_id="conv_l2",
            tensor_name="conv_win_l2",
            kind="conv_window",
            update_rule="append_window",
            window_size=3,
            lifecycle="request_lifetime",
            reset_policy="zero_init",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="conv_win_l2_snap",
            shape=(1, 1024, 3),
            dtype="bf16",
            prefill_writers=("pf_conv",),
            decode_readers=("dec_conv",),
            decode_writers=("dec_conv",),
            verify_readers=("ver_conv_snap", "ver_conv"),
            verify_writers=("ver_conv",),
        ),
        "gdn_l3": PersistentStateSpec(
            state_id="gdn_l3",
            tensor_name="gdn_state_l3",
            kind="gated_delta_net",
            update_rule="gated_delta_update",
            lifecycle="chunk_persistent",
            reset_policy="zero_init",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="gdn_state_l3_snap",
            shape=(1, 16, 128, 128),
            dtype="fp32",
            prefill_writers=("pf_gdn",),
            decode_readers=("dec_gdn",),
            decode_writers=("dec_gdn",),
            verify_readers=("ver_gdn_snap", "ver_gdn"),
            verify_writers=("ver_gdn",),
        ),
        "lin_l4": PersistentStateSpec(
            state_id="lin_l4",
            tensor_name="lin_summary_l4",
            kind="linear_summary",
            update_rule="additive_summary",
            lifecycle="request_lifetime",
            reset_policy="zero_init",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="lin_summary_l4_snap",
            shape=(1, 8, 64, 64),
            dtype="fp32",
            prefill_writers=("pf_lin",),
            decode_readers=("dec_lin",),
            decode_writers=("dec_lin",),
            verify_readers=("ver_lin_snap", "ver_lin"),
            verify_writers=("ver_lin",),
        ),
        "carry_l5": PersistentStateSpec(
            state_id="carry_l5",
            tensor_name="carry_tail_l5",
            kind="carry_scan",
            update_rule="accumulate_carry",
            lifecycle="request_lifetime",
            reset_policy="zero_init",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="carry_tail_l5_snap",
            shape=(1, 1, 1024),
            dtype="fp32",
            prefill_writers=("pf_carry",),
            decode_readers=("dec_carry",),
            decode_writers=("dec_carry",),
            verify_readers=("ver_carry_snap", "ver_carry"),
            verify_writers=("ver_carry",),
        ),
        "enc_cond": PersistentStateSpec(
            state_id="enc_cond",
            tensor_name="enc_kv_cache",
            kind="invariant_cond",
            update_rule="write_once_prefill",
            lifecycle="prefix_cacheable",
            reset_policy="recompute_on_miss",
            rollback_policy="immutable_noop",
            shape=(1, 8, 512, 64),
            dtype="bf16",
            prefill_writers=("pf_enc_kv",),
            decode_readers=("dec_cross_attn",),
            decode_writers=(),
            verify_readers=("ver_cross_attn",),
            verify_writers=(),
        ),
    }


def _shared_state_tensors(*, include_snapshots: bool) -> dict[str, TensorSpec]:
    tensors = {
        "x_in": TensorSpec(name="x_in", shape=(1, 1024), dtype="bf16", nbytes=2048, is_persistent=True),
        "enc_in": TensorSpec(name="enc_in", shape=(1, 512, 512), dtype="bf16", nbytes=524_288, is_persistent=True),
        "kv_pool_l0": TensorSpec(name="kv_pool_l0", shape=(64, 16, 8, 128), dtype="bf16", nbytes=2_097_152, is_persistent=True),
        "mla_latent_l1": TensorSpec(name="mla_latent_l1", shape=(64, 16, 576), dtype="bf16", nbytes=1_179_648, is_persistent=True),
        "conv_win_l2": TensorSpec(name="conv_win_l2", shape=(1, 1024, 3), dtype="bf16", nbytes=6144, is_persistent=True),
        "gdn_state_l3": TensorSpec(name="gdn_state_l3", shape=(1, 16, 128, 128), dtype="fp32", nbytes=1_048_576, is_persistent=True),
        "lin_summary_l4": TensorSpec(name="lin_summary_l4", shape=(1, 8, 64, 64), dtype="fp32", nbytes=131_072, is_persistent=True),
        "carry_tail_l5": TensorSpec(name="carry_tail_l5", shape=(1, 1, 1024), dtype="fp32", nbytes=4096, is_persistent=True),
        "enc_kv_cache": TensorSpec(name="enc_kv_cache", shape=(1, 8, 512, 64), dtype="bf16", nbytes=524_288, is_persistent=True),
    }
    if include_snapshots:
        tensors.update(
            {
                "conv_win_l2_snap": TensorSpec(name="conv_win_l2_snap", shape=(1, 1024, 3), dtype="bf16", nbytes=6144, is_persistent=True),
                "gdn_state_l3_snap": TensorSpec(name="gdn_state_l3_snap", shape=(1, 16, 128, 128), dtype="fp32", nbytes=1_048_576, is_persistent=True),
                "lin_summary_l4_snap": TensorSpec(name="lin_summary_l4_snap", shape=(1, 8, 64, 64), dtype="fp32", nbytes=131_072, is_persistent=True),
                "carry_tail_l5_snap": TensorSpec(name="carry_tail_l5_snap", shape=(1, 1, 1024), dtype="fp32", nbytes=4096, is_persistent=True),
            }
        )
    return tensors


def _build_hybrid_program() -> CrossStepGraphProgram:
    states = _build_hybrid_states()

    pf_tensors = _shared_state_tensors(include_snapshots=False)
    pf_tensors.update(
        {
            "t0": TensorSpec(name="t0", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "t1": TensorSpec(name="t1", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "t2": TensorSpec(name="t2", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "t3": TensorSpec(name="t3", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "t4": TensorSpec(name="t4", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "t5": TensorSpec(name="t5", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "pf_out": TensorSpec(name="pf_out", shape=(1, 1024), dtype="bf16", nbytes=2048),
        }
    )
    pf_nodes = {
        "pf_enc_kv": KernelNode(node_id="pf_enc_kv", kernel_source_ref="enc_kv.cu", reads=("enc_in",), writes=("enc_kv_cache",)),
        "pf_kv_write": KernelNode(node_id="pf_kv_write", kernel_source_ref="kv_pf.cu", reads=("x_in",), writes=("kv_pool_l0", "t0")),
        "pf_mla_write": KernelNode(node_id="pf_mla_write", kernel_source_ref="mla_pf.cu", reads=("t0",), writes=("mla_latent_l1", "t1")),
        "pf_conv": KernelNode(node_id="pf_conv", kernel_source_ref="conv_pf.cu", reads=("t1",), writes=("conv_win_l2", "t2")),
        "pf_gdn": KernelNode(node_id="pf_gdn", kernel_source_ref="gdn_pf.cu", reads=("t2",), writes=("gdn_state_l3", "t3")),
        "pf_lin": KernelNode(node_id="pf_lin", kernel_source_ref="lin_pf.cu", reads=("t3",), writes=("lin_summary_l4", "t4")),
        "pf_carry": KernelNode(node_id="pf_carry", kernel_source_ref="carry_pf.cu", reads=("t4",), writes=("carry_tail_l5", "t5")),
        "pf_head": KernelNode(node_id="pf_head", kernel_source_ref="head.cu", reads=("t5",), writes=("pf_out",)),
    }
    prefill_graph = derive_data_edges(
        StepGraphIR(
            step_name="hybrid_prefill",
            model_id="Hybrid-GDN-MLA",
            step_phase="prefill",
            prefill_tokens=128,
            tensors=pf_tensors,
            nodes=pf_nodes,
        )
    )

    dec_tensors = _shared_state_tensors(include_snapshots=False)
    dec_tensors.update(
        {
            "d0": TensorSpec(name="d0", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d1": TensorSpec(name="d1", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d2": TensorSpec(name="d2", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d3": TensorSpec(name="d3", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d4": TensorSpec(name="d4", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d5": TensorSpec(name="d5", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "d6": TensorSpec(name="d6", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "dec_out": TensorSpec(name="dec_out", shape=(1, 1024), dtype="bf16", nbytes=2048),
        }
    )
    dec_nodes = {
        "dec_kv_append": KernelNode(
            node_id="dec_kv_append",
            kernel_source_ref="kv_append.cu",
            reads=("x_in",),
            writes=("kv_pool_l0", "d0"),
            triggers_pdl=True,
        ),
        "dec_paged_attn": KernelNode(
            node_id="dec_paged_attn",
            kernel_source_ref="paged_attn.cu",
            reads=("d0", "kv_pool_l0"),
            writes=("d1",),
            supports_pdl=True,
        ),
        "dec_mla_write": KernelNode(
            node_id="dec_mla_write",
            kernel_source_ref="mla_append.cu",
            reads=("d1",),
            writes=("mla_latent_l1", "d2"),
        ),
        "dec_mla_attn": KernelNode(
            node_id="dec_mla_attn",
            kernel_source_ref="mla_attn.cu",
            reads=("d2", "mla_latent_l1"),
            writes=("d3",),
        ),
        "dec_conv": KernelNode(
            node_id="dec_conv",
            kernel_source_ref="conv_step.cu",
            reads=("d3", "conv_win_l2"),
            writes=("conv_win_l2", "d4"),
        ),
        "dec_gdn": KernelNode(
            node_id="dec_gdn",
            kernel_source_ref="gdn_step.cu",
            reads=("d4", "gdn_state_l3"),
            writes=("gdn_state_l3", "d5"),
        ),
        "dec_lin": KernelNode(
            node_id="dec_lin",
            kernel_source_ref="lin_step.cu",
            reads=("d5", "lin_summary_l4"),
            writes=("lin_summary_l4", "d6"),
        ),
        "dec_carry": KernelNode(
            node_id="dec_carry",
            kernel_source_ref="carry_step.cu",
            reads=("d6", "carry_tail_l5"),
            writes=("carry_tail_l5", "dec_out"),
        ),
        "dec_cross_attn": KernelNode(
            node_id="dec_cross_attn",
            kernel_source_ref="cross_attn.cu",
            reads=("dec_out", "enc_kv_cache"),
            writes=(),
        ),
    }
    decode_graph = derive_data_edges(
        StepGraphIR(
            step_name="hybrid_decode",
            model_id="Hybrid-GDN-MLA",
            step_phase="decode",
            tensors=dec_tensors,
            nodes=dec_nodes,
        )
    )

    ver_tensors = _shared_state_tensors(include_snapshots=True)
    ver_tensors.update(
        {
            "v0": TensorSpec(name="v0", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v1": TensorSpec(name="v1", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v2": TensorSpec(name="v2", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v3": TensorSpec(name="v3", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v4": TensorSpec(name="v4", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v5": TensorSpec(name="v5", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "v6": TensorSpec(name="v6", shape=(1, 1024), dtype="bf16", nbytes=2048),
            "ver_out": TensorSpec(name="ver_out", shape=(1, 1024), dtype="bf16", nbytes=2048),
        }
    )
    ver_nodes = {
        "ver_conv_snap": KernelNode(node_id="ver_conv_snap", kernel_source_ref="snap.cu", reads=("conv_win_l2",), writes=("conv_win_l2_snap",)),
        "ver_gdn_snap": KernelNode(node_id="ver_gdn_snap", kernel_source_ref="snap.cu", reads=("gdn_state_l3",), writes=("gdn_state_l3_snap",)),
        "ver_lin_snap": KernelNode(node_id="ver_lin_snap", kernel_source_ref="snap.cu", reads=("lin_summary_l4",), writes=("lin_summary_l4_snap",)),
        "ver_carry_snap": KernelNode(node_id="ver_carry_snap", kernel_source_ref="snap.cu", reads=("carry_tail_l5",), writes=("carry_tail_l5_snap",)),
        "ver_kv_append": KernelNode(node_id="ver_kv_append", kernel_source_ref="kv_ver.cu", reads=("x_in",), writes=("kv_pool_l0", "v0")),
        "ver_paged_attn": KernelNode(node_id="ver_paged_attn", kernel_source_ref="attn_ver.cu", reads=("v0", "kv_pool_l0"), writes=("v1",)),
        "ver_mla_write": KernelNode(node_id="ver_mla_write", kernel_source_ref="mla_ver.cu", reads=("v1",), writes=("mla_latent_l1", "v2")),
        "ver_mla_attn": KernelNode(node_id="ver_mla_attn", kernel_source_ref="mla_attn_ver.cu", reads=("v2", "mla_latent_l1"), writes=("v3",)),
        "ver_conv": KernelNode(node_id="ver_conv", kernel_source_ref="conv_ver.cu", reads=("v3", "conv_win_l2"), writes=("conv_win_l2", "v4")),
        "ver_gdn": KernelNode(node_id="ver_gdn", kernel_source_ref="gdn_ver.cu", reads=("v4", "gdn_state_l3"), writes=("gdn_state_l3", "v5")),
        "ver_lin": KernelNode(node_id="ver_lin", kernel_source_ref="lin_ver.cu", reads=("v5", "lin_summary_l4"), writes=("lin_summary_l4", "v6")),
        "ver_carry": KernelNode(node_id="ver_carry", kernel_source_ref="carry_ver.cu", reads=("v6", "carry_tail_l5"), writes=("carry_tail_l5", "ver_out")),
        "ver_cross_attn": KernelNode(node_id="ver_cross_attn", kernel_source_ref="cross_ver.cu", reads=("ver_out", "enc_kv_cache"), writes=()),
    }
    verify_graph = derive_data_edges(
        StepGraphIR(
            step_name="hybrid_verify",
            model_id="Hybrid-GDN-MLA",
            step_phase="verify",
            tensors=ver_tensors,
            nodes=ver_nodes,
        )
    )

    return CrossStepGraphProgram(
        program_name="hybrid_gdn_mla_prog",
        model_id="Hybrid-GDN-MLA",
        states=states,
        prefill_graph=prefill_graph,
        decode_graph=decode_graph,
        verify_graph=verify_graph,
        supports_speculative_rollback=True,
        supports_prefix_cache=True,
    )


def test_gdn_and_linear_summary_are_strictly_separated() -> None:
    with pytest.raises(ValidationError, match="incompatible kind `gated_delta_net`"):
        PersistentStateSpec(
            state_id="bad_gdn",
            tensor_name="gdn_buf",
            kind="gated_delta_net",
            update_rule="additive_summary",
        )

    with pytest.raises(ValidationError, match="incompatible kind `linear_summary`"):
        PersistentStateSpec(
            state_id="bad_lin",
            tensor_name="lin_buf",
            kind="linear_summary",
            update_rule="gated_delta_update",
        )

    # Recurrent/window states cannot roll back via logical cursor truncation or slot_reclaim reset.
    for kind, rule in (
        ("gated_delta_net", "gated_delta_update"),
        ("linear_summary", "additive_summary"),
        ("carry_scan", "accumulate_carry"),
    ):
        with pytest.raises(ValidationError, match="rollback_policy"):
            PersistentStateSpec(
                state_id="bad_rb",
                tensor_name="buf",
                kind=kind,
                update_rule=rule,
                rollback_policy="truncate_cursor",
            )
        with pytest.raises(ValidationError, match="slot_reclaim"):
            PersistentStateSpec(
                state_id="bad_reset",
                tensor_name="buf",
                kind=kind,
                update_rule=rule,
                reset_policy="slot_reclaim",
            )


def test_state_spec_window_snapshot_and_invariant_validation() -> None:
    with pytest.raises(ValidationError, match="window_size >= 1"):
        PersistentStateSpec(
            state_id="conv_no_win",
            tensor_name="conv_buf",
            kind="conv_window",
            update_rule="append_window",
        )

    with pytest.raises(ValidationError, match="must not set `window_size`"):
        PersistentStateSpec(
            state_id="paged_with_win",
            tensor_name="kv_buf",
            kind="kv_history",
            update_rule="append_paged",
            window_size=8,
        )

    # Sliding-window KV cannot safely roll back with truncate_cursor alone, and ALL
    # append_window states (including kv_history and latent_kv) forbid slot_reclaim reset.
    with pytest.raises(ValidationError, match="rollback_policy"):
        PersistentStateSpec(
            state_id="win_kv_bad_rb",
            tensor_name="kv_win",
            kind="kv_history",
            update_rule="append_window",
            window_size=512,
            rollback_policy="truncate_cursor",
        )

    for win_kind in ("kv_history", "latent_kv", "conv_window"):
        with pytest.raises(ValidationError, match="slot_reclaim"):
            PersistentStateSpec(
                state_id=f"{win_kind}_bad_reset",
                tensor_name="win_buf",
                kind=win_kind,
                update_rule="append_window",
                window_size=4,
                reset_policy="slot_reclaim",
            )

    ok_win_kv = PersistentStateSpec(
        state_id="kv_win_ok",
        tensor_name="kv_win_buf",
        kind="kv_history",
        update_rule="append_window",
        window_size=512,
        reset_policy="zero_init",
        rollback_policy="snapshot_restore",
        rollback_snapshot_tensor="kv_win_snap",
    )
    assert ok_win_kv.reset_policy == "zero_init"

    with pytest.raises(ValidationError, match="rollback_snapshot_source"):
        PersistentStateSpec(
            state_id="ext_snap_bad_policy",
            tensor_name="gdn_buf",
            kind="gated_delta_net",
            update_rule="gated_delta_update",
            rollback_policy="none",
            rollback_snapshot_source="external_checkpoint",
        )

    with pytest.raises(ValidationError, match="must not declare `decode_writers`/`verify_writers`"):
        PersistentStateSpec(
            state_id="inv_bad_write",
            tensor_name="enc_kv",
            kind="invariant_cond",
            update_rule="write_once_prefill",
            decode_writers=("illegal_writer",),
        )

    with pytest.raises(ValidationError, match="expected `snapshot_restore`"):
        PersistentStateSpec(
            state_id="snap_without_policy",
            tensor_name="gdn_buf",
            kind="gated_delta_net",
            update_rule="gated_delta_update",
            rollback_policy="none",
            rollback_snapshot_tensor="gdn_snap",
        )

    with pytest.raises(ValidationError, match="must not alias live state tensor"):
        PersistentStateSpec(
            state_id="snap_self_alias",
            tensor_name="gdn_buf",
            kind="gated_delta_net",
            update_rule="gated_delta_update",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="gdn_buf",
        )

    with pytest.raises(ValidationError, match="duplicate node IDs"):
        PersistentStateSpec(
            state_id="dup_nodes",
            tensor_name="kv_buf",
            kind="kv_history",
            update_rule="append_paged",
            decode_readers=("a", "a"),
        )

    with pytest.raises(ValidationError, match="shape dimensions must all be > 0"):
        PersistentStateSpec(
            state_id="bad_shape",
            tensor_name="kv_buf",
            kind="kv_history",
            update_rule="append_paged",
            shape=(1, 0, 128),
        )


def test_cross_step_hybrid_program_verifies_and_isolates_arena() -> None:
    program = _build_hybrid_program()
    report = verify_cross_step_program(program)
    assert report.valid, f"Unexpected errors: {report.errors}"
    assert report.prefill_report.valid
    assert report.decode_report.valid
    assert report.verify_report is not None and report.verify_report.valid

    # Every persistent state + snapshot tensor must be strictly excluded from scratch ArenaMemoryPlan.
    protected = {st.tensor_name for st in program.states.values()} | {
        st.rollback_snapshot_tensor
        for st in program.states.values()
        if st.rollback_snapshot_tensor is not None
    }
    assert report.prefill_arena is not None
    assert report.decode_arena is not None
    assert report.verify_arena is not None

    for arena in (report.prefill_arena, report.decode_arena, report.verify_arena):
        assert protected.isdisjoint(arena.allocations.keys())
        assert arena.reused_slot_count >= 1
        assert arena.total_arena_bytes < arena.peak_without_reuse_bytes

    for st in program.states.values():
        assert st.tensor_name in report.prefill_arena.excluded_persistent_tensors
        assert st.tensor_name in report.decode_arena.excluded_persistent_tensors
        assert st.tensor_name in report.verify_arena.excluded_persistent_tensors
        if st.rollback_snapshot_tensor is not None:
            assert st.rollback_snapshot_tensor in report.verify_arena.excluded_persistent_tensors

    # Invariant state has prefill->decode and decode->verify transitions, never decode->decode mutation.
    inv_transitions = [t for t in report.transitions if t.state_id == "enc_cond"]
    assert {(t.from_phase, t.to_phase, t.mutated_in_target) for t in inv_transitions} == {
        ("prefill", "decode", False),
        ("decode", "verify", False),
    }
    # Mutable GDN state transitions across prefill->decode, decode->decode, and decode->verify.
    gdn_transitions = [t for t in report.transitions if t.state_id == "gdn_l3"]
    assert {(t.from_phase, t.to_phase, t.mutated_in_target) for t in gdn_transitions} == {
        ("prefill", "decode", True),
        ("decode", "decode", True),
        ("decode", "verify", True),
    }

    bound_decode = program.decode_graph.model_copy(update={"persistent_states": program.states})
    cpp = emit_cuda_graph_builder_cpp(bound_decode, report.decode_arena)
    assert "Externally bound persistent tensors" in cpp
    assert "buf_gdn_state_l3" not in cpp
    assert "buf_kv_pool_l0" not in cpp


def test_non_persistent_state_or_snapshot_buffer_is_rejected_by_verifier_and_arena() -> None:
    program = _build_hybrid_program()
    bad_dec_tensors = dict(program.decode_graph.tensors)
    bad_dec_tensors["gdn_state_l3"] = bad_dec_tensors["gdn_state_l3"].model_copy(
        update={"is_persistent": False}
    )
    bad_dec = program.decode_graph.model_copy(update={"tensors": bad_dec_tensors})
    bad_prog = program.model_copy(update={"decode_graph": bad_dec})

    report = verify_cross_step_program(bad_prog)
    assert not report.valid
    assert any("is_persistent=True" in err for err in report.errors)
    assert report.decode_arena is None

    with pytest.raises(ValueError, match="Cannot plan arena memory"):
        plan_arena_memory(bad_dec.model_copy(update={"persistent_states": program.states}))

    # Non-persistent or undersized snapshot tensor in verify graph must also be rejected.
    assert program.verify_graph is not None
    bad_ver_tensors = dict(program.verify_graph.tensors)
    bad_ver_tensors["gdn_state_l3_snap"] = bad_ver_tensors["gdn_state_l3_snap"].model_copy(
        update={"is_persistent": False}
    )
    bad_ver = program.verify_graph.model_copy(update={"tensors": bad_ver_tensors})
    report_snap = verify_cross_step_program(program.model_copy(update={"verify_graph": bad_ver}))
    assert not report_snap.valid
    assert any("Rollback snapshot tensor `gdn_state_l3_snap`" in err for err in report_snap.errors)

    small_ver_tensors = dict(program.verify_graph.tensors)
    small_ver_tensors["gdn_state_l3_snap"] = small_ver_tensors["gdn_state_l3_snap"].model_copy(
        update={"nbytes": 64}
    )
    small_ver = program.verify_graph.model_copy(update={"tensors": small_ver_tensors})
    report_small = verify_cross_step_program(program.model_copy(update={"verify_graph": small_ver}))
    assert not report_small.valid
    assert any("is smaller than state tensor" in err for err in report_small.errors)


def test_persistent_state_pdl_hazard_and_snapshot_after_mutation_rejected() -> None:
    program = _build_hybrid_program()
    bound_decode = program.decode_graph.model_copy(update={"persistent_states": program.states})

    # Turning dec_kv_append -> dec_paged_attn into PDL overlaps write and read on kv_pool_l0.
    with pytest.raises(ValueError, match="PDL-overlapping access"):
        mutate_set_edge_pdl(bound_decode, "dec_kv_append", "dec_paged_attn", enable_pdl=True)

    # Taking rollback snapshot AFTER mutating gdn_state_l3 must be rejected.
    assert program.verify_graph is not None
    reversed_edges = tuple(
        GraphEdge(src="ver_gdn", dst="ver_gdn_snap", kind="completion", reason="bad_snap_after_write")
        if (e.src == "ver_gdn_snap" and e.dst == "ver_gdn")
        else e
        for e in program.verify_graph.edges
    )
    bad_verify = program.verify_graph.model_copy(update={"edges": reversed_edges})
    report = verify_cross_step_program(program.model_copy(update={"verify_graph": bad_verify}))
    assert not report.valid
    assert any("must strictly complete before mutation node `ver_gdn`" in err for err in report.errors)


def test_concurrent_reads_on_invariant_state_allowed_while_unordered_write_rejected() -> None:
    tensors = {
        "x": TensorSpec(name="x", shape=(1, 1024), dtype="bf16", nbytes=2048, is_persistent=True),
        "enc_kv": TensorSpec(name="enc_kv", shape=(1, 8, 64, 64), dtype="bf16", nbytes=65536, is_persistent=True),
        "out_a": TensorSpec(name="out_a", shape=(1, 1024), dtype="bf16", nbytes=2048),
        "out_b": TensorSpec(name="out_b", shape=(1, 1024), dtype="bf16", nbytes=2048),
    }
    inv_state = PersistentStateSpec(
        state_id="enc_cond",
        tensor_name="enc_kv",
        kind="invariant_cond",
        update_rule="write_once_prefill",
        rollback_policy="immutable_noop",
        prefill_writers=("pf_enc",),
        decode_readers=("cross_a", "cross_b"),
    )
    decode_graph = StepGraphIR(
        step_name="parallel_inv_reads",
        step_phase="decode",
        tensors=tensors,
        persistent_states={"enc_cond": inv_state},
        nodes={
            "cross_a": KernelNode(node_id="cross_a", kernel_source_ref="ca.cu", reads=("x", "enc_kv"), writes=("out_a",)),
            "cross_b": KernelNode(node_id="cross_b", kernel_source_ref="cb.cu", reads=("x", "enc_kv"), writes=("out_b",)),
        },
        edges=(),
    )
    assert verify_step_graph(decode_graph).valid

    # Unordered concurrent write + read on mutable KV state must fail.
    kv_state = PersistentStateSpec(
        state_id="kv",
        tensor_name="kv_buf",
        kind="kv_history",
        update_rule="append_paged",
        prefill_writers=("pf_kv",),
        decode_readers=("attn",),
        decode_writers=("append",),
    )
    race_graph = StepGraphIR(
        step_name="unordered_kv",
        step_phase="decode",
        tensors={
            "x": TensorSpec(name="x", shape=(1, 1024), dtype="bf16", nbytes=2048, is_persistent=True),
            "kv_buf": TensorSpec(name="kv_buf", shape=(16, 16, 8, 128), dtype="bf16", nbytes=524288, is_persistent=True),
            "y": TensorSpec(name="y", shape=(1, 1024), dtype="bf16", nbytes=2048),
        },
        persistent_states={"kv": kv_state},
        nodes={
            "append": KernelNode(node_id="append", kernel_source_ref="app.cu", reads=("x",), writes=("kv_buf",)),
            "attn": KernelNode(node_id="attn", kernel_source_ref="attn.cu", reads=("x", "kv_buf"), writes=("y",)),
        },
        edges=(),
    )
    race_report = verify_step_graph(race_graph)
    assert not race_report.valid
    assert any("unordered or PDL-overlapping access" in err for err in race_report.errors)


def test_fuse_nodes_preserves_persistent_state_reads_and_remaps_bindings() -> None:
    program = _build_hybrid_program()
    bound_decode = program.decode_graph.model_copy(update={"persistent_states": program.states})

    fused, rec = mutate_fuse_nodes(
        bound_decode,
        "dec_kv_append",
        "dec_paged_attn",
        fused_id="dec_kv_append_and_attn",
    )
    assert "d0" in rec.eliminated_tensors
    assert "kv_pool_l0" not in rec.eliminated_tensors
    assert "kv_pool_l0" in fused.tensors

    merged_node = fused.nodes["dec_kv_append_and_attn"]
    assert "kv_pool_l0" in merged_node.reads
    assert "kv_pool_l0" in merged_node.writes
    assert fused.persistent_states["kv_l0"].decode_readers == ("dec_kv_append_and_attn",)
    assert fused.persistent_states["kv_l0"].decode_writers == ("dec_kv_append_and_attn",)

    assert verify_step_graph(fused).valid
    fused_arena = plan_arena_memory(fused)
    assert "kv_pool_l0" not in fused_arena.allocations
    assert "kv_pool_l0" in fused_arena.excluded_persistent_tensors


def test_cross_step_contract_mismatch_aliasing_and_policy_errors() -> None:
    program = _build_hybrid_program()

    # 1. Aliasing between two states' backing tensors.
    aliased_states = dict(program.states)
    aliased_states["lin_l4"] = aliased_states["lin_l4"].model_copy(
        update={"tensor_name": "gdn_state_l3"}
    )
    rep_alias = verify_cross_step_program(program.model_copy(update={"states": aliased_states}))
    assert not rep_alias.valid
    assert any("aliases tensor `gdn_state_l3`" in err for err in rep_alias.errors)

    # 2. Size mismatch between prefill and decode backing tensors.
    mismatch_dec_tensors = dict(program.decode_graph.tensors)
    mismatch_dec_tensors["kv_pool_l0"] = mismatch_dec_tensors["kv_pool_l0"].model_copy(
        update={"nbytes": 1024}
    )
    rep_size = verify_cross_step_program(
        program.model_copy(
            update={"decode_graph": program.decode_graph.model_copy(update={"tensors": mismatch_dec_tensors})}
        )
    )
    assert not rep_size.valid
    assert any("size mismatch between prefill" in err for err in rep_size.errors)

    # 3. Speculative rollback enabled while a state has rollback_policy='none'.
    no_rb_states = dict(program.states)
    no_rb_states["kv_l0"] = no_rb_states["kv_l0"].model_copy(update={"rollback_policy": "none"})
    rep_rb = verify_cross_step_program(program.model_copy(update={"states": no_rb_states}))
    assert not rep_rb.valid
    assert any("must not use rollback_policy `none`" in err for err in rep_rb.errors)

    # 4. Undeclared hidden writer in decode graph.
    hidden_dec_nodes = dict(program.decode_graph.nodes)
    hidden_dec_nodes["dec_cross_attn"] = hidden_dec_nodes["dec_cross_attn"].model_copy(
        update={"writes": ("enc_kv_cache",)}
    )
    rep_inv_mut = verify_cross_step_program(
        program.model_copy(
            update={"decode_graph": program.decode_graph.model_copy(update={"nodes": hidden_dec_nodes})}
        )
    )
    assert not rep_inv_mut.valid
    assert any("read-only in `decode` phase" in err for err in rep_inv_mut.errors)

    # 5. Orphan per-graph state not registered in CrossStepGraphProgram.states.
    orphan_state = PersistentStateSpec(
        state_id="orphan_kv",
        tensor_name="kv_pool_l0",
        kind="kv_history",
        update_rule="append_paged",
        prefill_writers=("pf_kv_write",),
        decode_readers=("dec_paged_attn",),
        decode_writers=("dec_kv_append",),
    )
    rep_orphan = verify_cross_step_program(
        program.model_copy(
            update={
                "decode_graph": program.decode_graph.model_copy(
                    update={"persistent_states": {"orphan_kv": orphan_state}}
                )
            }
        )
    )
    assert not rep_orphan.valid
    assert any("missing from CrossStepGraphProgram.states" in err for err in rep_orphan.errors)

    # 6. Wrong phase tag on decode_graph.
    rep_phase = verify_cross_step_program(
        program.model_copy(
            update={"decode_graph": program.decode_graph.model_copy(update={"step_phase": "prefill"})}
        )
    )
    assert not rep_phase.valid
    assert any("decode_graph must have step_phase `decode`" in err for err in rep_phase.errors)

    # 7. supports_prefix_cache=True with no prefix_cacheable states.
    no_apc_states = {
        sid: st.model_copy(update={"lifecycle": "request_lifetime"})
        for sid, st in program.states.items()
    }
    rep_apc = verify_cross_step_program(program.model_copy(update={"states": no_apc_states}))
    assert not rep_apc.valid
    assert any("declares no state with `lifecycle='prefix_cacheable'`" in err for err in rep_apc.errors)


def test_mixed_phase_chunked_prefill_and_decode_validation() -> None:
    st = PersistentStateSpec(
        state_id="gdn_mix",
        tensor_name="gdn_buf",
        kind="gated_delta_net",
        update_rule="gated_delta_update",
        lifecycle="chunk_persistent",
        reset_policy="zero_init",
        rollback_policy="none",
        dtype="fp32",
        prefill_writers=("pf_gdn",),
        prefill_readers=("pf_gdn",),
        decode_readers=("dec_gdn",),
        decode_writers=("dec_gdn",),
    )
    tensors = {
        "x": TensorSpec(name="x", shape=(1, 1024), dtype="bf16", nbytes=2048, is_persistent=True),
        "gdn_buf": TensorSpec(name="gdn_buf", shape=(1, 16, 128, 128), dtype="fp32", nbytes=1_048_576, is_persistent=True),
        "pf_y": TensorSpec(name="pf_y", shape=(1, 1024), dtype="bf16", nbytes=2048),
        "dec_y": TensorSpec(name="dec_y", shape=(1, 1024), dtype="bf16", nbytes=2048),
    }
    mixed_graph = derive_data_edges(
        StepGraphIR(
            step_name="mixed_step",
            step_phase="mixed",
            prefill_tokens=64,
            tensors=tensors,
            persistent_states={"gdn_mix": st},
            nodes={
                "pf_gdn": KernelNode(node_id="pf_gdn", kernel_source_ref="gdn_pf.cu", reads=("x", "gdn_buf"), writes=("gdn_buf", "pf_y")),
                "dec_gdn": KernelNode(node_id="dec_gdn", kernel_source_ref="gdn_dec.cu", reads=("x", "gdn_buf"), writes=("gdn_buf", "dec_y")),
            },
        )
    )
    assert verify_step_graph(mixed_graph).valid
    mixed_arena = plan_arena_memory(mixed_graph)
    assert "gdn_buf" not in mixed_arena.allocations
    assert "gdn_buf" in mixed_arena.excluded_persistent_tensors


def test_review_finding1_snapshot_capture_completeness_and_no_overwrite() -> None:
    program = _build_hybrid_program()
    assert program.verify_graph is not None

    # 1a. Unwritten snapshot (writes=()) must fail (stale snapshot hazard).
    stale_nodes = dict(program.verify_graph.nodes)
    stale_nodes["ver_gdn_snap"] = stale_nodes["ver_gdn_snap"].model_copy(update={"writes": ()})
    stale_verify = program.verify_graph.model_copy(update={"nodes": stale_nodes})
    rep_stale = verify_cross_step_program(program.model_copy(update={"verify_graph": stale_verify}))
    assert not rep_stale.valid
    assert any("stale snapshot hazard" in err for err in rep_stale.errors)

    # 1b. Snapshot writer that does NOT read live state must fail.
    bogus_nodes = dict(program.verify_graph.nodes)
    bogus_nodes["ver_gdn_snap"] = bogus_nodes["ver_gdn_snap"].model_copy(update={"reads": ("x_in",)})
    bogus_states = dict(program.states)
    bogus_states["gdn_l3"] = bogus_states["gdn_l3"].model_copy(update={"verify_readers": ("ver_gdn",)})
    bogus_verify = derive_data_edges(
        program.verify_graph.model_copy(update={"nodes": bogus_nodes, "edges": ()})
    )
    rep_bogus = verify_cross_step_program(
        program.model_copy(update={"states": bogus_states, "verify_graph": bogus_verify})
    )
    assert not rep_bogus.valid
    assert any("without reading live state `gdn_state_l3`" in err for err in rep_bogus.errors)

    # 1c. Extra overwrite of snapshot tensor by a second writer must fail.
    extra_nodes = dict(program.verify_graph.nodes)
    extra_nodes["ver_gdn_snap_clobber"] = KernelNode(
        node_id="ver_gdn_snap_clobber",
        kernel_source_ref="clobber.cu",
        reads=("x_in",),
        writes=("gdn_state_l3_snap",),
    )
    extra_verify = derive_data_edges(
        program.verify_graph.model_copy(update={"nodes": extra_nodes, "edges": ()})
    )
    rep_extra = verify_cross_step_program(program.model_copy(update={"verify_graph": extra_verify}))
    assert not rep_extra.valid
    assert any("multiple writer nodes" in err for err in rep_extra.errors)

    # 1d. Fusing snapshot capture into the live state mutation node is conservatively rejected.
    with pytest.raises(ValueError, match="also mutates live state `gdn_state_l3`"):
        mutate_program_fuse_nodes(
            program, "verify", "ver_gdn_snap", "ver_gdn", fused_id="ver_gdn_snap_and_mut"
        )

    # 1e. No verify_graph + supports_speculative_rollback=True must still enforce decode capture,
    #     and explicit external_checkpoint must pass when unmutated and fail if clobbered.
    gdn_state = PersistentStateSpec(
        state_id="gdn_only",
        tensor_name="gdn_buf",
        kind="gated_delta_net",
        update_rule="gated_delta_update",
        reset_policy="zero_init",
        rollback_policy="snapshot_restore",
        rollback_snapshot_tensor="gdn_snap",
        shape=(1, 4, 32, 32),
        dtype="fp32",
        prefill_writers=("pf_gdn",),
        decode_readers=("dec_gdn",),
        decode_writers=("dec_gdn",),
    )
    base_tensors = {
        "x": TensorSpec(name="x", shape=(1, 128), dtype="bf16", nbytes=256, is_persistent=True),
        "gdn_buf": TensorSpec(name="gdn_buf", shape=(1, 4, 32, 32), dtype="fp32", nbytes=16384, is_persistent=True),
        "gdn_snap": TensorSpec(name="gdn_snap", shape=(1, 4, 32, 32), dtype="fp32", nbytes=16384, is_persistent=True),
        "y": TensorSpec(name="y", shape=(1, 128), dtype="bf16", nbytes=256),
    }
    pf_g = derive_data_edges(
        StepGraphIR(
            step_name="pf",
            step_phase="prefill",
            tensors=base_tensors,
            nodes={"pf_gdn": KernelNode(node_id="pf_gdn", kernel_source_ref="pf.cu", reads=("x",), writes=("gdn_buf", "y"))},
        )
    )
    dec_no_snap = derive_data_edges(
        StepGraphIR(
            step_name="dec",
            step_phase="decode",
            tensors=base_tensors,
            nodes={"dec_gdn": KernelNode(node_id="dec_gdn", kernel_source_ref="dec.cu", reads=("x", "gdn_buf"), writes=("gdn_buf", "y"))},
        )
    )
    prog_no_snap = CrossStepGraphProgram(
        program_name="decode_only_rb",
        states={"gdn_only": gdn_state},
        prefill_graph=pf_g,
        decode_graph=dec_no_snap,
        supports_speculative_rollback=True,
    )
    rep_dec_stale = verify_cross_step_program(prog_no_snap)
    assert not rep_dec_stale.valid
    assert any("stale snapshot hazard" in err for err in rep_dec_stale.errors)

    # Explicit external_checkpoint succeeds when decode does not clobber gdn_snap.
    ext_state = gdn_state.model_copy(update={"rollback_snapshot_source": "external_checkpoint"})
    rep_ext_ok = verify_cross_step_program(
        prog_no_snap.model_copy(update={"states": {"gdn_only": ext_state}})
    )
    assert rep_ext_ok.valid, rep_ext_ok.errors

    # External checkpoint fails if an in-graph node overwrites gdn_snap.
    dec_clobber_ext = derive_data_edges(
        StepGraphIR(
            step_name="dec_clobber",
            step_phase="decode",
            tensors=base_tensors,
            nodes={
                "clobber": KernelNode(node_id="clobber", kernel_source_ref="c.cu", reads=("x",), writes=("gdn_snap",)),
                "dec_gdn": KernelNode(node_id="dec_gdn", kernel_source_ref="dec.cu", reads=("x", "gdn_buf"), writes=("gdn_buf", "y")),
            },
        )
    )
    rep_ext_bad = verify_cross_step_program(
        prog_no_snap.model_copy(update={"states": {"gdn_only": ext_state}, "decode_graph": dec_clobber_ext})
    )
    assert not rep_ext_bad.valid
    assert any("external rollback checkpoint" in err for err in rep_ext_bad.errors)


def test_review_finding2_dense_capacity_padding_shape_and_packed_layout() -> None:
    program = _build_hybrid_program()
    assert program.verify_graph is not None

    # 2a. Setting nbytes=1 across all 3 phases for fp32 (1,16,128,128) must fail.
    def _shrink(g: StepGraphIR, tname: str, nbytes: int) -> StepGraphIR:
        ts = dict(g.tensors)
        ts[tname] = ts[tname].model_copy(update={"nbytes": nbytes})
        return g.model_copy(update={"tensors": ts})

    shrunk = program.model_copy(
        update={
            "prefill_graph": _shrink(program.prefill_graph, "gdn_state_l3", 1),
            "decode_graph": _shrink(program.decode_graph, "gdn_state_l3", 1),
            "verify_graph": _shrink(program.verify_graph, "gdn_state_l3", 1),
        }
    )
    rep_shrunk = verify_cross_step_program(shrunk)
    assert not rep_shrunk.valid
    assert any("capacity (1 B) is smaller than required 1048576 B" in err for err in rep_shrunk.errors)

    # 2b. Padding above prod(shape) * itemsize is allowed.
    padded_bytes = 1_048_576 + 512
    padded = program.model_copy(
        update={
            "prefill_graph": _shrink(program.prefill_graph, "gdn_state_l3", padded_bytes),
            "decode_graph": _shrink(program.decode_graph, "gdn_state_l3", padded_bytes),
            "verify_graph": _shrink(
                _shrink(program.verify_graph, "gdn_state_l3", padded_bytes),
                "gdn_state_l3_snap",
                padded_bytes,
            ),
        }
    )
    assert verify_cross_step_program(padded).valid

    # 2c. Equal nbytes with different shape across phases must fail.
    reshaped_dec_tensors = dict(program.decode_graph.tensors)
    reshaped_dec_tensors["gdn_state_l3"] = reshaped_dec_tensors["gdn_state_l3"].model_copy(
        update={"shape": (1, 32, 64, 128)}
    )
    rep_reshape = verify_cross_step_program(
        program.model_copy(
            update={"decode_graph": program.decode_graph.model_copy(update={"tensors": reshaped_dec_tensors})}
        )
    )
    assert not rep_reshape.valid
    assert any("shape mismatch between prefill" in err for err in rep_reshape.errors)

    # 2d. Missing shape=() on backing tensor when state declares shape must fail.
    no_shape_tensors = dict(program.decode_graph.tensors)
    no_shape_tensors["gdn_state_l3"] = no_shape_tensors["gdn_state_l3"].model_copy(update={"shape": ()})
    rep_noshape = verify_cross_step_program(
        program.model_copy(
            update={"decode_graph": program.decode_graph.model_copy(update={"tensors": no_shape_tensors})}
        )
    )
    assert not rep_noshape.valid
    assert any("must also declare matching non-empty shape" in err for err in rep_noshape.errors)

    # 2e. Non-standard sub-byte dtype rejected under dense layout, accepted with packed_subbyte.
    subbyte_state = PersistentStateSpec(
        state_id="kv_fp4",
        tensor_name="kv_fp4_buf",
        kind="kv_history",
        update_rule="append_paged",
        shape=(16, 16, 8, 128),
        dtype="fp4_e2m1",
        prefill_writers=("pf",),
        decode_readers=("dec",),
        decode_writers=("dec",),
    )
    dense_bad = StepGraphIR(
        step_name="fp4_dense_bad",
        step_phase="decode",
        tensors={
            "x": TensorSpec(name="x", shape=(1, 64), dtype="bf16", nbytes=128, is_persistent=True),
            "kv_fp4_buf": TensorSpec(name="kv_fp4_buf", shape=(16, 16, 8, 128), dtype="fp4_e2m1", nbytes=131_072, is_persistent=True),
            "y": TensorSpec(name="y", shape=(1, 64), dtype="bf16", nbytes=128),
        },
        persistent_states={"kv_fp4": subbyte_state},
        nodes={"dec": KernelNode(node_id="dec", kernel_source_ref="d.cu", reads=("x", "kv_fp4_buf"), writes=("kv_fp4_buf", "y"))},
    )
    rep_fp4_dense = verify_step_graph(dense_bad)
    assert not rep_fp4_dense.valid
    assert any("incompatible dense dtype `fp4_e2m1`" in err for err in rep_fp4_dense.errors)

    packed_ok = dense_bad.model_copy(
        update={
            "tensors": {
                **dense_bad.tensors,
                "kv_fp4_buf": dense_bad.tensors["kv_fp4_buf"].model_copy(
                    update={"storage_layout": "packed_subbyte"}
                ),
            }
        }
    )
    assert verify_step_graph(packed_ok).valid


def test_review_round2_subbyte_bitwidth_disguised_dense_and_empty_shape() -> None:
    program = _build_hybrid_program()
    assert program.verify_graph is not None

    def _patch_tensor(g: StepGraphIR, tname: str, **updates: object) -> StepGraphIR:
        ts = dict(g.tensors)
        ts[tname] = ts[tname].model_copy(update=updates)
        return g.model_copy(update={"tensors": ts})

    # 1. Dense dtype (fp32) disguised as packed_subbyte with nbytes=1 must fail (round-tripped).
    disguised_raw = program.model_copy(
        update={
            "prefill_graph": _patch_tensor(
                program.prefill_graph, "gdn_state_l3", storage_layout="packed_subbyte", nbytes=1
            ),
            "decode_graph": _patch_tensor(
                program.decode_graph, "gdn_state_l3", storage_layout="packed_subbyte", nbytes=1
            ),
            "verify_graph": _patch_tensor(
                _patch_tensor(
                    program.verify_graph, "gdn_state_l3", storage_layout="packed_subbyte", nbytes=1
                ),
                "gdn_state_l3_snap",
                storage_layout="packed_subbyte",
                nbytes=1,
            ),
        }
    )
    disguised = CrossStepGraphProgram.model_validate(disguised_raw.model_dump())
    rep_disguised = verify_cross_step_program(disguised)
    assert not rep_disguised.valid
    assert any("uses dense dtype `fp32` and cannot declare `storage_layout='packed_subbyte'`" in err for err in rep_disguised.errors)

    # 2. fp4_e2m1 kv_l0 with packed_subbyte and nbytes=1 must fail (needs 524288 B for (64,16,8,128)).
    fp4_states = dict(program.states)
    fp4_states["kv_l0"] = fp4_states["kv_l0"].model_copy(update={"dtype": "fp4_e2m1"})
    fp4_under_raw = program.model_copy(
        update={
            "states": fp4_states,
            "prefill_graph": _patch_tensor(
                program.prefill_graph, "kv_pool_l0", dtype="fp4_e2m1", storage_layout="packed_subbyte", nbytes=1
            ),
            "decode_graph": _patch_tensor(
                program.decode_graph, "kv_pool_l0", dtype="fp4_e2m1", storage_layout="packed_subbyte", nbytes=1
            ),
            "verify_graph": _patch_tensor(
                program.verify_graph, "kv_pool_l0", dtype="fp4_e2m1", storage_layout="packed_subbyte", nbytes=1
            ),
        }
    )
    fp4_under = CrossStepGraphProgram.model_validate(fp4_under_raw.model_dump())
    rep_fp4_under = verify_cross_step_program(fp4_under)
    assert not rep_fp4_under.valid
    assert any("capacity (1 B) is smaller than required 524288 B" in err for err in rep_fp4_under.errors)

    # 3. Odd element counts for packed_subbyte: exact minimum, 1 byte short, and padded (live & snapshot).
    def _make_subbyte_verify(
        *, dtype: str, shape: tuple[int, ...], live_bytes: int, snap_bytes: int
    ) -> StepGraphIR:
        st = PersistentStateSpec(
            state_id="sub_state",
            tensor_name="sub_live",
            kind="conv_window",
            update_rule="append_window",
            window_size=3,
            reset_policy="zero_init",
            rollback_policy="snapshot_restore",
            rollback_snapshot_tensor="sub_snap",
            shape=shape,
            dtype=dtype,
            prefill_writers=("pf",),
            decode_readers=("ver_snap", "ver_step"),
            decode_writers=("ver_step",),
        )
        return derive_data_edges(
            StepGraphIR(
                step_name="sub_verify",
                step_phase="verify",
                tensors={
                    "x": TensorSpec(name="x", shape=(1, 16), dtype="bf16", nbytes=32, is_persistent=True),
                    "sub_live": TensorSpec(
                        name="sub_live",
                        shape=shape,
                        dtype=dtype,
                        nbytes=live_bytes,
                        storage_layout="packed_subbyte",
                        is_persistent=True,
                    ),
                    "sub_snap": TensorSpec(
                        name="sub_snap",
                        shape=shape,
                        dtype=dtype,
                        nbytes=snap_bytes,
                        storage_layout="packed_subbyte",
                        is_persistent=True,
                    ),
                    "y": TensorSpec(name="y", shape=(1, 16), dtype="bf16", nbytes=32),
                },
                persistent_states={"sub_state": st},
                nodes={
                    "ver_snap": KernelNode(node_id="ver_snap", kernel_source_ref="s.cu", reads=("sub_live",), writes=("sub_snap",)),
                    "ver_step": KernelNode(node_id="ver_step", kernel_source_ref="u.cu", reads=("x", "sub_live"), writes=("sub_live", "y")),
                },
            )
        )

    # fp4_e2m1 (4-bit), odd shape (3, 5) = 15 elems = 60 bits -> ceil(60/8) = 8 B.
    assert verify_step_graph(_make_subbyte_verify(dtype="fp4_e2m1", shape=(3, 5), live_bytes=8, snap_bytes=8)).valid
    assert verify_step_graph(_make_subbyte_verify(dtype="fp4_e2m1", shape=(3, 5), live_bytes=16, snap_bytes=16)).valid
    rep_live_short = verify_step_graph(_make_subbyte_verify(dtype="fp4_e2m1", shape=(3, 5), live_bytes=7, snap_bytes=8))
    assert not rep_live_short.valid
    assert any("capacity (7 B) is smaller than required 8 B" in err for err in rep_live_short.errors)
    rep_snap_short = verify_step_graph(_make_subbyte_verify(dtype="fp4_e2m1", shape=(3, 5), live_bytes=8, snap_bytes=7))
    assert not rep_snap_short.valid
    assert any("capacity (7 B) is smaller than required 8 B" in err for err in rep_snap_short.errors)

    # int2 (2-bit), odd shape (5,) = 10 bits -> ceil(10/8) = 2 B.
    assert verify_step_graph(_make_subbyte_verify(dtype="int2", shape=(5,), live_bytes=2, snap_bytes=2)).valid
    rep_int2_short = verify_step_graph(_make_subbyte_verify(dtype="int2", shape=(5,), live_bytes=1, snap_bytes=2))
    assert not rep_int2_short.valid
    assert any("capacity (1 B) is smaller than required 2 B" in err for err in rep_int2_short.errors)

    # Unknown sub-byte dtype must fail closed.
    rep_unknown_sub = verify_step_graph(_make_subbyte_verify(dtype="fp3_custom", shape=(4,), live_bytes=8, snap_bytes=8))
    assert not rep_unknown_sub.valid
    assert any("unsupported sub-byte dtype `fp3_custom`" in err for err in rep_unknown_sub.errors)

    # 4. All-empty shape (both state.shape=() and tensor.shape=()) must be rejected on executable persistent states.
    empty_shape_st = PersistentStateSpec(
        state_id="no_shape_kv",
        tensor_name="kv_empty_shape",
        kind="kv_history",
        update_rule="append_paged",
        dtype="bf16",
        prefill_writers=("pf",),
        decode_readers=("dec",),
        decode_writers=("dec",),
    )
    empty_shape_graph = StepGraphIR(
        step_name="empty_shape_decode",
        step_phase="decode",
        tensors={
            "x": TensorSpec(name="x", shape=(1, 16), dtype="bf16", nbytes=32, is_persistent=True),
            "kv_empty_shape": TensorSpec(name="kv_empty_shape", shape=(), dtype="bf16", nbytes=1, is_persistent=True),
            "y": TensorSpec(name="y", shape=(1, 16), dtype="bf16", nbytes=32),
        },
        persistent_states={"no_shape_kv": empty_shape_st},
        nodes={"dec": KernelNode(node_id="dec", kernel_source_ref="d.cu", reads=("x", "kv_empty_shape"), writes=("kv_empty_shape", "y"))},
    )
    rep_empty_shape = verify_step_graph(empty_shape_graph)
    assert not rep_empty_shape.valid
    assert any("must declare a non-empty `shape` so storage capacity can be verified" in err for err in rep_empty_shape.errors)


def test_review_finding3_local_binding_conflict_and_synchronized_program_fusion() -> None:
    program = _build_hybrid_program()

    # 3a. Local persistent_states binding conflict (ghost reader) must fail cross-step verification.
    ghost_kv = program.states["kv_l0"].model_copy(update={"decode_readers": ("ghost",)})
    dec_with_ghost = program.decode_graph.model_copy(update={"persistent_states": {"kv_l0": ghost_kv}})
    assert not verify_step_graph(dec_with_ghost).valid
    rep_ghost = verify_cross_step_program(program.model_copy(update={"decode_graph": dec_with_ghost}))
    assert not rep_ghost.valid
    assert any("`decode_readers` ('ghost',) conflicts" in err for err in rep_ghost.errors)

    # 3b. Unsynchronized single-graph fusion placed back into program must fail cross-step check.
    fused_dec_only, _ = mutate_fuse_nodes(
        program.decode_graph.model_copy(update={"persistent_states": program.states}),
        "dec_kv_append",
        "dec_paged_attn",
        fused_id="dec_kv_fused",
    )
    assert verify_step_graph(fused_dec_only).valid
    rep_unsynced = verify_cross_step_program(program.model_copy(update={"decode_graph": fused_dec_only}))
    assert not rep_unsynced.valid
    assert any("conflicts with CrossStepGraphProgram.states[`kv_l0`]" in err for err in rep_unsynced.errors)

    # 3c. Synchronized cross-step fusion via mutate_program_fuse_nodes updates both graph and states.
    fused_prog, rec = mutate_program_fuse_nodes(
        program,
        "decode",
        "dec_kv_append",
        "dec_paged_attn",
        fused_id="dec_kv_fused",
    )
    assert "d0" in rec.eliminated_tensors
    assert "kv_pool_l0" not in rec.eliminated_tensors
    assert fused_prog.states["kv_l0"].decode_readers == ("dec_kv_fused",)
    assert fused_prog.states["kv_l0"].decode_writers == ("dec_kv_fused",)
    assert fused_prog.states["kv_l0"].verify_readers == ("ver_paged_attn",)
    assert fused_prog.states["kv_l0"].verify_writers == ("ver_kv_append",)
    rep_fused = verify_cross_step_program(fused_prog)
    assert rep_fused.valid, rep_fused.errors
    assert rep_fused.decode_arena is not None
    assert "kv_pool_l0" not in rep_fused.decode_arena.allocations

    # 3d. Implicit verify fallback bindings stay intact when decode fuses nodes.
    shared_kv = PersistentStateSpec(
        state_id="kv_shared",
        tensor_name="kv_buf",
        kind="kv_history",
        update_rule="append_paged",
        rollback_policy="truncate_cursor",
        shape=(16, 16, 8, 128),
        dtype="bf16",
        prefill_writers=("pf_kv",),
        decode_readers=("attn",),
        decode_writers=("append",),
    )
    shared_tensors = {
        "x": TensorSpec(name="x", shape=(1, 128), dtype="bf16", nbytes=256, is_persistent=True),
        "kv_buf": TensorSpec(name="kv_buf", shape=(16, 16, 8, 128), dtype="bf16", nbytes=524_288, is_persistent=True),
        "t": TensorSpec(name="t", shape=(1, 128), dtype="bf16", nbytes=256),
        "y": TensorSpec(name="y", shape=(1, 128), dtype="bf16", nbytes=256),
    }
    step_nodes = {
        "append": KernelNode(node_id="append", kernel_source_ref="a.cu", reads=("x",), writes=("kv_buf", "t")),
        "attn": KernelNode(node_id="attn", kernel_source_ref="b.cu", reads=("t", "kv_buf"), writes=("y",)),
    }
    shared_prog = CrossStepGraphProgram(
        program_name="shared_verify_names",
        states={"kv_shared": shared_kv},
        prefill_graph=derive_data_edges(
            StepGraphIR(
                step_name="pf",
                step_phase="prefill",
                tensors=shared_tensors,
                nodes={"pf_kv": KernelNode(node_id="pf_kv", kernel_source_ref="p.cu", reads=("x",), writes=("kv_buf", "y"))},
            )
        ),
        decode_graph=derive_data_edges(
            StepGraphIR(step_name="dec", step_phase="decode", tensors=shared_tensors, nodes=step_nodes)
        ),
        verify_graph=derive_data_edges(
            StepGraphIR(step_name="ver", step_phase="verify", tensors=shared_tensors, nodes=step_nodes)
        ),
        supports_speculative_rollback=True,
    )
    assert verify_cross_step_program(shared_prog).valid
    fused_shared, _ = mutate_program_fuse_nodes(shared_prog, "decode", "append", "attn", fused_id="append_attn")
    assert fused_shared.states["kv_shared"].decode_readers == ("append_attn",)
    assert fused_shared.states["kv_shared"].verify_readers == ("attn",)
    assert fused_shared.states["kv_shared"].verify_writers == ("append",)
    assert verify_cross_step_program(fused_shared).valid


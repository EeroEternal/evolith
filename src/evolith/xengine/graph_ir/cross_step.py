from __future__ import annotations

from typing import Literal

from evolith.xengine.graph_ir.mutations import mutate_fuse_nodes
from evolith.xengine.graph_ir.spec import (
    ArenaMemoryPlan,
    CrossStepGraphProgram,
    CrossStepVerificationReport,
    GraphMutationRecord,
    PersistentStateSpec,
    StateTransitionEdge,
    StepGraphIR,
    StepPhase,
)
from evolith.xengine.graph_ir.verify import (
    _strict_completion_ancestors,
    _verify_snapshot_capture_in_step,
    plan_arena_memory,
    verify_step_graph,
)


def _state_contract_signature(
    spec: PersistentStateSpec,
) -> tuple[object, ...]:
    return (
        spec.state_id,
        spec.tensor_name,
        spec.kind,
        spec.update_rule,
        spec.lifecycle,
        spec.reset_policy,
        spec.rollback_policy,
        spec.rollback_snapshot_source,
        spec.window_size,
        spec.rollback_snapshot_tensor,
        spec.shape,
        spec.dtype,
    )


def _check_local_state_binding_conflicts(
    *,
    label: str,
    phase: StepPhase,
    sid: str,
    local_st: PersistentStateSpec,
    prog_st: PersistentStateSpec,
    errors: list[str],
) -> None:
    """Detect conflicts between a phase graph's local persistent_states bindings and program.states."""
    active_fields: tuple[str, ...]
    if phase == "prefill":
        active_fields = ("prefill_writers", "prefill_readers")
    elif phase == "decode":
        active_fields = ("decode_readers", "decode_writers")
    elif phase == "verify":
        local_eff_r = local_st.verify_readers or local_st.decode_readers
        prog_eff_r = prog_st.verify_readers or prog_st.decode_readers
        local_eff_w = local_st.verify_writers or local_st.decode_writers
        prog_eff_w = prog_st.verify_writers or prog_st.decode_writers
        if local_eff_r != prog_eff_r:
            errors.append(
                f"{label} persistent state `{sid}` effective verify readers {local_eff_r} conflict "
                f"with CrossStepGraphProgram.states[`{sid}`] {prog_eff_r}."
            )
        if local_eff_w != prog_eff_w:
            errors.append(
                f"{label} persistent state `{sid}` effective verify writers {local_eff_w} conflict "
                f"with CrossStepGraphProgram.states[`{sid}`] {prog_eff_w}."
            )
        active_fields = ()
    else:
        active_fields = (
            "prefill_writers",
            "prefill_readers",
            "decode_readers",
            "decode_writers",
        )

    for field in active_fields:
        local_val = getattr(local_st, field)
        prog_val = getattr(prog_st, field)
        if local_val != prog_val:
            errors.append(
                f"{label} persistent state `{sid}` `{field}` {local_val} conflicts with "
                f"CrossStepGraphProgram.states[`{sid}`] {prog_val}."
            )

    all_fields = (
        "prefill_writers",
        "prefill_readers",
        "decode_readers",
        "decode_writers",
        "verify_readers",
        "verify_writers",
    )
    for field in all_fields:
        if field in active_fields:
            continue
        local_val = getattr(local_st, field)
        prog_val = getattr(prog_st, field)
        if local_val and local_val != prog_val:
            errors.append(
                f"{label} persistent state `{sid}` `{field}` {local_val} conflicts with "
                f"CrossStepGraphProgram.states[`{sid}`] {prog_val}."
            )


def verify_cross_step_program(program: CrossStepGraphProgram) -> CrossStepVerificationReport:
    """Verify cross-step persistent state handoff, rollback/reset rules, and arena isolation."""
    errors: list[str] = []

    if program.prefill_graph.step_phase not in ("prefill", "mixed"):
        errors.append(
            f"Program `{program.program_name}` prefill_graph must have step_phase `prefill` "
            f"or `mixed`, got `{program.prefill_graph.step_phase}`."
        )
    if program.decode_graph.step_phase != "decode":
        errors.append(
            f"Program `{program.program_name}` decode_graph must have step_phase `decode`, "
            f"got `{program.decode_graph.step_phase}`."
        )
    if program.verify_graph is not None and program.verify_graph.step_phase != "verify":
        errors.append(
            f"Program `{program.program_name}` verify_graph must have step_phase `verify`, "
            f"got `{program.verify_graph.step_phase}`."
        )

    claimed_tensors: dict[str, str] = {}
    for key, st in program.states.items():
        if st.state_id != key:
            errors.append(
                f"Program `{program.program_name}` state key `{key}` does not match "
                f"`state_id` `{st.state_id}`."
            )
        prev_owner = claimed_tensors.get(st.tensor_name)
        if prev_owner is not None:
            errors.append(
                f"Program `{program.program_name}` state `{st.state_id}` aliases tensor "
                f"`{st.tensor_name}` already owned by `{prev_owner}`."
            )
        else:
            claimed_tensors[st.tensor_name] = st.state_id

        if st.rollback_snapshot_tensor is not None:
            snap_owner = claimed_tensors.get(st.rollback_snapshot_tensor)
            if snap_owner is not None:
                errors.append(
                    f"Program `{program.program_name}` state `{st.state_id}` snapshot tensor "
                    f"`{st.rollback_snapshot_tensor}` aliases tensor owned by `{snap_owner}`."
                )
            else:
                claimed_tensors[st.rollback_snapshot_tensor] = f"{st.state_id}.rollback_snapshot"

    phase_graphs: list[tuple[str, StepGraphIR]] = [
        ("prefill_graph", program.prefill_graph),
        ("decode_graph", program.decode_graph),
    ]
    if program.verify_graph is not None:
        phase_graphs.append(("verify_graph", program.verify_graph))

    # Reject orphan or conflicting per-graph persistent_states declarations (contract + bindings).
    for label, g in phase_graphs:
        for sid, local_st in g.persistent_states.items():
            if sid not in program.states:
                errors.append(
                    f"{label} declares persistent state `{sid}` missing from "
                    f"CrossStepGraphProgram.states."
                )
                continue
            prog_st = program.states[sid]
            if _state_contract_signature(local_st) != _state_contract_signature(prog_st):
                errors.append(
                    f"{label} persistent state `{sid}` contract conflicts with "
                    f"CrossStepGraphProgram.states[`{sid}`]."
                )
            _check_local_state_binding_conflicts(
                label=label,
                phase=g.step_phase,
                sid=sid,
                local_st=local_st,
                prog_st=prog_st,
                errors=errors,
            )

    bound_prefill = program.prefill_graph.model_copy(
        update={"persistent_states": dict(program.states)}
    )
    bound_decode = program.decode_graph.model_copy(
        update={"persistent_states": dict(program.states)}
    )
    bound_verify = (
        program.verify_graph.model_copy(update={"persistent_states": dict(program.states)})
        if program.verify_graph is not None
        else None
    )

    prefill_report = verify_step_graph(bound_prefill)
    decode_report = verify_step_graph(bound_decode)
    verify_report = verify_step_graph(bound_verify) if bound_verify is not None else None

    for err in prefill_report.errors:
        errors.append(f"[prefill] {err}")
    for err in decode_report.errors:
        errors.append(f"[decode] {err}")
    if verify_report is not None:
        for err in verify_report.errors:
            errors.append(f"[verify] {err}")

    require_rollback = program.supports_speculative_rollback or (program.verify_graph is not None)
    decode_strict_before = (
        _strict_completion_ancestors(bound_decode)
        if require_rollback and bound_verify is None and decode_report.topological_order
        else None
    )
    decode_readers_by_tensor: dict[str, set[str]] = {}
    decode_writers_by_tensor: dict[str, set[str]] = {}
    if decode_strict_before is not None:
        for nid, node in bound_decode.nodes.items():
            for tname in node.reads:
                decode_readers_by_tensor.setdefault(tname, set()).add(nid)
            for tname in node.writes:
                decode_writers_by_tensor.setdefault(tname, set()).add(nid)

    prefix_cacheable_count = 0
    transitions: list[StateTransitionEdge] = []

    for sid, st in program.states.items():
        if st.lifecycle == "prefix_cacheable":
            prefix_cacheable_count += 1

        pt = bound_prefill.tensors.get(st.tensor_name)
        dt = bound_decode.tensors.get(st.tensor_name)
        vt = bound_verify.tensors.get(st.tensor_name) if bound_verify is not None else None

        if pt is not None and dt is not None:
            if pt.dtype != dt.dtype:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` dtype mismatch between "
                    f"prefill (`{pt.dtype}`) and decode (`{dt.dtype}`)."
                )
            if pt.storage_layout != dt.storage_layout:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` storage_layout mismatch "
                    f"between prefill (`{pt.storage_layout}`) and decode (`{dt.storage_layout}`)."
                )
            if pt.shape != dt.shape:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` shape mismatch between "
                    f"prefill {pt.shape} and decode {dt.shape}."
                )
            if pt.nbytes != dt.nbytes:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` size mismatch between "
                    f"prefill ({pt.nbytes} B) and decode ({dt.nbytes} B)."
                )
        if pt is not None and vt is not None:
            if pt.dtype != vt.dtype:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` dtype mismatch between "
                    f"prefill (`{pt.dtype}`) and verify (`{vt.dtype}`)."
                )
            if pt.storage_layout != vt.storage_layout:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` storage_layout mismatch "
                    f"between prefill (`{pt.storage_layout}`) and verify (`{vt.storage_layout}`)."
                )
            if pt.shape != vt.shape:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` shape mismatch between "
                    f"prefill {pt.shape} and verify {vt.shape}."
                )
            if pt.nbytes != vt.nbytes:
                errors.append(
                    f"Persistent state `{sid}` tensor `{st.tensor_name}` size mismatch between "
                    f"prefill ({pt.nbytes} B) and verify ({vt.nbytes} B)."
                )

        if require_rollback:
            if st.rollback_policy == "none":
                errors.append(
                    f"Program `{program.program_name}` enables speculative rollback, so state "
                    f"`{sid}` (`{st.kind}`) must not use rollback_policy `none`."
                )
            if st.rollback_policy == "snapshot_restore":
                if st.rollback_snapshot_tensor is None:
                    errors.append(
                        f"Program `{program.program_name}` enables speculative rollback, so state "
                        f"`{sid}` (`{st.kind}`) with `snapshot_restore` must declare "
                        "`rollback_snapshot_tensor`."
                    )
                elif bound_verify is None:
                    if st.rollback_snapshot_tensor not in bound_decode.tensors:
                        errors.append(
                            f"Program `{program.program_name}` enables speculative rollback, so "
                            f"decode_graph must declare persistent snapshot tensor "
                            f"`{st.rollback_snapshot_tensor}` for state `{sid}`."
                        )
                    elif decode_strict_before is not None:
                        _verify_snapshot_capture_in_step(
                            spec=st,
                            actual_readers=decode_readers_by_tensor.get(st.tensor_name, set()),
                            actual_writers=decode_writers_by_tensor.get(st.tensor_name, set()),
                            snap_writers=decode_writers_by_tensor.get(
                                st.rollback_snapshot_tensor, set()
                            ),
                            strict_before=decode_strict_before,
                            require_capture=True,
                            errors=errors,
                        )

        if program.supports_prefix_cache and st.lifecycle == "prefix_cacheable":
            if not st.shape:
                errors.append(
                    f"Prefix-cacheable state `{sid}` must declare static `shape` for APC sizing."
                )
            if pt is not None and pt.nbytes <= 0:
                errors.append(
                    f"Prefix-cacheable state `{sid}` backing tensor `{st.tensor_name}` must "
                    "have `nbytes > 0`."
                )

        transitions.append(
            StateTransitionEdge(
                state_id=sid,
                tensor_name=st.tensor_name,
                kind=st.kind,
                update_rule=st.update_rule,
                from_phase=bound_prefill.step_phase,
                to_phase="decode",
                producer_nodes=st.prefill_writers,
                consumer_nodes=st.decode_readers,
                mutated_in_target=bool(st.decode_writers),
            )
        )
        if st.kind != "invariant_cond":
            transitions.append(
                StateTransitionEdge(
                    state_id=sid,
                    tensor_name=st.tensor_name,
                    kind=st.kind,
                    update_rule=st.update_rule,
                    from_phase="decode",
                    to_phase="decode",
                    producer_nodes=st.decode_writers,
                    consumer_nodes=st.decode_readers,
                    mutated_in_target=True,
                )
            )
        if bound_verify is not None:
            v_readers = st.verify_readers or st.decode_readers
            v_writers = st.verify_writers or st.decode_writers
            transitions.append(
                StateTransitionEdge(
                    state_id=sid,
                    tensor_name=st.tensor_name,
                    kind=st.kind,
                    update_rule=st.update_rule,
                    from_phase="decode",
                    to_phase="verify",
                    producer_nodes=st.decode_writers or st.prefill_writers,
                    consumer_nodes=v_readers,
                    mutated_in_target=bool(v_writers),
                )
            )

    if program.supports_prefix_cache and prefix_cacheable_count == 0:
        errors.append(
            f"Program `{program.program_name}` sets `supports_prefix_cache=True` but declares "
            "no state with `lifecycle='prefix_cacheable'`."
        )

    prefill_arena: ArenaMemoryPlan | None = None
    decode_arena: ArenaMemoryPlan | None = None
    verify_arena: ArenaMemoryPlan | None = None
    protected_names = set(claimed_tensors.keys())

    if prefill_report.valid:
        prefill_arena = plan_arena_memory(bound_prefill)
        leaked = sorted(protected_names.intersection(prefill_arena.allocations))
        if leaked:
            errors.append(
                f"Prefill ArenaMemoryPlan illegally allocated persistent state tensor(s): {leaked}."
            )
    if decode_report.valid:
        decode_arena = plan_arena_memory(bound_decode)
        leaked = sorted(protected_names.intersection(decode_arena.allocations))
        if leaked:
            errors.append(
                f"Decode ArenaMemoryPlan illegally allocated persistent state tensor(s): {leaked}."
            )
    if bound_verify is not None and verify_report is not None and verify_report.valid:
        verify_arena = plan_arena_memory(bound_verify)
        leaked = sorted(protected_names.intersection(verify_arena.allocations))
        if leaked:
            errors.append(
                f"Verify ArenaMemoryPlan illegally allocated persistent state tensor(s): {leaked}."
            )

    return CrossStepVerificationReport(
        valid=not errors,
        prefill_report=prefill_report,
        decode_report=decode_report,
        verify_report=verify_report,
        transitions=tuple(transitions),
        prefill_arena=prefill_arena,
        decode_arena=decode_arena,
        verify_arena=verify_arena,
        errors=errors,
    )


def mutate_program_fuse_nodes(
    program: CrossStepGraphProgram,
    phase: Literal["prefill", "decode", "verify"],
    node_a_id: str,
    node_b_id: str,
    *,
    fused_id: str | None = None,
    fused_source_ref: str | None = None,
) -> tuple[CrossStepGraphProgram, GraphMutationRecord]:
    """Fuse two nodes in one phase of a CrossStepGraphProgram and synchronize program.states."""
    if phase == "prefill":
        target_graph = program.prefill_graph
        attr_name = "prefill_graph"
    elif phase == "decode":
        target_graph = program.decode_graph
        attr_name = "decode_graph"
    elif phase == "verify":
        if program.verify_graph is None:
            raise ValueError(
                f"Program `{program.program_name}` has no `verify_graph` to fuse nodes in."
            )
        target_graph = program.verify_graph
        attr_name = "verify_graph"
    else:
        raise ValueError(f"Unsupported program phase for node fusion: {phase!r}")

    had_local_states = bool(target_graph.persistent_states)
    bound_target = target_graph.model_copy(update={"persistent_states": dict(program.states)})
    fused_target, rec = mutate_fuse_nodes(
        bound_target,
        node_a_id,
        node_b_id,
        fused_id=fused_id,
        fused_source_ref=fused_source_ref,
    )

    merged_id = fused_id or f"{node_a_id}__{node_b_id}_fused"

    def _remap(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(merged_id if nid in (node_a_id, node_b_id) else nid for nid in items)
        )

    updated_states: dict[str, PersistentStateSpec] = {}
    for sid, st in program.states.items():
        if phase == "prefill":
            updated_states[sid] = st.model_copy(
                update={
                    "prefill_writers": _remap(st.prefill_writers),
                    "prefill_readers": _remap(st.prefill_readers),
                }
            )
        elif phase == "decode":
            updates: dict[str, tuple[str, ...]] = {
                "decode_readers": _remap(st.decode_readers),
                "decode_writers": _remap(st.decode_writers),
            }
            # Preserve verify_graph fallback bindings if verify_readers/verify_writers were implicit.
            if program.verify_graph is not None and not (st.verify_readers or st.verify_writers):
                updates["verify_readers"] = st.decode_readers
                updates["verify_writers"] = st.decode_writers
            updated_states[sid] = st.model_copy(update=updates)
        else:
            base_ver_r = st.verify_readers or st.decode_readers
            base_ver_w = st.verify_writers or st.decode_writers
            updated_states[sid] = st.model_copy(
                update={
                    "verify_readers": _remap(base_ver_r),
                    "verify_writers": _remap(base_ver_w),
                }
            )

    new_target_graph = fused_target.model_copy(
        update={"persistent_states": dict(updated_states) if had_local_states else {}}
    )
    candidate_updates: dict[str, object] = {
        "states": updated_states,
        attr_name: new_target_graph,
    }
    # Synchronize any other phase graphs that opted into local persistent_states mirrors.
    for other_attr in ("prefill_graph", "decode_graph", "verify_graph"):
        if other_attr == attr_name:
            continue
        other_g = getattr(program, other_attr)
        if other_g is not None and other_g.persistent_states:
            candidate_updates[other_attr] = other_g.model_copy(
                update={
                    "persistent_states": {
                        sid: updated_states[sid]
                        for sid in other_g.persistent_states
                        if sid in updated_states
                    }
                }
            )

    candidate = program.model_copy(update=candidate_updates)
    report = verify_cross_step_program(candidate)
    if not report.valid:
        raise ValueError(
            "Cross-step node fusion rejected by verifier: " + "; ".join(report.errors)
        )
    return candidate, rec


def emit_cuda_graph_builder_cpp(
    graph: StepGraphIR,
    memory_plan: ArenaMemoryPlan,
) -> str:
    """Emit direct CUDA Graph API C++ builder code (bypassing implicit stream capture)."""
    report = verify_step_graph(graph)
    if not report.valid:
        raise ValueError("Cannot emit CUDA Graph C++ for invalid StepGraphIR: " + "; ".join(report.errors))

    lines: list[str] = [
        f"// Auto-generated direct CUDA Graph builder for step `{graph.step_name}` ({graph.model_id})",
        f"// Phase={graph.step_phase}, Batch={graph.batch_size}, PrefillTokens={graph.prefill_tokens}, "
        f"ArenaBytes={memory_plan.total_arena_bytes} (reused_slots={memory_plan.reused_slot_count})",
        "#include <cuda_runtime.h>",
        "",
        f"cudaError_t build_{graph.step_name}_graph(cudaGraph_t* out_graph, void* arena_base) {{",
        "  cudaGraph_t g = nullptr;",
        "  cudaError_t err = cudaGraphCreate(&g, 0);",
        "  if (err != cudaSuccess) return err;",
        "",
    ]

    if memory_plan.excluded_persistent_tensors:
        lines.append(
            "  // Externally bound persistent tensors (never arena-allocated): "
            + ", ".join(memory_plan.excluded_persistent_tensors)
        )
        lines.append("")

    for tname, alloc in sorted(memory_plan.allocations.items()):
        lines.append(
            f"  void* buf_{tname} = static_cast<char*>(arena_base) + {alloc.offset_bytes}ULL; "
            f"// {alloc.size_bytes} B"
        )
    lines.append("")

    for nid in report.topological_order:
        node = graph.nodes[nid]
        lines.append(
            f"  cudaGraphNode_t node_{nid} = nullptr; "
            f"// {node.op_kind}: {node.kernel_source_ref}"
        )
        lines.append(
            f"  // cudaGraphAddKernelNode(&node_{nid}, g, nullptr, 0, &params_{nid});"
        )
    lines.append("")

    for edge in graph.edges:
        if edge.kind == "programmatic":
            lines.extend(
                [
                    "  {",
                    "    cudaGraphEdgeData edge_data{};",
                    "    edge_data.type = cudaGraphDependencyTypeProgrammatic;",
                    f"    err = cudaGraphAddDependencies(g, &node_{edge.src}, &node_{edge.dst}, &edge_data, 1);",
                    "    if (err != cudaSuccess) return err;",
                    "  }",
                ]
            )
        else:
            lines.extend(
                [
                    f"  err = cudaGraphAddDependencies(g, &node_{edge.src}, &node_{edge.dst}, 1); // {edge.kind}: {edge.reason}",
                    "  if (err != cudaSuccess) return err;",
                ]
            )

    lines.extend(
        [
            "  *out_graph = g;",
            "  return cudaSuccess;",
            "}",
        ]
    )
    return "\n".join(lines)



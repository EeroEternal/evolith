from __future__ import annotations

from collections.abc import Sequence

from evolith.xengine.graph_ir.spec import (
    ComposedGraphResult,
    EdgeKind,
    GraphEdge,
    GraphMutationOp,
    GraphMutationRecord,
    KernelNode,
    StepGraphIR,
)
from evolith.xengine.graph_ir.verify import (
    plan_arena_memory,
    verify_step_graph,
)


def mutate_set_edge_pdl(
    graph: StepGraphIR,
    src: str,
    dst: str,
    *,
    enable_pdl: bool = True,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    """Toggle a dependency edge between `completion` and hardware `programmatic` (PDL)."""
    target_kind: EdgeKind = "programmatic" if enable_pdl else "completion"
    found = False
    new_edges: list[GraphEdge] = []
    for edge in graph.edges:
        if edge.src == src and edge.dst == dst:
            found = True
            new_edges.append(
                edge.model_copy(
                    update={
                        "kind": target_kind,
                        "reason": "pdl_overlap" if enable_pdl else "data_dep",
                    }
                )
            )
        else:
            new_edges.append(edge)

    if not found:
        raise ValueError(f"Edge `{src} -> {dst}` not found in StepGraphIR `{graph.step_name}`.")

    candidate = graph.model_copy(update={"edges": tuple(new_edges)})
    report = verify_step_graph(candidate)
    if not report.valid:
        raise ValueError("PDL mutation rejected by verifier: " + "; ".join(report.errors))

    return candidate, GraphMutationRecord(
        kind="set_edge_pdl",
        summary=f"Set edge `{src} -> {dst}` to `{target_kind}`",
        touched_nodes=(src, dst),
    )


def mutate_fuse_nodes(
    graph: StepGraphIR,
    node_a_id: str,
    node_b_id: str,
    *,
    fused_id: str | None = None,
    fused_source_ref: str | None = None,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    """Fuse two adjacent nodes `(node_a, node_b)` into one kernel, dropping internal-only scratch tensors."""
    if node_a_id not in graph.nodes or node_b_id not in graph.nodes:
        raise ValueError(f"Cannot fuse unknown nodes `{node_a_id}` and `{node_b_id}`.")
    if node_a_id == node_b_id:
        raise ValueError("Cannot fuse a node with itself.")

    a = graph.nodes[node_a_id]
    b = graph.nodes[node_b_id]
    merged_id = fused_id or f"{node_a_id}__{node_b_id}_fused"
    if merged_id in graph.nodes:
        raise ValueError(f"Fused node ID `{merged_id}` already exists in graph.")

    # Identify scratch tensors produced by A and consumed ONLY by B (no other readers).
    other_readers: set[str] = set()
    for nid, n in graph.nodes.items():
        if nid not in (node_a_id, node_b_id):
            other_readers.update(n.reads)

    eliminated: list[str] = []
    for tname in a.writes:
        spec = graph.tensors.get(tname)
        if (
            spec is not None
            and not spec.is_persistent
            and tname in b.reads
            and tname not in other_readers
            and tname not in b.writes
        ):
            eliminated.append(tname)

    eliminated_set = set(eliminated)
    merged_reads = tuple(
        dict.fromkeys(
            [t for t in a.reads if t not in eliminated_set]
            + [
                t
                for t in b.reads
                if t not in eliminated_set
                and (
                    t not in a.writes
                    or (t in graph.tensors and graph.tensors[t].is_persistent)
                )
            ]
        )
    )
    merged_writes = tuple(
        dict.fromkeys(
            [t for t in a.writes if t not in eliminated_set] + list(b.writes)
        )
    )
    merged_node = KernelNode(
        node_id=merged_id,
        op_kind="fused_compute_comm"
        if "fused_compute_comm" in (a.op_kind, b.op_kind)
        else a.op_kind,
        kernel_source_ref=fused_source_ref or f"{a.kernel_source_ref}+{b.kernel_source_ref}",
        reads=merged_reads,
        writes=merged_writes,
        estimated_us=round(a.estimated_us + b.estimated_us, 4),
        sm_occupancy_class="heavy"
        if "heavy" in (a.sm_occupancy_class, b.sm_occupancy_class)
        else a.sm_occupancy_class,
        supports_pdl=a.supports_pdl,
        triggers_pdl=b.triggers_pdl,
        can_inline_comm=a.can_inline_comm or b.can_inline_comm,
        fused_from=(*(a.fused_from or (node_a_id,)), *(b.fused_from or (node_b_id,))),
    )

    new_nodes: dict[str, KernelNode] = {}
    inserted = False
    for nid, n in graph.nodes.items():
        if nid in (node_a_id, node_b_id):
            if not inserted:
                new_nodes[merged_id] = merged_node
                inserted = True
            continue
        new_nodes[nid] = n

    new_tensors = {k: v for k, v in graph.tensors.items() if k not in eliminated_set}
    rewired_edges: dict[tuple[str, str], GraphEdge] = {}
    for e in graph.edges:
        nsrc = merged_id if e.src in (node_a_id, node_b_id) else e.src
        ndst = merged_id if e.dst in (node_a_id, node_b_id) else e.dst
        if nsrc == ndst:
            continue
        # Conservatively keep completion if colliding edges disagree.
        prev = rewired_edges.get((nsrc, ndst))
        if prev is None or prev.kind == "programmatic":
            rewired_edges[(nsrc, ndst)] = e.model_copy(update={"src": nsrc, "dst": ndst})

    def _remap_nodes(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(merged_id if nid in (node_a_id, node_b_id) else nid for nid in items)
        )

    new_persistent_states = {
        sid: st.model_copy(
            update={
                "prefill_writers": _remap_nodes(st.prefill_writers),
                "prefill_readers": _remap_nodes(st.prefill_readers),
                "decode_readers": _remap_nodes(st.decode_readers),
                "decode_writers": _remap_nodes(st.decode_writers),
                "verify_readers": _remap_nodes(st.verify_readers),
                "verify_writers": _remap_nodes(st.verify_writers),
            }
        )
        for sid, st in graph.persistent_states.items()
    }

    candidate = graph.model_copy(
        update={
            "nodes": new_nodes,
            "tensors": new_tensors,
            "persistent_states": new_persistent_states,
            "edges": tuple(rewired_edges.values()),
        }
    )
    report = verify_step_graph(candidate)
    if not report.valid:
        raise ValueError("Node fusion rejected by verifier: " + "; ".join(report.errors))

    return candidate, GraphMutationRecord(
        kind="fuse_nodes",
        summary=f"Fused `{node_a_id}` + `{node_b_id}` -> `{merged_id}` (dropped {len(eliminated)} scratch tensors)",
        touched_nodes=(node_a_id, node_b_id),
        eliminated_tensors=tuple(eliminated),
    )


def mutate_inline_comm(
    graph: StepGraphIR,
    compute_node_id: str,
    comm_node_id: str,
    *,
    peer_buffer_tensor: str,
    fused_id: str | None = None,
    fused_source_ref: str | None = None,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    """Replace `Compute -> Collective` with a single `fused_compute_comm` node writing peer memory."""
    if compute_node_id not in graph.nodes or comm_node_id not in graph.nodes:
        raise ValueError(f"Unknown nodes `{compute_node_id}` or `{comm_node_id}`.")
    comp = graph.nodes[compute_node_id]
    comm = graph.nodes[comm_node_id]
    if comm.op_kind != "collective":
        raise ValueError(f"Node `{comm_node_id}` has op_kind `{comm.op_kind}`, expected `collective`.")
    if not comp.can_inline_comm:
        raise ValueError(
            f"Compute node `{compute_node_id}` does not declare `can_inline_comm=True`."
        )
    peer_spec = graph.tensors.get(peer_buffer_tensor)
    if peer_spec is None or not peer_spec.is_peer_mapped:
        raise ValueError(
            f"Tensor `{peer_buffer_tensor}` must be declared with `is_peer_mapped=True`."
        )

    merged_id = fused_id or f"{compute_node_id}_peer_write"
    inlined_graph, rec = mutate_fuse_nodes(
        graph,
        compute_node_id,
        comm_node_id,
        fused_id=merged_id,
        fused_source_ref=fused_source_ref or f"{comp.kernel_source_ref}#peer_write",
    )
    node = inlined_graph.nodes[merged_id]
    writes = tuple(dict.fromkeys((*node.writes, peer_buffer_tensor)))
    updated_node = node.model_copy(
        update={
            "op_kind": "fused_compute_comm",
            "writes": writes,
            "triggers_pdl": True,
        }
    )
    new_nodes = dict(inlined_graph.nodes)
    new_nodes[merged_id] = updated_node
    candidate = inlined_graph.model_copy(update={"nodes": new_nodes})
    report = verify_step_graph(candidate)
    if not report.valid:
        raise ValueError("Inline-comm mutation rejected by verifier: " + "; ".join(report.errors))

    return candidate, GraphMutationRecord(
        kind="inline_comm",
        summary=(
            f"Inlined collective `{comm_node_id}` into `{compute_node_id}` -> `{merged_id}` "
            f"via peer-mapped `{peer_buffer_tensor}`"
        ),
        touched_nodes=(compute_node_id, comm_node_id),
        eliminated_tensors=rec.eliminated_tensors,
    )


def mutate_add_defer_edge(
    graph: StepGraphIR,
    heavy_node_id: str,
    light_node_id: str,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    """Insert an explicit SM-contention deferral edge `heavy -> light` between independent nodes."""
    if heavy_node_id not in graph.nodes or light_node_id not in graph.nodes:
        raise ValueError(f"Unknown nodes `{heavy_node_id}` or `{light_node_id}`.")
    for e in graph.edges:
        if e.src == heavy_node_id and e.dst == light_node_id:
            raise ValueError(f"Edge `{heavy_node_id} -> {light_node_id}` already exists.")

    candidate = graph.model_copy(
        update={
            "edges": (
                *graph.edges,
                GraphEdge(
                    src=heavy_node_id,
                    dst=light_node_id,
                    kind="defer",
                    reason="sm_deferral",
                ),
            )
        }
    )
    report = verify_step_graph(candidate)
    if not report.valid:
        raise ValueError("SM-deferral edge rejected by verifier: " + "; ".join(report.errors))

    return candidate, GraphMutationRecord(
        kind="add_defer_edge",
        summary=f"Deferred `{light_node_id}` behind `{heavy_node_id}` to prevent SM/SMEM contention",
        touched_nodes=(heavy_node_id, light_node_id),
    )


def mutate_remove_defer_edge(
    graph: StepGraphIR,
    src: str,
    dst: str,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    """Remove an explicit `defer` edge to restore concurrent execution."""
    new_edges: list[GraphEdge] = []
    removed = False
    for e in graph.edges:
        if e.src == src and e.dst == dst and e.kind == "defer":
            removed = True
            continue
        new_edges.append(e)
    if not removed:
        raise ValueError(f"No explicit `defer` edge `{src} -> {dst}` found to remove.")

    candidate = graph.model_copy(update={"edges": tuple(new_edges)})
    report = verify_step_graph(candidate)
    if not report.valid:
        raise ValueError("Defer-edge removal rejected by verifier: " + "; ".join(report.errors))

    return candidate, GraphMutationRecord(
        kind="remove_defer_edge",
        summary=f"Removed SM-deferral edge `{src} -> {dst}` to restore concurrency",
        touched_nodes=(src, dst),
    )


def _apply_mutation_op(
    graph: StepGraphIR,
    op: GraphMutationOp,
) -> tuple[StepGraphIR, GraphMutationRecord]:
    if op.kind == "set_edge_pdl":
        return mutate_set_edge_pdl(graph, op.src, op.dst, enable_pdl=op.enable_pdl)
    if op.kind == "fuse_nodes":
        return mutate_fuse_nodes(
            graph, op.src, op.dst, fused_id=op.fused_id, fused_source_ref=op.fused_source_ref
        )
    if op.kind == "inline_comm":
        return mutate_inline_comm(
            graph,
            op.src,
            op.dst,
            peer_buffer_tensor=op.peer_buffer_tensor,
            fused_id=op.fused_id,
            fused_source_ref=op.fused_source_ref,
        )
    if op.kind == "add_defer_edge":
        return mutate_add_defer_edge(graph, op.src, op.dst)
    if op.kind == "remove_defer_edge":
        return mutate_remove_defer_edge(graph, op.src, op.dst)
    raise ValueError(f"Unsupported graph mutation kind: {op.kind}")


def compose_graph_mutations(
    base: StepGraphIR,
    ops: Sequence[GraphMutationOp],
) -> ComposedGraphResult:
    """Zero-token orthogonal composition of verified graph mutations onto `base`."""
    claimed_nodes: set[str] = set()
    for op in ops:
        op_nodes = {n for n in (op.src, op.dst) if n}
        overlap = claimed_nodes & op_nodes
        if overlap:
            raise ValueError(
                f"Non-orthogonal graph mutations share node(s) {sorted(overlap)}; "
                "cannot auto-compose without conflict resolution."
            )
        claimed_nodes.update(op_nodes)

    current = base
    records: list[GraphMutationRecord] = []
    for op in ops:
        current, rec = _apply_mutation_op(current, op)
        records.append(rec)

    verification = verify_step_graph(current)
    if not verification.valid:
        raise ValueError("Composed StepGraphIR failed verification: " + "; ".join(verification.errors))
    memory_plan = plan_arena_memory(current)
    return ComposedGraphResult(
        composed_graph=current,
        verification=verification,
        memory_plan=memory_plan,
        applied_records=tuple(records),
    )



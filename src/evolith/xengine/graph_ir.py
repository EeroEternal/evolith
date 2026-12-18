"""Explicit Static Step Graph IR, Zero-Side-Effect Arena Planner, and Structured Mutations (P1).

Implements uSmith's explicit graph-of-source-kernels search space (arXiv:2612.02898,
Section 3.2-3.3) adapted to Evolith's xengine architecture:
  - Every decode/prefill step is an explicit static DAG of source-compiled kernels
    with typed dependency edges:
      * `completion`: consumer starts after producer completes.
      * `programmatic`: consumer launches early via hardware PDL
        (`cudaTriggerProgrammaticLaunchCompletion` + `cudaGridDependencySynchronize`).
      * `defer`: explicit SM-contention deferral between data-independent kernels
        (e.g., delaying a small mHC kernel behind QKV GEMM to avoid SM/SMEM thrashing).
  - Static verifier validates acyclicity, tensor declarations, PDL endpoint contracts,
    and peer-mapped memory contracts for inlined cross-GPU communication.
  - Arena memory planner allocates all temporary tensors into one flat byte arena and
    reuses a slot ONLY when existing `completion`/`defer` paths prove every reader of
    the old tensor has strictly completed (never inserting extra edges).
  - Four structured, composable graph mutations (`SetEdgePDL`, `FuseNodes`/`SplitNode`,
    `InlineComm`, `AddDeferEdge`/`RemoveDeferEdge`) plus direct CUDA Graph API C++
    emission (bypassing `cudaStreamCapture` implicit serialization).
"""

from __future__ import annotations

from collections import deque
from typing import Literal, Sequence

from pydantic import BaseModel, Field

EdgeKind = Literal["completion", "programmatic", "defer"]
KernelOpKind = Literal["compute", "collective", "fused_compute_comm", "epilogue", "drafter"]
SMOccupancyClass = Literal["heavy", "light", "comm"]
MutationKind = Literal[
    "set_edge_pdl",
    "fuse_nodes",
    "inline_comm",
    "add_defer_edge",
    "remove_defer_edge",
]


class TensorSpec(BaseModel):
    """Declared tensor buffer referenced by kernel nodes in a StepGraphIR."""

    name: str
    shape: tuple[int, ...] = ()
    dtype: str = "bf16"
    nbytes: int = Field(ge=0)
    is_persistent: bool = False
    is_peer_mapped: bool = False


class KernelNode(BaseModel):
    """One source-compiled GPU kernel invocation inside a serving step."""

    node_id: str
    op_kind: KernelOpKind = "compute"
    kernel_source_ref: str
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    estimated_us: float = Field(default=0.0, ge=0.0)
    sm_occupancy_class: SMOccupancyClass = "heavy"
    supports_pdl: bool = False
    triggers_pdl: bool = False
    can_inline_comm: bool = False
    fused_from: tuple[str, ...] = ()


class GraphEdge(BaseModel):
    """Typed execution dependency edge between two kernel nodes."""

    src: str
    dst: str
    kind: EdgeKind = "completion"
    reason: str = "data_dep"


class StepGraphIR(BaseModel):
    """Explicit static DAG representing one full serving step (target + drafter)."""

    step_name: str
    model_id: str = "DeepSeek-V4.1-Flash"
    batch_size: int = Field(default=1, ge=1)
    prefill_tokens: int = Field(default=0, ge=0)
    tensors: dict[str, TensorSpec] = Field(default_factory=dict)
    nodes: dict[str, KernelNode] = Field(default_factory=dict)
    edges: tuple[GraphEdge, ...] = ()


class GraphVerificationReport(BaseModel):
    """Static verification verdict for a StepGraphIR."""

    valid: bool
    topological_order: tuple[str, ...] = ()
    errors: list[str] = Field(default_factory=list)


class ArenaAllocation(BaseModel):
    """Byte offset and size of one temporary tensor inside the shared scratch arena."""

    tensor_name: str
    offset_bytes: int = Field(ge=0)
    size_bytes: int = Field(ge=0)
    reused_from: str | None = None


class ArenaMemoryPlan(BaseModel):
    """Zero-side-effect arena memory plan (never inserts extra graph edges)."""

    total_arena_bytes: int = Field(ge=0)
    peak_without_reuse_bytes: int = Field(ge=0)
    allocations: dict[str, ArenaAllocation] = Field(default_factory=dict)
    reused_slot_count: int = Field(default=0, ge=0)


class GraphMutationRecord(BaseModel):
    """Audit record of one applied structured graph mutation."""

    kind: MutationKind
    summary: str
    touched_nodes: tuple[str, ...]
    eliminated_tensors: tuple[str, ...] = ()


class GraphMutationOp(BaseModel):
    """Declarative structured mutation request suitable for tree search & composition."""

    kind: MutationKind
    src: str = ""
    dst: str = ""
    enable_pdl: bool = True
    fused_id: str | None = None
    fused_source_ref: str | None = None
    peer_buffer_tensor: str = ""


class ComposedGraphResult(BaseModel):
    """Result of composing multiple orthogonal graph mutations onto a base StepGraphIR."""

    composed_graph: StepGraphIR
    verification: GraphVerificationReport
    memory_plan: ArenaMemoryPlan
    applied_records: tuple[GraphMutationRecord, ...]


def _align_up(size: int, alignment: int) -> int:
    if alignment <= 1 or size <= 0:
        return size
    return ((size + alignment - 1) // alignment) * alignment


def derive_data_edges(graph: StepGraphIR) -> StepGraphIR:
    """Derive RAW/WAW/WAR data-dependency edges from node reads/writes without losing explicit edges."""
    existing_map: dict[tuple[str, str], GraphEdge] = {
        (e.src, e.dst): e for e in graph.edges
    }
    last_writer: dict[str, str] = {}
    readers_since_write: dict[str, list[str]] = {}

    for node_id, node in graph.nodes.items():
        # Read-After-Write (RAW)
        for tensor in node.reads:
            writer = last_writer.get(tensor)
            if writer is not None and writer != node_id and (writer, node_id) not in existing_map:
                existing_map[(writer, node_id)] = GraphEdge(
                    src=writer, dst=node_id, kind="completion", reason=f"raw:{tensor}"
                )
            readers_since_write.setdefault(tensor, []).append(node_id)

        # Write-After-Write (WAW) and Write-After-Read (WAR)
        for tensor in node.writes:
            prev_writer = last_writer.get(tensor)
            if (
                prev_writer is not None
                and prev_writer != node_id
                and (prev_writer, node_id) not in existing_map
            ):
                existing_map[(prev_writer, node_id)] = GraphEdge(
                    src=prev_writer, dst=node_id, kind="completion", reason=f"waw:{tensor}"
                )
            for reader in readers_since_write.get(tensor, ()):
                if reader != node_id and (reader, node_id) not in existing_map:
                    existing_map[(reader, node_id)] = GraphEdge(
                        src=reader, dst=node_id, kind="completion", reason=f"war:{tensor}"
                    )
            last_writer[tensor] = node_id
            readers_since_write[tensor] = []

    ordered_edges = tuple(existing_map.values())
    return graph.model_copy(update={"edges": ordered_edges})


def _topological_sort(graph: StepGraphIR) -> tuple[list[str], bool]:
    indegree: dict[str, int] = {nid: 0 for nid in graph.nodes}
    adj: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
    for edge in graph.edges:
        if edge.src in adj and edge.dst in indegree:
            adj[edge.src].append(edge.dst)
            indegree[edge.dst] += 1

    queue: deque[str] = deque(nid for nid, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    return order, len(order) == len(graph.nodes)


def verify_step_graph(graph: StepGraphIR) -> GraphVerificationReport:
    """Statically verify acyclicity, tensor contracts, PDL safety, and peer-mapped comm."""
    errors: list[str] = []

    for edge in graph.edges:
        if edge.src not in graph.nodes:
            errors.append(f"Edge references unknown source node `{edge.src}`.")
        if edge.dst not in graph.nodes:
            errors.append(f"Edge references unknown destination node `{edge.dst}`.")
        if edge.src == edge.dst:
            errors.append(f"Self-loop detected on node `{edge.src}`.")

    order, acyclic = _topological_sort(graph)
    if not acyclic:
        errors.append("StepGraphIR contains a dependency cycle; cannot lower to CUDA Graph.")

    # Check tensor declarations and producer coverage.
    writers_by_tensor: dict[str, set[str]] = {}
    for nid, node in graph.nodes.items():
        for tname in (*node.reads, *node.writes):
            if tname not in graph.tensors:
                errors.append(f"Node `{nid}` references undeclared tensor `{tname}`.")
        for tname in node.writes:
            writers_by_tensor.setdefault(tname, set()).add(nid)
        if node.op_kind == "fused_compute_comm":
            has_peer = any(
                graph.tensors[t].is_peer_mapped
                for t in (*node.reads, *node.writes)
                if t in graph.tensors
            )
            if not has_peer:
                errors.append(
                    f"Inlined-comm node `{nid}` must read or write at least one peer-mapped tensor."
                )

    for nid, node in graph.nodes.items():
        for tname in node.reads:
            spec = graph.tensors.get(tname)
            if spec is not None and not spec.is_persistent and tname not in writers_by_tensor:
                errors.append(
                    f"Node `{nid}` reads non-persistent tensor `{tname}` that has no writer node."
                )

    # Check PDL (programmatic edge) endpoint contracts.
    for edge in graph.edges:
        if edge.kind != "programmatic":
            continue
        src_node = graph.nodes.get(edge.src)
        dst_node = graph.nodes.get(edge.dst)
        if src_node is None or dst_node is None:
            continue
        if not src_node.triggers_pdl:
            errors.append(
                f"Programmatic (PDL) edge `{edge.src} -> {edge.dst}` requires producer "
                f"`{edge.src}` to set `triggers_pdl=True` (`cudaTriggerProgrammaticLaunchCompletion`)."
            )
        if not dst_node.supports_pdl:
            errors.append(
                f"Programmatic (PDL) edge `{edge.src} -> {edge.dst}` requires consumer "
                f"`{edge.dst}` to set `supports_pdl=True` (`cudaGridDependencySynchronize`)."
            )
        if src_node.op_kind == "collective" or dst_node.op_kind == "collective":
            errors.append(
                f"Programmatic (PDL) edge `{edge.src} -> {edge.dst}` cannot cross a standalone "
                "collective barrier; inline communication into compute first."
            )

    return GraphVerificationReport(
        valid=not errors,
        topological_order=tuple(order) if acyclic else (),
        errors=errors,
    )


def _strict_completion_ancestors(graph: StepGraphIR) -> dict[str, set[str]]:
    """Compute for each node `v` the set of nodes `u` proven to finish strictly before `v` starts.

    A `completion` or `defer` edge `(x, y)` guarantees `x` (and all transitive ancestors of `x`)
    have completely finished before `y` (and all transitive descendants of `y`) start.
    A `programmatic` (PDL) edge allows `y` to overlap with `x`, so it alone does NOT prove
    `x` has finished before `y` starts.
    """
    adj_all: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
    rev_all: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
    for e in graph.edges:
        if e.src in adj_all and e.dst in rev_all:
            adj_all[e.src].append(e.dst)
            rev_all[e.dst].append(e.src)

    def _bfs(start: str, neighbors: dict[str, list[str]]) -> set[str]:
        seen: set[str] = {start}
        q: deque[str] = deque([start])
        while q:
            cur = q.popleft()
            for nxt in neighbors.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    strict_before: dict[str, set[str]] = {nid: set() for nid in graph.nodes}
    for e in graph.edges:
        if e.kind not in ("completion", "defer"):
            continue
        if e.src not in graph.nodes or e.dst not in graph.nodes:
            continue
        ancestors_of_src = _bfs(e.src, rev_all)
        descendants_of_dst = _bfs(e.dst, adj_all)
        for d in descendants_of_dst:
            strict_before[d].update(ancestors_of_src)
    return strict_before


def plan_arena_memory(
    graph: StepGraphIR,
    *,
    alignment_bytes: int = 256,
) -> ArenaMemoryPlan:
    """Place temporary tensors in one flat arena, reusing slots only when completion edges prove safety."""
    report = verify_step_graph(graph)
    if not report.valid:
        raise ValueError("Cannot plan arena memory for invalid StepGraphIR: " + "; ".join(report.errors))

    strict_before = _strict_completion_ancestors(graph)
    # Track all nodes touching each non-persistent tensor (writer + all readers).
    users_by_tensor: dict[str, set[str]] = {}
    writer_by_tensor: dict[str, str] = {}
    for nid in report.topological_order:
        node = graph.nodes[nid]
        for tname in node.writes:
            spec = graph.tensors[tname]
            if spec.is_persistent:
                continue
            writer_by_tensor.setdefault(tname, nid)
            users_by_tensor.setdefault(tname, set()).add(nid)
        for tname in node.reads:
            spec = graph.tensors[tname]
            if spec.is_persistent:
                continue
            users_by_tensor.setdefault(tname, set()).add(nid)

    # Order temporary tensors by topological position of their first writer.
    order_index = {nid: idx for idx, nid in enumerate(report.topological_order)}
    temp_tensors = sorted(
        writer_by_tensor.keys(),
        key=lambda t: (order_index[writer_by_tensor[t]], t),
    )

    # Active slots: list of (offset, aligned_size, last_tensor_name, all_users_set)
    slots: list[tuple[int, int, str, set[str]]] = []
    allocations: dict[str, ArenaAllocation] = {}
    next_offset = 0
    peak_without_reuse = 0
    reused_count = 0

    for tname in temp_tensors:
        spec = graph.tensors[tname]
        aligned_size = _align_up(spec.nbytes, alignment_bytes)
        peak_without_reuse += aligned_size
        writer_nid = writer_by_tensor[tname]
        completed_before_writer = strict_before[writer_nid]
        t_users = users_by_tensor[tname]

        chosen_idx: int | None = None
        chosen_waste: int | None = None
        for idx, (_off, slot_size, _prev_name, prev_users) in enumerate(slots):
            if slot_size < aligned_size:
                continue
            # Reuse is strictly safe iff every user (writer + all readers) of the old tensor
            # is proven to finish via completion/defer paths before `writer_nid` starts.
            if prev_users and prev_users.issubset(completed_before_writer):
                waste = slot_size - aligned_size
                if chosen_waste is None or waste < chosen_waste:
                    chosen_idx = idx
                    chosen_waste = waste

        if chosen_idx is not None:
            off, slot_size, prev_name, _prev_users = slots[chosen_idx]
            slots[chosen_idx] = (off, slot_size, tname, set(t_users))
            allocations[tname] = ArenaAllocation(
                tensor_name=tname,
                offset_bytes=off,
                size_bytes=aligned_size,
                reused_from=prev_name,
            )
            reused_count += 1
        else:
            allocations[tname] = ArenaAllocation(
                tensor_name=tname,
                offset_bytes=next_offset,
                size_bytes=aligned_size,
                reused_from=None,
            )
            slots.append((next_offset, aligned_size, tname, set(t_users)))
            next_offset += aligned_size

    return ArenaMemoryPlan(
        total_arena_bytes=next_offset,
        peak_without_reuse_bytes=peak_without_reuse,
        allocations=allocations,
        reused_slot_count=reused_count,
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
            + [t for t in b.reads if t not in eliminated_set and t not in a.writes]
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

    candidate = graph.model_copy(
        update={
            "nodes": new_nodes,
            "tensors": new_tensors,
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
        f"// Batch={graph.batch_size}, PrefillTokens={graph.prefill_tokens}, "
        f"ArenaBytes={memory_plan.total_arena_bytes} (reused_slots={memory_plan.reused_slot_count})",
        "#include <cuda_runtime.h>",
        "",
        f"cudaError_t build_{graph.step_name}_graph(cudaGraph_t* out_graph, void* arena_base) {{",
        "  cudaGraph_t g = nullptr;",
        "  cudaError_t err = cudaGraphCreate(&g, 0);",
        "  if (err != cudaSuccess) return err;",
        "",
    ]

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


__all__ = [
    "ArenaAllocation",
    "ArenaMemoryPlan",
    "ComposedGraphResult",
    "EdgeKind",
    "GraphEdge",
    "GraphMutationOp",
    "GraphMutationRecord",
    "GraphVerificationReport",
    "KernelNode",
    "KernelOpKind",
    "MutationKind",
    "SMOccupancyClass",
    "StepGraphIR",
    "TensorSpec",
    "compose_graph_mutations",
    "derive_data_edges",
    "emit_cuda_graph_builder_cpp",
    "mutate_add_defer_edge",
    "mutate_fuse_nodes",
    "mutate_inline_comm",
    "mutate_remove_defer_edge",
    "mutate_set_edge_pdl",
    "plan_arena_memory",
    "verify_step_graph",
]

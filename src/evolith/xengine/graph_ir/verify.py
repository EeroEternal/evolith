from __future__ import annotations

from collections import deque

from evolith.xengine.graph_ir.spec import (
    ArenaAllocation,
    ArenaMemoryPlan,
    GraphEdge,
    GraphVerificationReport,
    PersistentStateSpec,
    StepGraphIR,
    _check_tensor_capacity,
)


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

    if graph.persistent_states:
        _verify_persistent_states_in_step(graph, acyclic=acyclic, errors=errors)

    return GraphVerificationReport(
        valid=not errors,
        topological_order=tuple(order) if acyclic else (),
        errors=errors,
    )


def _verify_persistent_states_in_step(
    graph: StepGraphIR,
    *,
    acyclic: bool,
    errors: list[str],
) -> None:
    """Validate persistent-state tensor bindings, phase read/write contracts, and intra-step hazards."""
    readers_by_tensor: dict[str, set[str]] = {}
    writers_by_tensor: dict[str, set[str]] = {}
    for nid, node in graph.nodes.items():
        for tname in node.reads:
            readers_by_tensor.setdefault(tname, set()).add(nid)
        for tname in node.writes:
            writers_by_tensor.setdefault(tname, set()).add(nid)

    claimed_tensors: dict[str, str] = {}
    strict_before = _strict_completion_ancestors(graph) if acyclic else None

    for key, spec in graph.persistent_states.items():
        if spec.state_id != key:
            errors.append(
                f"Persistent state key `{key}` does not match `state_id` `{spec.state_id}`."
            )

        owner = claimed_tensors.get(spec.tensor_name)
        if owner is not None:
            errors.append(
                f"Persistent state `{spec.state_id}` aliases tensor `{spec.tensor_name}` "
                f"already owned by `{owner}`."
            )
        else:
            claimed_tensors[spec.tensor_name] = spec.state_id

        tspec = graph.tensors.get(spec.tensor_name)
        if tspec is None:
            errors.append(
                f"Persistent state `{spec.state_id}` references undeclared tensor "
                f"`{spec.tensor_name}`."
            )
        else:
            if not tspec.is_persistent:
                errors.append(
                    f"Persistent state `{spec.state_id}` backing tensor `{spec.tensor_name}` "
                    "must set `is_persistent=True` so ArenaMemoryPlan cannot reuse it."
                )
            if tspec.dtype != spec.dtype:
                errors.append(
                    f"Persistent state `{spec.state_id}` dtype `{spec.dtype}` mismatches "
                    f"tensor `{spec.tensor_name}` dtype `{tspec.dtype}`."
                )
            if spec.shape and not tspec.shape:
                errors.append(
                    f"Persistent state `{spec.state_id}` declares shape {spec.shape}, so backing "
                    f"tensor `{spec.tensor_name}` must also declare matching non-empty shape."
                )
            elif spec.shape and tspec.shape and spec.shape != tspec.shape:
                errors.append(
                    f"Persistent state `{spec.state_id}` shape {spec.shape} mismatches "
                    f"tensor `{spec.tensor_name}` shape {tspec.shape}."
                )
            _check_tensor_capacity(
                label=f"Persistent state `{spec.state_id}` backing",
                tensor_spec=tspec,
                expected_shape=spec.shape,
                errors=errors,
            )

        if spec.rollback_snapshot_tensor is not None:
            snap_name = spec.rollback_snapshot_tensor
            snap_owner = claimed_tensors.get(snap_name)
            if snap_owner is not None:
                errors.append(
                    f"Persistent state `{spec.state_id}` snapshot tensor `{snap_name}` "
                    f"aliases tensor already owned by `{snap_owner}`."
                )
            else:
                claimed_tensors[snap_name] = f"{spec.state_id}.rollback_snapshot"

            snap_spec = graph.tensors.get(snap_name)
            snap_touched = bool(
                readers_by_tensor.get(snap_name) or writers_by_tensor.get(snap_name)
            )
            if snap_spec is None:
                if graph.step_phase == "verify" or snap_touched:
                    errors.append(
                        f"Persistent state `{spec.state_id}` references undeclared rollback "
                        f"snapshot tensor `{snap_name}`."
                    )
            else:
                if not snap_spec.is_persistent:
                    errors.append(
                        f"Rollback snapshot tensor `{snap_name}` for state `{spec.state_id}` "
                        "must set `is_persistent=True` so ArenaMemoryPlan cannot reuse it."
                    )
                if tspec is not None:
                    if snap_spec.dtype != tspec.dtype:
                        errors.append(
                            f"Rollback snapshot tensor `{snap_name}` dtype `{snap_spec.dtype}` "
                            f"mismatches state tensor `{spec.tensor_name}` dtype `{tspec.dtype}`."
                        )
                    if snap_spec.storage_layout != tspec.storage_layout:
                        errors.append(
                            f"Rollback snapshot tensor `{snap_name}` storage_layout "
                            f"`{snap_spec.storage_layout}` mismatches state tensor "
                            f"`{spec.tensor_name}` layout `{tspec.storage_layout}`."
                        )
                    expected_snap_shape = tspec.shape or spec.shape
                    if expected_snap_shape and not snap_spec.shape:
                        errors.append(
                            f"Rollback snapshot tensor `{snap_name}` for state `{spec.state_id}` "
                            f"must declare matching shape {expected_snap_shape}."
                        )
                    elif expected_snap_shape and snap_spec.shape != expected_snap_shape:
                        errors.append(
                            f"Rollback snapshot tensor `{snap_name}` shape {snap_spec.shape} "
                            f"mismatches state tensor `{spec.tensor_name}` shape {expected_snap_shape}."
                        )
                    if snap_spec.nbytes < tspec.nbytes:
                        errors.append(
                            f"Rollback snapshot tensor `{snap_name}` ({snap_spec.nbytes} B) "
                            f"is smaller than state tensor `{spec.tensor_name}` ({tspec.nbytes} B)."
                        )
                _check_tensor_capacity(
                    label=f"Rollback snapshot for state `{spec.state_id}`",
                    tensor_spec=snap_spec,
                    expected_shape=(tspec.shape if tspec is not None else ()) or spec.shape,
                    errors=errors,
                )

        actual_readers = readers_by_tensor.get(spec.tensor_name, set())
        actual_writers = writers_by_tensor.get(spec.tensor_name, set())
        phase = graph.step_phase

        if phase == "prefill":
            declared_writers = set(spec.prefill_writers)
            declared_readers = set(spec.prefill_readers)
            for nid in spec.prefill_writers:
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` prefill writer `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].writes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` prefill writer `{nid}` does not "
                        f"write `{spec.tensor_name}`."
                    )
            for nid in spec.prefill_readers:
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` prefill reader `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].reads:
                    errors.append(
                        f"Persistent state `{spec.state_id}` prefill reader `{nid}` does not "
                        f"read `{spec.tensor_name}`."
                    )
            undeclared_w = sorted(actual_writers - declared_writers)
            if undeclared_w:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared prefill writer(s) "
                    f"{undeclared_w} touching `{spec.tensor_name}`."
                )
            undeclared_r = sorted(actual_readers - declared_readers)
            if undeclared_r:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared prefill reader(s) "
                    f"{undeclared_r} touching `{spec.tensor_name}`."
                )
            if not declared_writers:
                errors.append(
                    f"Persistent state `{spec.state_id}` must declare at least one prefill writer."
                )
        elif phase in ("decode", "verify"):
            use_verify_bindings = phase == "verify" and bool(
                spec.verify_readers or spec.verify_writers
            )
            phase_readers = spec.verify_readers if use_verify_bindings else spec.decode_readers
            phase_writers = spec.verify_writers if use_verify_bindings else spec.decode_writers
            declared_readers = set(phase_readers)
            declared_writers = set(phase_writers)
            for nid in phase_readers:
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` {phase} reader `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].reads:
                    errors.append(
                        f"Persistent state `{spec.state_id}` {phase} reader `{nid}` does not "
                        f"read `{spec.tensor_name}`."
                    )
            for nid in phase_writers:
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` {phase} writer `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].writes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` {phase} writer `{nid}` does not "
                        f"write `{spec.tensor_name}`."
                    )
            undeclared_r = sorted(actual_readers - declared_readers)
            if undeclared_r:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared {phase} reader(s) "
                    f"{undeclared_r} touching `{spec.tensor_name}`."
                )
            undeclared_w = sorted(actual_writers - declared_writers)
            if undeclared_w:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared {phase} writer(s) "
                    f"{undeclared_w} touching `{spec.tensor_name}`."
                )
            if not declared_readers:
                errors.append(
                    f"Persistent state `{spec.state_id}` must declare at least one {phase} reader."
                )
            if spec.kind == "invariant_cond":
                if actual_writers or declared_writers:
                    errors.append(
                        f"Invariant persistent state `{spec.state_id}` must be read-only in "
                        f"`{phase}` phase."
                    )
            elif not declared_writers:
                errors.append(
                    f"Mutable persistent state `{spec.state_id}` (`{spec.kind}`) must declare "
                    f"at least one {phase} writer."
                )
            if phase == "verify":
                if spec.rollback_policy == "none":
                    errors.append(
                        f"Verify-phase persistent state `{spec.state_id}` must declare a "
                        "rollback policy (got `none`)."
                    )
                if (
                    spec.rollback_policy == "snapshot_restore"
                    and spec.rollback_snapshot_tensor is None
                ):
                    errors.append(
                        f"Verify-phase persistent state `{spec.state_id}` with `snapshot_restore` "
                        "must declare `rollback_snapshot_tensor`."
                    )
        else:
            # Mixed chunked prefill + decode step.
            declared_writers = set(spec.prefill_writers) | set(spec.decode_writers)
            declared_readers = set(spec.prefill_readers) | set(spec.decode_readers)
            for nid in sorted(declared_writers):
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` mixed writer `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].writes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` mixed writer `{nid}` does not "
                        f"write `{spec.tensor_name}`."
                    )
            for nid in sorted(declared_readers):
                if nid not in graph.nodes:
                    errors.append(
                        f"Persistent state `{spec.state_id}` mixed reader `{nid}` not found in graph."
                    )
                elif spec.tensor_name not in graph.nodes[nid].reads:
                    errors.append(
                        f"Persistent state `{spec.state_id}` mixed reader `{nid}` does not "
                        f"read `{spec.tensor_name}`."
                    )
            undeclared_w = sorted(actual_writers - declared_writers)
            if undeclared_w:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared mixed writer(s) "
                    f"{undeclared_w} touching `{spec.tensor_name}`."
                )
            undeclared_r = sorted(actual_readers - declared_readers)
            if undeclared_r:
                errors.append(
                    f"Persistent state `{spec.state_id}` has undeclared mixed reader(s) "
                    f"{undeclared_r} touching `{spec.tensor_name}`."
                )
            if spec.kind == "invariant_cond":
                if not declared_writers and not declared_readers:
                    errors.append(
                        f"Invariant persistent state `{spec.state_id}` has no readers or "
                        "prefill writers in `mixed` phase."
                    )
            elif not declared_writers:
                errors.append(
                    f"Mutable persistent state `{spec.state_id}` (`{spec.kind}`) must declare "
                    "at least one writer in `mixed` phase."
                )

        if strict_before is not None:
            _check_persistent_tensor_ordering(
                spec.state_id,
                spec.tensor_name,
                actual_readers,
                actual_writers,
                strict_before,
                errors,
            )
            if spec.rollback_snapshot_tensor is not None:
                snap_name = spec.rollback_snapshot_tensor
                snap_readers = readers_by_tensor.get(snap_name, set())
                snap_writers = writers_by_tensor.get(snap_name, set())
                _check_persistent_tensor_ordering(
                    spec.state_id,
                    snap_name,
                    snap_readers,
                    snap_writers,
                    strict_before,
                    errors,
                )
                _verify_snapshot_capture_in_step(
                    spec=spec,
                    actual_readers=actual_readers,
                    actual_writers=actual_writers,
                    snap_writers=snap_writers,
                    strict_before=strict_before,
                    require_capture=(phase == "verify"),
                    errors=errors,
                )


def _verify_snapshot_capture_in_step(
    *,
    spec: PersistentStateSpec,
    actual_readers: set[str],
    actual_writers: set[str],
    snap_writers: set[str],
    strict_before: dict[str, set[str]],
    require_capture: bool,
    errors: list[str],
) -> None:
    """Enforce valid, non-stale, pre-mutation snapshot capture for snapshot_restore states."""
    if spec.rollback_policy != "snapshot_restore" or spec.rollback_snapshot_tensor is None:
        return
    snap_name = spec.rollback_snapshot_tensor
    if spec.rollback_snapshot_source == "external_checkpoint":
        if snap_writers:
            errors.append(
                f"Persistent state `{spec.state_id}` declares external rollback checkpoint "
                f"`{snap_name}`, so in-graph node(s) {sorted(snap_writers)} must not overwrite it."
            )
        return

    if not require_capture and not snap_writers:
        return

    if not snap_writers:
        errors.append(
            f"Persistent state `{spec.state_id}` requires `snapshot_restore` capture into "
            f"`{snap_name}`, but no node writes `{snap_name}` in this step (stale snapshot hazard)."
        )
        return

    if len(snap_writers) > 1:
        errors.append(
            f"Persistent state `{spec.state_id}` snapshot `{snap_name}` has multiple writer nodes "
            f"{sorted(snap_writers)}; require exactly one pre-mutation capture node to prevent "
            "snapshot overwrite."
        )
        return

    (snap_w,) = tuple(snap_writers)
    if snap_w not in actual_readers:
        errors.append(
            f"Snapshot writer `{snap_w}` for persistent state `{spec.state_id}` writes "
            f"`{snap_name}` without reading live state `{spec.tensor_name}`."
        )
        return

    if snap_w in actual_writers:
        errors.append(
            f"Snapshot writer `{snap_w}` for persistent state `{spec.state_id}` also mutates "
            f"live state `{spec.tensor_name}` in the same node; keep snapshot capture in a "
            "distinct pre-mutation node so pre-mutation ordering is statically provable."
        )
        return

    for live_w in sorted(actual_writers):
        if snap_w not in strict_before[live_w]:
            errors.append(
                f"Snapshot capture node `{snap_w}` for persistent state `{spec.state_id}` must "
                f"strictly complete before mutation node `{live_w}` writes `{spec.tensor_name}`."
            )


def _check_persistent_tensor_ordering(
    state_id: str,
    tensor_name: str,
    readers: set[str],
    writers: set[str],
    strict_before: dict[str, set[str]],
    errors: list[str],
) -> None:
    """Require completion/defer ordering between distinct nodes when at least one writes a persistent state."""
    touching = sorted(readers | writers)
    for idx, u in enumerate(touching):
        for v in touching[idx + 1 :]:
            if u not in writers and v not in writers:
                continue
            if u not in strict_before[v] and v not in strict_before[u]:
                errors.append(
                    f"Persistent state `{state_id}` tensor `{tensor_name}` has unordered or "
                    f"PDL-overlapping access between `{u}` and `{v}`; require a `completion` "
                    "or `defer` dependency path."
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
    persistent_tensors: set[str] = {
        tname for tname, spec in graph.tensors.items() if spec.is_persistent
    }
    for st in graph.persistent_states.values():
        persistent_tensors.add(st.tensor_name)
        if st.rollback_snapshot_tensor is not None:
            persistent_tensors.add(st.rollback_snapshot_tensor)

    # Track all nodes touching each non-persistent tensor (writer + all readers).
    users_by_tensor: dict[str, set[str]] = {}
    writer_by_tensor: dict[str, str] = {}
    for nid in report.topological_order:
        node = graph.nodes[nid]
        for tname in node.writes:
            if tname in persistent_tensors:
                continue
            writer_by_tensor.setdefault(tname, nid)
            users_by_tensor.setdefault(tname, set()).add(nid)
        for tname in node.reads:
            if tname in persistent_tensors:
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

    leaked_persistent = sorted(persistent_tensors.intersection(allocations))
    if leaked_persistent:
        raise RuntimeError(
            "ArenaMemoryPlan invariant violated: persistent tensor(s) allocated in scratch arena: "
            f"{leaked_persistent}"
        )

    return ArenaMemoryPlan(
        total_arena_bytes=next_offset,
        peak_without_reuse_bytes=peak_without_reuse,
        allocations=allocations,
        reused_slot_count=reused_count,
        excluded_persistent_tensors=tuple(sorted(persistent_tensors)),
    )



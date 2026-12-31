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

import math
from collections import deque
from typing import Literal, Sequence

from pydantic import BaseModel, Field, model_validator

EdgeKind = Literal["completion", "programmatic", "defer"]
KernelOpKind = Literal["compute", "collective", "fused_compute_comm", "epilogue", "drafter"]
SMOccupancyClass = Literal["heavy", "light", "comm"]
StepPhase = Literal["prefill", "decode", "mixed", "verify"]
TensorStorageLayout = Literal["dense", "packed_subbyte"]
StateSnapshotSource = Literal["in_graph", "external_checkpoint"]
PersistentStateKind = Literal[
    "kv_history",
    "conv_window",
    "carry_scan",
    "linear_summary",
    "gated_delta_net",
    "latent_kv",
    "invariant_cond",
]
StateUpdateRule = Literal[
    "append_paged",
    "append_window",
    "accumulate_carry",
    "additive_summary",
    "gated_delta_update",
    "write_once_prefill",
]
StateLifecycle = Literal[
    "request_lifetime",
    "prefix_cacheable",
    "chunk_persistent",
]
StateResetPolicy = Literal[
    "zero_init",
    "slot_reclaim",
    "recompute_on_miss",
]
StateRollbackPolicy = Literal[
    "truncate_cursor",
    "snapshot_restore",
    "immutable_noop",
    "none",
]
MutationKind = Literal[
    "set_edge_pdl",
    "fuse_nodes",
    "inline_comm",
    "add_defer_edge",
    "remove_defer_edge",
]

# Strict kind -> update_rule compatibility keeps GatedDeltaNet distinct from simple
# additive outer-product linear_summary states (S_t = S_{t-1} + k_t^T v_t).
_ALLOWED_UPDATE_RULES_BY_KIND: dict[PersistentStateKind, frozenset[StateUpdateRule]] = {
    "kv_history": frozenset({"append_paged", "append_window"}),
    "latent_kv": frozenset({"append_paged", "append_window"}),
    "conv_window": frozenset({"append_window"}),
    "carry_scan": frozenset({"accumulate_carry"}),
    "linear_summary": frozenset({"additive_summary"}),
    "gated_delta_net": frozenset({"gated_delta_update"}),
    "invariant_cond": frozenset({"write_once_prefill"}),
}

# Destructive/recurrent updates cannot safely roll back via logical cursor truncation alone.
_ALLOWED_ROLLBACK_BY_UPDATE_RULE: dict[StateUpdateRule, frozenset[StateRollbackPolicy]] = {
    "append_paged": frozenset({"truncate_cursor", "snapshot_restore", "none"}),
    "append_window": frozenset({"snapshot_restore", "none"}),
    "accumulate_carry": frozenset({"snapshot_restore", "none"}),
    "additive_summary": frozenset({"snapshot_restore", "none"}),
    "gated_delta_update": frozenset({"snapshot_restore", "none"}),
    "write_once_prefill": frozenset({"immutable_noop", "none"}),
}

_ZERO_OR_RECOMPUTE_RESET_RULES: frozenset[StateUpdateRule] = frozenset(
    {"append_window", "accumulate_carry", "additive_summary", "gated_delta_update"}
)

_DENSE_DTYPE_ITEMSIZE: dict[str, int] = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e4m3fn": 1,
    "fp8_e5m2": 1,
    "f8e4m3": 1,
    "f8e5m2": 1,
    "int16": 2,
    "uint16": 2,
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "fp32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "fp64": 8,
    "float64": 8,
}

_SUBBYTE_DTYPE_BITS: dict[str, int] = {
    "int4": 4,
    "uint4": 4,
    "fp4": 4,
    "fp4_e2m1": 4,
    "nf4": 4,
    "mxfp4": 4,
    "int2": 2,
    "uint2": 2,
}


def _check_tensor_capacity(
    *,
    label: str,
    tensor_spec: TensorSpec,
    expected_shape: tuple[int, ...],
    errors: list[str],
) -> None:
    """Verify dtype/layout compatibility and byte capacity lower bound (allowing alignment padding)."""
    if any(dim <= 0 for dim in tensor_spec.shape):
        errors.append(
            f"{label} tensor `{tensor_spec.name}` shape dimensions must all be > 0 "
            f"(got {tensor_spec.shape})."
        )
        return

    norm_dtype = tensor_spec.dtype.strip().lower()
    if tensor_spec.storage_layout == "packed_subbyte":
        bits = _SUBBYTE_DTYPE_BITS.get(norm_dtype)
        if bits is None:
            if norm_dtype in _DENSE_DTYPE_ITEMSIZE:
                errors.append(
                    f"{label} tensor `{tensor_spec.name}` uses dense dtype `{tensor_spec.dtype}` "
                    "and cannot declare `storage_layout='packed_subbyte'`."
                )
            else:
                errors.append(
                    f"{label} tensor `{tensor_spec.name}` uses unsupported sub-byte dtype "
                    f"`{tensor_spec.dtype}`; supported packed_subbyte dtypes: "
                    f"{sorted(_SUBBYTE_DTYPE_BITS)}."
                )
            return
    else:
        itemsize = _DENSE_DTYPE_ITEMSIZE.get(norm_dtype)
        if itemsize is None:
            hint = (
                "set `storage_layout='packed_subbyte'` for sub-byte storage"
                if norm_dtype in _SUBBYTE_DTYPE_BITS
                else "use a known dense dtype"
            )
            errors.append(
                f"{label} tensor `{tensor_spec.name}` uses incompatible dense dtype "
                f"`{tensor_spec.dtype}`; {hint}."
            )
            return
        bits = itemsize * 8

    effective_shape = tensor_spec.shape or expected_shape
    if not effective_shape:
        errors.append(
            f"{label} tensor `{tensor_spec.name}` must declare a non-empty `shape` so storage "
            "capacity can be verified."
        )
        return

    min_bytes = (math.prod(effective_shape) * bits + 7) // 8
    if tensor_spec.nbytes < min_bytes:
        errors.append(
            f"{label} tensor `{tensor_spec.name}` capacity ({tensor_spec.nbytes} B) is smaller "
            f"than required {min_bytes} B for `{tensor_spec.dtype}` ({tensor_spec.storage_layout}) "
            f"shape {effective_shape}."
        )


def _ensure_unique_nodes(nodes: tuple[str, ...], field_name: str, state_id: str) -> None:
    if len(set(nodes)) != len(nodes):
        raise ValueError(
            f"PersistentStateSpec `{state_id}` has duplicate node IDs in `{field_name}`: {nodes}."
        )


class PersistentStateSpec(BaseModel):
    """Cross-step persistent state contract linking prefill, decode, and rollback semantics."""

    state_id: str
    tensor_name: str
    kind: PersistentStateKind
    update_rule: StateUpdateRule
    lifecycle: StateLifecycle = "request_lifetime"
    reset_policy: StateResetPolicy = "zero_init"
    rollback_policy: StateRollbackPolicy = "none"
    rollback_snapshot_source: StateSnapshotSource = "in_graph"
    window_size: int | None = Field(default=None, ge=1)
    rollback_snapshot_tensor: str | None = None
    shape: tuple[int, ...] = ()
    dtype: str = "bf16"
    prefill_writers: tuple[str, ...] = ()
    prefill_readers: tuple[str, ...] = ()
    decode_readers: tuple[str, ...] = ()
    decode_writers: tuple[str, ...] = ()
    verify_readers: tuple[str, ...] = ()
    verify_writers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_state_invariants(self) -> PersistentStateSpec:
        if not self.state_id.strip():
            raise ValueError("PersistentStateSpec `state_id` must be non-empty.")
        if not self.tensor_name.strip():
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` must declare a non-empty `tensor_name`."
            )
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` shape dimensions must all be > 0 "
                f"(got {self.shape})."
            )

        allowed_rules = _ALLOWED_UPDATE_RULES_BY_KIND[self.kind]
        if self.update_rule not in allowed_rules:
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` has incompatible kind `{self.kind}` "
                f"and update_rule `{self.update_rule}`; allowed rules: {sorted(allowed_rules)}."
            )

        allowed_rollbacks = _ALLOWED_ROLLBACK_BY_UPDATE_RULE[self.update_rule]
        if self.rollback_policy not in allowed_rollbacks:
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` with update_rule `{self.update_rule}` "
                f"cannot use rollback_policy `{self.rollback_policy}`; "
                f"allowed policies: {sorted(allowed_rollbacks)}."
            )

        if self.update_rule == "append_window" and self.window_size is None:
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` with update_rule `append_window` "
                "must set `window_size >= 1`."
            )
        if self.update_rule != "append_window" and self.window_size is not None:
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` with update_rule `{self.update_rule}` "
                "must not set `window_size`."
            )

        if self.update_rule in _ZERO_OR_RECOMPUTE_RESET_RULES and self.reset_policy == "slot_reclaim":
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` with update_rule `{self.update_rule}` "
                "cannot use `slot_reclaim` reset without zero-initialization or recomputation."
            )

        if self.kind == "invariant_cond" and (self.decode_writers or self.verify_writers):
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` of kind `invariant_cond` is read-only "
                f"after prefill and must not declare `decode_writers`/`verify_writers` "
                f"({self.decode_writers or self.verify_writers})."
            )

        if (
            self.rollback_snapshot_source == "external_checkpoint"
            and self.rollback_policy != "snapshot_restore"
        ):
            raise ValueError(
                f"PersistentStateSpec `{self.state_id}` sets `rollback_snapshot_source="
                f"'external_checkpoint'` but rollback_policy is `{self.rollback_policy}`, "
                "expected `snapshot_restore`."
            )

        if self.rollback_snapshot_tensor is not None:
            if not self.rollback_snapshot_tensor.strip():
                raise ValueError(
                    f"PersistentStateSpec `{self.state_id}` has empty `rollback_snapshot_tensor`."
                )
            if self.rollback_policy != "snapshot_restore":
                raise ValueError(
                    f"PersistentStateSpec `{self.state_id}` sets `rollback_snapshot_tensor` "
                    f"but rollback_policy is `{self.rollback_policy}`, expected `snapshot_restore`."
                )
            if self.rollback_snapshot_tensor == self.tensor_name:
                raise ValueError(
                    f"PersistentStateSpec `{self.state_id}` `rollback_snapshot_tensor` must not "
                    f"alias live state tensor `{self.tensor_name}`."
                )

        _ensure_unique_nodes(self.prefill_writers, "prefill_writers", self.state_id)
        _ensure_unique_nodes(self.prefill_readers, "prefill_readers", self.state_id)
        _ensure_unique_nodes(self.decode_readers, "decode_readers", self.state_id)
        _ensure_unique_nodes(self.decode_writers, "decode_writers", self.state_id)
        _ensure_unique_nodes(self.verify_readers, "verify_readers", self.state_id)
        _ensure_unique_nodes(self.verify_writers, "verify_writers", self.state_id)
        return self


class TensorSpec(BaseModel):
    """Declared tensor buffer referenced by kernel nodes in a StepGraphIR."""

    name: str
    shape: tuple[int, ...] = ()
    dtype: str = "bf16"
    nbytes: int = Field(ge=0)
    storage_layout: TensorStorageLayout = "dense"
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
    step_phase: StepPhase = "decode"
    batch_size: int = Field(default=1, ge=1)
    prefill_tokens: int = Field(default=0, ge=0)
    tensors: dict[str, TensorSpec] = Field(default_factory=dict)
    persistent_states: dict[str, PersistentStateSpec] = Field(default_factory=dict)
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
    excluded_persistent_tensors: tuple[str, ...] = ()


class StateTransitionEdge(BaseModel):
    """Explicit cross-step handoff of one persistent state between execution phases."""

    state_id: str
    tensor_name: str
    kind: PersistentStateKind
    update_rule: StateUpdateRule
    from_phase: StepPhase
    to_phase: StepPhase
    producer_nodes: tuple[str, ...]
    consumer_nodes: tuple[str, ...]
    mutated_in_target: bool


class CrossStepVerificationReport(BaseModel):
    """Verification verdict for a linked prefill -> decode (-> verify) CrossStepGraphProgram."""

    valid: bool
    prefill_report: GraphVerificationReport
    decode_report: GraphVerificationReport
    verify_report: GraphVerificationReport | None = None
    transitions: tuple[StateTransitionEdge, ...] = ()
    prefill_arena: ArenaMemoryPlan | None = None
    decode_arena: ArenaMemoryPlan | None = None
    verify_arena: ArenaMemoryPlan | None = None
    errors: list[str] = Field(default_factory=list)


class CrossStepGraphProgram(BaseModel):
    """Links prefill, decode, and optional verify StepGraphIRs via persistent state contracts."""

    program_name: str
    model_id: str = "DeepSeek-V4.1-Flash"
    states: dict[str, PersistentStateSpec] = Field(default_factory=dict)
    prefill_graph: StepGraphIR
    decode_graph: StepGraphIR
    verify_graph: StepGraphIR | None = None
    supports_speculative_rollback: bool = False
    supports_prefix_cache: bool = False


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


__all__ = [
    "ArenaAllocation",
    "ArenaMemoryPlan",
    "ComposedGraphResult",
    "CrossStepGraphProgram",
    "CrossStepVerificationReport",
    "EdgeKind",
    "GraphEdge",
    "GraphMutationOp",
    "GraphMutationRecord",
    "GraphVerificationReport",
    "KernelNode",
    "KernelOpKind",
    "MutationKind",
    "PersistentStateKind",
    "PersistentStateSpec",
    "SMOccupancyClass",
    "StateLifecycle",
    "StateResetPolicy",
    "StateRollbackPolicy",
    "StateSnapshotSource",
    "StateTransitionEdge",
    "StateUpdateRule",
    "StepGraphIR",
    "StepPhase",
    "TensorSpec",
    "TensorStorageLayout",
    "compose_graph_mutations",
    "derive_data_edges",
    "emit_cuda_graph_builder_cpp",
    "mutate_add_defer_edge",
    "mutate_fuse_nodes",
    "mutate_inline_comm",
    "mutate_program_fuse_nodes",
    "mutate_remove_defer_edge",
    "mutate_set_edge_pdl",
    "plan_arena_memory",
    "verify_cross_step_program",
    "verify_step_graph",
]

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
from typing import Literal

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



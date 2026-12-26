"""Deterministic safety and invariant verifiers for SM120 / Decode evolution (Issue #216 P0).

Encodes fail-closed checks for the invariants audited in Issue #216 Section 3.3 & 3.7:
1. ``check_hc_splitk_workspace`` (`[Evolith-DecodeSafety-01/02]`):
   Verifies HyperConnection Split-K FP32 partial-sum scratch capacity and alignment inside
   caller-provided BF16 buffers:
       ``required_bf16 = align_offset_bf16 + 2 * split_k * rows * down_n``
   Explicitly rejects overflow plans such as ``down_n=260, split_k=16`` on ``8192``-BF16
   buffers (``8320 > 8192`` per row), non-contiguous tensors, odd BF16 storage offsets
   (violating 4-byte FP32 alignment), dtype mismatches, and cross-device mismatches.
2. ``check_warmup_isolation`` (`[Evolith-DecodeSafety-03]`):
   Verifies pre-warmup vs post-warmup request state digests remain identical, warmup only
   writes to designated null/scratch blocks, and distinct cache groups never share warmup
   blocks.
3. ``check_kv_cache_ownership`` (`[Evolith-DecodeSafety-04]`):
   Verifies disjoint physical block ownership across active requests, read-only discipline
   on shared prefix blocks, prohibition of Null Block recurrent-state reads (QSA/GDN),
   and cache-group isolation.
4. ``check_buffer_aliasing`` (`[Evolith-DecodeSafety-05]`):
   Detects unapproved overlapping byte ranges where at least one tensor descriptor writes.
5. ``check_cuda_graph_replay_consistency`` (`[Evolith-DecodeSafety-06]`):
   Verifies fixed-input repeated CUDA Graph replays yield bit-exact outputs (or within
   declared deterministic tolerance), zero steady-state memory allocations, preserved
   inputs, and non-zero expected execution-evidence counter increments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DECODE_SAFETY_SCHEMA_VERSION = "evolith.decode_safety_report.v1"


class TensorLayoutSpec(BaseModel):
    """Minimal tensor layout metadata required for deterministic safety verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    shape: tuple[int, ...] = Field(min_length=1)
    strides: tuple[int, ...] = Field(min_length=1)
    dtype: str = Field(default="bfloat16", min_length=1)
    device: str = Field(default="cuda:0", min_length=1)
    storage_offset_elements: int = Field(default=0, ge=0)
    data_ptr: int = Field(default=0, ge=0)

    def is_contiguous(self) -> bool:
        if len(self.shape) != len(self.strides):
            return False
        expected = 1
        for dim, stride in zip(reversed(self.shape), reversed(self.strides), strict=True):
            if dim == 0:
                return True
            if dim > 1 and stride != expected:
                return False
            expected *= dim
        return True


class HCSplitKWorkspaceSpec(BaseModel):
    """Configuration for HyperConnection Split-K FP32 partial-sum workspace verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: int = Field(ge=1)
    down_n: int = Field(ge=1)
    split_k: int = Field(ge=1)
    scratch_bf16_per_row: int = Field(default=8192, ge=1)
    scratch_total_bf16_elements: int | None = Field(default=None, ge=1)
    align_offset_bf16: int = Field(default=0, ge=0)
    require_fp32_alignment_bytes: int = Field(default=4, ge=4)
    scratch_base_ptr_bytes: int = Field(default=0, ge=0)
    tensors: tuple[TensorLayoutSpec, ...] = ()


class SafetyCheckResult(BaseModel):
    """Result for one deterministic safety invariant check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: str
    passed: bool
    violations: tuple[str, ...] = ()
    metrics: dict[str, int | float | str | bool] = Field(default_factory=dict)


def check_hc_splitk_workspace(spec: HCSplitKWorkspaceSpec) -> SafetyCheckResult:
    """Deterministically verify HC Split-K FP32 partial-sum capacity, alignment, and layouts."""
    violations: list[str] = []

    if spec.require_fp32_alignment_bytes % 4 != 0:
        violations.append(
            f"[Evolith-DecodeSafety-02] require_fp32_alignment_bytes={spec.require_fp32_alignment_bytes} "
            "is not a multiple of 4 | FP32 partial sums require >= 4-byte alignment | "
            "Fix: set require_fp32_alignment_bytes to a multiple of 4 (e.g. 4 or 16)."
        )

    effective_base_bytes = spec.scratch_base_ptr_bytes + spec.align_offset_bf16 * 2
    if (spec.align_offset_bf16 % 2) != 0 or (
        effective_base_bytes % spec.require_fp32_alignment_bytes
    ) != 0:
        violations.append(
            f"[Evolith-DecodeSafety-02] HC Split-K scratch start offset "
            f"(align_offset_bf16={spec.align_offset_bf16}, effective_bytes={effective_base_bytes}) "
            f"violates {spec.require_fp32_alignment_bytes}-byte FP32 alignment | "
            "reinterpreting an odd BF16 offset as float32 causes misaligned access or silent view failure | "
            "Fix: align start offset to an even BF16 index divisible by alignment/2."
        )

    required_partial_bf16 = 2 * spec.split_k * spec.rows * spec.down_n
    required_total_bf16 = spec.align_offset_bf16 + required_partial_bf16
    available_total_bf16 = (
        spec.scratch_total_bf16_elements
        if spec.scratch_total_bf16_elements is not None
        else spec.rows * spec.scratch_bf16_per_row
    )
    required_per_row_bf16 = 2 * spec.split_k * spec.down_n

    if required_total_bf16 > available_total_bf16:
        violations.append(
            f"[Evolith-DecodeSafety-01] HC Split-K workspace overflow: "
            f"rows={spec.rows}, down_n={spec.down_n}, split_k={spec.split_k}, "
            f"align_offset_bf16={spec.align_offset_bf16} requires {required_total_bf16} BF16 elements "
            f"({required_per_row_bf16}/row) > available {available_total_bf16} BF16 elements "
            f"({spec.scratch_bf16_per_row}/row) | "
            "overflowing the caller BF16 scratch corrupts adjacent activation memory or raises view OOB | "
            "Fix: lower split_k (e.g. split_k <= available_per_row // (2 * down_n)) or allocate a dedicated verified workspace."
        )

    devices: set[str] = set()
    for t in spec.tensors:
        devices.add(t.device)
        if t.dtype.lower() not in ("bfloat16", "bf16"):
            violations.append(
                f"[Evolith-DecodeSafety-02] Tensor `{t.name}` has dtype={t.dtype!r}, expected `bfloat16` | "
                "HC Split-K fast path assumes BF16 activations/weights/scratch | "
                "Fix: fall back to generic path for non-BF16 dtypes."
            )
        if not t.is_contiguous():
            violations.append(
                f"[Evolith-DecodeSafety-02] Tensor `{t.name}` is non-contiguous "
                f"(shape={t.shape}, strides={t.strides}) | "
                "Split-K scratch view and vectorized loads require contiguous layout | "
                "Fix: reject fast path or materialize a contiguous buffer before launch."
            )
        if (t.storage_offset_elements % 2) != 0:
            violations.append(
                f"[Evolith-DecodeSafety-02] Tensor `{t.name}` has odd BF16 storage_offset="
                f"{t.storage_offset_elements} | odd 2-byte offset breaks 4-byte FP32/vector alignment | "
                "Fix: fall back to safe reference path or realign storage_offset to an even index."
            )
        if t.data_ptr > 0 and ((t.data_ptr + t.storage_offset_elements * 2) % 4) != 0:
            violations.append(
                f"[Evolith-DecodeSafety-02] Tensor `{t.name}` effective pointer "
                f"{t.data_ptr + t.storage_offset_elements * 2} is not 4-byte aligned | "
                "Fix: ensure 4-byte/16-byte aligned base allocation."
            )

    if len(devices) > 1:
        violations.append(
            f"[Evolith-DecodeSafety-02] HC Split-K tensors span multiple devices {sorted(devices)} | "
            "all operands and scratch must reside on the same CUDA device | "
            "Fix: validate uniform tensor.device before dispatch."
        )

    return SafetyCheckResult(
        check_id="HC_SPLITK_WORKSPACE_AND_LAYOUT",
        passed=not violations,
        violations=tuple(violations),
        metrics={
            "rows": spec.rows,
            "down_n": spec.down_n,
            "split_k": spec.split_k,
            "align_offset_bf16": spec.align_offset_bf16,
            "required_bf16": required_total_bf16,
            "required_per_row_bf16": required_per_row_bf16,
            "available_bf16": available_total_bf16,
            "margin_bf16": available_total_bf16 - required_total_bf16,
        },
    )


class WarmupIsolationSpec(BaseModel):
    """Pre/post-warmup snapshot of real request state and warmup block assignments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pre_warmup_request_digests: dict[str, str]
    post_warmup_request_digests: dict[str, str]
    live_request_blocks: tuple[int, ...] = ()
    warmup_written_blocks: tuple[int, ...] = ()
    designated_null_blocks: tuple[int, ...] = ()
    warmup_blocks_by_cache_group: dict[str, tuple[int, ...]] = Field(default_factory=dict)


def check_warmup_isolation(spec: WarmupIsolationSpec) -> SafetyCheckResult:
    """Verify warmup leaves real request states untouched and isolates cache-group warmup blocks."""
    violations: list[str] = []

    pre_keys = set(spec.pre_warmup_request_digests)
    post_keys = set(spec.post_warmup_request_digests)
    if pre_keys != post_keys:
        violations.append(
            f"[Evolith-DecodeSafety-03] Warmup altered tracked request set "
            f"(missing={sorted(pre_keys - post_keys)}, added={sorted(post_keys - pre_keys)}) | "
            "warmup must not register, evict, or mutate real serving requests | "
            "Fix: run capacity warmup strictly on isolated scratch/null slots."
        )
    for req_id in sorted(pre_keys & post_keys):
        if spec.pre_warmup_request_digests[req_id] != spec.post_warmup_request_digests[req_id]:
            violations.append(
                f"[Evolith-DecodeSafety-03] Real request `{req_id}` state digest changed across warmup | "
                "warmup writes corrupted live KV or recurrent state | "
                "Fix: redirect warmup KV writes strictly to designated null blocks."
            )

    live_set = set(spec.live_request_blocks)
    written_set = set(spec.warmup_written_blocks)
    null_set = set(spec.designated_null_blocks)

    live_overlap = sorted(live_set & written_set)
    if live_overlap:
        violations.append(
            f"[Evolith-DecodeSafety-03] Warmup wrote into live request KV block(s) {live_overlap} | "
            "warmup must never touch blocks owned by active requests | "
            "Fix: route warmup writes exclusively to designated null/scratch blocks."
        )
    if null_set:
        unapproved_writes = sorted(written_set - null_set)
        if unapproved_writes:
            violations.append(
                f"[Evolith-DecodeSafety-03] Warmup wrote outside designated null blocks: {unapproved_writes} | "
                "unexpected warmup block writes risk corrupting prefix cache or allocator state | "
                "Fix: confine warmup writes to `designated_null_blocks`."
            )

    group_names = sorted(spec.warmup_blocks_by_cache_group)
    for i, g1 in enumerate(group_names):
        b1 = set(spec.warmup_blocks_by_cache_group[g1])
        for g2 in group_names[i + 1 :]:
            shared = sorted(b1 & set(spec.warmup_blocks_by_cache_group[g2]))
            if shared:
                violations.append(
                    f"[Evolith-DecodeSafety-03] Cache groups `{g1}` and `{g2}` share warmup block(s) {shared} | "
                    "distinct cache groups (e.g. full/sliding/GDN/QSA) must not share warmup blocks | "
                    "Fix: allocate dedicated per-group warmup/null blocks."
                )

    return SafetyCheckResult(
        check_id="WARMUP_ISOLATION",
        passed=not violations,
        violations=tuple(violations),
        metrics={
            "checked_requests": len(pre_keys),
            "warmup_written_blocks": len(written_set),
            "cache_groups": len(group_names),
        },
    )


class KVBlockAccess(BaseModel):
    """Declared physical block ownership and access pattern for one request + cache group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    cache_group: str = Field(min_length=1)
    owned_writable_blocks: tuple[int, ...] = ()
    shared_readonly_blocks: tuple[int, ...] = ()
    written_blocks: tuple[int, ...] = ()
    recurrent_read_blocks: tuple[int, ...] = ()


class KVCacheOwnershipSpec(BaseModel):
    """Cluster of active request KV accesses plus designated null blocks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    null_blocks: tuple[int, ...] = ()
    accesses: tuple[KVBlockAccess, ...] = ()


def check_kv_cache_ownership(spec: KVCacheOwnershipSpec) -> SafetyCheckResult:
    """Verify KV block ownership, cross-request read-only prefix safety, null-block read ban, and group isolation."""
    violations: list[str] = []
    null_set = set(spec.null_blocks)
    owner_by_group_block: dict[tuple[str, int], str] = {}
    groups_by_block: dict[int, set[str]] = {}
    shared_ro_holders: dict[tuple[str, int], set[str]] = {}
    recurrent_readers: dict[tuple[str, int], set[str]] = {}

    for acc in spec.accesses:
        for blk in acc.shared_readonly_blocks:
            shared_ro_holders.setdefault((acc.cache_group, blk), set()).add(acc.request_id)
        for blk in acc.recurrent_read_blocks:
            recurrent_readers.setdefault((acc.cache_group, blk), set()).add(acc.request_id)

    for acc in spec.accesses:
        owned = set(acc.owned_writable_blocks)
        shared_ro = set(acc.shared_readonly_blocks)
        written = set(acc.written_blocks)
        rec_reads = set(acc.recurrent_read_blocks)

        for blk in owned | shared_ro | written | rec_reads:
            groups_by_block.setdefault(blk, set()).add(acc.cache_group)

        ro_writes = sorted(written & shared_ro)
        if ro_writes:
            violations.append(
                f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` (`{acc.cache_group}`) wrote "
                f"to shared read-only prefix block(s) {ro_writes} | "
                "mutating shared prefix blocks silently corrupts other requests | "
                "Fix: copy-on-write into private owned blocks before writing."
            )

        for blk in sorted(owned | written):
            holders = shared_ro_holders.get((acc.cache_group, blk), set()) - {acc.request_id}
            if holders:
                action = "wrote to" if blk in written else "claimed writable ownership of"
                violations.append(
                    f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` (`{acc.cache_group}`) {action} "
                    f"block {blk} which is held in shared_readonly_blocks by request(s) {sorted(holders)} | "
                    "cross-request writes or exclusive ownership claims on shared prefix blocks corrupt peer KV state | "
                    "Fix: allocate a fresh copy-on-write block instead of writing or owning any shared prefix block."
                )

        for blk in sorted(written):
            peer_readers = recurrent_readers.get((acc.cache_group, blk), set()) - {acc.request_id}
            if peer_readers and blk not in null_set:
                violations.append(
                    f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` (`{acc.cache_group}`) wrote "
                    f"to block {blk} concurrently read as recurrent state by request(s) {sorted(peer_readers)} | "
                    "concurrent write/read across distinct requests causes KV/recurrent state corruption | "
                    "Fix: enforce disjoint physical block ownership across active requests."
                )

        unowned_writes = sorted(written - owned - null_set)
        if unowned_writes:
            violations.append(
                f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` (`{acc.cache_group}`) wrote "
                f"to unowned block(s) {unowned_writes} | "
                "Fix: allocate and bind writable physical blocks before launching KV write kernels."
            )

        null_rec_reads = sorted(rec_reads & null_set)
        if null_rec_reads:
            violations.append(
                f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` (`{acc.cache_group}`) read "
                f"recurrent/ring state from Null Block(s) {null_rec_reads} | "
                "QSA/GDN recurrent state must never be read from shared warmup Null Blocks | "
                "Fix: mask out null-block slots or guard recurrent reads behind valid-state checks."
            )

        for blk in sorted(owned):
            if blk in null_set:
                violations.append(
                    f"[Evolith-DecodeSafety-04] Request `{acc.request_id}` claims writable ownership "
                    f"of Null Block {blk} | Fix: keep Null Blocks reserved outside request allocation."
                )
                continue
            key = (acc.cache_group, blk)
            prev_owner = owner_by_group_block.get(key)
            if prev_owner is not None and prev_owner != acc.request_id:
                violations.append(
                    f"[Evolith-DecodeSafety-04] Physical block {blk} in `{acc.cache_group}` has "
                    f"conflicting writable owners `{prev_owner}` and `{acc.request_id}` | "
                    "Fix: enforce unique writable block ownership in the KV block allocator."
                )
            else:
                owner_by_group_block[key] = acc.request_id

    for blk, groups in sorted(groups_by_block.items()):
        if blk not in null_set and len(groups) > 1:
            violations.append(
                f"[Evolith-DecodeSafety-04] Physical block {blk} is referenced across distinct "
                f"cache groups {sorted(groups)} | Fix: partition physical block pools by cache group."
            )

    return SafetyCheckResult(
        check_id="KV_CACHE_OWNERSHIP",
        passed=not violations,
        violations=tuple(violations),
        metrics={
            "checked_accesses": len(spec.accesses),
            "unique_blocks": len(groups_by_block),
            "null_blocks": len(null_set),
        },
    )


class BufferRegion(BaseModel):
    """Contiguous byte span `[start, end)` of one kernel operand buffer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    data_ptr: int = Field(ge=0)
    storage_offset_bytes: int = Field(default=0, ge=0)
    nbytes: int = Field(gt=0)
    access_mode: Literal["read", "write", "read_write"]
    device: str = Field(default="cuda:0", min_length=1)

    @property
    def start_byte(self) -> int:
        return self.data_ptr + self.storage_offset_bytes

    @property
    def end_byte(self) -> int:
        return self.start_byte + self.nbytes


class BufferAliasingSpec(BaseModel):
    """Set of operand regions for a kernel invocation plus explicitly approved alias pairs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    regions: tuple[BufferRegion, ...] = ()
    approved_alias_pairs: tuple[tuple[str, str], ...] = ()


def check_buffer_aliasing(spec: BufferAliasingSpec) -> SafetyCheckResult:
    """Reject any unapproved overlapping byte spans where at least one region is writable."""
    violations: list[str] = []
    approved = {frozenset((a, b)) for a, b in spec.approved_alias_pairs}
    checked_pairs = 0

    for i, reg_a in enumerate(spec.regions):
        for reg_b in spec.regions[i + 1 :]:
            if reg_a.device != reg_b.device:
                continue
            checked_pairs += 1
            if reg_a.access_mode == "read" and reg_b.access_mode == "read":
                continue
            overlaps = reg_a.start_byte < reg_b.end_byte and reg_b.start_byte < reg_a.end_byte
            if not overlaps:
                continue
            if frozenset((reg_a.name, reg_b.name)) in approved:
                continue
            overlap_lo = max(reg_a.start_byte, reg_b.start_byte)
            overlap_hi = min(reg_a.end_byte, reg_b.end_byte)
            violations.append(
                f"[Evolith-DecodeSafety-05] Unapproved buffer aliasing between `{reg_a.name}` "
                f"({reg_a.access_mode}) and `{reg_b.name}` ({reg_b.access_mode}) on "
                f"{reg_a.device} over bytes [{overlap_lo}, {overlap_hi}) | "
                "overlapping write buffers cause silent data races or activation corruption | "
                "Fix: allocate disjoint scratch/output buffers or explicitly prove and register safe in-place reuse."
            )

    return SafetyCheckResult(
        check_id="BUFFER_ALIASING",
        passed=not violations,
        violations=tuple(violations),
        metrics={
            "regions": len(spec.regions),
            "checked_pairs": checked_pairs,
        },
    )


class CUDAGraphReplaySample(BaseModel):
    """Observation from one replay of a captured CUDA Graph with fixed input and state."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    replay_index: int = Field(ge=0)
    output_digest: str = Field(min_length=1)
    max_abs_diff_vs_first: float = Field(ge=0.0)
    inputs_unchanged: bool
    alloc_delta_bytes: int = Field(ge=0)
    execution_counter_delta: int = Field(ge=0)


class CUDAGraphReplaySpec(BaseModel):
    """Set of repeated replays plus invariance thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    replays: tuple[CUDAGraphReplaySample, ...] = Field(min_length=2)
    max_allowed_replay_diff: float = Field(default=0.0, ge=0.0)
    require_exact_digest_match: bool = True
    require_zero_steady_alloc: Literal[True] = True
    require_positive_execution_counter: Literal[True] = True


def check_cuda_graph_replay_consistency(spec: CUDAGraphReplaySpec) -> SafetyCheckResult:
    """Verify deterministic CUDA Graph replay, zero steady-state allocs, and execution counters."""
    violations: list[str] = []
    first = spec.replays[0]
    max_diff = 0.0
    total_alloc_delta = 0

    if len({s.replay_index for s in spec.replays}) != len(spec.replays):
        violations.append(
            "[Evolith-DecodeSafety-06] Duplicate replay index | repeated samples cannot "
            "prove independent execution | Fix: supply one distinct index per replay."
        )

    for sample in spec.replays:
        max_diff = max(max_diff, sample.max_abs_diff_vs_first)
        total_alloc_delta += sample.alloc_delta_bytes
        if not sample.inputs_unchanged:
            violations.append(
                f"[Evolith-DecodeSafety-06] Replay #{sample.replay_index} mutated fixed input tensor(s) | "
                "CUDA Graph replay must preserve read-only inputs | "
                "Fix: eliminate in-place input writes inside the captured graph."
            )
        if spec.require_exact_digest_match and sample.output_digest != first.output_digest:
            violations.append(
                f"[Evolith-DecodeSafety-06] Replay #{sample.replay_index} output digest "
                f"`{sample.output_digest}` != replay #0 `{first.output_digest}` | "
                "non-deterministic or stateful stale-buffer drift detected across replays | "
                "Fix: clear/initialize scratch deterministically and remove non-deterministic atomics."
            )
        if sample.max_abs_diff_vs_first > spec.max_allowed_replay_diff:
            violations.append(
                f"[Evolith-DecodeSafety-06] Replay #{sample.replay_index} max_abs_diff="
                f"{sample.max_abs_diff_vs_first} > allowed {spec.max_allowed_replay_diff} | "
                "Fix: ensure identical output across repeated graph replays."
            )
        if spec.require_zero_steady_alloc and sample.alloc_delta_bytes > 0:
            violations.append(
                f"[Evolith-DecodeSafety-06] Replay #{sample.replay_index} performed unexpected "
                f"steady-state allocation of {sample.alloc_delta_bytes} bytes | "
                "Fix: pre-allocate all scratch and bias tensors outside graph replay."
            )
        if spec.require_positive_execution_counter and sample.execution_counter_delta <= 0:
            violations.append(
                f"[Evolith-DecodeSafety-06] Replay #{sample.replay_index} recorded "
                f"execution_counter_delta={sample.execution_counter_delta} <= 0 | "
                "cannot prove the candidate kernel actually executed inside the captured graph | "
                "Fix: instrument and verify a per-launch execution counter on the candidate path."
            )

    return SafetyCheckResult(
        check_id="CUDA_GRAPH_REPLAY_CONSISTENCY",
        passed=not violations,
        violations=tuple(violations),
        metrics={
            "replay_count": len(spec.replays),
            "max_abs_diff_vs_first": max_diff,
            "total_alloc_delta_bytes": total_alloc_delta,
        },
    )


class DecodeSafetySuiteInput(BaseModel):
    """Combined input bundle for running all configured deterministic decode safety checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hc_splitk_checks: tuple[HCSplitKWorkspaceSpec, ...] = ()
    warmup_isolation: WarmupIsolationSpec | None = None
    kv_cache_ownership: KVCacheOwnershipSpec | None = None
    buffer_aliasing: BufferAliasingSpec | None = None
    cuda_graph_replay: CUDAGraphReplaySpec | None = None


class DecodeSafetyReport(BaseModel):
    """Aggregated deterministic safety verification verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.decode_safety_report.v1"] = "evolith.decode_safety_report.v1"
    passed: bool
    checks: tuple[SafetyCheckResult, ...]
    violations: tuple[str, ...]


def run_decode_safety_suite(suite: DecodeSafetySuiteInput) -> DecodeSafetyReport:
    """Execute all configured deterministic decode safety checks (fail-closed if empty)."""
    results: list[SafetyCheckResult] = []
    for hc_spec in suite.hc_splitk_checks:
        results.append(check_hc_splitk_workspace(hc_spec))
    if suite.warmup_isolation is not None:
        results.append(check_warmup_isolation(suite.warmup_isolation))
    if suite.kv_cache_ownership is not None:
        results.append(check_kv_cache_ownership(suite.kv_cache_ownership))
    if suite.buffer_aliasing is not None:
        results.append(check_buffer_aliasing(suite.buffer_aliasing))
    if suite.cuda_graph_replay is not None:
        results.append(check_cuda_graph_replay_consistency(suite.cuda_graph_replay))

    if not results:
        fail = SafetyCheckResult(
            check_id="EMPTY_SAFETY_SUITE",
            passed=False,
            violations=(
                "[Evolith-DecodeSafety-00] No safety checks supplied to decode safety suite | "
                "empty verification suites must fail closed | "
                "Fix: provide at least one workspace, warmup, KV, aliasing, or replay check spec.",
            ),
        )
        results.append(fail)

    all_violations = tuple(v for r in results for v in r.violations)
    return DecodeSafetyReport(
        passed=all(r.passed for r in results),
        checks=tuple(results),
        violations=all_violations,
    )


def verify_decode_safety_file(path: Path) -> DecodeSafetyReport:
    """Load a JSON ``DecodeSafetySuiteInput`` from disk and run all checks."""
    suite = DecodeSafetySuiteInput.model_validate_json(path.read_bytes())
    return run_decode_safety_suite(suite)


__all__ = [
    "BufferAliasingSpec",
    "BufferRegion",
    "CUDAGraphReplaySample",
    "CUDAGraphReplaySpec",
    "DECODE_SAFETY_SCHEMA_VERSION",
    "DecodeSafetyReport",
    "DecodeSafetySuiteInput",
    "HCSplitKWorkspaceSpec",
    "KVBlockAccess",
    "KVCacheOwnershipSpec",
    "SafetyCheckResult",
    "TensorLayoutSpec",
    "WarmupIsolationSpec",
    "check_buffer_aliasing",
    "check_cuda_graph_replay_consistency",
    "check_hc_splitk_workspace",
    "check_kv_cache_ownership",
    "check_warmup_isolation",
    "run_decode_safety_suite",
    "verify_decode_safety_file",
]

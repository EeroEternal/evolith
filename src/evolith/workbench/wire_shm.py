"""`xe-wire` v5 POSIX Shared-Memory Step Publisher & Source Layout Parity Guard.

Extracted from `gpu_daemon.py` (`P1-3`) so wire constants, `WireGeometry`,
`WirePlanLayout`, `PosixShmStepPublisher`, and `verify_wire_shm_source_parity`
form an isolated, independently testable layer with zero dependency on `evolith.xengine`.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

# Exact `xe-wire` v6 binary layout constants mirrored from `xengine_worker/shm_bridge.py`
XENGINE_SHM_MAGIC = 0x5A53_5445_505F_5631
XENGINE_PROTOCOL_VERSION = 6
SHM_SUPERBLOCK_STRUCT_BYTES = 128
SHM_SUPERBLOCK_REGION_BYTES = 4096
WORKER_STATES_OFFSET = 4096
WORKER_STATES_REGION_BYTES = 4096
WORKER_STATE_BYTES = 64
SUPERBLOCK_TOTAL_BYTES_OFFSET = 48
SUPERBLOCK_PLAN_OFFSETS_OFFSET = 56
SUPERBLOCK_PLAN_STRIDE_OFFSET = 72
SUPERBLOCK_RESULT_OFFSETS_OFFSET = 80
SUPERBLOCK_RESULT_STRIDE_OFFSET = 96
SUPERBLOCK_LAYOUT_HASH_OFFSET = 104
SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET = 112
SUPERBLOCK_ABORT_OFFSET = 128
WORKER_HEARTBEAT_OFFSET = 8
WORKER_STATUS_OFFSET = 24
WORKER_NUMA_OFFSET = 40
WORKER_TRITON_RECOMP_OFFSET = 44
WORKER_WATCHED_KERNELS_OFFSET = 48
STEP_HEADER_BYTES = 64
STEP_HEADER_FLAGS_OFFSET = 40
STEP_RESULT_HEADER_BYTES = 64
SEQ_STEP_OUTPUT_BYTES = 104
SEQ_OUTPUT_LOGPROBS_OFFSET = 72
STEP_FLAG_DECODE_ONLY = 1
STEP_FLAG_DEVICE_TOKENS = 1 << 1
STEP_FLAG_NEXT_PREPUBLISHED = 1 << 2
STEP_FLAG_SAMPLING = 1 << 3
STEP_FLAG_PENALTY = 1 << 4
STEP_FLAG_LOGIT_MASK = 1 << 5
MAX_LOGIT_MASK_VOCAB = 262_144
LOGIT_MASK_WORDS = MAX_LOGIT_MASK_VOCAB // 32
MAX_DECODE_GRAPH_SEQS = 512
OPCODE_NORMAL_STEP = 1
VEC_ALIGN = 256
PAGE_ALIGN = 4096


def _align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class WireGeometry:
    world_size: int = 8
    max_seqs: int = 128
    max_step_tokens: int = 4096
    max_decoder_rows: int = 4096
    max_pages_per_seq: int = 256
    page_block_tokens: int = 128
    spec_verify_width: int = 1


@dataclass(frozen=True)
class WirePlanLayout:
    total_slot_bytes: int
    header_offset: int
    token_ids_offset: int
    positions_offset: int
    req_slot_ids_offset: int
    replay_mask_offset: int
    engram_prev_window_offset: int
    narrow_keep_indices_offset: int
    sample_row_indices_offset: int
    seq_lens_offset: int
    query_start_loc_offset: int
    global_kv_page_table_offset: int
    swa_page_table_offset: int
    compressor_slot_ids_offset: int
    temperatures_offset: int
    top_p_offset: int
    top_k_offset: int
    rng_seeds_offset: int
    presence_penalties_offset: int
    frequency_penalties_offset: int
    penalty_reset_mask_offset: int
    logit_mask_row_flags_offset: int
    logit_mask_bits_offset: int

    @classmethod
    def compute(cls, g: WireGeometry) -> WirePlanLayout:
        max_t = g.max_step_tokens
        max_dec = g.max_decoder_rows
        max_b = g.max_seqs
        max_p = g.max_pages_per_seq

        header_offset = 0
        cursor = _align_up(STEP_HEADER_BYTES, VEC_ALIGN)
        token_ids_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)
        positions_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)
        req_slot_ids_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)
        replay_mask_offset = cursor
        cursor = _align_up(cursor + max_t, VEC_ALIGN)
        engram_prev_window_offset = cursor
        cursor = _align_up(cursor + max_t * 3 * 4, VEC_ALIGN)
        narrow_keep_indices_offset = cursor
        cursor = _align_up(cursor + max_dec * 4, VEC_ALIGN)
        sample_row_indices_offset = cursor
        cursor = _align_up(cursor + max_dec * 4, VEC_ALIGN)
        seq_lens_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        query_start_loc_offset = cursor
        cursor = _align_up(cursor + (max_b + 1) * 4, VEC_ALIGN)
        global_kv_page_table_offset = cursor
        cursor = _align_up(cursor + max_b * max_p * 4, VEC_ALIGN)
        swa_page_table_offset = cursor
        cursor = _align_up(cursor + max_b * 4 * 4, VEC_ALIGN)
        compressor_slot_ids_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        temperatures_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        top_p_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        top_k_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        rng_seeds_offset = cursor
        cursor = _align_up(cursor + max_b * 8, VEC_ALIGN)
        presence_penalties_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        frequency_penalties_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)
        penalty_reset_mask_offset = cursor
        cursor = _align_up(cursor + max_b, VEC_ALIGN)
        logit_mask_row_flags_offset = cursor
        cursor = _align_up(cursor + max_b, VEC_ALIGN)
        logit_mask_bits_offset = cursor
        cursor = _align_up(cursor + max_b * LOGIT_MASK_WORDS * 4, PAGE_ALIGN)

        return cls(
            total_slot_bytes=cursor,
            header_offset=header_offset,
            token_ids_offset=token_ids_offset,
            positions_offset=positions_offset,
            req_slot_ids_offset=req_slot_ids_offset,
            replay_mask_offset=replay_mask_offset,
            engram_prev_window_offset=engram_prev_window_offset,
            narrow_keep_indices_offset=narrow_keep_indices_offset,
            sample_row_indices_offset=sample_row_indices_offset,
            seq_lens_offset=seq_lens_offset,
            query_start_loc_offset=query_start_loc_offset,
            global_kv_page_table_offset=global_kv_page_table_offset,
            swa_page_table_offset=swa_page_table_offset,
            compressor_slot_ids_offset=compressor_slot_ids_offset,
            temperatures_offset=temperatures_offset,
            top_p_offset=top_p_offset,
            top_k_offset=top_k_offset,
            rng_seeds_offset=rng_seeds_offset,
            presence_penalties_offset=presence_penalties_offset,
            frequency_penalties_offset=frequency_penalties_offset,
            penalty_reset_mask_offset=penalty_reset_mask_offset,
            logit_mask_row_flags_offset=logit_mask_row_flags_offset,
            logit_mask_bits_offset=logit_mask_bits_offset,
        )


def compute_wire_layout_hash(layout: WirePlanLayout, result_slot_stride: int) -> int:
    fnv_hash = 0xCBF2_9CE4_8422_2325
    fnv_prime = 0x0000_0100_0000_01B3
    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    words = (
        XENGINE_PROTOCOL_VERSION,
        SHM_SUPERBLOCK_STRUCT_BYTES,
        WORKER_STATE_BYTES,
        STEP_HEADER_BYTES,
        STEP_RESULT_HEADER_BYTES,
        SEQ_STEP_OUTPUT_BYTES,
        SUPERBLOCK_ABORT_OFFSET,
        WORKER_STATES_OFFSET,
        STEP_FLAG_DECODE_ONLY,
        STEP_FLAG_DEVICE_TOKENS,
        STEP_FLAG_NEXT_PREPUBLISHED,
        STEP_FLAG_SAMPLING,
        STEP_FLAG_PENALTY,
        STEP_FLAG_LOGIT_MASK,
        LOGIT_MASK_WORDS,
        MAX_DECODE_GRAPH_SEQS,
        SUPERBLOCK_TOTAL_BYTES_OFFSET,
        SUPERBLOCK_PLAN_OFFSETS_OFFSET,
        SUPERBLOCK_PLAN_STRIDE_OFFSET,
        SUPERBLOCK_RESULT_OFFSETS_OFFSET,
        SUPERBLOCK_RESULT_STRIDE_OFFSET,
        SUPERBLOCK_LAYOUT_HASH_OFFSET,
        SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET,
        WORKER_HEARTBEAT_OFFSET,
        WORKER_STATUS_OFFSET,
        WORKER_NUMA_OFFSET,
        WORKER_TRITON_RECOMP_OFFSET,
        WORKER_WATCHED_KERNELS_OFFSET,
        STEP_HEADER_FLAGS_OFFSET,
        SEQ_OUTPUT_LOGPROBS_OFFSET,
        layout.total_slot_bytes,
        layout.header_offset,
        layout.token_ids_offset,
        layout.positions_offset,
        layout.req_slot_ids_offset,
        layout.replay_mask_offset,
        layout.engram_prev_window_offset,
        layout.narrow_keep_indices_offset,
        layout.sample_row_indices_offset,
        layout.seq_lens_offset,
        layout.query_start_loc_offset,
        layout.global_kv_page_table_offset,
        layout.swa_page_table_offset,
        layout.compressor_slot_ids_offset,
        layout.temperatures_offset,
        layout.top_p_offset,
        layout.top_k_offset,
        layout.rng_seeds_offset,
        layout.presence_penalties_offset,
        layout.frequency_penalties_offset,
        layout.penalty_reset_mask_offset,
        layout.logit_mask_row_flags_offset,
        layout.logit_mask_bits_offset,
        result_slot_stride,
    )
    for word in words:
        for byte in int(word).to_bytes(8, "little", signed=False):
            fnv_hash ^= byte
            fnv_hash = (fnv_hash * fnv_prime) & mask64
    return fnv_hash


class PosixShmStepPublisher:
    """Creates a `xe-wire` v5 POSIX SHM superblock and publishes prefill/decode plans."""

    def __init__(
        self,
        name: str,
        geometry: WireGeometry | None = None,
        *,
        max_decode_graph_seqs: int = 128,
        shm_dir: Path | None = None,
        token_streams: list[np.ndarray] | None = None,
    ) -> None:
        if not name or "/" in name or name in {".", ".."}:
            raise ValueError("SHM name must be one nonempty path component")
        self.name = name
        self.geometry = geometry or WireGeometry()
        self.max_decode_graph_seqs = max_decode_graph_seqs
        self.shm_dir = shm_dir or Path("/dev/shm")
        self.token_streams = token_streams or []
        self.path = self.shm_dir / name
        self.layout = WirePlanLayout.compute(self.geometry)
        self.result_slot_stride = _align_up(
            STEP_RESULT_HEADER_BYTES + self.geometry.max_seqs * SEQ_STEP_OUTPUT_BYTES,
            PAGE_ALIGN,
        )
        self.layout_hash = compute_wire_layout_hash(self.layout, self.result_slot_stride)
        plans_base = SHM_SUPERBLOCK_REGION_BYTES + WORKER_STATES_REGION_BYTES
        self.plan_slot_offsets = (plans_base, plans_base + self.layout.total_slot_bytes)
        results_base = plans_base + 2 * self.layout.total_slot_bytes
        self.result_slot_offsets = (results_base, results_base + self.result_slot_stride)
        self.total_shm_bytes = results_base + 2 * self.result_slot_stride

        self.shm_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            str(self.path),
            os.O_CREAT | os.O_TRUNC | os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        try:
            os.ftruncate(fd, self.total_shm_bytes)
            self._mapping = mmap.mmap(
                fd,
                self.total_shm_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            os.close(fd)

        self._write_superblock()
        for slot in (0, 1):
            pt = self._array(
                self.plan_slot_offsets[slot] + self.layout.global_kv_page_table_offset,
                self.geometry.max_seqs * self.geometry.max_pages_per_seq,
                np.int32,
            )
            pt.fill(-1)
        self._closed = False

    def _write_superblock(self) -> None:
        g = self.geometry
        struct.pack_into(
            "<Q9I",
            self._mapping,
            0,
            XENGINE_SHM_MAGIC,
            XENGINE_PROTOCOL_VERSION,
            g.world_size,
            g.max_seqs,
            g.max_step_tokens,
            g.max_decoder_rows,
            g.max_pages_per_seq,
            g.page_block_tokens,
            g.spec_verify_width,
            os.getpid(),
        )
        struct.pack_into("<Q", self._mapping, SUPERBLOCK_TOTAL_BYTES_OFFSET, self.total_shm_bytes)
        struct.pack_into(
            "<2Q",
            self._mapping,
            SUPERBLOCK_PLAN_OFFSETS_OFFSET,
            self.plan_slot_offsets[0],
            self.plan_slot_offsets[1],
        )
        struct.pack_into(
            "<Q", self._mapping, SUPERBLOCK_PLAN_STRIDE_OFFSET, self.layout.total_slot_bytes
        )
        struct.pack_into(
            "<2Q",
            self._mapping,
            SUPERBLOCK_RESULT_OFFSETS_OFFSET,
            self.result_slot_offsets[0],
            self.result_slot_offsets[1],
        )
        struct.pack_into(
            "<Q", self._mapping, SUPERBLOCK_RESULT_STRIDE_OFFSET, self.result_slot_stride
        )
        struct.pack_into("<Q", self._mapping, SUPERBLOCK_LAYOUT_HASH_OFFSET, self.layout_hash)
        struct.pack_into(
            "<I",
            self._mapping,
            SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET,
            self.max_decode_graph_seqs,
        )

    def _array(self, offset: int, count: int, dtype: Any) -> np.ndarray:
        return np.frombuffer(self._mapping, dtype=np.dtype(dtype), count=count, offset=offset)

    def assign_linear_page_tables(self, *, total_seqs: int, pages_per_seq: int) -> None:
        """Populate 0-based KV page indices (`-1` = null block) in both parity slots."""
        max_b = self.geometry.max_seqs
        max_p = self.geometry.max_pages_per_seq
        if total_seqs > max_b or pages_per_seq > max_p:
            raise ValueError(
                f"Requested ({total_seqs}, {pages_per_seq}) exceeds geometry ({max_b}, {max_p})"
            )
        for slot in (0, 1):
            pt = self._array(
                self.plan_slot_offsets[slot] + self.layout.global_kv_page_table_offset,
                max_b * max_p,
                np.int32,
            ).reshape(max_b, max_p)
            pt.fill(-1)
            for s in range(total_seqs):
                base_page = s * pages_per_seq
                pt[s, :pages_per_seq] = np.arange(
                    base_page, base_page + pages_per_seq, dtype=np.int32
                )

    def publish_prefill_step(
        self,
        *,
        step_id: int,
        slot_ids: Sequence[int],
        context_len: int,
        prompt_seed: int = 101,
    ) -> None:
        num_seqs = len(slot_ids)
        total_tokens = num_seqs * context_len
        if total_tokens > self.geometry.max_step_tokens:
            raise ValueError(
                f"Prefill tokens {total_tokens} exceed max_step_tokens={self.geometry.max_step_tokens}"
            )
        base = self.plan_slot_offsets[step_id & 1]
        tok = self._array(base + self.layout.token_ids_offset, total_tokens, np.int32)
        pos = self._array(base + self.layout.positions_offset, total_tokens, np.int32)
        req_slots = self._array(base + self.layout.req_slot_ids_offset, total_tokens, np.int32)
        seq_lens = self._array(base + self.layout.seq_lens_offset, num_seqs, np.int32)
        qsl = self._array(base + self.layout.query_start_loc_offset, num_seqs + 1, np.int32)
        prev_win = self._array(
            base + self.layout.engram_prev_window_offset, num_seqs * 3, np.int32
        ).reshape(num_seqs, 3)
        sample_rows = self._array(base + self.layout.sample_row_indices_offset, num_seqs, np.int32)

        qsl[0] = 0
        for i, s_id in enumerate(slot_ids):
            start = i * context_len
            end = start + context_len
            qsl[i + 1] = end
            seq_lens[i] = context_len
            pos[start:end] = np.arange(context_len, dtype=np.int32)
            req_slots[start:end] = int(s_id)
            stream = self._seq_stream(int(s_id), context_len + 64, prompt_seed)
            tok[start:end] = stream[:context_len]
            prev_win[i, :] = -1
            sample_rows[i] = end - 1

        self._publish_header(
            base=base,
            step_id=step_id,
            opcode=OPCODE_NORMAL_STEP,
            num_seqs=num_seqs,
            num_encoder_tokens=total_tokens,
            encoder_graph_bucket=total_tokens,
            num_decoder_rows=total_tokens,
            decoder_graph_bucket=0,
            num_sample_rows=num_seqs,
            flags=0,
        )

    def _seq_stream(self, slot_id: int, min_len: int, seed: int) -> np.ndarray:
        if self.token_streams:
            base = self.token_streams[slot_id % len(self.token_streams)]
            if len(base) >= min_len:
                return base
            reps = (min_len + len(base) - 1) // len(base)
            return np.tile(base, reps)[:min_len]
        return ((np.arange(min_len, dtype=np.int32) * 13 + seed + slot_id * 7) % 4096) + 16

    def publish_decode_step(
        self,
        *,
        step_id: int,
        num_seqs: int,
        decode_pos: int,
        decode_graph_bucket: int,
        token_seed: int = 101,
    ) -> None:
        base = self.plan_slot_offsets[step_id & 1]
        tok = self._array(base + self.layout.token_ids_offset, num_seqs, np.int32)
        pos = self._array(base + self.layout.positions_offset, num_seqs, np.int32)
        req_slots = self._array(base + self.layout.req_slot_ids_offset, num_seqs, np.int32)
        seq_lens = self._array(base + self.layout.seq_lens_offset, num_seqs, np.int32)
        qsl = self._array(base + self.layout.query_start_loc_offset, num_seqs + 1, np.int32)
        prev_win = self._array(
            base + self.layout.engram_prev_window_offset, num_seqs * 3, np.int32
        ).reshape(num_seqs, 3)
        sample_rows = self._array(base + self.layout.sample_row_indices_offset, num_seqs, np.int32)

        idx = np.arange(num_seqs, dtype=np.int32)
        pos[:] = int(decode_pos)
        req_slots[:] = idx
        seq_lens[:] = int(decode_pos) + 1
        qsl[:] = np.arange(num_seqs + 1, dtype=np.int32)
        sample_rows[:] = idx
        for s in range(num_seqs):
            stream = self._seq_stream(s, decode_pos + 4, token_seed)
            tok[s] = int(stream[decode_pos])
            prev_win[s, 0] = int(stream[decode_pos - 3]) if decode_pos >= 3 else -1
            prev_win[s, 1] = int(stream[decode_pos - 2]) if decode_pos >= 2 else -1
            prev_win[s, 2] = int(stream[decode_pos - 1]) if decode_pos >= 1 else -1

        self._publish_header(
            base=base,
            step_id=step_id,
            opcode=OPCODE_NORMAL_STEP,
            num_seqs=num_seqs,
            num_encoder_tokens=num_seqs,
            encoder_graph_bucket=0,
            num_decoder_rows=num_seqs,
            decoder_graph_bucket=decode_graph_bucket,
            num_sample_rows=num_seqs,
            flags=STEP_FLAG_DECODE_ONLY,
        )

    def _publish_header(
        self,
        *,
        base: int,
        step_id: int,
        opcode: int,
        num_seqs: int,
        num_encoder_tokens: int,
        encoder_graph_bucket: int,
        num_decoder_rows: int,
        decoder_graph_bucket: int,
        num_sample_rows: int,
        flags: int,
    ) -> None:
        struct.pack_into(
            "<12I",
            self._mapping,
            base + 8,
            opcode,
            num_seqs,
            num_encoder_tokens,
            encoder_graph_bucket,
            num_decoder_rows,
            decoder_graph_bucket,
            num_sample_rows,
            0,
            flags,
            0,
            0,
            0,
        )
        struct.pack_into("<Q", self._mapping, base, int(step_id))

    def close(self, *, unlink: bool = True) -> None:
        if not self._closed:
            self._mapping.close()
            self._closed = True
        if unlink:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass



_MIRRORED_WIRE_CONSTANTS: dict[str, int] = {
    "XENGINE_SHM_MAGIC": XENGINE_SHM_MAGIC,
    "XENGINE_PROTOCOL_VERSION": XENGINE_PROTOCOL_VERSION,
    "SHM_SUPERBLOCK_STRUCT_BYTES": SHM_SUPERBLOCK_STRUCT_BYTES,
    "SHM_SUPERBLOCK_REGION_BYTES": SHM_SUPERBLOCK_REGION_BYTES,
    "WORKER_STATES_OFFSET": WORKER_STATES_OFFSET,
    "WORKER_STATES_REGION_BYTES": WORKER_STATES_REGION_BYTES,
    "WORKER_STATE_BYTES": WORKER_STATE_BYTES,
    "SUPERBLOCK_TOTAL_BYTES_OFFSET": SUPERBLOCK_TOTAL_BYTES_OFFSET,
    "SUPERBLOCK_PLAN_OFFSETS_OFFSET": SUPERBLOCK_PLAN_OFFSETS_OFFSET,
    "SUPERBLOCK_PLAN_STRIDE_OFFSET": SUPERBLOCK_PLAN_STRIDE_OFFSET,
    "SUPERBLOCK_RESULT_OFFSETS_OFFSET": SUPERBLOCK_RESULT_OFFSETS_OFFSET,
    "SUPERBLOCK_RESULT_STRIDE_OFFSET": SUPERBLOCK_RESULT_STRIDE_OFFSET,
    "SUPERBLOCK_LAYOUT_HASH_OFFSET": SUPERBLOCK_LAYOUT_HASH_OFFSET,
    "SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET": SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET,
    "SUPERBLOCK_ABORT_OFFSET": SUPERBLOCK_ABORT_OFFSET,
    "WORKER_HEARTBEAT_OFFSET": WORKER_HEARTBEAT_OFFSET,
    "WORKER_STATUS_OFFSET": WORKER_STATUS_OFFSET,
    "WORKER_NUMA_OFFSET": WORKER_NUMA_OFFSET,
    "WORKER_TRITON_RECOMP_OFFSET": WORKER_TRITON_RECOMP_OFFSET,
    "WORKER_WATCHED_KERNELS_OFFSET": WORKER_WATCHED_KERNELS_OFFSET,
    "STEP_HEADER_BYTES": STEP_HEADER_BYTES,
    "STEP_HEADER_FLAGS_OFFSET": STEP_HEADER_FLAGS_OFFSET,
    "STEP_RESULT_HEADER_BYTES": STEP_RESULT_HEADER_BYTES,
    "SEQ_STEP_OUTPUT_BYTES": SEQ_STEP_OUTPUT_BYTES,
    "SEQ_OUTPUT_LOGPROBS_OFFSET": SEQ_OUTPUT_LOGPROBS_OFFSET,
    "STEP_FLAG_DECODE_ONLY": STEP_FLAG_DECODE_ONLY,
    "STEP_FLAG_DEVICE_TOKENS": STEP_FLAG_DEVICE_TOKENS,
    "STEP_FLAG_NEXT_PREPUBLISHED": STEP_FLAG_NEXT_PREPUBLISHED,
    "STEP_FLAG_SAMPLING": STEP_FLAG_SAMPLING,
    "STEP_FLAG_PENALTY": STEP_FLAG_PENALTY,
    "STEP_FLAG_LOGIT_MASK": STEP_FLAG_LOGIT_MASK,
    "MAX_LOGIT_MASK_VOCAB": MAX_LOGIT_MASK_VOCAB,
    "LOGIT_MASK_WORDS": LOGIT_MASK_WORDS,
    "MAX_DECODE_GRAPH_SEQS": MAX_DECODE_GRAPH_SEQS,
}

_RUST_CONST_RE = re.compile(
    r"pub\s+const\s+([A-Z][A-Z0-9_]*)\s*:\s*(?:usize|u64|u32|u16|u8)\s*=\s*([^;]+);"
)


class WireLayoutParityError(RuntimeError):
    """Raised when `evolith.workbench.wire_shm` constants drift from `xengine` source."""


class WireLayoutParityReport(BaseModel):
    passed: bool
    checked_files: tuple[str, ...] = ()
    checked_constants: int = 0
    layout_hash_u64: int
    mismatches: list[str] = Field(default_factory=list)


def _eval_simple_const_ast(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp):
        left = _eval_simple_const_ast(node.left, env)
        right = _eval_simple_const_ast(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.LShift):
            return left << right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _extract_python_int_constants(py_source: str) -> dict[str, int]:
    tree = ast.parse(py_source)
    env: dict[str, int] = {}
    for stmt in tree.body:
        name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            val_node = stmt.value
        if name and val_node is not None:
            evaluated = _eval_simple_const_ast(val_node, env)
            if evaluated is not None:
                env[name] = evaluated
    return env


def _parse_rust_int_expr(expr: str, env: dict[str, int]) -> int | None:
    cleaned = expr.strip()
    if "<<" in cleaned:
        parts = cleaned.split("<<", 1)
        lhs = _parse_rust_int_expr(parts[0], env)
        rhs = _parse_rust_int_expr(parts[1], env)
        return (lhs << rhs) if (lhs is not None and rhs is not None) else None
    if "/" in cleaned:
        parts = cleaned.split("/", 1)
        lhs = _parse_rust_int_expr(parts[0], env)
        rhs = _parse_rust_int_expr(parts[1], env)
        return (lhs // rhs) if (lhs is not None and rhs is not None and rhs != 0) else None
    token = re.sub(r"(?:usize|u64|u32|u16|u8)$", "", cleaned.replace("_", "").strip())
    if token in env:
        return env[token]
    try:
        return int(token, 0)
    except ValueError:
        return None


def _extract_rust_int_constants(rs_source: str) -> dict[str, int]:
    env: dict[str, int] = {}
    for match in _RUST_CONST_RE.finditer(rs_source):
        name = match.group(1)
        val = _parse_rust_int_expr(match.group(2), env)
        if val is not None:
            env[name] = val
    return env


def verify_wire_shm_source_parity(
    xengine_root: Path,
    *,
    geometry: WireGeometry | None = None,
    strict: bool = False,
) -> WireLayoutParityReport:
    """Verify `wire_shm.py` constants against `shm_bridge.py` and `crates/xe-wire/src/lib.rs`."""
    geom = geometry or WireGeometry()
    plan_layout = WirePlanLayout.compute(geom)
    result_stride = _align_up(
        STEP_RESULT_HEADER_BYTES + geom.max_seqs * SEQ_STEP_OUTPUT_BYTES,
        PAGE_ALIGN,
    )
    layout_hash = compute_wire_layout_hash(plan_layout, result_stride)

    checked_files: list[str] = []
    mismatches: list[str] = []
    checked_count = 0

    candidates: list[tuple[str, Path, bool]] = [
        ("worker/xengine_worker/shm_bridge.py", xengine_root / "worker/xengine_worker/shm_bridge.py", True),
        ("xengine_worker/shm_bridge.py", xengine_root / "xengine_worker/shm_bridge.py", True),
        ("crates/xe-wire/src/lib.rs", xengine_root / "crates/xe-wire/src/lib.rs", False),
    ]
    for rel_label, path, is_py in candidates:
        if not path.is_file():
            continue
        checked_files.append(rel_label)
        text = path.read_text(encoding="utf-8", errors="replace")
        extracted = _extract_python_int_constants(text) if is_py else _extract_rust_int_constants(text)
        for const_name, expected_val in _MIRRORED_WIRE_CONSTANTS.items():
            if const_name not in extracted:
                continue
            checked_count += 1
            actual_val = extracted[const_name]
            if actual_val != expected_val:
                mismatches.append(
                    f"[Evolith-Wire-01] `{rel_label}` constant `{const_name}` = {actual_val} "
                    f"!= workbench.wire_shm ({expected_val}) "
                    "| ABI/SHM offset drift risks silent resident worker memory corruption "
                    "| Fix: synchronize `evolith.workbench.wire_shm` constants and layout hash with `xe-wire`."
                )

    report = WireLayoutParityReport(
        passed=(len(mismatches) == 0),
        checked_files=tuple(checked_files),
        checked_constants=checked_count,
        layout_hash_u64=layout_hash,
        mismatches=mismatches,
    )
    if strict and not report.passed:
        raise WireLayoutParityError("; ".join(mismatches))
    return report

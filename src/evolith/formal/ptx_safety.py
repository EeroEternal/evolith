"""PTX-Level Symbolic 64-Bit Offset Overflow (`QF_BV`) & Synchronization Safety Verifier.

Brings *TensorLean* (arXiv:2612.05654) PTX-level bug detection directly into `evolith.formal`
as a `<1s` deterministic pre-court gate over compiled NVIDIA `.ptx` assembly (`sm_90a`,
`sm_100a`, `sm_120`, `sm_120a`):

1. **`[Evolith-PTX-01]` `PTX_64BIT_GLOBAL_OFFSET_SAFETY` (Backward Slice + Z3 `QF_BV`)**:
   - Traces register def-use chains backward from `.global` memory dereferences
     (`ld.global`, `st.global`, `atom.global`, `red.global`, `cp.async.*.global`).
   - Distinguishes safe 64-bit widening *before* multiplication (`mul.wide.s32`/`u32`,
     `mad.wide.s32`/`u32`, or `cvt.{s64,u64}.{s32,u32}` followed by `mul.lo.s64`/`mad.lo.s64`)
     from buggy 32-bit truncating multiplication (`mul.lo.{s32,u32}`, `mad.lo.{s32,u32}`)
     over runtime `.param` / `%ctaid` factors that is widened to 64-bit *after* wrapping
     past `2^31 - 1` (FlashAttention-4 `#3166` and Liger `#1570/#1659/#1692/#1727–#1733`).
   - Synthesizes a concrete overflowing `(factor_a, factor_b, elem_scale)` witness via Z3
     `QF_BV` 64-bit bitvectors (`z3 -smt2 -in`) within HBM bounds (`< 64 GiB`).
2. **`[Evolith-PTX-02]` `PTX_MBARRIER_ELECT_SYNC_DISCIPLINE`**:
   - Audits PTX `.entry` kernels for four production concurrency hazards:
     - Unpredicated `mbarrier.init` executed across all warp lanes (FA-4 `#3197`);
     - `elect.sync` + `mbarrier` inside a backward-branch loop with no `bar.warp.sync` /
       `bar.sync` convergence barrier (FA-3 forward deadlock);
     - `st.bulk` shared-memory store followed in the same un-synchronized basic block by
       `ld.shared` / `mma.sync` / `tcgen05.mma` (TileLang `#2699/#2703` on Blackwell `sm_120`),
       or `cp.async` + `tcgen05.mma` missing `fence.proxy.async.shared::cta` (FA-4 `#3260`);
     - `tcgen05.ld` / `tcgen05.st` missing `tcgen05.wait::ld` / `tcgen05.wait::st` before
       `mbarrier.arrive` (FA-4 `#3208/#3261/#3262`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from evolith.formal.smt import find_z3_binary, run_z3_smt2, strip_cpp_comments
from evolith.formal.types import ClauseResult


class PtxHazardKind(StrEnum):
    TRUNCATED_32BIT_GLOBAL_OFFSET = "truncated_32bit_global_offset"
    UNPREDICATED_MBARRIER_INIT = "unpredicated_mbarrier_init"
    ELECT_SYNC_MISSING_WARP_BARRIER = "elect_sync_missing_warp_barrier"
    BULK_OR_ASYNC_SHARED_MISSING_FENCE = "bulk_or_async_shared_missing_fence"
    TCGEN05_MISSING_WAIT = "tcgen05_missing_wait"


class PtxSafetyFinding(BaseModel):
    """Structured diagnostic & counterexample witness for a PTX-level safety violation."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    hazard_kind: PtxHazardKind
    kernel_name: str
    lineno: int = Field(ge=1)
    instruction: str
    witness: str
    message: str


class PtxSafetyReport(BaseModel):
    """Aggregate report produced by `audit_ptx_safety` across all `.entry` kernels."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    target_arch: str = ""
    ptx_version: str = ""
    kernels_audited: tuple[str, ...] = ()
    z3_used: bool = False
    findings: tuple[PtxSafetyFinding, ...] = ()

    def to_clause_results(self) -> tuple[ClauseResult, ClauseResult]:
        offset_findings = [
            f for f in self.findings if f.hazard_kind == PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET
        ]
        sync_findings = [
            f for f in self.findings if f.hazard_kind != PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET
        ]
        c_off = ClauseResult(
            clause_id="PTX_64BIT_GLOBAL_OFFSET_SAFETY",
            pillar="ptx_memory_safety",
            method="ptx_slice_z3_qfbv" if self.z3_used else "ptx_slice_exact",
            enforced=True,
            verdict="PASS" if not offset_findings else "VIOLATION",
            passed=(len(offset_findings) == 0),
            anchored_sites=list(self.kernels_audited),
            explored_states=len(self.kernels_audited),
            detail=None if not offset_findings else offset_findings[0].message,
            counterexample=None if not offset_findings else offset_findings[0].witness,
        )
        c_sync = ClauseResult(
            clause_id="PTX_MBARRIER_ELECT_SYNC_DISCIPLINE",
            pillar="ptx_concurrency_safety",
            method="ptx_cfg_sync_audit",
            enforced=True,
            verdict="PASS" if not sync_findings else "VIOLATION",
            passed=(len(sync_findings) == 0),
            anchored_sites=list(self.kernels_audited),
            explored_states=len(self.kernels_audited),
            detail=None if not sync_findings else sync_findings[0].message,
            counterexample=None if not sync_findings else sync_findings[0].witness,
        )
        return c_off, c_sync


@dataclass(frozen=True)
class _PtxStmt:
    lineno: int
    predicate: str | None
    opcode: str
    operands: tuple[str, ...]
    raw: str


@dataclass(frozen=True)
class _PtxKernel:
    name: str
    start_line: int
    labels: dict[str, int]
    stmts: tuple[_PtxStmt, ...]


_TARGET_RE = re.compile(r"\.target\s+([A-Za-z0-9_]+)")
_VERSION_RE = re.compile(r"\.version\s+([0-9]+\.[0-9]+)")
_ENTRY_RE = re.compile(r"(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$.]+)\s*\(")
_LABEL_RE = re.compile(r"^([A-Za-z0-9_$]+):\s*(.*)$")
_PRED_RE = re.compile(r"^(@!?%[A-Za-z0-9_]+)\s+(.*)$")
_REG_TOKEN_RE = re.compile(r"%[A-Za-z0-9_.]+")
_ADDR_BRACKET_RE = re.compile(r"\[\s*(%[A-Za-z0-9_.]+)")
_INT_LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")


def _parse_int_lit(tok: str) -> int | None:
    s = tok.strip()
    if _INT_LIT_RE.match(s):
        return int(s, 0)
    return None


def _split_operands(rest: str) -> tuple[str, ...]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch in "[{":
            depth += 1
            cur.append(ch)
        elif ch in "]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return tuple(parts)


def _extract_ptx_kernels(clean_ptx: str) -> list[_PtxKernel]:
    kernels: list[_PtxKernel] = []
    lines = clean_ptx.splitlines()
    n = len(lines)
    idx = 0
    while idx < n:
        m = _ENTRY_RE.search(lines[idx])
        if m is None:
            idx += 1
            continue
        kname = m.group(1)
        entry_line = idx + 1
        # Advance past parameter list `(...)` to opening `{` of kernel body (skipping `;` declarations).
        paren_depth = 0
        saw_open_paren = False
        body_open_line = -1
        scan = idx
        while scan < n:
            ln = lines[scan]
            for ch in ln:
                if ch == "(":
                    paren_depth += 1
                    saw_open_paren = True
                elif ch == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif ch == "{" and saw_open_paren and paren_depth == 0:
                    body_open_line = scan
                    break
                elif ch == ";" and saw_open_paren and paren_depth == 0 and body_open_line < 0:
                    body_open_line = -2
                    break
            if body_open_line != -1:
                break
            scan += 1
        if body_open_line < 0:
            idx = scan + 1
            continue

        brace_depth = 0
        body_lines: list[tuple[int, str]] = []
        end_scan = body_open_line
        while end_scan < n:
            ln = lines[end_scan]
            for ch in ln:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth -= 1
            body_lines.append((end_scan + 1, ln))
            if brace_depth == 0:
                break
            end_scan += 1

        labels: dict[str, int] = {}
        stmts: list[_PtxStmt] = []
        for lineno, raw_ln in body_lines:
            s = raw_ln.strip().strip("{}").strip()
            if not s:
                continue
            while True:
                lm = _LABEL_RE.match(s)
                if lm is None:
                    break
                labels[lm.group(1)] = len(stmts)
                s = lm.group(2).strip()
            if not s or s.startswith("."):
                continue
            for clause in s.split(";"):
                c = clause.strip()
                if not c or c.startswith("."):
                    continue
                pred: str | None = None
                pm = _PRED_RE.match(c)
                if pm is not None:
                    pred = pm.group(1)
                    c = pm.group(2).strip()
                toks = c.split(None, 1)
                if not toks:
                    continue
                opcode = toks[0]
                operands = _split_operands(toks[1]) if len(toks) > 1 else ()
                stmts.append(
                    _PtxStmt(
                        lineno=lineno,
                        predicate=pred,
                        opcode=opcode,
                        operands=operands,
                        raw=c if pred is None else f"{pred} {c}",
                    )
                )
        kernels.append(
            _PtxKernel(
                name=kname,
                start_line=entry_line,
                labels=labels,
                stmts=tuple(stmts),
            )
        )
        idx = end_scan + 1
    return kernels


def _synthesize_z3_32bit_overflow_witness(
    *,
    signed_ext: bool,
    const_factor: int | None,
    elem_scale: int,
    max_row_bound: int,
    max_stride_bound: int,
    z3_bin: str | None,
) -> tuple[bool, str]:
    """Prove via Z3 `QF_BV` whether `ext64(mul32(a, b)) * scale != mul64(a, b) * scale` under host bounds."""
    scale = max(1, elem_scale)
    row_cap = max(1, max_row_bound)
    stride_cap = max(1, max_stride_bound)
    stride_floor = min(4096, stride_cap)
    if z3_bin:
        ext_op = "(_ sign_extend 32)" if signed_ext else "(_ zero_extend 32)"
        b_constraints = (
            f"(assert (= b (_ bv{const_factor} 64)))"
            if const_factor is not None
            else f"(assert (bvuge b (_ bv{stride_floor} 64)))\n(assert (bvule b (_ bv{stride_cap} 64)))"
        )
        smt2 = "\n".join(
            [
                "(set-logic QF_BV)",
                "(declare-const a (_ BitVec 64))",
                "(declare-const b (_ BitVec 64))",
                "(assert (bvuge a (_ bv1 64)))",
                f"(assert (bvule a (_ bv{row_cap} 64)))",
                b_constraints,
                f"(define-fun scale64 () (_ BitVec 64) (_ bv{scale} 64))",
                "(define-fun exact_bytes () (_ BitVec 64) (bvmul (bvmul a b) scale64))",
                # Valid HBM tensor extent <= 48 GiB (`0xC00000000`) on 96 GiB GPUs:
                "(assert (bvult exact_bytes #x0000000c00000000))",
                "(define-fun a32 () (_ BitVec 32) ((_ extract 31 0) a))",
                "(define-fun b32 () (_ BitVec 32) ((_ extract 31 0) b))",
                f"(define-fun trunc_bytes () (_ BitVec 64) (bvmul ({ext_op} (bvmul a32 b32)) scale64))",
                "(assert (not (= exact_bytes trunc_bytes)))",
            ]
        )
        status, model_str = run_z3_smt2(
            smt2,
            z3_bin,
            get_value_expr="(a b exact_bytes trunc_bytes)",
            timeout_sec=3.0,
        )
        if status == "sat":
            return True, f"Z3 QF_BV sat witness: {model_str}"
        if status == "unsat":
            return False, "Z3 QF_BV unsat (proved overflow-free under host bounds)"

    # Deterministic analytical fallback when Z3 binary is absent in minimal containers:
    b_val = const_factor if const_factor is not None else stride_cap
    limit = (1 << 31) if signed_ext else (1 << 32)
    a_val = min(row_cap, (limit // max(1, b_val)) + 1)
    exact_b = a_val * b_val * scale
    raw32 = (a_val * b_val) & 0xFFFFFFFF
    if signed_ext and (raw32 & 0x80000000):
        raw32 -= 1 << 32
    trunc_b = raw32 * scale
    return (
        exact_b != trunc_b,
        f"analytical witness: a={a_val}, b={b_val}, elem_scale={scale} -> "
        f"exact_offset={exact_b} B vs 32-bit_wrapped_offset={trunc_b} B",
    )


def _classify_32bit_unbounded_origin(
    reg: str,
    defs_first: dict[str, _PtxStmt],
    visited: set[str],
) -> bool:
    """Return True if 32-bit `reg` depends on a runtime `.param` or unbounded grid `%ctaid`."""
    if reg in visited:
        return False
    visited.add(reg)
    if reg.startswith("%ctaid."):
        return True
    if reg.startswith(("%tid.", "%ntid.", "%laneid", "%warpid")):
        return False
    st = defs_first.get(reg)
    if st is None:
        return False
    op = st.opcode
    if op.startswith("ld.param."):
        return True
    if op.startswith(("mov.", "cvt.", "add.", "sub.", "shl.", "shr.", "or.", "xor.", "max.", "min.")):
        for src_op in st.operands[1:]:
            for sub_reg in _REG_TOKEN_RE.findall(src_op):
                if _classify_32bit_unbounded_origin(sub_reg, defs_first, visited):
                    return True
    if op.startswith(("mad.lo.", "mul.lo.")):
        for src_op in st.operands[1:]:
            for sub_reg in _REG_TOKEN_RE.findall(src_op):
                if _classify_32bit_unbounded_origin(sub_reg, defs_first, visited):
                    return True
    return False


def _find_truncating_32bit_mul_in_expr(
    reg32: str,
    defs_first: dict[str, _PtxStmt],
    visited: set[str],
) -> tuple[_PtxStmt, int | None] | None:
    """Detect `mul.lo.{s32,u32}` / `mad.lo.{s32,u32}` over unbounded runtime/grid factors."""
    if reg32 in visited:
        return None
    visited.add(reg32)
    st = defs_first.get(reg32)
    if st is None:
        return None
    op = st.opcode
    if op.startswith(("mul.lo.s32", "mul.lo.u32", "mad.lo.s32", "mad.lo.u32")) and len(st.operands) >= 3:
        lhs, rhs = st.operands[1], st.operands[2]
        lhs_regs = _REG_TOKEN_RE.findall(lhs)
        rhs_regs = _REG_TOKEN_RE.findall(rhs)
        lhs_unb = any(_classify_32bit_unbounded_origin(r, defs_first, set()) for r in lhs_regs)
        rhs_unb = any(_classify_32bit_unbounded_origin(r, defs_first, set()) for r in rhs_regs)
        lhs_lit = _parse_int_lit(lhs)
        rhs_lit = _parse_int_lit(rhs)
        # Two unbounded runtime/grid factors multiplied in 32-bit (e.g. `row * stride`, `batch * stride_b`,
        # `num_pages * page_size`) OR one unbounded factor multiplied by a large constant stride >= 4096:
        if lhs_unb and rhs_unb:
            return st, None
        if lhs_unb and rhs_lit is not None and abs(rhs_lit) >= 4096:
            return st, abs(rhs_lit)
        if rhs_unb and lhs_lit is not None and abs(lhs_lit) >= 4096:
            return st, abs(lhs_lit)
        if op.startswith("mad.lo.") and len(st.operands) >= 4:
            for add_reg in _REG_TOKEN_RE.findall(st.operands[3]):
                hit = _find_truncating_32bit_mul_in_expr(add_reg, defs_first, visited)
                if hit is not None:
                    return hit
        return None

    if op.startswith("shl.b32") and len(st.operands) >= 3:
        shift_lit = _parse_int_lit(st.operands[2])
        src_regs = _REG_TOKEN_RE.findall(st.operands[1])
        if shift_lit is not None and shift_lit >= 12:
            if any(_classify_32bit_unbounded_origin(r, defs_first, set()) for r in src_regs):
                return st, (1 << shift_lit)
        for r in src_regs:
            hit = _find_truncating_32bit_mul_in_expr(r, defs_first, visited)
            if hit is not None:
                return hit
        return None

    if op.startswith(("add.s32", "add.u32", "sub.s32", "sub.u32", "or.b32", "mov.u32", "mov.b32", "mov.s32")):
        for src_op in st.operands[1:]:
            for r in _REG_TOKEN_RE.findall(src_op):
                hit = _find_truncating_32bit_mul_in_expr(r, defs_first, visited)
                if hit is not None:
                    return hit
    return None


def _audit_kernel_64bit_offsets(
    kernel: _PtxKernel,
    *,
    max_row_bound: int,
    max_stride_bound: int,
    z3_bin: str | None,
) -> tuple[list[PtxSafetyFinding], bool]:
    findings: list[PtxSafetyFinding] = []
    z3_used = False
    defs_first: dict[str, _PtxStmt] = {}
    for st in kernel.stmts:
        if st.operands and st.operands[0].startswith("%") and "[" not in st.operands[0]:
            dst = st.operands[0]
            if dst not in defs_first:
                defs_first[dst] = st

    # Collect 64-bit address registers dereferenced in `.global` memory operations.
    global_addr_regs: set[str] = set()
    for st in kernel.stmts:
        if ".global" in st.opcode:
            for opnd in st.operands:
                for m in _ADDR_BRACKET_RE.finditer(opnd):
                    global_addr_regs.add(m.group(1))

    if not global_addr_regs:
        return findings, False

    # Backward slice over 64-bit address registers to find 32->64 widening bridges.
    worklist = list(sorted(global_addr_regs))
    seen64: set[str] = set()
    reported_lines: set[int] = set()

    while worklist:
        r64 = worklist.pop()
        if r64 in seen64:
            continue
        seen64.add(r64)
        st = defs_first.get(r64)
        if st is None:
            continue
        op = st.opcode

        # Bridge 1: `cvt.{s64,u64}.{s32,u32} %rd_dst, %r_src`
        if op.startswith(("cvt.s64.s32", "cvt.u64.u32", "cvt.s64.u32", "cvt.u64.s32")) and len(st.operands) >= 2:
            signed_ext = ".s32" in op
            for r32 in _REG_TOKEN_RE.findall(st.operands[1]):
                hit = _find_truncating_32bit_mul_in_expr(r32, defs_first, set())
                if hit is not None:
                    mul_stmt, const_factor = hit
                    if mul_stmt.lineno not in reported_lines:
                        reported_lines.add(mul_stmt.lineno)
                        proved, wit = _synthesize_z3_32bit_overflow_witness(
                            signed_ext=signed_ext,
                            const_factor=const_factor,
                            elem_scale=1,
                            max_row_bound=max_row_bound,
                            max_stride_bound=max_stride_bound,
                            z3_bin=z3_bin,
                        )
                        z3_used = z3_used or bool(z3_bin)
                        if proved:
                            findings.append(
                                PtxSafetyFinding(
                                    rule_id="Evolith-PTX-01",
                                    hazard_kind=PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET,
                                    kernel_name=kernel.name,
                                    lineno=mul_stmt.lineno,
                                    instruction=mul_stmt.raw,
                                    witness=wit,
                                    message=(
                                        f"[Evolith-PTX-01] `{kernel.name}`:{mul_stmt.lineno}: 32-bit truncating "
                                        f"multiplication `{mul_stmt.raw}` widened via `{st.raw}` into `.global` pointer "
                                        f"({wit}) "
                                        "| overflows past 2^31 / 2^32 elements on large HBM tensors (FA-4 #3166 / Liger #1570) "
                                        "| Fix: cast row/batch/page indices to `int64_t` / `tl.int64` BEFORE multiplying by stride."
                                    ),
                                )
                            )
            continue

        # Bridge 2: `mul.wide.{s32,u32} %rd_dst, %r_a, %r_b_or_imm` or `mad.wide.{s32,u32} %rd_dst, %r_a, %r_b, %rd_c`
        # Note: `mul.wide.s32 %rd, %r_row, %r_stride` is SAFE when `%r_row` and `%r_stride` are NOT
        # themselves results of an earlier truncating `mul.lo.s32`! If `%r_a` WAS already truncated by
        # `mul.lo.s32 %r_idx, %r_row, %r_stride` and `mul.wide.s32 %rd_bytes, %r_idx, 2` only scales by
        # sizeof(bf16)=2, then `%r_idx` ALREADY wrapped at 2^31 elements!
        if op.startswith(("mul.wide.s32", "mul.wide.u32", "mad.wide.s32", "mad.wide.u32")) and len(st.operands) >= 3:
            signed_ext = ".s32" in op
            elem_scale = _parse_int_lit(st.operands[2]) or _parse_int_lit(st.operands[1]) or 1
            for opnd in st.operands[1:3]:
                for r32 in _REG_TOKEN_RE.findall(opnd):
                    hit = _find_truncating_32bit_mul_in_expr(r32, defs_first, set())
                    if hit is not None:
                        mul_stmt, const_factor = hit
                        if mul_stmt.lineno not in reported_lines:
                            reported_lines.add(mul_stmt.lineno)
                            proved, wit = _synthesize_z3_32bit_overflow_witness(
                                signed_ext=signed_ext,
                                const_factor=const_factor,
                                elem_scale=abs(elem_scale),
                                max_row_bound=max_row_bound,
                                max_stride_bound=max_stride_bound,
                                z3_bin=z3_bin,
                            )
                            z3_used = z3_used or bool(z3_bin)
                            if proved:
                                findings.append(
                                    PtxSafetyFinding(
                                        rule_id="Evolith-PTX-01",
                                        hazard_kind=PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET,
                                        kernel_name=kernel.name,
                                        lineno=mul_stmt.lineno,
                                        instruction=mul_stmt.raw,
                                        witness=wit,
                                        message=(
                                            f"[Evolith-PTX-01] `{kernel.name}`:{mul_stmt.lineno}: 32-bit linear index "
                                            f"`{mul_stmt.raw}` wraps before byte scaling `{st.raw}` ({wit}) "
                                            "| `int32` element index overflows past 2^31 elements before `sizeof(T)` widening "
                                            "| Fix: compute `(int64_t)row * stride` (or `tl.int64`) in 64-bit arithmetic."
                                        ),
                                    )
                                )
            if op.startswith("mad.wide.") and len(st.operands) >= 4:
                for r64_next in _REG_TOKEN_RE.findall(st.operands[3]):
                    worklist.append(r64_next)
            continue

        # Continue slicing across 64-bit arithmetic / address conversions:
        if op.startswith(
            (
                "add.s64",
                "add.u64",
                "sub.s64",
                "sub.u64",
                "mul.lo.s64",
                "mul.lo.u64",
                "mad.lo.s64",
                "mad.lo.u64",
                "shl.b64",
                "or.b64",
                "mov.u64",
                "mov.b64",
                "mov.s64",
                "cvta.to.global.u64",
            )
        ):
            for opnd in st.operands[1:]:
                for sub_reg in _REG_TOKEN_RE.findall(opnd):
                    if sub_reg.startswith("%rd"):
                        worklist.append(sub_reg)

    return findings, z3_used


def _is_barrier_or_sync_opcode(opcode: str) -> bool:
    return opcode.startswith(
        (
            "bar.sync",
            "bar.warp.sync",
            "barrier.sync",
            "barrier.cta.sync",
            "mbarrier.test_wait",
            "mbarrier.try_wait",
            "fence.proxy.async",
        )
    )


def _audit_kernel_sync_discipline(kernel: _PtxKernel) -> list[PtxSafetyFinding]:
    findings: list[PtxSafetyFinding] = []
    stmts = kernel.stmts
    if not stmts:
        return findings

    # 1. Unpredicated `mbarrier.init` across all lanes (FlashAttention-4 #3197):
    for st in stmts:
        if st.opcode.startswith("mbarrier.init") and st.predicate is None:
            # Allow explicit single-thread launch kernels only if they never use `elect.sync` or warp ops,
            # wait: in CUDA/PTX any multi-lane CTA executing unpredicated `mbarrier.init.shared` races on
            # the shared mbarrier state unless guarded by `@%p_leader`.
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-02",
                    hazard_kind=PtxHazardKind.UNPREDICATED_MBARRIER_INIT,
                    kernel_name=kernel.name,
                    lineno=st.lineno,
                    instruction=st.raw,
                    witness=f"unpredicated `{st.opcode}` in `{kernel.name}` line {st.lineno}",
                    message=(
                        f"[Evolith-PTX-02] `{kernel.name}`:{st.lineno}: unpredicated `{st.raw}` "
                        "| initializing a shared `mbarrier` from every lane without leader election causes hardware UB (FA-4 #3197) "
                        "| Fix: guard `mbarrier.init` with `@%p_elect` (`elect.sync` or `tid == 0` predicate)."
                    ),
                )
            )

    # 2. `elect.sync` + `mbarrier` inside a backward loop without `bar.warp.sync` / `bar.sync` (FA-3 deadlock):
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("bra") and st.operands:
            target_lbl = st.operands[-1].strip()
            target_idx = kernel.labels.get(target_lbl)
            if target_idx is not None and target_idx <= idx:
                loop_slice = stmts[target_idx : idx + 1]
                elect_stmt = next((s for s in loop_slice if s.opcode.startswith("elect.sync")), None)
                has_mbar_op = any(s.opcode.startswith("mbarrier.") for s in loop_slice)
                has_warp_or_cta_sync = any(
                    s.opcode.startswith(("bar.warp.sync", "bar.sync", "barrier.sync", "barrier.cta"))
                    for s in loop_slice
                )
                if elect_stmt is not None and has_mbar_op and not has_warp_or_cta_sync:
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.ELECT_SYNC_MISSING_WARP_BARRIER,
                            kernel_name=kernel.name,
                            lineno=elect_stmt.lineno,
                            instruction=elect_stmt.raw,
                            witness=(
                                f"loop `{target_lbl}` (lines {loop_slice[0].lineno}..{st.lineno}) executes "
                                f"`elect.sync` + `mbarrier` with zero `bar.warp.sync`/`bar.sync`"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel.name}`:{elect_stmt.lineno}: `elect.sync` leader loop "
                                f"`{target_lbl}` mutates `mbarrier` without `bar.warp.sync` before loop back-edge "
                                "| elected lane 0 can advance into the next iteration while peer lanes stall (FA-3 deadlock) "
                                "| Fix: insert `__syncwarp()` / `bar.warp.sync 0xffffffff;` before loop latch."
                            ),
                        )
                    )

    # 3a. `st.bulk` shared store followed by `ld.shared` / `mma` in same basic block without sync
    #     (TileLang #2699 / #2703 on Blackwell `sm_120`):
    pending_bulk_stmt: _PtxStmt | None = None
    label_indices = set(kernel.labels.values())
    for idx, st in enumerate(stmts):
        if idx in label_indices:
            pending_bulk_stmt = None
        if st.opcode.startswith("st.bulk"):
            pending_bulk_stmt = st
            continue
        if _is_barrier_or_sync_opcode(st.opcode) or st.opcode.startswith(("bra", "ret", "exit")):
            pending_bulk_stmt = None
            continue
        if pending_bulk_stmt is not None and st.opcode.startswith(
            ("ld.shared", "mma.sync", "wgmma.", "tcgen05.mma")
        ):
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-02",
                    hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                    kernel_name=kernel.name,
                    lineno=pending_bulk_stmt.lineno,
                    instruction=pending_bulk_stmt.raw,
                    witness=(
                        f"`{pending_bulk_stmt.raw}` (line {pending_bulk_stmt.lineno}) read by "
                        f"`{st.raw}` (line {st.lineno}) with no intervening barrier"
                    ),
                    message=(
                        f"[Evolith-PTX-02] `{kernel.name}`:{pending_bulk_stmt.lineno}: `{pending_bulk_stmt.raw}` "
                        f"consumed by `{st.opcode}` at line {st.lineno} without synchronization "
                        "| `st.bulk` is asynchronous/weakly ordered across threads on `sm_120` (TileLang #2699/#2703) "
                        "| Fix: emit `bar.sync` / `fence.proxy.async.shared::cta` between `st.bulk` and shared consumers."
                    ),
                )
            )
            pending_bulk_stmt = None

    # 3b. `cp.async` + `tcgen05.mma` in same kernel with zero `fence.proxy.async.shared::cta` (FA-4 #3260):
    has_cp_async = any(s.opcode.startswith("cp.async") for s in stmts)
    tcgen_mma = next((s for s in stmts if s.opcode.startswith("tcgen05.mma")), None)
    has_proxy_fence = any("fence.proxy.async" in s.opcode for s in stmts)
    if has_cp_async and tcgen_mma is not None and not has_proxy_fence:
        findings.append(
            PtxSafetyFinding(
                rule_id="Evolith-PTX-02",
                hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                kernel_name=kernel.name,
                lineno=tcgen_mma.lineno,
                instruction=tcgen_mma.raw,
                witness=f"`cp.async` + `{tcgen_mma.opcode}` with zero `fence.proxy.async.shared::cta`",
                message=(
                    f"[Evolith-PTX-02] `{kernel.name}`:{tcgen_mma.lineno}: `tcgen05.mma` consumes `cp.async` "
                    "shared tiles without `fence.proxy.async.shared::cta` "
                    "| generic-to-async shared proxy visibility race before TensorCore MMA (FA-4 #3260) "
                    "| Fix: emit `fence.proxy.async.shared::cta` before `tcgen05.mma`."
                ),
            )
        )

    # 4. `tcgen05.ld` / `tcgen05.st` with `mbarrier.arrive` missing `tcgen05.wait::ld` / `tcgen05.wait::st`
    #    (FA-4 #3208 / #3261 / #3262):
    has_mbar_arrive = any(s.opcode.startswith("mbarrier.arrive") for s in stmts)
    if has_mbar_arrive:
        tcgen_ld = next((s for s in stmts if s.opcode.startswith("tcgen05.ld")), None)
        has_wait_ld = any("tcgen05.wait::ld" in s.opcode for s in stmts)
        if tcgen_ld is not None and not has_wait_ld:
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-02",
                    hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                    kernel_name=kernel.name,
                    lineno=tcgen_ld.lineno,
                    instruction=tcgen_ld.raw,
                    witness=f"`{tcgen_ld.opcode}` + `mbarrier.arrive` with zero `tcgen05.wait::ld`",
                    message=(
                        f"[Evolith-PTX-02] `{kernel.name}`:{tcgen_ld.lineno}: TMEM load `{tcgen_ld.opcode}` "
                        "releases barrier via `mbarrier.arrive` without `tcgen05.wait::ld` "
                        "| MMA producer can overwrite TMEM accumulator while epilogue load is still in flight (FA-4 #3208/#3261) "
                        "| Fix: execute `tcgen05.wait::ld` prior to `mbarrier.arrive`."
                    ),
                )
            )
        tcgen_st = next((s for s in stmts if s.opcode.startswith("tcgen05.st")), None)
        has_wait_st = any("tcgen05.wait::st" in s.opcode for s in stmts)
        if tcgen_st is not None and not has_wait_st:
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-02",
                    hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                    kernel_name=kernel.name,
                    lineno=tcgen_st.lineno,
                    instruction=tcgen_st.raw,
                    witness=f"`{tcgen_st.opcode}` + `mbarrier.arrive` with zero `tcgen05.wait::st`",
                    message=(
                        f"[Evolith-PTX-02] `{kernel.name}`:{tcgen_st.lineno}: TMEM store `{tcgen_st.opcode}` "
                        "releases barrier via `mbarrier.arrive` without `tcgen05.wait::st` "
                        "| consumer reads stale TMEM before `tcgen05.st` commits (FA-4 #3262) "
                        "| Fix: execute `tcgen05.wait::st` prior to `mbarrier.arrive`."
                    ),
                )
            )

    return findings


def audit_ptx_safety(
    ptx_source: str,
    *,
    use_z3: bool = True,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
    which_fn: Callable[[str], str | None] | None = None,
) -> PtxSafetyReport:
    """Audit compiled NVIDIA PTX assembly for 32-bit global offset overflows & sync hazards."""
    clean = strip_cpp_comments(ptx_source)
    tm = _TARGET_RE.search(clean)
    vm = _VERSION_RE.search(clean)
    target_arch = tm.group(1) if tm else ""
    ptx_ver = vm.group(1) if vm else ""
    kernels = _extract_ptx_kernels(clean)

    z3_bin: str | None = None
    if use_z3:
        z3_bin = find_z3_binary(which_fn=which_fn) if which_fn is not None else find_z3_binary()

    all_findings: list[PtxSafetyFinding] = []
    any_z3_used = False
    for k in kernels:
        off_findings, k_z3 = _audit_kernel_64bit_offsets(
            k,
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            z3_bin=z3_bin,
        )
        any_z3_used = any_z3_used or k_z3
        all_findings.extend(off_findings)
        all_findings.extend(_audit_kernel_sync_discipline(k))

    return PtxSafetyReport(
        passed=(len(all_findings) == 0),
        target_arch=target_arch,
        ptx_version=ptx_ver,
        kernels_audited=tuple(k.name for k in kernels),
        z3_used=any_z3_used,
        findings=tuple(all_findings),
    )

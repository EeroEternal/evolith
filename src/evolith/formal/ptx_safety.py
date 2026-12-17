"""PTX-Level Symbolic 64-Bit Offset Overflow (`QF_BV`) & Lachesis-Calibrated Sync Verifier.

Combines *TensorLean* (arXiv:2612.05654) and *Lachesis* (PTX ISA 9.4 mechanized model +
1,600+ A100/H200/B300 hardware litmus tests) into a `<1s` deterministic pre-court gate over
compiled NVIDIA `.ptx` assembly (`sm_80`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120`, `sm_120a`):

1. **`[Evolith-PTX-01]` `PTX_64BIT_GLOBAL_OFFSET_SAFETY` (Multi-Def Slice + Z3 `QF_BV`)**:
   - Traces all register definitions (including loop induction updates, brace tuples, and
     dual-destination `r|p` bindings) backward from `.global` dereferences.
   - Distinguishes safe 64-bit widening *before* multiplication (`mul.wide`, `mad.wide`, or
     `cvt.{s64,u64}.{s32,u32}` before `mul.lo.s64`) from buggy 32-bit wrapping (`mul.lo.s32`)
     widened *after* overflow, synthesizing a concrete Z3 `QF_BV` witness within 48 GiB HBM.
2. **`[Evolith-PTX-02..08]` `PTX_MBARRIER_ELECT_SYNC_DISCIPLINE` (Per-Epoch & Loop-Carry Audit)**:
   - `[Evolith-PTX-02]`: Unpredicated `mbarrier.init`, `elect.sync` + `mbarrier` loop missing
     `bar.warp.sync`, per-epoch `st.bulk` / `cp.async` -> `ld.shared` / `tcgen05.mma` missing
     intervening proxy/CTA synchronization (including across loop back-edges), and per-epoch
     `tcgen05.ld` / `tcgen05.st` missing `tcgen05.wait::{ld,st}` before sync handoff or WAR
     destination-register overwrite (Lachesis `E1-wld`, `E-tcld-wld`).
   - `[Evolith-PTX-03]`: `tcgen05.wait::{ld,st}` or `tcgen05.alloc` followed by cross-thread
     synchronization (`mbarrier.arrive`, `bar.sync`, `bar.arrive`, `bar.warp.sync`) without
     `tcgen05.fence::before_thread_sync` (Lachesis `E-tc-before`, `T359`).
   - `[Evolith-PTX-04]`: Unpredicated 32-lane `cp.async.bulk.tensor` TMA global store race
     (or `%laneid` predicate peel trap vs `elect.sync`, Lachesis `E3-lane0st`, `T846`, `T1385`).
   - `[Evolith-PTX-05]`: `cp.async.bulk.wait_group.read` followed by `st.shared` or barrier
     handback without `fence.proxy.async.shared::cta` (Lachesis `E-px-read`).
   - `[Evolith-PTX-06]`: `bra.uni` / `ret.uni` guarded by a lane-divergent predicate (`T1286`)
     or unpredicated `clusterlaunchcontrol.query_cancel.get_first_ctaid` (Lachesis `E4-clcpred`).
   - `[Evolith-PTX-07]`: `ld.global` after `griddepcontrol.launch_dependents` in a CUDA PDL
     prerequisite kernel (reads dependent's pre-`griddepcontrol.wait` writes, Lachesis `T888`/`L042`).
   - `[Evolith-PTX-08]`: `setmaxnreg` missing explicit `.maxnreg` entry directive (`T1353`),
     misaligned count, or CTA register-pool deadlock `w*n + (b-w)*m > b*r` (`T169`).
3. **`[Evolith-PTX-09..10]` Explicit Capability Refusal & Bitwise Batch-Invariance Auditing**:
   - Always inventories unmodeled PTX constructs (`tensormap.replace`, `st.async`,
     `.sync_restrict`, `fence.proxy.alias`, `.address_size 32`, indirect register `call`) and
     unmarked floating-point operations (`add`/`sub`/`mul` without `.rn`/`.rz`/`.rm`/`.rp`
     contraction guard, Lachesis `E-mark-rn`), failing closed when `fail_closed_unmodeled=True`
     or `require_explicit_fp_rounding=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.register_wall import evaluate_setmaxnreg_pool_conservation
from evolith.formal.smt import find_z3_binary, run_z3_smt2, strip_cpp_comments
from evolith.formal.types import ClauseResult


class PtxHazardKind(StrEnum):
    TRUNCATED_32BIT_GLOBAL_OFFSET = "truncated_32bit_global_offset"
    UNPREDICATED_MBARRIER_INIT = "unpredicated_mbarrier_init"
    ELECT_SYNC_MISSING_WARP_BARRIER = "elect_sync_missing_warp_barrier"
    BULK_OR_ASYNC_SHARED_MISSING_FENCE = "bulk_or_async_shared_missing_fence"
    TCGEN05_MISSING_WAIT = "tcgen05_missing_wait"
    TCGEN05_MISSING_THREAD_SYNC_FENCE = "tcgen05_missing_thread_sync_fence"
    UNPREDICATED_TMA_BULK_TENSOR_STORE = "unpredicated_tma_bulk_tensor_store"
    WAIT_GROUP_READ_MISSING_PROXY_FENCE = "wait_group_read_missing_proxy_fence"
    DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC = "divergent_bra_uni_or_unpredicated_clc"
    PDL_POST_TRIGGER_GLOBAL_READ = "pdl_post_trigger_global_read"
    SETMAXNREG_POOL_OR_DIRECTIVE_HAZARD = "setmaxnreg_pool_or_directive_hazard"
    REFUSED_UNMODELED_PTX_CONSTRUCT = "refused_unmodeled_ptx_construct"
    UNMARKED_FLOAT_ROUNDING_CONTRACTION = "unmarked_float_rounding_contraction"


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
    address_size: int = 64
    kernels_audited: tuple[str, ...] = ()
    z3_used: bool = False
    unmodeled_constructs: tuple[str, ...] = ()
    unmarked_fp_rounding_sites: int = 0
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
    req_threads_per_cta: int | None
    entry_maxnreg: int | None
    labels: dict[str, int]
    stmts: tuple[_PtxStmt, ...]


_TARGET_RE = re.compile(r"\.target\s+([A-Za-z0-9_]+)")
_VERSION_RE = re.compile(r"\.version\s+([0-9]+\.[0-9]+)")
_ADDR_SIZE_RE = re.compile(r"\.address_size\s+(\d+)")
_ENTRY_RE = re.compile(r"(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$.]+)\s*\(")
_MAXNREG_DIR_RE = re.compile(r"\.maxnreg\s+(\d+)")
_REQNTID_DIR_RE = re.compile(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?")
_LABEL_RE = re.compile(r"^([A-Za-z0-9_$]+):\s*(.*)$")
_PRED_RE = re.compile(r"^(@!?%[A-Za-z0-9_]+)\s+(.*)$")
_REG_TOKEN_RE = re.compile(r"%[A-Za-z0-9_.]+")
_ADDR_BRACKET_RE = re.compile(r"\[\s*(%[A-Za-z0-9_.]+)")
_INT_LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")

_NON_WRITING_OPCODE_PREFIXES: tuple[str, ...] = (
    "st.",
    "cp.",
    "mbarrier.init",
    "mbarrier.inval",
    "mbarrier.expect_tx",
    "mbarrier.complete_tx",
    "bar.",
    "barrier.",
    "fence.",
    "membar.",
    "bra",
    "brx.",
    "ret",
    "exit",
    "trap",
    "setmaxnreg.",
    "tcgen05.mma",
    "tcgen05.st",
    "tcgen05.cp",
    "tcgen05.commit",
    "tcgen05.wait",
    "tcgen05.fence",
    "tcgen05.dealloc",
    "tcgen05.relinquish",
    "tcgen05.alloc",
    "griddepcontrol.",
    "prefetch.",
)

_UNMODELED_OPCODE_PREFIXES: tuple[str, ...] = (
    "tensormap.replace",
    "tensormap.cp_fenceproxy",
    "fence.proxy.tensormap",
    "fence.proxy.alias",
    "membar.proxy.alias",
    "st.async",
    "red.async",
    "multimem.",
)

_FP_CONTRACTION_OP_RE = re.compile(
    r"^(?:add|sub|mul)(?:\.ftz)?\.(?:f16|f16x2|bf16|bf16x2|f32|f32x2|f64)$"
)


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


def _stmt_defined_regs(st: _PtxStmt) -> tuple[str, ...]:
    """Return destination registers written by `st` (supporting `{...}` tuples and `r|p` pairs)."""
    if not st.operands:
        return ()
    if st.opcode.startswith(_NON_WRITING_OPCODE_PREFIXES):
        return ()
    first = st.operands[0]
    if "[" in first:
        return ()
    return tuple(_REG_TOKEN_RE.findall(first))


def _build_defs_map(stmts: tuple[_PtxStmt, ...]) -> dict[str, list[_PtxStmt]]:
    defs_all: dict[str, list[_PtxStmt]] = {}
    for st in stmts:
        for dst in _stmt_defined_regs(st):
            defs_all.setdefault(dst, []).append(st)
    return defs_all


def _parse_header_directives(header_text: str) -> tuple[int | None, int | None]:
    maxnreg: int | None = None
    for m_nr in _MAXNREG_DIR_RE.finditer(header_text):
        maxnreg = int(m_nr.group(1))
    threads_per_cta: int | None = None
    for m_tid in _REQNTID_DIR_RE.finditer(header_text):
        tx = int(m_tid.group(1))
        ty = int(m_tid.group(2)) if m_tid.group(2) is not None else 1
        tz = int(m_tid.group(3)) if m_tid.group(3) is not None else 1
        threads_per_cta = tx * ty * tz
    return threads_per_cta, maxnreg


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

        header_text = "\n".join(lines[idx : body_open_line + 1])
        req_threads, entry_maxnreg = _parse_header_directives(header_text)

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
                if not c:
                    continue
                while True:
                    lm_inline = _LABEL_RE.match(c)
                    if lm_inline is None:
                        break
                    labels[lm_inline.group(1)] = len(stmts)
                    c = lm_inline.group(2).strip()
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
                req_threads_per_cta=req_threads,
                entry_maxnreg=entry_maxnreg,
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
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    """Return True if any definition of 32-bit `reg` depends on `.param` or unbounded `%ctaid`."""
    if reg in visited:
        return False
    visited.add(reg)
    if reg.startswith("%ctaid."):
        return True
    if reg.startswith(("%tid.", "%ntid.", "%laneid", "%warpid")):
        return False
    for st in defs_all.get(reg, ()):
        op = st.opcode
        if op.startswith("ld.param."):
            return True
        if op.startswith(
            ("mov.", "cvt.", "add.", "sub.", "shl.", "shr.", "or.", "xor.", "max.", "min.", "mad.lo.", "mul.lo.")
        ):
            for src_op in st.operands[1:]:
                for sub_reg in _REG_TOKEN_RE.findall(src_op):
                    if _classify_32bit_unbounded_origin(sub_reg, defs_all, visited):
                        return True
    return False


def _find_truncating_32bit_mul_in_expr(
    reg32: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> tuple[_PtxStmt, int | None] | None:
    """Detect `mul.lo.{s32,u32}` / `mad.lo.{s32,u32}` over unbounded runtime/grid factors across all defs."""
    if reg32 in visited:
        return None
    visited.add(reg32)
    for st in defs_all.get(reg32, ()):
        op = st.opcode
        if op.startswith(("mul.lo.s32", "mul.lo.u32", "mad.lo.s32", "mad.lo.u32")) and len(st.operands) >= 3:
            lhs, rhs = st.operands[1], st.operands[2]
            lhs_regs = _REG_TOKEN_RE.findall(lhs)
            rhs_regs = _REG_TOKEN_RE.findall(rhs)
            lhs_unb = any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in lhs_regs)
            rhs_unb = any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in rhs_regs)
            lhs_lit = _parse_int_lit(lhs)
            rhs_lit = _parse_int_lit(rhs)
            if lhs_unb and rhs_unb:
                return st, None
            if lhs_unb and rhs_lit is not None and abs(rhs_lit) >= 4096:
                return st, abs(rhs_lit)
            if rhs_unb and lhs_lit is not None and abs(lhs_lit) >= 4096:
                return st, abs(lhs_lit)
            if op.startswith("mad.lo.") and len(st.operands) >= 4:
                for add_reg in _REG_TOKEN_RE.findall(st.operands[3]):
                    hit = _find_truncating_32bit_mul_in_expr(add_reg, defs_all, visited)
                    if hit is not None:
                        return hit
            continue

        if op.startswith("shl.b32") and len(st.operands) >= 3:
            shift_lit = _parse_int_lit(st.operands[2])
            src_regs = _REG_TOKEN_RE.findall(st.operands[1])
            if shift_lit is not None and shift_lit >= 12:
                if any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in src_regs):
                    return st, (1 << shift_lit)
            for r in src_regs:
                hit = _find_truncating_32bit_mul_in_expr(r, defs_all, visited)
                if hit is not None:
                    return hit
            continue

        if op.startswith(("add.s32", "add.u32", "sub.s32", "sub.u32", "or.b32", "mov.u32", "mov.b32", "mov.s32")):
            for src_op in st.operands[1:]:
                for r in _REG_TOKEN_RE.findall(src_op):
                    hit = _find_truncating_32bit_mul_in_expr(r, defs_all, visited)
                    if hit is not None:
                        return hit
    return None


def _audit_kernel_64bit_offsets(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    max_row_bound: int,
    max_stride_bound: int,
    z3_bin: str | None,
) -> tuple[list[PtxSafetyFinding], bool]:
    findings: list[PtxSafetyFinding] = []
    z3_used = False

    global_addr_regs: set[str] = set()
    for st in kernel.stmts:
        if ".global" in st.opcode:
            for opnd in st.operands:
                for m in _ADDR_BRACKET_RE.finditer(opnd):
                    global_addr_regs.add(m.group(1))

    if not global_addr_regs:
        return findings, False

    worklist = list(sorted(global_addr_regs))
    seen64: set[str] = set()
    reported_lines: set[int] = set()

    while worklist:
        r64 = worklist.pop()
        if r64 in seen64:
            continue
        seen64.add(r64)
        for st in defs_all.get(r64, ()):
            op = st.opcode

            if op.startswith(("cvt.s64.s32", "cvt.u64.u32", "cvt.s64.u32", "cvt.u64.s32")) and len(st.operands) >= 2:
                signed_ext = ".s32" in op
                for r32 in _REG_TOKEN_RE.findall(st.operands[1]):
                    hit = _find_truncating_32bit_mul_in_expr(r32, defs_all, set())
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

            if op.startswith(("mul.wide.s32", "mul.wide.u32", "mad.wide.s32", "mad.wide.u32")) and len(st.operands) >= 3:
                signed_ext = ".s32" in op
                elem_scale = _parse_int_lit(st.operands[2]) or _parse_int_lit(st.operands[1]) or 1
                for opnd in st.operands[1:3]:
                    for r32 in _REG_TOKEN_RE.findall(opnd):
                        hit = _find_truncating_32bit_mul_in_expr(r32, defs_all, set())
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


def _is_thread_handoff_sync_opcode(opcode: str) -> bool:
    return opcode.startswith(
        (
            "mbarrier.arrive",
            "bar.sync",
            "bar.arrive",
            "bar.warp.sync",
            "barrier.sync",
            "barrier.cta.",
            "barrier.cluster.arrive",
        )
    )


def _predicate_reg_name(pred_token: str | None) -> str | None:
    if pred_token is None:
        return None
    m = _REG_TOKEN_RE.search(pred_token)
    return m.group(0) if m is not None else None


def _reg_depends_on_lane_divergence(
    reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    """Return True if `reg` (or predicate) depends on `%tid.*`, `%laneid`, or `elect.sync`."""
    if reg in visited:
        return False
    visited.add(reg)
    if reg.startswith(("%tid.", "%laneid")):
        return True
    for st in defs_all.get(reg, ()):
        if st.opcode.startswith("elect.sync"):
            return True
        for opnd in st.operands[1:]:
            for sub_reg in _REG_TOKEN_RE.findall(opnd):
                if _reg_depends_on_lane_divergence(sub_reg, defs_all, visited):
                    return True
    return False


def _predicate_depends_purely_on_laneid(
    pred_reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    """Detect `%laneid == 0` predicate anti-pattern vs `elect.sync` (`T1385`)."""
    if pred_reg in visited:
        return False
    visited.add(pred_reg)
    if pred_reg == "%laneid":
        return True
    for st in defs_all.get(pred_reg, ()):
        if st.opcode.startswith("elect.sync"):
            return False
        for opnd in st.operands[1:]:
            for sub_reg in _REG_TOKEN_RE.findall(opnd):
                if _predicate_depends_purely_on_laneid(sub_reg, defs_all, visited):
                    return True
    return False


def _reg_depends_on_elect_sync(
    reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    if reg in visited:
        return False
    visited.add(reg)
    for st in defs_all.get(reg, ()):
        if st.opcode.startswith("elect.sync"):
            return True
        for opnd in st.operands[1:]:
            for sub_reg in _REG_TOKEN_RE.findall(opnd):
                if _reg_depends_on_elect_sync(sub_reg, defs_all, visited):
                    return True
    return False


def _compute_branch_leader_guards(
    kernel: _PtxKernel,
    defs_all: dict[str, list[_PtxStmt]],
) -> dict[int, str]:
    """Identify statements inside short forward branch-around leader blocks (`if (elect_one_sync())`).

    LLVM NVPTX and CuTe DSL lower `if (elect_one_sync()) { ... }` as:
      `elect.sync %r|%p, -1; not.pred %p_skip, %p; @%p_skip bra $L_JOIN; <leader_body>; $L_JOIN:`
    Returns `{stmt_idx: "elect" | "laneid" | "tid"}` for statements strictly inside `<leader_body>`.
    """
    guarded: dict[int, str] = {}
    label_positions = set(kernel.labels.values())
    stmts = kernel.stmts
    for idx, st in enumerate(stmts):
        if not (st.opcode.startswith("bra") and st.predicate is not None and st.operands):
            continue
        target_lbl = st.operands[-1].strip()
        target_idx = kernel.labels.get(target_lbl)
        if target_idx is None or target_idx <= idx or (target_idx - idx) > 32:
            continue
        pred_reg = _predicate_reg_name(st.predicate)
        if pred_reg is None:
            continue
        kind: str | None = None
        if _reg_depends_on_elect_sync(pred_reg, defs_all, set()):
            kind = "elect"
        elif _predicate_depends_purely_on_laneid(pred_reg, defs_all, set()):
            kind = "laneid"
        elif _reg_depends_on_lane_divergence(pred_reg, defs_all, set()):
            kind = "tid"
        if kind is None:
            continue
        for k in range(idx + 1, target_idx):
            if k in label_positions:
                break
            guarded.setdefault(k, kind)
    return guarded


def _audit_sequence_async_and_tcgen05(
    kernel_name: str,
    seq: tuple[_PtxStmt, ...],
    label_indices: set[int],
    *,
    reset_on_labels: bool,
    check_before_thread_sync_fence: bool,
    reported_keys: set[tuple[PtxHazardKind, int]],
) -> list[PtxSafetyFinding]:
    """Per-epoch audit for `st.bulk`, `cp.async`, `wait_group.read`, and `tcgen05` waits/fences."""
    findings: list[PtxSafetyFinding] = []
    pending_bulk_stmt: _PtxStmt | None = None
    pending_cp_async_stmt: _PtxStmt | None = None
    pending_wait_group_read_stmt: _PtxStmt | None = None
    pending_tcgen_ld: list[tuple[_PtxStmt, frozenset[str]]] = []
    pending_tcgen_st: list[_PtxStmt] = []
    awaited_tcgen_needs_before_fence: _PtxStmt | None = None

    for idx, st in enumerate(seq):
        op = st.opcode
        if reset_on_labels and idx in label_indices:
            pending_bulk_stmt = None

        # Check WAR anti-dependency overwrite on pending `tcgen05.ld` destination registers (`E-tcld-wld`):
        if pending_tcgen_ld and not op.startswith("tcgen05.ld"):
            written = set(_stmt_defined_regs(st))
            if written:
                still_pending: list[tuple[_PtxStmt, frozenset[str]]] = []
                for ld_stmt, dst_regs in pending_tcgen_ld:
                    clobbered = sorted(written & dst_regs)
                    if clobbered:
                        key = (PtxHazardKind.TCGEN05_MISSING_WAIT, ld_stmt.lineno)
                        if key not in reported_keys:
                            reported_keys.add(key)
                            findings.append(
                                PtxSafetyFinding(
                                    rule_id="Evolith-PTX-02",
                                    hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                                    kernel_name=kernel_name,
                                    lineno=ld_stmt.lineno,
                                    instruction=ld_stmt.raw,
                                    witness=(
                                        f"`{ld_stmt.raw}` (line {ld_stmt.lineno}) destination register(s) "
                                        f"{clobbered} overwritten at line {st.lineno} (`{st.raw}`) before `tcgen05.wait::ld`"
                                    ),
                                    message=(
                                        f"[Evolith-PTX-02] `{kernel_name}`:{ld_stmt.lineno}: pending `{ld_stmt.opcode}` "
                                        f"destination {clobbered} overwritten at line {st.lineno} without `tcgen05.wait::ld` "
                                        "| PTX S:41399-41404 orders WAR anti-dependencies on `tcgen05.ld` destinations ONLY via `tcgen05.wait::ld` (Lachesis E-tcld-wld) "
                                        "| Fix: emit `tcgen05.wait::ld.sync.aligned;` before reusing or overwriting `tcgen05.ld` registers."
                                    ),
                                )
                            )
                    else:
                        still_pending.append((ld_stmt, dst_regs))
                pending_tcgen_ld = still_pending

        if op.startswith("st.bulk"):
            pending_bulk_stmt = st
            continue

        if op.startswith("cp.async") and not op.startswith("cp.async.bulk.wait_group") and not op.startswith(
            ("cp.async.commit_group", "cp.async.wait_group", "cp.async.wait_all", "cp.async.mbarrier.arrive")
        ):
            if ".shared" in op:
                pending_cp_async_stmt = st
            continue

        if op.startswith("cp.async.bulk.wait_group"):
            if ".read" in op:
                pending_wait_group_read_stmt = st
            else:
                # Full `wait_group` carries an implicit generic-async proxy fence (PTX S:20841-20843).
                pending_wait_group_read_stmt = None
                pending_cp_async_stmt = None
            continue

        if "fence.proxy.async" in op:
            pending_cp_async_stmt = None
            pending_wait_group_read_stmt = None
            pending_bulk_stmt = None
            continue

        if "tcgen05.fence::before_thread_sync" in op:
            awaited_tcgen_needs_before_fence = None
            continue

        if "tcgen05.wait::ld" in op:
            awaited_tcgen_needs_before_fence = pending_tcgen_ld[-1][0] if pending_tcgen_ld else st
            pending_tcgen_ld.clear()
            continue

        if "tcgen05.wait::st" in op:
            awaited_tcgen_needs_before_fence = pending_tcgen_st[-1] if pending_tcgen_st else st
            pending_tcgen_st.clear()
            continue

        if op.startswith("tcgen05.alloc"):
            awaited_tcgen_needs_before_fence = st
            continue

        if op.startswith("tcgen05.ld"):
            dst_set = frozenset(_stmt_defined_regs(st))
            pending_tcgen_ld.append((st, dst_set))
            continue

        if op.startswith("tcgen05.st"):
            pending_tcgen_st.append(st)
            continue

        # `wait_group.read` lacks implicit proxy fence before `st.shared` or barrier handback (`E-px-read`):
        if pending_wait_group_read_stmt is not None and (
            op.startswith("st.shared") or _is_thread_handoff_sync_opcode(op)
        ):
            w_stmt = pending_wait_group_read_stmt
            key = (PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE, w_stmt.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-05",
                        hazard_kind=PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE,
                        kernel_name=kernel_name,
                        lineno=w_stmt.lineno,
                        instruction=w_stmt.raw,
                        witness=(
                            f"`{w_stmt.raw}` (line {w_stmt.lineno}) followed by `{st.raw}` (line {st.lineno}) "
                            "with no `fence.proxy.async.shared::cta`"
                        ),
                        message=(
                            f"[Evolith-PTX-05] `{kernel_name}`:{w_stmt.lineno}: `{w_stmt.opcode}` followed by "
                            f"`{st.opcode}` at line {st.lineno} without `fence.proxy.async.shared::cta` "
                            "| `.read` waits only for TMA source reads and carries NO implicit generic-async proxy fence (Lachesis E-px-read) "
                            "| Fix: insert `fence.proxy.async.shared::cta;` after `cp.async.bulk.wait_group.read` before generic overwrites or barrier handback."
                        ),
                    )
                )
            pending_wait_group_read_stmt = None

        # Cross-thread sync handoff or TMEM deallocation checks on pending/awaited `tcgen05` ops:
        if _is_thread_handoff_sync_opcode(op) or op.startswith("tcgen05.dealloc"):
            if pending_tcgen_ld:
                ld_stmt = pending_tcgen_ld[0][0]
                key = (PtxHazardKind.TCGEN05_MISSING_WAIT, ld_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                            kernel_name=kernel_name,
                            lineno=ld_stmt.lineno,
                            instruction=ld_stmt.raw,
                            witness=(
                                f"`{ld_stmt.opcode}` (line {ld_stmt.lineno}) reaches `{st.opcode}` "
                                f"(line {st.lineno}) without intervening `tcgen05.wait::ld`"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel_name}`:{ld_stmt.lineno}: TMEM load `{ld_stmt.opcode}` "
                                f"reaches `{st.opcode}` (line {st.lineno}) without `tcgen05.wait::ld` "
                                "| MMA producer or deallocator can clobber TMEM while load is still in flight (FA-4 #3208/#3261, Lachesis E1-wld) "
                                "| Fix: execute `tcgen05.wait::ld.sync.aligned;` (plus `tcgen05.fence::before_thread_sync;`) prior to barrier handoff."
                            ),
                        )
                    )
                pending_tcgen_ld.clear()

            if pending_tcgen_st:
                st_stmt = pending_tcgen_st[0]
                key = (PtxHazardKind.TCGEN05_MISSING_WAIT, st_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                            kernel_name=kernel_name,
                            lineno=st_stmt.lineno,
                            instruction=st_stmt.raw,
                            witness=(
                                f"`{st_stmt.opcode}` (line {st_stmt.lineno}) reaches `{st.opcode}` "
                                f"(line {st.lineno}) without intervening `tcgen05.wait::st`"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel_name}`:{st_stmt.lineno}: TMEM store `{st_stmt.opcode}` "
                                f"reaches `{st.opcode}` (line {st.lineno}) without `tcgen05.wait::st` "
                                "| consumer reads stale TMEM before `tcgen05.st` commits (FA-4 #3262) "
                                "| Fix: execute `tcgen05.wait::st.sync.aligned;` (plus `tcgen05.fence::before_thread_sync;`) prior to barrier handoff."
                            ),
                        )
                    )
                pending_tcgen_st.clear()

            if (
                check_before_thread_sync_fence
                and awaited_tcgen_needs_before_fence is not None
                and _is_thread_handoff_sync_opcode(op)
            ):
                # A mid-pipeline `bar.arrive` (non-blocking named-barrier signal while the thread
                # continues executing a later `tcgen05.fence::before_thread_sync` before its actual
                # TMEM release / exit) is not yet the TMEM handoff boundary (e.g. FA4 WG0/WG1 softmax
                # ping-pong `bar.arrive %r, 64` before `tcgen05.st` + `before_thread_sync` + `mbarrier.arrive`).
                has_later_before_fence = op.startswith("bar.arrive") and any(
                    "tcgen05.fence::before_thread_sync" in later.opcode for later in seq[idx + 1 :]
                )
                if not has_later_before_fence:
                    src_tc = awaited_tcgen_needs_before_fence
                    key = (PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE, src_tc.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-03",
                                hazard_kind=PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE,
                                kernel_name=kernel_name,
                                lineno=src_tc.lineno,
                                instruction=src_tc.raw,
                                witness=(
                                    f"`{src_tc.raw}` (line {src_tc.lineno}) signals `{st.raw}` (line {st.lineno}) "
                                    "without `tcgen05.fence::before_thread_sync`"
                                ),
                                message=(
                                    f"[Evolith-PTX-03] `{kernel_name}`:{src_tc.lineno}: `{src_tc.opcode}` crosses into "
                                    f"thread synchronization `{st.opcode}` at line {st.lineno} without `tcgen05.fence::before_thread_sync` "
                                    "| `ptxas` emits no SASS instruction for `tcgen05.wait::ld` and `tcgen05.alloc` uses a weak shared store (Lachesis E-tc-before / T359) "
                                    "| Fix: insert zero-cost `tcgen05.fence::before_thread_sync;` (compiles to NOP) before `mbarrier.arrive` / `bar.*`."
                                ),
                            )
                        )
                    awaited_tcgen_needs_before_fence = None

        if _is_barrier_or_sync_opcode(op):
            pending_bulk_stmt = None
            if op.startswith(("mbarrier.test_wait", "mbarrier.try_wait")):
                # Acquiring mbarrier wait completes bulk TMA async-proxy copies (not generic `cp.async`).
                if pending_cp_async_stmt is not None and pending_cp_async_stmt.opcode.startswith("cp.async.bulk"):
                    pending_cp_async_stmt = None
            continue

        if op.startswith(("bra", "ret", "exit")):
            pending_bulk_stmt = None
            continue

        if pending_bulk_stmt is not None and op.startswith(("ld.shared", "mma.sync", "wgmma.", "tcgen05.mma")):
            key = (PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE, pending_bulk_stmt.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-02",
                        hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                        kernel_name=kernel_name,
                        lineno=pending_bulk_stmt.lineno,
                        instruction=pending_bulk_stmt.raw,
                        witness=(
                            f"`{pending_bulk_stmt.raw}` (line {pending_bulk_stmt.lineno}) read by "
                            f"`{st.raw}` (line {st.lineno}) with no intervening barrier"
                        ),
                        message=(
                            f"[Evolith-PTX-02] `{kernel_name}`:{pending_bulk_stmt.lineno}: `{pending_bulk_stmt.raw}` "
                            f"consumed by `{st.opcode}` at line {st.lineno} without synchronization "
                            "| `st.bulk` is asynchronous/weakly ordered across threads on `sm_120` (TileLang #2699/#2703) "
                            "| Fix: emit `bar.sync` / `fence.proxy.async.shared::cta` between `st.bulk` and shared consumers."
                        ),
                    )
                )
            pending_bulk_stmt = None

        if pending_cp_async_stmt is not None and op.startswith("tcgen05.mma"):
            key = (PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE, st.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-02",
                        hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                        kernel_name=kernel_name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`{pending_cp_async_stmt.raw}` (line {pending_cp_async_stmt.lineno}) -> "
                            f"`{st.raw}` (line {st.lineno}) with no intervening `fence.proxy.async.shared::cta`"
                        ),
                        message=(
                            f"[Evolith-PTX-02] `{kernel_name}`:{st.lineno}: `tcgen05.mma` consumes `cp.async` "
                            f"(line {pending_cp_async_stmt.lineno}) shared tiles without intervening `fence.proxy.async.shared::cta` "
                            "| generic-to-async shared proxy visibility race before TensorCore MMA (FA-4 #3260) "
                            "| Fix: emit `fence.proxy.async.shared::cta;` between `cp.async` completion and `tcgen05.mma`."
                        ),
                    )
                )
            pending_cp_async_stmt = None

    return findings


def _audit_kernel_sync_discipline(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    check_before_thread_sync_fence: bool,
    fail_closed_unmodeled: bool,
    require_explicit_fp_rounding: bool,
) -> tuple[list[PtxSafetyFinding], list[str], int]:
    findings: list[PtxSafetyFinding] = []
    unmodeled: list[str] = []
    unmarked_fp_count = 0
    stmts = kernel.stmts
    if not stmts:
        return findings, unmodeled, 0

    reported_keys: set[tuple[PtxHazardKind, int]] = set()
    branch_leader_guards = _compute_branch_leader_guards(kernel, defs_all)

    # 1. Unpredicated `mbarrier.init` across all lanes (FlashAttention-4 #3197):
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("mbarrier.init") and st.predicate is None and idx not in branch_leader_guards:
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

    # 2. Backward loops: `elect.sync` + `mbarrier` missing warp/wait sync, PLUS 2-iteration loop-carry sync audit:
    label_indices = set(kernel.labels.values())
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("bra") and st.operands:
            target_lbl = st.operands[-1].strip()
            target_idx = kernel.labels.get(target_lbl)
            if target_idx is not None and target_idx <= idx:
                loop_slice = stmts[target_idx : idx + 1]
                elect_stmt = next((s for s in loop_slice if s.opcode.startswith("elect.sync")), None)
                has_mbar_op = any(s.opcode.startswith("mbarrier.") for s in loop_slice)
                has_warp_or_cta_sync = any(
                    s.opcode.startswith(
                        (
                            "bar.warp.sync",
                            "bar.sync",
                            "barrier.sync",
                            "barrier.cta",
                            "mbarrier.try_wait",
                            "mbarrier.test_wait",
                        )
                    )
                    for s in loop_slice
                )
                if elect_stmt is not None and has_mbar_op and not has_warp_or_cta_sync:
                    key = (PtxHazardKind.ELECT_SYNC_MISSING_WARP_BARRIER, elect_stmt.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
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
                # Unroll loop body twice (`loop_body + loop_body`) without the final back-edge branch on pass 1
                # so tail-issued `cp.async` / `tcgen05.ld` carrying into next iteration's head are audited:
                loop_without_latch = loop_slice[:-1]
                findings.extend(
                    _audit_sequence_async_and_tcgen05(
                        kernel.name,
                        loop_without_latch + loop_slice,
                        set(),
                        reset_on_labels=False,
                        check_before_thread_sync_fence=check_before_thread_sync_fence,
                        reported_keys=reported_keys,
                    )
                )

    # 3. Linear/per-epoch pass across full kernel body:
    findings.extend(
        _audit_sequence_async_and_tcgen05(
            kernel.name,
            stmts,
            label_indices,
            reset_on_labels=True,
            check_before_thread_sync_fence=check_before_thread_sync_fence,
            reported_keys=reported_keys,
        )
    )

    # 4. `[Evolith-PTX-04]` Unpredicated (or `%laneid`-peeled) 32-lane TMA bulk tensor store (`E3-lane0st`, `T846`, `T1385`):
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("cp.async.bulk.tensor.") and ".global.shared" in st.opcode:
            pred_reg = _predicate_reg_name(st.predicate)
            branch_guard_kind = branch_leader_guards.get(idx)
            if pred_reg is None and branch_guard_kind is None:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-04",
                        hazard_kind=PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"unpredicated 32-lane TMA tensor store `{st.opcode}` at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-04] `{kernel.name}`:{st.lineno}: unpredicated `{st.raw}` "
                            "| issuing a uniform 4D/ND TMA tensor store across all 32 warp lanes causes an unordered 32-way weak write-write race (Lachesis E3-lane0st / T846) "
                            "| Fix: elect a single leader via `elect.sync _|%p, -1; @%p cp.async.bulk.tensor...` (avoid `%laneid == 0`, which triggers `ptxas` vote/elect peel loops, T1385)."
                        ),
                    )
                )
            elif branch_guard_kind == "laneid" or (
                pred_reg is not None and _predicate_depends_purely_on_laneid(pred_reg, defs_all, set())
            ):
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-04",
                        hazard_kind=PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"`{st.opcode}` guarded by `%laneid`-derived predicate `{pred_reg or 'branch'}` at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-04] `{kernel.name}`:{st.lineno}: TMA store `{st.opcode}` predicated on `%laneid` (`{pred_reg or 'branch'}`) "
                            "| `%laneid` predicates make `ptxas` wrap uniform-datapath TMA issues in a peeled vote/elect loop (Lachesis T1385) "
                            "| Fix: replace `%laneid == 0` guard with `elect.sync _|%p, -1; @%p cp.async.bulk.tensor...`."
                        ),
                    )
                )

    # 5. `[Evolith-PTX-06]` Divergent `bra.uni`/`ret.uni` (`T1286`) & unpredicated CLC `get_first_ctaid` (`E4-clcpred`):
    for st in stmts:
        if st.opcode in {"bra.uni", "brx.idx.uni", "ret.uni"} and st.predicate is not None:
            pred_reg = _predicate_reg_name(st.predicate)
            if pred_reg is not None and _reg_depends_on_lane_divergence(pred_reg, defs_all, set()):
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-06",
                        hazard_kind=PtxHazardKind.DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`.uni` control transfer `{st.raw}` guarded by lane-divergent predicate `{pred_reg}`"
                        ),
                        message=(
                            f"[Evolith-PTX-06] `{kernel.name}`:{st.lineno}: uniform branch `{st.raw}` depends on "
                            f"lane-divergent register/election chain via `{pred_reg}` "
                            "| `ptxas` lowers `.uni` to a uniform PC with zero hardware reconvergence on divergent lanes (Lachesis T1286) "
                            "| Fix: drop `.uni` (`bra` compiles byte-identically when provably uniform under `ptxas` 12.9-13.4) or make the guard warp-uniform."
                        ),
                    )
                )
        if st.opcode.startswith("clusterlaunchcontrol.query_cancel.get_first_ctaid") and st.predicate is None:
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-06",
                    hazard_kind=PtxHazardKind.DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC,
                    kernel_name=kernel.name,
                    lineno=st.lineno,
                    instruction=st.raw,
                    witness=f"unpredicated `{st.opcode}` at line {st.lineno}",
                    message=(
                        f"[Evolith-PTX-06] `{kernel.name}`:{st.lineno}: unpredicated `{st.raw}` "
                        "| extracting `get_first_ctaid` from a failed `try_cancel` response is PTX UB (S:30511, Lachesis E4-clcpred) "
                        "| Fix: zero-initialize destination and guard with `is_canceled` predicate (`mov.b32 %dst, 0; @%p_ok clusterlaunchcontrol.query_cancel.get_first_ctaid...`)."
                    ),
                )
            )

    # 6. `[Evolith-PTX-07]` CUDA PDL post-`launch_dependents` global read (`T888` / `L042`):
    pdl_trigger_stmt: _PtxStmt | None = None
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("griddepcontrol.launch_dependents"):
            pdl_trigger_stmt = st
            continue
        if pdl_trigger_stmt is not None:
            if st.opcode.startswith(("ret", "exit")) and (idx + 1) in label_indices:
                pdl_trigger_stmt = None
                continue
            if st.opcode.startswith("ld.") and ".global" in st.opcode and ".nc" not in st.opcode:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-07",
                        hazard_kind=PtxHazardKind.PDL_POST_TRIGGER_GLOBAL_READ,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`{st.raw}` (line {st.lineno}) reads `.global` memory after "
                            f"`{pdl_trigger_stmt.raw}` (line {pdl_trigger_stmt.lineno})"
                        ),
                        message=(
                            f"[Evolith-PTX-07] `{kernel.name}`:{st.lineno}: global load `{st.raw}` executes after "
                            f"`griddepcontrol.launch_dependents` (line {pdl_trigger_stmt.lineno}) "
                            "| dependent PDL grid starts immediately and overwrites global buffers before `griddepcontrol.wait` (57,456/57,456 B300/H200 race, Lachesis T888/L042) "
                            "| Fix: hoist all prerequisite global reads strictly BEFORE `griddepcontrol.launch_dependents`."
                        ),
                    )
                )

    # 7. `[Evolith-PTX-08]` Dynamic warpgroup `setmaxnreg` directive & CTA register-pool deadlock (`T1353`, `T169`):
    inc_targets: list[int] = []
    dec_targets: list[int] = []
    first_smr_stmt: _PtxStmt | None = None
    for st in stmts:
        if st.opcode.startswith("setmaxnreg."):
            if first_smr_stmt is None:
                first_smr_stmt = st
            cnt = _parse_int_lit(st.operands[-1]) if st.operands else None
            if cnt is not None:
                if ".inc." in st.opcode or st.opcode.endswith(".inc"):
                    inc_targets.append(cnt)
                elif ".dec." in st.opcode or st.opcode.endswith(".dec"):
                    dec_targets.append(cnt)
    if first_smr_stmt is not None and (inc_targets or dec_targets):
        pool_audit = evaluate_setmaxnreg_pool_conservation(
            kernel.name,
            threads_per_cta=kernel.req_threads_per_cta or 384,
            entry_maxnreg=kernel.entry_maxnreg,
            inc_targets=inc_targets,
            dec_targets=dec_targets,
        )
        for v_msg in pool_audit.violations:
            findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-08",
                    hazard_kind=PtxHazardKind.SETMAXNREG_POOL_OR_DIRECTIVE_HAZARD,
                    kernel_name=kernel.name,
                    lineno=first_smr_stmt.lineno,
                    instruction=first_smr_stmt.raw,
                    witness=f"`setmaxnreg` inc={inc_targets}, dec={dec_targets}, maxnreg={kernel.entry_maxnreg}, threads={kernel.req_threads_per_cta or 384}",
                    message=v_msg,
                )
            )

    # 8. `[Evolith-PTX-09..10]` Unmodeled construct refusal & batch-invariance unmarked float contraction:
    for st in stmts:
        op = st.opcode
        is_unmodeled = (
            op.startswith(_UNMODELED_OPCODE_PREFIXES)
            or ".sync_restrict" in op
            or (op.startswith("call") and any("%" in opnd for opnd in st.operands))
        )
        if is_unmodeled:
            tag = f"{kernel.name}:{st.lineno}:{op}"
            unmodeled.append(tag)
            if fail_closed_unmodeled:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-09",
                        hazard_kind=PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"refused unmodeled PTX construct `{op}` at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-09] `{kernel.name}`:{st.lineno}: refused unmodeled PTX construct `{st.raw}` "
                            "| formal PTX safety model refuses unmodeled tensormap/sync_restrict/indirect-call semantics rather than guessing SAFE (Lachesis SURFACE.md) "
                            "| Fix: treat as an explicit capability gap or replace with verified static tensormap / standard fence primitives."
                        ),
                    )
                )

        if _FP_CONTRACTION_OP_RE.match(op):
            unmarked_fp_count += 1
            if require_explicit_fp_rounding:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-10",
                        hazard_kind=PtxHazardKind.UNMARKED_FLOAT_ROUNDING_CONTRACTION,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"unmarked float op `{op}` eligible for `ptxas` FMA contraction at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-10] `{kernel.name}`:{st.lineno}: floating-point `{st.raw}` omits explicit rounding modifier "
                            "| PTX permits `ptxas` to contract unmarked `mul`+`add`/`sub` into `FFMA` asymmetrically across branches, breaking bitwise batch invariance (Lachesis E-mark-rn) "
                            "| Fix: add explicit `.rn` rounding modifier (e.g. `add.rn.f32`, `mul.rn.f32`) or compile with `--fmad=false` on `ptxas >= 13.1`."
                        ),
                    )
                )

    return findings, unmodeled, unmarked_fp_count


def audit_ptx_safety(
    ptx_source: str,
    *,
    use_z3: bool = True,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
    check_before_thread_sync_fence: bool = True,
    fail_closed_unmodeled: bool = False,
    require_explicit_fp_rounding: bool = False,
    which_fn: Callable[[str], str | None] | None = None,
) -> PtxSafetyReport:
    """Audit compiled NVIDIA PTX assembly for 64-bit offset overflows & Lachesis sync/ABI hazards."""
    clean = strip_cpp_comments(ptx_source)
    tm = _TARGET_RE.search(clean)
    vm = _VERSION_RE.search(clean)
    am = _ADDR_SIZE_RE.search(clean)
    target_arch = tm.group(1) if tm else ""
    ptx_ver = vm.group(1) if vm else ""
    addr_size = int(am.group(1)) if am else 64
    kernels = _extract_ptx_kernels(clean)

    z3_bin: str | None = None
    if use_z3:
        z3_bin = find_z3_binary(which_fn=which_fn) if which_fn is not None else find_z3_binary()

    all_findings: list[PtxSafetyFinding] = []
    all_unmodeled: list[str] = []
    total_unmarked_fp = 0
    any_z3_used = False

    if addr_size != 64:
        all_unmodeled.append(f"module:.address_size={addr_size}")
        if fail_closed_unmodeled:
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-09",
                    hazard_kind=PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
                    kernel_name="<module>",
                    lineno=1,
                    instruction=f".address_size {addr_size}",
                    witness=f"module `.address_size {addr_size}` != 64",
                    message=(
                        f"[Evolith-PTX-09] `<module>`:1: refused `.address_size {addr_size}` "
                        "| 64-bit HBM address-window safety proofs require `.address_size 64` (Lachesis Front/Prog.lean) "
                        "| Fix: compile PTX in 64-bit address mode (`.address_size 64`)."
                    ),
                )
            )

    for k in kernels:
        defs_all = _build_defs_map(k.stmts)
        off_findings, k_z3 = _audit_kernel_64bit_offsets(
            k,
            defs_all=defs_all,
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            z3_bin=z3_bin,
        )
        any_z3_used = any_z3_used or k_z3
        all_findings.extend(off_findings)
        sync_findings, k_unmodeled, k_unmarked_fp = _audit_kernel_sync_discipline(
            k,
            defs_all=defs_all,
            check_before_thread_sync_fence=check_before_thread_sync_fence,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
        )
        all_findings.extend(sync_findings)
        all_unmodeled.extend(k_unmodeled)
        total_unmarked_fp += k_unmarked_fp

    return PtxSafetyReport(
        passed=(len(all_findings) == 0),
        target_arch=target_arch,
        ptx_version=ptx_ver,
        address_size=addr_size,
        kernels_audited=tuple(k.name for k in kernels),
        z3_used=any_z3_used,
        unmodeled_constructs=tuple(all_unmodeled),
        unmarked_fp_rounding_sites=total_unmarked_fp,
        findings=tuple(all_findings),
    )

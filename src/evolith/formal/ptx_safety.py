"""PTX-Level Symbolic 64-Bit Offset Overflow (`QF_BV`) & Lachesis CFG Sync Verifier.

Combines *TensorLean* (arXiv:2612.05654) and *Lachesis* (PTX ISA 9.4 mechanized model +
1,600+ A100/H200/B300 hardware litmus tests) into a `<1s` deterministic pre-court gate over
compiled NVIDIA `.ptx` assembly (`sm_80`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120`, `sm_120a`):

1. **`[Evolith-PTX-01]` `PTX_64BIT_GLOBAL_OFFSET_SAFETY` (Multi-Def Slice + Z3 `QF_BV`)**:
   - Traces all register definitions (including loop induction updates, brace tuples, and
     dual-destination `r|p` bindings) backward from `.global` dereferences.
   - Distinguishes safe 64-bit widening *before* multiplication (`mul.wide`, `mad.wide`, or
     `cvt.{s64,u64}.{s32,u32}` before `mul.lo.s64`) from buggy 32-bit wrapping (`mul.lo.s32`)
     widened *after* overflow, synthesizing a concrete Z3 `QF_BV` witness within 48 GiB HBM.
2. **`[Evolith-PTX-02..08]` `PTX_MBARRIER_ELECT_SYNC_DISCIPLINE` (Polarity + CFG May-Reach)**:
   - Exact single-lane leader predicate polarity lattice (`at_most_one_true` vs
     `at_most_one_false` vs `unknown`) over `elect.sync`, `not.pred`, `and.pred`, `or.pred`,
     and `setp`, rejecting inverted `@%p_elect bra L_SKIP` / `@!%p_elect` guards where 31
     non-leader lanes execute leader-only instructions.
   - Whole-kernel CFG forward `may-reach` fixpoint analysis catching any branch, diamond,
     loop back-edge, dead-code fence, or predicated fence bypassing `fence.proxy.async`,
     `bar.sync`, `tcgen05.wait::{ld,st}`, or `tcgen05.fence::before_thread_sync`, as well
     as WAR overwrites of pending `tcgen05.ld` registers (`E1-wld`, `E-tcld-wld`, `E-tc-before`),
     32-lane TMA bulk tensor store races (`E3-lane0st`, `T1385`), `wait_group.read` missing
     proxy fences (`E-px-read`), divergent `bra.uni` / unpredicated CLC `get_first_ctaid`
     (`T1286`, `E4-clcpred`), PDL post-`launch_dependents` global loads (`T888`/`L042`), and
     `setmaxnreg` directive/pool deadlocks (`T1353`, `T169`).
3. **`[Evolith-PTX-09..10]` Explicit Capability Refusal & Bitwise Batch-Invariance Auditing**:
   - Inventories unmodeled PTX constructs and unmarked floating-point operations (`add`/`sub`/`mul`
     without explicit rounding modifiers, Lachesis `E-mark-rn`), failing closed when
     `fail_closed_unmodeled=True` or `require_explicit_fp_rounding=True`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import re
from typing import Callable, Literal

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
    TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD = "tma_ring_reacquire_or_piecewise_tx_hazard"
    BATCH_INVARIANCE_APPROX_FOLD_OR_FP_ATOMIC = "batch_invariance_approx_fold_or_fp_atomic"
    GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS = "global_write_outside_declared_outputs"
    VACUOUS_NO_REACHABLE_KERNEL_EXIT = "vacuous_no_reachable_kernel_exit"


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
    constant_folded_approx_sites: int = 0
    nondeterministic_fp_atomic_sites: int = 0
    global_write_roots: dict[str, tuple[str, ...]] = Field(default_factory=dict)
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
    scope_chain: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class _PtxKernel:
    name: str
    start_line: int
    params: tuple[str, ...]
    req_threads_per_cta: int | None
    entry_maxnreg: int | None
    labels: dict[str, int]
    scoped_labels: dict[tuple[int, str], int]
    branch_targets: dict[str, tuple[str, ...]]
    stmts: tuple[_PtxStmt, ...]


_TARGET_RE = re.compile(r"\.target\s+([A-Za-z0-9_]+)")
_VERSION_RE = re.compile(r"\.version\s+([0-9]+\.[0-9]+)")
_ADDR_SIZE_RE = re.compile(r"\.address_size\s+(\d+)")
_ENTRY_RE = re.compile(r"(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$.]+)\s*\(")
_MAXNREG_DIR_RE = re.compile(r"\.maxnreg\s+(\d+)")
_REQNTID_DIR_RE = re.compile(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?")
_LABEL_RE = re.compile(r"^([A-Za-z0-9_$]+):\s*(.*)$")
_BRANCHTARGETS_RE = re.compile(r"^\.branchtargets\s+(.+)$")
_PRED_RE = re.compile(r"^(@!?[%A-Za-z_$][A-Za-z0-9_$.]*)\s+(.*)$")
_REG_TOKEN_RE = re.compile(r"%[A-Za-z0-9_.]+")
_IDENT_TOKEN_RE = re.compile(r"[%A-Za-z_$][A-Za-z0-9_$.]*")
_ADDR_BRACKET_RE = re.compile(r"\[\s*(%[A-Za-z0-9_.]+)")
_INT_LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
_FLOAT_HEX_LIT_RE = re.compile(r"^0[fFdDehH][0-9a-fA-F]+$")
_FLOAT_DEC_LIT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_BRACKET_EXPR_RE = re.compile(r"\[\s*([^\]]+?)\s*\]")
_MBAR_BASE_OFFSET_RE = re.compile(r"^([%A-Za-z_$][A-Za-z0-9_$.]*)(?:\s*([+-])\s*(0x[0-9a-fA-F]+|\d+))?$")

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


def _is_register_ident(tok: str) -> bool:
    if not tok or tok == "_":
        return False
    if _INT_LIT_RE.match(tok) or _FLOAT_HEX_LIT_RE.match(tok):
        return False
    return _IDENT_TOKEN_RE.fullmatch(tok) is not None


def _extract_ident_tokens(expr: str) -> tuple[str, ...]:
    return tuple(t for t in _IDENT_TOKEN_RE.findall(expr) if _is_register_ident(t))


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
    """Return destination registers written by `st` (including named inline-asm regs, `{...}`, and `r|p`)."""
    if not st.operands:
        return ()
    if st.opcode.startswith(_NON_WRITING_OPCODE_PREFIXES):
        return ()
    first = st.operands[0]
    if "[" in first:
        return ()
    return _extract_ident_tokens(first)


def _build_defs_map(stmts: tuple[_PtxStmt, ...]) -> dict[str, list[_PtxStmt]]:
    defs_all: dict[str, list[_PtxStmt]] = {}
    for st in stmts:
        for dst in _stmt_defined_regs(st):
            defs_all.setdefault(dst, []).append(st)
    return defs_all


def _parse_entry_params(header_text: str) -> tuple[str, ...]:
    """Extract ordered `.param` identifier names from a `.entry name(...)` signature."""
    open_p = header_text.find("(")
    if open_p < 0:
        return ()
    depth = 0
    close_p = -1
    for pos in range(open_p, len(header_text)):
        ch = header_text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_p = pos
                break
    if close_p <= open_p:
        return ()
    sig_inner = header_text[open_p + 1 : close_p]
    params: list[str] = []
    for raw_item in sig_inner.split(","):
        item = raw_item.strip()
        if ".param" not in item:
            continue
        item_no_arr = re.sub(r"\[[^\]]*\]\s*$", "", item).strip()
        toks = item_no_arr.split()
        if toks and not toks[-1].startswith(".") and _is_register_ident(toks[-1]):
            params.append(toks[-1])
    return tuple(params)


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


_REG_DECL_PARAM_RE = re.compile(r"^([%A-Za-z_$][A-Za-z0-9_$.]*)<(\d+)>$")


def _resolve_label_for_stmt(kernel: _PtxKernel, st: _PtxStmt, label_name: str) -> int | None:
    """Resolve `label_name` from innermost `{ ... }` lexical block scope outward to kernel scope."""
    for sid in st.scope_chain:
        hit = kernel.scoped_labels.get((sid, label_name))
        if hit is not None:
            return hit
    return kernel.labels.get(label_name)


def _qualify_scoped_expr(
    expr: str,
    scope_chain: tuple[int, ...],
    scope_local_regs: dict[int, set[str]],
) -> str:
    """Alpha-rename block-local `.reg` identifiers (`ki_p` -> `ki_p.__s3`) to prevent cross-block collisions."""
    if len(scope_chain) <= 1:
        return expr

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        for sid in scope_chain:
            if sid != 0 and tok in scope_local_regs.get(sid, ()):
                return f"{tok}.__s{sid}"
        return tok

    return _IDENT_TOKEN_RE.sub(_repl, expr)


_LINE_ONLY_DIRECTIVE_PREFIXES: tuple[str, ...] = (
    ".loc ",
    ".loc\t",
    ".file ",
    ".file\t",
    ".pragma ",
    ".pragma\t",
    ".dwarf ",
    ".dwarf\t",
)


def _tokenize_scoped_clauses(
    body_lines: list[tuple[int, str]],
) -> list[tuple[int, tuple[int, ...], str]]:
    """Split an `.entry` body into `(lineno, scope_chain_inner_to_outer, clause)` while tracking `{ ... }` blocks.

    Distinguishes statement-block `{ ... }` scopes (which occur before any opcode token in a clause)
    from operand vector tuples like `mov.b64 {%r1, %r2}, %rd0` or `[%rd1, {%r1, %r2}]`, and strips
    semicolon-less debug/line-table directives (`.loc`, `.file`, `.pragma`) so they never swallow
    the next line's instruction.
    """
    clauses: list[tuple[int, tuple[int, ...], str]] = []
    scope_stack: list[int] = []
    next_scope_id = 0
    cur_chars: list[str] = []
    cur_lineno = body_lines[0][0] if body_lines else 1
    operand_brace_depth = 0
    bracket_depth = 0

    def _flush_clause(line_no: int) -> None:
        nonlocal cur_chars
        text = "".join(cur_chars).strip()
        cur_chars = []
        if text and scope_stack:
            clauses.append((line_no, tuple(reversed(scope_stack)), text))

    def _is_at_statement_boundary() -> bool:
        if operand_brace_depth > 0 or bracket_depth > 0:
            return False
        rem = "".join(cur_chars).strip()
        while rem:
            m_lbl = _LABEL_RE.match(rem)
            if m_lbl is None:
                return False
            rem = m_lbl.group(2).strip()
        return True

    for lineno, ln in body_lines:
        stripped_ln = ln.lstrip()
        if stripped_ln.startswith(_LINE_ONLY_DIRECTIVE_PREFIXES) or stripped_ln in {".loc", ".file", ".pragma"}:
            continue
        for ch in ln + "\n":
            if not cur_chars and ch.isspace():
                continue
            if not cur_chars:
                cur_lineno = lineno
            if ch == "[":
                bracket_depth += 1
                cur_chars.append(ch)
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
                cur_chars.append(ch)
            elif ch == "{":
                if _is_at_statement_boundary():
                    if "".join(cur_chars).strip():
                        _flush_clause(cur_lineno)
                    scope_stack.append(next_scope_id)
                    next_scope_id += 1
                else:
                    operand_brace_depth += 1
                    cur_chars.append(ch)
            elif ch == "}":
                if operand_brace_depth > 0:
                    operand_brace_depth -= 1
                    cur_chars.append(ch)
                else:
                    if "".join(cur_chars).strip():
                        _flush_clause(cur_lineno)
                    if scope_stack:
                        scope_stack.pop()
            elif ch == ";" and operand_brace_depth == 0 and bracket_depth == 0:
                _flush_clause(cur_lineno)
            else:
                cur_chars.append(ch)
    if "".join(cur_chars).strip():
        _flush_clause(cur_lineno)
    return clauses


def _register_inner_scope_reg_decl(
    directive_clause: str,
    scope_id: int,
    scope_local_regs: dict[int, set[str]],
) -> None:
    """Record block-local `.reg` declarations inside an inner `{ ... }` compound block (`scope_id != 0`)."""
    if scope_id == 0:
        return
    # Format: `.reg [.type]+ name1[, name2, name<N>]`
    parts = directive_clause.split(None)
    idx = 1
    while idx < len(parts) and parts[idx].startswith("."):
        idx += 1
    if idx >= len(parts):
        return
    decl_tail = " ".join(parts[idx:])
    bucket = scope_local_regs.setdefault(scope_id, set())
    for raw_item in decl_tail.split(","):
        item = raw_item.strip()
        if not item:
            continue
        m_param = _REG_DECL_PARAM_RE.match(item)
        if m_param is not None:
            prefix, cnt_s = m_param.group(1), int(m_param.group(2))
            for k in range(min(cnt_s, 4096)):
                bucket.add(f"{prefix}{k}")
        elif _is_register_ident(item):
            bucket.add(item)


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
        entry_params = _parse_entry_params(header_text)
        req_threads, entry_maxnreg = _parse_header_directives(header_text)

        brace_depth = 0
        body_lines: list[tuple[int, str]] = []
        end_scan = body_open_line
        while end_scan < n:
            ln = lines[end_scan]
            if end_scan == body_open_line:
                open_pos = ln.find("{")
                ln_slice = ln[open_pos:] if open_pos >= 0 else ln
            else:
                ln_slice = ln
            for ch in ln_slice:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth -= 1
            body_lines.append((end_scan + 1, ln_slice))
            if brace_depth == 0:
                break
            end_scan += 1

        labels: dict[str, int] = {}
        scoped_labels: dict[tuple[int, str], int] = {}
        scope_local_regs: dict[int, set[str]] = {}
        branch_targets: dict[str, tuple[str, ...]] = {}
        stmts: list[_PtxStmt] = []
        for lineno, scope_chain, raw_clause in _tokenize_scoped_clauses(body_lines):
            c = raw_clause.strip()
            if not c:
                continue
            cur_scope = scope_chain[0] if scope_chain else 0
            last_label: str | None = None
            while True:
                lm_inline = _LABEL_RE.match(c)
                if lm_inline is None:
                    break
                last_label = lm_inline.group(1)
                scoped_labels[(cur_scope, last_label)] = len(stmts)
                if cur_scope == 0 or last_label not in labels:
                    labels[last_label] = len(stmts)
                c = lm_inline.group(2).strip()
            if not c:
                continue
            m_bt = _BRANCHTARGETS_RE.match(c)
            if m_bt is not None:
                if last_label is not None:
                    targets = tuple(
                        t.strip() for t in m_bt.group(1).split(",") if t.strip()
                    )
                    branch_targets[last_label] = targets
                continue
            if c.startswith(".reg"):
                _register_inner_scope_reg_decl(c, cur_scope, scope_local_regs)
                continue
            if c.startswith("."):
                continue
            pred_raw: str | None = None
            pm = _PRED_RE.match(c)
            if pm is not None:
                pred_raw = pm.group(1)
                c = pm.group(2).strip()
            toks = c.split(None, 1)
            if not toks:
                continue
            opcode = toks[0]
            raw_rest = toks[1] if len(toks) > 1 else ""
            qual_pred = (
                _qualify_scoped_expr(pred_raw, scope_chain, scope_local_regs)
                if pred_raw is not None
                else None
            )
            qual_rest = (
                _qualify_scoped_expr(raw_rest, scope_chain, scope_local_regs)
                if raw_rest
                else ""
            )
            operands = _split_operands(qual_rest) if qual_rest else ()
            stmts.append(
                _PtxStmt(
                    lineno=lineno,
                    predicate=qual_pred,
                    opcode=opcode,
                    operands=operands,
                    raw=c if pred_raw is None else f"{pred_raw} {c}",
                    scope_chain=scope_chain,
                )
            )
        kernels.append(
            _PtxKernel(
                name=kname,
                start_line=entry_line,
                params=entry_params,
                req_threads_per_cta=req_threads,
                entry_maxnreg=entry_maxnreg,
                labels=labels,
                scoped_labels=scoped_labels,
                branch_targets=branch_targets,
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


# ---------------------------------------------------------------------------
# Exact Single-Lane Leader Predicate Polarity Lattice (`[Evolith-PTX-02/04]`)
# ---------------------------------------------------------------------------

_PredCardinality = Literal["at_most_one_true", "at_most_one_false", "unknown"]
_PredOrigin = Literal["elect", "laneid", "tid", "unknown"]


def _parse_predicate_token(pred_token: str | None) -> tuple[bool, str | None]:
    """Return `(is_negated, reg_name)` for `@%p1` / `@!%p1` / `@ki_p` / `@!P1`."""
    if pred_token is None:
        return False, None
    s = pred_token.strip()
    if not s.startswith("@"):
        return False, None
    s = s[1:]
    negated = False
    if s.startswith("!"):
        negated = True
        s = s[1:]
    return negated, (s if _is_register_ident(s) else None)


def _classify_scalar_thread_id_reg(
    reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> Literal["laneid", "tid"] | None:
    """Return `'laneid'` or `'tid'` if `reg` is an unmodified copy of `%laneid` or `%tid.x`."""
    if reg in visited:
        return None
    visited.add(reg)
    if reg == "%laneid":
        return "laneid"
    if reg == "%tid.x":
        return "tid"
    defs = defs_all.get(reg)
    if not defs:
        return None
    kinds: set[Literal["laneid", "tid"]] = set()
    for st in defs:
        if st.opcode.startswith(("mov.u32", "mov.b32", "mov.s32", "cvt.u32.", "cvt.s32.")) and len(st.operands) >= 2:
            src_toks = _extract_ident_tokens(st.operands[1])
            if len(src_toks) != 1:
                return None
            sub = _classify_scalar_thread_id_reg(src_toks[0], defs_all, visited)
            if sub is None:
                return None
            kinds.add(sub)
        else:
            return None
    return next(iter(kinds)) if len(kinds) == 1 else None


def _eval_predicate_polarity(
    pred_reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> tuple[_PredCardinality, _PredOrigin]:
    """Evaluate exact lane-set cardinality of predicate `pred_reg` across all definitions.

    - `at_most_one_true`: True on `<= 1` lane (e.g. `p` in `elect.sync d|p, -1`, or `tid.x == c`).
    - `at_most_one_false`: False on `<= 1` lane, True on `>= 31` non-leader lanes (e.g. `not.pred`
      of `at_most_one_true`, or `tid.x != c`).
    - `unknown`: arbitrary/warp-uniform/ambiguous predicate; NEVER trusted as a leader guard.
    """
    if pred_reg in visited:
        return "unknown", "unknown"
    defs = defs_all.get(pred_reg)
    if not defs:
        return "unknown", "unknown"

    next_vis = visited | {pred_reg}
    per_def_results: list[tuple[_PredCardinality, _PredOrigin]] = []

    for st in defs:
        if st.predicate is not None:
            return "unknown", "unknown"
        op = st.opcode
        if op.startswith("elect.sync") and st.operands:
            # In `elect.sync d|p, membermask`, ONLY `p` (after `|`) is the 1-lane leader predicate;
            # `d` (before `|`) receives the elected lane index uniformly across all lanes!
            first = st.operands[0]
            if "|" in first:
                _lhs, rhs = first.split("|", 1)
                rhs_clean = rhs.strip()
                if rhs_clean == pred_reg:
                    per_def_results.append(("at_most_one_true", "elect"))
                    continue
            return "unknown", "unknown"

        if op.startswith("mov.pred") and len(st.operands) >= 2:
            srcs = _extract_ident_tokens(st.operands[1])
            if len(srcs) == 1:
                per_def_results.append(_eval_predicate_polarity(srcs[0], defs_all, next_vis))
                continue
            return "unknown", "unknown"

        if op.startswith("not.pred") and len(st.operands) >= 2:
            srcs = _extract_ident_tokens(st.operands[1])
            if len(srcs) == 1:
                c_sub, o_sub = _eval_predicate_polarity(srcs[0], defs_all, next_vis)
                if c_sub == "at_most_one_true":
                    per_def_results.append(("at_most_one_false", o_sub))
                    continue
                if c_sub == "at_most_one_false":
                    per_def_results.append(("at_most_one_true", o_sub))
                    continue
            return "unknown", "unknown"

        if op.startswith("and.pred") and len(st.operands) >= 3:
            srcs_a = _extract_ident_tokens(st.operands[1])
            srcs_b = _extract_ident_tokens(st.operands[2])
            if len(srcs_a) == 1 and len(srcs_b) == 1:
                ca, oa = _eval_predicate_polarity(srcs_a[0], defs_all, next_vis)
                cb, ob = _eval_predicate_polarity(srcs_b[0], defs_all, next_vis)
                if ca == "at_most_one_true" and cb == "at_most_one_true":
                    orig: _PredOrigin = "elect" if ("elect" in (oa, ob)) else oa
                    per_def_results.append(("at_most_one_true", orig))
                    continue
                if ca == "at_most_one_true":
                    per_def_results.append(("at_most_one_true", oa))
                    continue
                if cb == "at_most_one_true":
                    per_def_results.append(("at_most_one_true", ob))
                    continue
            return "unknown", "unknown"

        if op.startswith("or.pred") and len(st.operands) >= 3:
            srcs_a = _extract_ident_tokens(st.operands[1])
            srcs_b = _extract_ident_tokens(st.operands[2])
            if len(srcs_a) == 1 and len(srcs_b) == 1:
                ca, oa = _eval_predicate_polarity(srcs_a[0], defs_all, next_vis)
                cb, ob = _eval_predicate_polarity(srcs_b[0], defs_all, next_vis)
                if ca == "at_most_one_false":
                    per_def_results.append(("at_most_one_false", oa))
                    continue
                if cb == "at_most_one_false":
                    per_def_results.append(("at_most_one_false", ob))
                    continue
            return "unknown", "unknown"

        if op.startswith("setp.") and len(st.operands) == 3 and "|" not in st.operands[0]:
            lhs_op, rhs_op = st.operands[1].strip(), st.operands[2].strip()
            lhs_lit = _parse_int_lit(lhs_op)
            rhs_lit = _parse_int_lit(rhs_op)
            id_kind: Literal["laneid", "tid"] | None = None
            const_val: int | None = None
            const_on_rhs = False
            if rhs_lit is not None and _is_register_ident(lhs_op):
                id_kind = _classify_scalar_thread_id_reg(lhs_op, defs_all, set())
                const_val = rhs_lit
                const_on_rhs = True
            elif lhs_lit is not None and _is_register_ident(rhs_op):
                id_kind = _classify_scalar_thread_id_reg(rhs_op, defs_all, set())
                const_val = lhs_lit
                const_on_rhs = False

            if id_kind is not None and const_val is not None:
                parts = op.split(".")
                cmp_op = parts[1] if len(parts) >= 3 else ""
                is_unsigned = any(p.startswith(("u", "b")) for p in parts[2:])
                if cmp_op == "eq":
                    per_def_results.append(("at_most_one_true", id_kind))
                    continue
                if cmp_op == "ne":
                    per_def_results.append(("at_most_one_false", id_kind))
                    continue
                if const_on_rhs and is_unsigned and const_val == 0 and cmp_op in {"gt", "hi"}:
                    per_def_results.append(("at_most_one_false", id_kind))
                    continue
                if const_on_rhs and is_unsigned and const_val == 0 and cmp_op in {"le", "ls"}:
                    per_def_results.append(("at_most_one_true", id_kind))
                    continue
                if const_on_rhs and is_unsigned and const_val == 1 and cmp_op in {"lt", "lo"}:
                    per_def_results.append(("at_most_one_true", id_kind))
                    continue
                if const_on_rhs and is_unsigned and const_val == 1 and cmp_op in {"ge", "hs"}:
                    per_def_results.append(("at_most_one_false", id_kind))
                    continue

        return "unknown", "unknown"

    cards = {c for c, _ in per_def_results}
    if len(cards) != 1:
        return "unknown", "unknown"
    only_card = next(iter(cards))
    if only_card == "unknown":
        return "unknown", "unknown"
    origins = {o for _, o in per_def_results}
    if "elect" in origins and len(origins) == 1:
        return only_card, "elect"
    if len(origins) == 1:
        return only_card, next(iter(origins))
    return only_card, "tid"


def _inline_leader_guard_origin(
    pred_token: str | None,
    defs_all: dict[str, list[_PtxStmt]],
) -> _PredOrigin | None:
    """Return leader origin if inline `@pred` / `@!pred` restricts execution to `<= 1` lane."""
    negated, reg = _parse_predicate_token(pred_token)
    if reg is None:
        return None
    card, orig = _eval_predicate_polarity(reg, defs_all, set())
    if not negated and card == "at_most_one_true":
        return orig
    if negated and card == "at_most_one_false":
        return orig
    return None


def _compute_branch_leader_guards(
    kernel: _PtxKernel,
    defs_all: dict[str, list[_PtxStmt]],
) -> dict[int, _PredOrigin]:
    """Identify statements protected by a polarity-verified forward skip-branch leader block.

    A forward branch `@pred bra L_JOIN` (or `@!pred bra L_JOIN`) protects `<leader_body>` iff:
    1. Non-leaders take the jump to `L_JOIN` and `<= 1` leader lane falls through:
       - `@pred bra L_JOIN` with `pred` having cardinality `at_most_one_false` (`not leader`), OR
       - `@!pred bra L_JOIN` with `pred` having cardinality `at_most_one_true` (`leader`).
       (An inverted `@%p_elect bra L_JOIN` sends the 1 leader to `L_JOIN` while 31 non-leaders
       fall through — rejected here!)
    2. No label or control-transfer (`bra`, `brx`, `ret`, `exit`) appears inside `<leader_body>`
       before `L_JOIN`, preventing incoming jump bypasses into the middle of the block.
    """
    guarded: dict[int, _PredOrigin] = {}
    label_positions = set(kernel.labels.values()) | set(kernel.scoped_labels.values())
    stmts = kernel.stmts
    for idx, st in enumerate(stmts):
        if not (st.opcode.startswith("bra") and st.predicate is not None and st.operands):
            continue
        target_lbl = st.operands[-1].strip()
        target_idx = _resolve_label_for_stmt(kernel, st, target_lbl)
        if target_idx is None or target_idx <= idx or (target_idx - idx) > 512:
            continue
        negated, pred_reg = _parse_predicate_token(st.predicate)
        if pred_reg is None:
            continue
        card, orig = _eval_predicate_polarity(pred_reg, defs_all, set())
        fallthrough_is_single_leader = (
            (not negated and card == "at_most_one_false")
            or (negated and card == "at_most_one_true")
        )
        if not fallthrough_is_single_leader:
            continue
        for k in range(idx + 1, target_idx):
            if k in label_positions:
                break
            if stmts[k].opcode.startswith(("bra", "brx.", "ret", "exit", "trap", "bar.", "barrier.")):
                break
            guarded.setdefault(k, orig)
    return guarded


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
            for sub_reg in _extract_ident_tokens(opnd):
                if _reg_depends_on_lane_divergence(sub_reg, defs_all, visited):
                    return True
    return False


# ---------------------------------------------------------------------------
# Whole-Kernel CFG May-Reach Synchronization & Fence-Bypass Fixpoint Engine
# ---------------------------------------------------------------------------


_SETP_CMP_OPS: frozenset[str] = frozenset(
    {"eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs"}
)


def _const_int_value_of_operand(
    opnd: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> int | None:
    """Return exact compile-time integer constant if every def of `opnd` is an identical constant `mov`."""
    s = opnd.strip()
    lit = _parse_int_lit(s)
    if lit is not None:
        return lit
    if not _is_register_ident(s) or s in visited:
        return None
    defs = defs_all.get(s)
    if not defs:
        return None
    next_vis = visited | {s}
    agreed: int | None = None
    for st in defs:
        if st.predicate is not None or not st.opcode.startswith("mov.") or len(st.operands) != 2:
            return None
        if "{" in st.operands[1]:
            return None
        val = _const_int_value_of_operand(st.operands[1], defs_all, next_vis)
        if val is None:
            return None
        if agreed is None:
            agreed = val
        elif agreed != val:
            return None
    return agreed


def _eval_setp_int_cmp(cmp_op: str, type_tok: str, lhs: int, rhs: int) -> bool | None:
    width_map = {"8": 8, "16": 16, "32": 32, "64": 64}
    bits = next((w for suffix, w in width_map.items() if type_tok.endswith(suffix)), None)
    if bits is None:
        return None
    mask = (1 << bits) - 1
    is_signed = type_tok.startswith("s") and cmp_op not in {"lo", "ls", "hi", "hs"}
    a = lhs & mask
    b = rhs & mask
    if is_signed:
        sign_bit = 1 << (bits - 1)
        if a & sign_bit:
            a -= 1 << bits
        if b & sign_bit:
            b -= 1 << bits
    if cmp_op == "eq":
        return a == b
    if cmp_op == "ne":
        return a != b
    if cmp_op in {"lt", "lo"}:
        return a < b
    if cmp_op in {"le", "ls"}:
        return a <= b
    if cmp_op in {"gt", "hi"}:
        return a > b
    if cmp_op in {"ge", "hs"}:
        return a >= b
    return None


def _const_pred_truth_of_token(
    pred_token: str | None,
    defs_all: dict[str, list[_PtxStmt]] | None,
) -> bool | None:
    """Return `True`/`False` when `@[!]p` is provably constant across all defs in `defs_all`."""
    if pred_token is None or defs_all is None:
        return None
    negated, p_reg = _parse_predicate_token(pred_token)
    if p_reg is None:
        return None
    defs = defs_all.get(p_reg)
    if not defs:
        return None
    agreed: bool | None = None
    for st in defs:
        if st.predicate is not None or not st.opcode.startswith("setp.") or len(st.operands) != 3:
            return None
        parts = st.opcode.split(".")
        cmp_op = next((p for p in parts[1:] if p in _SETP_CMP_OPS), None)
        type_tok = parts[-1] if len(parts) >= 3 else ""
        if cmp_op is None or not type_tok.startswith(("u", "s", "b")):
            return None
        lhs = _const_int_value_of_operand(st.operands[1], defs_all, set())
        rhs = _const_int_value_of_operand(st.operands[2], defs_all, set())
        if lhs is None or rhs is None:
            return None
        res = _eval_setp_int_cmp(cmp_op, type_tok, lhs, rhs)
        if res is None:
            return None
        if agreed is None:
            agreed = res
        elif agreed != res:
            return None
    if agreed is None:
        return None
    return (not agreed) if negated else agreed


def _build_kernel_cfg(
    kernel: _PtxKernel,
    defs_all: dict[str, list[_PtxStmt]] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Build exact per-statement CFG successor lists across `bra`, `@p bra`, `brx.idx`, `ret`/`exit`."""
    stmts = kernel.stmts
    n = len(stmts)
    succs: list[tuple[int, ...]] = []
    for i, st in enumerate(stmts):
        op = st.opcode
        fallthrough = (i + 1,) if (i + 1) < n else ()
        if op.startswith(("ret", "exit", "trap")):
            succs.append(fallthrough if st.predicate is not None else ())
            continue
        if op.startswith("bra") and st.operands:
            target_lbl = st.operands[-1].strip()
            t_idx = _resolve_label_for_stmt(kernel, st, target_lbl)
            jmp = (t_idx,) if (t_idx is not None and 0 <= t_idx < n) else ()
            if st.predicate is None:
                succs.append(jmp)
            else:
                const_truth = _const_pred_truth_of_token(st.predicate, defs_all)
                if const_truth is True:
                    succs.append(jmp)
                elif const_truth is False:
                    succs.append(fallthrough)
                else:
                    ordered = tuple(dict.fromkeys((*fallthrough, *jmp)))
                    succs.append(ordered)
            continue
        if op.startswith("brx.idx") and len(st.operands) >= 2:
            tbl_lbl = st.operands[-1].strip()
            targets = [
                resolved
                for lbl in kernel.branch_targets.get(tbl_lbl, ())
                if (resolved := _resolve_label_for_stmt(kernel, st, lbl)) is not None
                and 0 <= resolved < n
            ]
            base = (*fallthrough, *targets) if st.predicate is not None else tuple(targets) or fallthrough
            succs.append(tuple(dict.fromkeys(base)))
            continue
        succs.append(fallthrough)
    return tuple(succs)


def _compute_nodes_reaching_before_thread_sync_fence(
    stmts: tuple[_PtxStmt, ...],
    succs: tuple[tuple[int, ...], ...],
) -> set[int]:
    """Backward reachability: nodes that can reach a `tcgen05.fence::before_thread_sync`."""
    n = len(stmts)
    preds: list[list[int]] = [[] for _ in range(n)]
    seed: list[int] = []
    for i, st in enumerate(stmts):
        if "tcgen05.fence::before_thread_sync" in st.opcode and st.predicate is None:
            seed.append(i)
        for nxt in succs[i]:
            preds[nxt].append(i)
    seen = set(seed)
    q = deque(seed)
    while q:
        cur = q.popleft()
        for prv in preds[cur]:
            if prv not in seen:
                seen.add(prv)
                q.append(prv)
    return seen


def _is_barrier_or_sync_opcode(opcode: str) -> bool:
    return opcode.startswith(
        (
            "bar.sync",
            "bar.warp.sync",
            "barrier.sync",
            "barrier.cta.sync",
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


_GuardFact = tuple[str, bool] | None
_PendingOrigin = tuple[int, _GuardFact]

_PENDING_ATTRS: tuple[str, ...] = (
    "st_bulk",
    "st_shared",
    "cp_async",
    "wait_group_read",
    "tcgen_ld",
    "tcgen_st",
    "awaited_tcgen",
    "pdl_trigger",
)


@dataclass
class _MayReachSyncState:
    """Per-node path-correlated union state of unfenced pending operations along incoming CFG paths.

    Each pending origin `(stmt_idx, guard_fact)` records an optional unmodified branch predicate
    fact `(pred_reg, truth_val)` known when `stmt_idx` executed, pruning infeasible zig-zag paths
    across repeated `@%p bra` causal-mask chunks while remaining 100% sound on all feasible traces.
    """

    active_fact: _GuardFact = None
    fact_initialized: bool = False
    st_bulk: set[_PendingOrigin] = field(default_factory=set)
    st_shared: set[_PendingOrigin] = field(default_factory=set)
    cp_async: set[_PendingOrigin] = field(default_factory=set)
    wait_group_read: set[_PendingOrigin] = field(default_factory=set)
    tcgen_ld: set[_PendingOrigin] = field(default_factory=set)
    tcgen_st: set[_PendingOrigin] = field(default_factory=set)
    awaited_tcgen: set[_PendingOrigin] = field(default_factory=set)
    pdl_trigger: set[_PendingOrigin] = field(default_factory=set)

    def copy(self) -> _MayReachSyncState:
        return _MayReachSyncState(
            active_fact=self.active_fact,
            fact_initialized=self.fact_initialized,
            st_bulk=set(self.st_bulk),
            st_shared=set(self.st_shared),
            cp_async=set(self.cp_async),
            wait_group_read=set(self.wait_group_read),
            tcgen_ld=set(self.tcgen_ld),
            tcgen_st=set(self.tcgen_st),
            awaited_tcgen=set(self.awaited_tcgen),
            pdl_trigger=set(self.pdl_trigger),
        )

    def invalidate_written_regs(self, written: frozenset[str]) -> None:
        if not written:
            return
        if self.active_fact is not None and self.active_fact[0] in written:
            self.active_fact = None
        for attr in _PENDING_ATTRS:
            cur_set: set[_PendingOrigin] = getattr(self, attr)
            if cur_set:
                setattr(
                    self,
                    attr,
                    {
                        (idx, None if (gf is not None and gf[0] in written) else gf)
                        for idx, gf in cur_set
                    },
                )

    def project_for_edge(self, edge_fact: _GuardFact) -> _MayReachSyncState:
        """Filter out origins whose unmodified creation predicate contradicts `edge_fact`."""
        projected = self.copy()
        if edge_fact is not None:
            e_reg, e_val = edge_fact
            projected.active_fact = edge_fact
            projected.fact_initialized = True
            for attr in _PENDING_ATTRS:
                cur_set: set[_PendingOrigin] = getattr(projected, attr)
                if cur_set:
                    setattr(
                        projected,
                        attr,
                        {
                            (idx, gf)
                            for idx, gf in cur_set
                            if not (gf is not None and gf[0] == e_reg and gf[1] != e_val)
                        },
                    )
        return projected

    def merge_from(self, other: _MayReachSyncState) -> bool:
        changed = False
        if not self.fact_initialized:
            self.active_fact = other.active_fact
            self.fact_initialized = True
            changed = True
        elif self.active_fact != other.active_fact and self.active_fact is not None:
            self.active_fact = None
            changed = True
        for attr in _PENDING_ATTRS:
            cur_set: set[_PendingOrigin] = getattr(self, attr)
            oth_set: set[_PendingOrigin] = getattr(other, attr)
            for idx, gf in oth_set:
                if (idx, None) in cur_set:
                    continue
                if gf is None:
                    cur_set.difference_update({item for item in cur_set if item[0] == idx})
                    cur_set.add((idx, None))
                    changed = True
                elif (idx, gf) not in cur_set:
                    cur_set.add((idx, gf))
                    changed = True
        return changed


def _filter_killed_by_fence(
    origins: set[_PendingOrigin],
    fence_stmt: _PtxStmt,
    stmts: tuple[_PtxStmt, ...],
) -> set[_PendingOrigin]:
    """An unpredicated fence kills all pending origins; `@p fence` kills only identically-predicated origins."""
    if not origins:
        return set()
    if fence_stmt.predicate is None:
        return set()
    return {(idx, gf) for idx, gf in origins if stmts[idx].predicate != fence_stmt.predicate}


def _origin_indices(origins: set[_PendingOrigin]) -> list[int]:
    return sorted({idx for idx, _ in origins})


def _branch_edge_fact(st: _PtxStmt, *, is_taken: bool) -> _GuardFact:
    """Return `(pred_reg, truth_val)` required to traverse `is_taken` vs fallthrough of `@[!]p bra`."""
    if st.predicate is None or not st.opcode.startswith("bra"):
        return None
    negated, pred_reg = _parse_predicate_token(st.predicate)
    if pred_reg is None:
        return None
    truth_when_taken = not negated
    return (pred_reg, truth_when_taken if is_taken else (not truth_when_taken))


def _audit_cfg_may_reach_sync_and_pdl(
    kernel: _PtxKernel,
    *,
    check_before_thread_sync_fence: bool,
    confirmed_wait_edges: dict[tuple[int, int], set[tuple[str, int]]] | None = None,
    succs: tuple[tuple[int, ...], ...] | None = None,
) -> list[PtxSafetyFinding]:
    """Propagate pending async/TMEM/PDL hazards across all CFG paths (catching branch/loop fence bypasses)."""
    stmts = kernel.stmts
    n = len(stmts)
    if n == 0:
        return []

    if succs is None:
        succs = _build_kernel_cfg(kernel)
    nodes_with_future_before_fence = _compute_nodes_reaching_before_thread_sync_fence(stmts, succs)
    tcgen_ld_dsts: dict[int, frozenset[str]] = {
        i: frozenset(_stmt_defined_regs(st))
        for i, st in enumerate(stmts)
        if st.opcode.startswith("tcgen05.ld")
    }
    stmt_writes: tuple[frozenset[str], ...] = tuple(
        frozenset() if st.opcode.startswith("tcgen05.ld") else frozenset(_stmt_defined_regs(st))
        for st in stmts
    )

    in_states: list[_MayReachSyncState | None] = [None] * n
    in_states[0] = _MayReachSyncState(fact_initialized=True)
    worklist: deque[int] = deque([0])
    in_queue: set[int] = {0}

    while worklist:
        i = worklist.popleft()
        in_queue.discard(i)
        cur_in = in_states[i]
        if cur_in is None:
            continue
        out = cur_in.copy()
        st = stmts[i]
        op = st.opcode

        # Any register write invalidates correlated predicate facts on overwritten predicates
        # and consumes WAR-clobbered pending `tcgen05.ld` along that trace (flagged below):
        if stmt_writes[i]:
            written = stmt_writes[i]
            out.invalidate_written_regs(written)
            if out.tcgen_ld:
                out.tcgen_ld = {
                    (ld_idx, gf)
                    for ld_idx, gf in out.tcgen_ld
                    if not (tcgen_ld_dsts.get(ld_idx, frozenset()) & written)
                }

        cur_fact = out.active_fact
        if op.startswith("st.bulk"):
            out.st_bulk.add((i, cur_fact))
        elif op.startswith("st.shared"):
            out.st_shared.add((i, cur_fact))
        elif op.startswith("cp.async") and not op.startswith(
            (
                "cp.async.bulk.wait_group",
                "cp.async.bulk.commit_group",
                "cp.async.commit_group",
                "cp.async.wait_group",
                "cp.async.wait_all",
                "cp.async.mbarrier.arrive",
            )
        ):
            if ".shared" in op and ".global.shared" not in op:
                out.cp_async.add((i, cur_fact))
        elif op.startswith("cp.async.bulk.wait_group"):
            if ".read" in op:
                out.wait_group_read.add((i, cur_fact))
            else:
                out.wait_group_read = _filter_killed_by_fence(out.wait_group_read, st, stmts)
                out.cp_async = _filter_killed_by_fence(out.cp_async, st, stmts)
        elif "fence.proxy.async" in op:
            out.cp_async = _filter_killed_by_fence(out.cp_async, st, stmts)
            out.st_shared = _filter_killed_by_fence(out.st_shared, st, stmts)
            out.wait_group_read = _filter_killed_by_fence(out.wait_group_read, st, stmts)
            out.st_bulk = _filter_killed_by_fence(out.st_bulk, st, stmts)
        elif "tcgen05.fence::before_thread_sync" in op:
            out.awaited_tcgen = _filter_killed_by_fence(out.awaited_tcgen, st, stmts)
        elif "tcgen05.wait::ld" in op:
            rem_lds = _filter_killed_by_fence(out.tcgen_ld, st, stmts)
            killed_lds = out.tcgen_ld - rem_lds
            out.tcgen_ld = rem_lds
            if killed_lds:
                out.awaited_tcgen.update(killed_lds)
            else:
                out.awaited_tcgen.add((i, cur_fact))
        elif "tcgen05.wait::st" in op:
            rem_sts = _filter_killed_by_fence(out.tcgen_st, st, stmts)
            killed_sts = out.tcgen_st - rem_sts
            out.tcgen_st = rem_sts
            if killed_sts:
                out.awaited_tcgen.update(killed_sts)
            else:
                out.awaited_tcgen.add((i, cur_fact))
        elif op.startswith("tcgen05.alloc"):
            out.awaited_tcgen.add((i, cur_fact))
        elif op.startswith("tcgen05.ld"):
            out.tcgen_ld.add((i, cur_fact))
        elif op.startswith("tcgen05.st"):
            out.tcgen_st.add((i, cur_fact))
        elif op.startswith("griddepcontrol.launch_dependents"):
            out.pdl_trigger.add((i, cur_fact))

        if _is_barrier_or_sync_opcode(op):
            out.st_bulk = _filter_killed_by_fence(out.st_bulk, st, stmts)

        is_cond_bra = op.startswith("bra") and st.predicate is not None and bool(st.operands)
        bra_target = (
            _resolve_label_for_stmt(kernel, st, st.operands[-1].strip())
            if is_cond_bra
            else None
        )
        for nxt in succs[i]:
            edge_fact: _GuardFact = None
            if is_cond_bra and bra_target != (i + 1):
                edge_fact = _branch_edge_fact(st, is_taken=(nxt == bra_target))
            edge_out = out.project_for_edge(edge_fact) if edge_fact is not None else out
            if confirmed_wait_edges and (i, nxt) in confirmed_wait_edges:
                if edge_out is out:
                    edge_out = out.copy()
                edge_out.st_bulk = set()
                edge_out.cp_async = {
                    (c_idx, gf)
                    for c_idx, gf in edge_out.cp_async
                    if not stmts[c_idx].opcode.startswith("cp.async.bulk")
                }
            nxt_state = in_states[nxt]
            if nxt_state is None:
                in_states[nxt] = edge_out.copy()
                worklist.append(nxt)
                in_queue.add(nxt)
            elif nxt_state.merge_from(edge_out) and nxt not in in_queue:
                worklist.append(nxt)
                in_queue.add(nxt)

    # Emit deterministic findings from converged `in_states`:
    findings: list[PtxSafetyFinding] = []
    reported_keys: set[tuple[PtxHazardKind, int]] = set()

    for i, st in enumerate(stmts):
        cur_in = in_states[i]
        if cur_in is None:
            continue
        op = st.opcode

        # 1. WAR clobber of pending `tcgen05.ld` destination registers (`E-tcld-wld`):
        if cur_in.tcgen_ld and stmt_writes[i]:
            for ld_idx in _origin_indices(cur_in.tcgen_ld):
                clobbered = sorted(tcgen_ld_dsts.get(ld_idx, frozenset()) & stmt_writes[i])
                if clobbered:
                    ld_stmt = stmts[ld_idx]
                    key = (PtxHazardKind.TCGEN05_MISSING_WAIT, ld_stmt.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-02",
                                hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                                kernel_name=kernel.name,
                                lineno=ld_stmt.lineno,
                                instruction=ld_stmt.raw,
                                witness=(
                                    f"`{ld_stmt.raw}` (line {ld_stmt.lineno}) destination register(s) "
                                    f"{clobbered} overwritten at line {st.lineno} (`{st.raw}`) before `tcgen05.wait::ld`"
                                ),
                                message=(
                                    f"[Evolith-PTX-02] `{kernel.name}`:{ld_stmt.lineno}: pending `{ld_stmt.opcode}` "
                                    f"destination {clobbered} overwritten at line {st.lineno} without `tcgen05.wait::ld` "
                                    "| PTX S:41399-41404 orders WAR anti-dependencies on `tcgen05.ld` destinations ONLY via `tcgen05.wait::ld` (Lachesis E-tcld-wld) "
                                    "| Fix: emit `tcgen05.wait::ld.sync.aligned;` before reusing or overwriting `tcgen05.ld` registers."
                                ),
                            )
                        )

        # 2. `wait_group.read` reaching `st.shared` or barrier handback without `fence.proxy.async` (`E-px-read`):
        if cur_in.wait_group_read and (op.startswith("st.shared") or _is_thread_handoff_sync_opcode(op)):
            for w_idx in _origin_indices(cur_in.wait_group_read):
                w_stmt = stmts[w_idx]
                key = (PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE, w_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-05",
                            hazard_kind=PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE,
                            kernel_name=kernel.name,
                            lineno=w_stmt.lineno,
                            instruction=w_stmt.raw,
                            witness=(
                                f"`{w_stmt.raw}` (line {w_stmt.lineno}) reaches `{st.raw}` (line {st.lineno}) "
                                "along a CFG path without `fence.proxy.async.shared::cta`"
                            ),
                            message=(
                                f"[Evolith-PTX-05] `{kernel.name}`:{w_stmt.lineno}: `{w_stmt.opcode}` reaches "
                                f"`{st.opcode}` at line {st.lineno} without `fence.proxy.async.shared::cta` "
                                "| `.read` waits only for TMA source reads and carries NO implicit generic-async proxy fence (Lachesis E-px-read) "
                                "| Fix: insert unpredicated `fence.proxy.async.shared::cta;` on every path after `cp.async.bulk.wait_group.read` before generic overwrites or barrier handback."
                            ),
                        )
                    )

        # 3. Unawaited or unfenced `tcgen05` reaching thread synchronization or `dealloc`:
        if _is_thread_handoff_sync_opcode(op) or op.startswith("tcgen05.dealloc"):
            for ld_idx in _origin_indices(cur_in.tcgen_ld):
                ld_stmt = stmts[ld_idx]
                key = (PtxHazardKind.TCGEN05_MISSING_WAIT, ld_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                            kernel_name=kernel.name,
                            lineno=ld_stmt.lineno,
                            instruction=ld_stmt.raw,
                            witness=(
                                f"`{ld_stmt.opcode}` (line {ld_stmt.lineno}) reaches `{st.opcode}` "
                                f"(line {st.lineno}) along a CFG path without `tcgen05.wait::ld`"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel.name}`:{ld_stmt.lineno}: TMEM load `{ld_stmt.opcode}` "
                                f"reaches `{st.opcode}` (line {st.lineno}) without `tcgen05.wait::ld` "
                                "| MMA producer or deallocator can clobber TMEM while load is still in flight (FA-4 #3208/#3261, Lachesis E1-wld) "
                                "| Fix: execute `tcgen05.wait::ld.sync.aligned;` (plus `tcgen05.fence::before_thread_sync;`) on every path prior to barrier handoff."
                            ),
                        )
                    )

            for st_idx in _origin_indices(cur_in.tcgen_st):
                st_stmt = stmts[st_idx]
                key = (PtxHazardKind.TCGEN05_MISSING_WAIT, st_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.TCGEN05_MISSING_WAIT,
                            kernel_name=kernel.name,
                            lineno=st_stmt.lineno,
                            instruction=st_stmt.raw,
                            witness=(
                                f"`{st_stmt.opcode}` (line {st_stmt.lineno}) reaches `{st.opcode}` "
                                f"(line {st.lineno}) along a CFG path without `tcgen05.wait::st`"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel.name}`:{st_stmt.lineno}: TMEM store `{st_stmt.opcode}` "
                                f"reaches `{st.opcode}` (line {st.lineno}) without `tcgen05.wait::st` "
                                "| consumer reads stale TMEM before `tcgen05.st` commits (FA-4 #3262) "
                                "| Fix: execute `tcgen05.wait::st.sync.aligned;` (plus `tcgen05.fence::before_thread_sync;`) on every path prior to barrier handoff."
                            ),
                        )
                    )

            if (
                check_before_thread_sync_fence
                and cur_in.awaited_tcgen
                and _is_thread_handoff_sync_opcode(op)
            ):
                is_mid_pipeline_bar_arrive = op.startswith("bar.arrive") and any(
                    nxt in nodes_with_future_before_fence for nxt in succs[i]
                )
                if not is_mid_pipeline_bar_arrive:
                    for tc_idx in _origin_indices(cur_in.awaited_tcgen):
                        src_tc = stmts[tc_idx]
                        key = (PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE, src_tc.lineno)
                        if key not in reported_keys:
                            reported_keys.add(key)
                            findings.append(
                                PtxSafetyFinding(
                                    rule_id="Evolith-PTX-03",
                                    hazard_kind=PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE,
                                    kernel_name=kernel.name,
                                    lineno=src_tc.lineno,
                                    instruction=src_tc.raw,
                                    witness=(
                                        f"`{src_tc.raw}` (line {src_tc.lineno}) reaches `{st.raw}` (line {st.lineno}) "
                                        "along a CFG path without `tcgen05.fence::before_thread_sync`"
                                    ),
                                    message=(
                                        f"[Evolith-PTX-03] `{kernel.name}`:{src_tc.lineno}: `{src_tc.opcode}` crosses into "
                                        f"thread synchronization `{st.opcode}` at line {st.lineno} without `tcgen05.fence::before_thread_sync` "
                                        "| `ptxas` emits no SASS instruction for `tcgen05.wait::ld` and `tcgen05.alloc` uses a weak shared store (Lachesis E-tc-before / T359) "
                                        "| Fix: insert zero-cost `tcgen05.fence::before_thread_sync;` (compiles to NOP) on every path before `mbarrier.arrive` / `bar.*`."
                                    ),
                                )
                            )

        # 4. `st.bulk` reaching shared consumer along a CFG path without barrier/proxy fence:
        if cur_in.st_bulk and op.startswith(("ld.shared", "mma.sync", "wgmma.", "tcgen05.mma")):
            for b_idx in _origin_indices(cur_in.st_bulk):
                b_stmt = stmts[b_idx]
                key = (PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE, b_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-02",
                            hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                            kernel_name=kernel.name,
                            lineno=b_stmt.lineno,
                            instruction=b_stmt.raw,
                            witness=(
                                f"`{b_stmt.raw}` (line {b_stmt.lineno}) reaches `{st.raw}` (line {st.lineno}) "
                                "along a CFG path without intervening barrier or proxy fence"
                            ),
                            message=(
                                f"[Evolith-PTX-02] `{kernel.name}`:{b_stmt.lineno}: `{b_stmt.raw}` "
                                f"consumed by `{st.opcode}` at line {st.lineno} without synchronization "
                                "| `st.bulk` is asynchronous/weakly ordered across threads on `sm_120` (TileLang #2699/#2703) "
                                "| Fix: emit unpredicated `bar.sync` / `fence.proxy.async.shared::cta` on every path between `st.bulk` and shared consumers."
                            ),
                        )
                    )

        # 5. `cp.async` (to shared) or `st.shared` (generic proxy) reaching async-proxy shared consumers
        # (`tcgen05.mma`, `tcgen05.cp`, `wgmma.`, `cp.async.bulk*.global.shared`) without `fence.proxy.async`:
        if cur_in.cp_async and op.startswith(("tcgen05.mma", "tcgen05.cp", "wgmma.")):
            cp_idx = _origin_indices(cur_in.cp_async)[0]
            cp_stmt = stmts[cp_idx]
            key = (PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE, st.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-02",
                        hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`{cp_stmt.raw}` (line {cp_stmt.lineno}) reaches `{st.raw}` (line {st.lineno}) "
                            "along a CFG path without `fence.proxy.async.shared::cta`"
                        ),
                        message=(
                            f"[Evolith-PTX-02] `{kernel.name}`:{st.lineno}: `{op}` consumes `cp.async` "
                            f"(line {cp_stmt.lineno}) shared tiles along an unfenced CFG path "
                            "| generic/async shared proxy visibility race or branch-bypassed `fence.proxy.async.shared::cta` before TensorCore MMA (FA-4 #3260) "
                            "| Fix: ensure unpredicated `fence.proxy.async.shared::cta;` dominates every CFG path from `cp.async` to async TensorCore consumers."
                        ),
                    )
                )

        is_async_shared_reader = (
            (op.startswith("cp.async.bulk") and ".global.shared" in op)
            or op.startswith(("wgmma.", "tcgen05.cp"))
        )
        if cur_in.st_shared and is_async_shared_reader:
            sh_idx = _origin_indices(cur_in.st_shared)[0]
            sh_stmt = stmts[sh_idx]
            key = (PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE, st.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-02",
                        hazard_kind=PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"generic-proxy `{sh_stmt.raw}` (line {sh_stmt.lineno}) reaches async-proxy "
                            f"`{st.raw}` (line {st.lineno}) along a CFG path without `fence.proxy.async.shared::cta`"
                        ),
                        message=(
                            f"[Evolith-PTX-02] `{kernel.name}`:{st.lineno}: async-proxy `{op}` reads shared memory "
                            f"after generic-proxy `{sh_stmt.opcode}` (line {sh_stmt.lineno}) along a CFG path lacking `fence.proxy.async.shared::cta` "
                            "| generic-proxy `st.shared` writes are invisible to async-proxy TMA/WGMMA/TCGEN05 engines if `fence.proxy.async` is omitted or bypassed "
                            "| Fix: ensure unpredicated `fence.proxy.async.shared::cta;` executes on every CFG path between `st.shared` and async-proxy consumers."
                        ),
                    )
                )

        # 6. `[Evolith-PTX-07]` CUDA PDL `.global` load reachable after `griddepcontrol.launch_dependents`:
        if cur_in.pdl_trigger and op.startswith("ld.") and ".global" in op and ".nc" not in op:
            trig_idx = _origin_indices(cur_in.pdl_trigger)[0]
            trig_stmt = stmts[trig_idx]
            key = (PtxHazardKind.PDL_POST_TRIGGER_GLOBAL_READ, st.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-07",
                        hazard_kind=PtxHazardKind.PDL_POST_TRIGGER_GLOBAL_READ,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`{st.raw}` (line {st.lineno}) reachable on CFG after "
                            f"`{trig_stmt.raw}` (line {trig_stmt.lineno})"
                        ),
                        message=(
                            f"[Evolith-PTX-07] `{kernel.name}`:{st.lineno}: global load `{st.raw}` executes after "
                            f"`griddepcontrol.launch_dependents` (line {trig_stmt.lineno}) "
                            "| dependent PDL grid starts immediately and overwrites global buffers before `griddepcontrol.wait` (57,456/57,456 B300/H200 race, Lachesis T888/L042) "
                            "| Fix: hoist all prerequisite global reads strictly BEFORE `griddepcontrol.launch_dependents`."
                        ),
                    )
                )

    return findings


def _normalize_mbar_addr(
    opnd: str,
    defs_all: dict[str, list[_PtxStmt]],
) -> tuple[str, int] | None:
    """Canonicalize a shared `mbarrier` operand `[base + const]` across single-def constant `add`/`sub`/`mov`."""
    m_br = _BRACKET_EXPR_RE.search(opnd)
    if m_br is None:
        return None
    inner = m_br.group(1).strip()
    m_bo = _MBAR_BASE_OFFSET_RE.match(inner)
    if m_bo is None:
        return (inner, 0)
    base = m_bo.group(1)
    offset = 0
    if m_bo.group(2) is not None and m_bo.group(3) is not None:
        lit = int(m_bo.group(3), 0)
        offset = lit if m_bo.group(2) == "+" else -lit

    visited: set[str] = set()
    for _ in range(8):
        if base in visited:
            break
        visited.add(base)
        defs = defs_all.get(base)
        if not defs or len(defs) != 1:
            break
        st = defs[0]
        if st.predicate is not None:
            break
        op = st.opcode
        if op.startswith(("mov.", "cvta.shared.", "cvta.to.shared.")) and len(st.operands) >= 2:
            src = st.operands[1].strip()
            if _is_register_ident(src):
                base = src
                continue
            break
        if op.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            la, lb = _parse_int_lit(a), _parse_int_lit(b)
            if lb is not None and _is_register_ident(a):
                base = a
                offset += lb
                continue
            if la is not None and _is_register_ident(b):
                base = b
                offset += la
                continue
            break
        if op.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            lb = _parse_int_lit(b)
            if lb is not None and _is_register_ident(a):
                base = a
                offset -= lb
                continue
            break
        break
    return (base, offset)


def _extract_last_bracket_operand(operands: tuple[str, ...]) -> str | None:
    for opnd in reversed(operands):
        if "[" in opnd and "]" in opnd:
            return opnd
    return None


def _extract_first_bracket_operand(operands: tuple[str, ...]) -> str | None:
    for opnd in operands:
        if "[" in opnd and "]" in opnd:
            return opnd
    return None


def _compute_confirmed_mbar_wait_edges(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    branch_leader_guards: dict[int, _PredOrigin],
) -> tuple[
    dict[tuple[int, int], set[tuple[str, int]]],
    dict[tuple[int, int], set[tuple[str, int]]],
]:
    """Identify CFG edges `(u -> v)` dominated by an acquiring `mbarrier.{try_wait,test_wait}` proven `True`.

    Neither `bar.sync` nor an unchecked/one-shot `mbarrier.{try_wait,test_wait}` whose `waitComplete`
    predicate is ignored (or whose `.relaxed` qualifier omits `.acquire` ordering) establishes phase
    completion (`Lachesis` `E-reacquire` / `D-Q1`). An edge `(u -> v)` is certified for normalized
    mbarrier address `norm` iff:
      1. Statement `w_idx` is an unpredicated, non-`.relaxed` `mbarrier.{try_wait,test_wait}` on `norm`
         writing predicate `p_wait`.
      2. No incoming label or control transfer can enter `(w_idx, u]` without executing `w_idx`, and
         `p_wait` (or its `mov.pred` / `not.pred` alias) is not overwritten before conditional branch `u`.
      3. Branch `u` (`@[!]b_reg bra L_TARGET`, with `t_idx != u + 1`) enters `v` exclusively when
         `p_wait == True` (`(u, t_idx)` for positive `@p_wait bra`, `(u, u + 1)` for negated `@!p_wait bra`).
    """
    stmts = kernel.stmts
    n = len(stmts)
    all_lane_edges: dict[tuple[int, int], set[tuple[str, int]]] = {}
    any_lane_edges: dict[tuple[int, int], set[tuple[str, int]]] = {}
    if n == 0:
        return all_lane_edges, any_lane_edges

    label_positions = set(kernel.labels.values()) | set(kernel.scoped_labels.values())
    for w_idx, w in enumerate(stmts):
        op = w.opcode
        if not op.startswith(("mbarrier.try_wait", "mbarrier.test_wait")):
            continue
        if ".relaxed" in op or w.predicate is not None or not w.operands:
            continue
        p_wait = w.operands[0].strip()
        if not _is_register_ident(p_wait):
            continue
        br_op = _extract_first_bracket_operand(w.operands)
        norm = _normalize_mbar_addr(br_op, defs_all) if br_op is not None else None
        if norm is None:
            continue
        is_all_lane = (
            _inline_leader_guard_origin(w.predicate, defs_all) is None
            and w_idx not in branch_leader_guards
        )

        pos_preds: set[str] = {p_wait}
        neg_preds: set[str] = set()
        for k in range(w_idx + 1, min(n, w_idx + 32)):
            if k in label_positions:
                break
            st_k = stmts[k]
            op_k = st_k.opcode
            if op_k.startswith(("mbarrier.inval", "mbarrier.init")):
                break
            if op_k.startswith("bra") and st_k.operands:
                if st_k.predicate is None:
                    break
                t_idx = _resolve_label_for_stmt(kernel, st_k, st_k.operands[-1].strip())
                negated, b_reg = _parse_predicate_token(st_k.predicate)
                if b_reg is not None and (b_reg in pos_preds or b_reg in neg_preds):
                    taken_when_complete = (not negated and b_reg in pos_preds) or (
                        negated and b_reg in neg_preds
                    )
                    if taken_when_complete:
                        if t_idx is not None and 0 <= t_idx < n and t_idx != (k + 1):
                            any_lane_edges.setdefault((k, t_idx), set()).add(norm)
                            if is_all_lane:
                                all_lane_edges.setdefault((k, t_idx), set()).add(norm)
                    else:
                        if (k + 1) < n and t_idx != (k + 1):
                            any_lane_edges.setdefault((k, k + 1), set()).add(norm)
                            if is_all_lane:
                                all_lane_edges.setdefault((k, k + 1), set()).add(norm)
                    break
                continue
            if op_k.startswith(("ret", "exit", "trap", "brx.")):
                if st_k.predicate is None:
                    break
                continue

            if st_k.predicate is None and op_k in {"mov.pred", "not.pred"} and len(st_k.operands) >= 2:
                dst_p = st_k.operands[0].strip()
                src_p = st_k.operands[1].strip()
                src_is_pos = src_p in pos_preds
                src_is_neg = src_p in neg_preds
                pos_preds.discard(dst_p)
                neg_preds.discard(dst_p)
                if op_k == "mov.pred":
                    if src_is_pos:
                        pos_preds.add(dst_p)
                    elif src_is_neg:
                        neg_preds.add(dst_p)
                else:
                    if src_is_pos:
                        neg_preds.add(dst_p)
                    elif src_is_neg:
                        pos_preds.add(dst_p)
                if not pos_preds and not neg_preds:
                    break
                continue

            defined = _stmt_defined_regs(st_k)
            if defined:
                for d in defined:
                    pos_preds.discard(d)
                    neg_preds.discard(d)
                if not pos_preds and not neg_preds:
                    break

    return all_lane_edges, any_lane_edges


def _audit_tma_ring_reacquire_and_piecewise_tx(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    succs: tuple[tuple[int, ...], ...],
    branch_leader_guards: dict[int, _PredOrigin],
    all_lane_wait_edges: dict[tuple[int, int], set[tuple[str, int]]] | None = None,
    any_lane_wait_edges: dict[tuple[int, int], set[tuple[str, int]]] | None = None,
) -> list[PtxSafetyFinding]:
    """Audit `[Evolith-PTX-11]` cyclic TMA ring `FULL` re-acquire (`E-reacquire`) & piecewise `expect_tx` (`D-TXP`)."""
    stmts = kernel.stmts
    n = len(stmts)
    if n == 0:
        return []
    findings: list[PtxSafetyFinding] = []
    reported_keys: set[tuple[str, int]] = set()

    if all_lane_wait_edges is None or any_lane_wait_edges is None:
        all_lane_wait_edges, any_lane_wait_edges = _compute_confirmed_mbar_wait_edges(
            kernel,
            defs_all=defs_all,
            branch_leader_guards=branch_leader_guards,
        )

    # Precompute normalized mbarrier addresses for init/expect_tx/complete_tx sites
    # (`bar.sync` does NOT wait on TMA `complete_tx`, and unconfirmed `try_wait` is excluded):
    init_addrs: dict[int, tuple[str, int]] = {}
    all_lane_init_addrs: dict[int, tuple[str, int]] = {}
    complete_tx_copies: list[tuple[int, tuple[str, int]]] = []
    reacquire_async_arrives: list[tuple[int, tuple[str, int]]] = []
    expect_tx_sites: dict[int, tuple[str, int]] = {}

    for i, st in enumerate(stmts):
        op = st.opcode
        if op.startswith("mbarrier.init"):
            br_op = _extract_first_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(br_op, defs_all) if br_op is not None else None
            if norm is not None and st.predicate is None:
                init_addrs[i] = norm
                if (
                    _inline_leader_guard_origin(st.predicate, defs_all) is None
                    and i not in branch_leader_guards
                ):
                    all_lane_init_addrs[i] = norm
        if op.startswith("cp.async.bulk") and "mbarrier::complete_tx" in op:
            mbar_op = _extract_last_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(mbar_op, defs_all) if mbar_op is not None else None
            if norm is not None:
                complete_tx_copies.append((i, norm))
                reacquire_async_arrives.append((i, norm))
        elif op.startswith("cp.async.mbarrier.arrive"):
            mbar_op = _extract_first_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(mbar_op, defs_all) if mbar_op is not None else None
            if norm is not None:
                reacquire_async_arrives.append((i, norm))
        if op.startswith(("mbarrier.expect_tx", "mbarrier.arrive.expect_tx")):
            br_op = _extract_first_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(br_op, defs_all) if br_op is not None else None
            if norm is not None:
                expect_tx_sites[i] = norm

    # 11a. `E-reacquire`: a cyclic `cp.async.bulk...mbarrier::complete_tx` (or `cp.async.mbarrier.arrive`)
    # reaching itself across loop iterations without traversing a confirmed-True all-lane acquiring wait edge:
    for c_idx, full_addr in reacquire_async_arrives:
        c_stmt = stmts[c_idx]
        seen: set[int] = set()
        q: deque[int] = deque()
        for nxt in succs[c_idx]:
            if full_addr in all_lane_wait_edges.get((c_idx, nxt), ()):
                continue
            seen.add(nxt)
            q.append(nxt)
        reaches_self_unreacquired = False
        while q:
            cur = q.popleft()
            if cur == c_idx:
                reaches_self_unreacquired = True
                break
            if all_lane_init_addrs.get(cur) == full_addr:
                continue
            for nxt in succs[cur]:
                if full_addr in all_lane_wait_edges.get((cur, nxt), ()):
                    continue
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        if reaches_self_unreacquired:
            key = ("reacquire", c_stmt.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                addr_disp = (
                    f"{full_addr[0]}{full_addr[1]:+d}" if full_addr[1] else full_addr[0]
                )
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-11",
                        hazard_kind=PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD,
                        kernel_name=kernel.name,
                        lineno=c_stmt.lineno,
                        instruction=c_stmt.raw,
                        witness=(
                            f"cyclic TMA refill `{c_stmt.raw}` (line {c_stmt.lineno}) re-enters along a loop "
                            f"path without a branch-confirmed all-lane acquiring `mbarrier.try_wait` on FULL barrier `[{addr_disp}]`"
                        ),
                        message=(
                            f"[Evolith-PTX-11] `{kernel.name}`:{c_stmt.lineno}: cyclic TMA bulk copy "
                            f"`{c_stmt.opcode}` refills stage without a confirmed all-lane acquiring wait on FULL mbarrier `[{addr_disp}]` "
                            "| `tcgen05.commit` on EMPTY, `bar.sync`, and unconfirmed one-shot `try_wait` do NOT order the previous TMA fill's write completion — causing an unordered weak write-write race on refill (Lachesis E-reacquire / D-Q1) "
                            "| Fix: insert a retry-confirmed all-lane acquiring parity wait loop (`@!%p bra WAIT` or `@%p bra DONE; bra WAIT`) on `[FULL]` OUTSIDE `elect.sync` before the EMPTY wait."
                        ),
                    )
                )

    # 11b. `D-TXP` / `T1318`: splitting a single mbarrier phase across multiple `expect_tx` + `cp.async.bulk`
    # waves (`cp.async.bulk [M]` -> `mbarrier.[arrive.]expect_tx [M]` -> `cp.async.bulk [M]` without a confirmed wait on `[M]`):
    if complete_tx_copies and expect_tx_sites:
        in_tx: list[
            tuple[
                set[tuple[tuple[str, int], int]],
                set[tuple[tuple[str, int], int, int]],
            ]
            | None
        ] = [None] * n
        in_tx[0] = (set(), set())
        wl: deque[int] = deque([0])
        in_q: set[int] = {0}
        copy_map = dict(complete_tx_copies)
        while wl:
            i = wl.popleft()
            in_q.discard(i)
            cur_pair = in_tx[i]
            if cur_pair is None:
                continue
            out_cp = set(cur_pair[0])
            out_sp = set(cur_pair[1])
            if i in init_addrs:
                w_addr = init_addrs[i]
                out_cp = {item for item in out_cp if item[0] != w_addr}
                out_sp = {item for item in out_sp if item[0] != w_addr}
            if i in expect_tx_sites:
                e_addr = expect_tx_sites[i]
                for addr, first_cp_i in sorted(out_cp):
                    if addr == e_addr:
                        out_sp.add((e_addr, i, first_cp_i))
            if i in copy_map:
                out_cp.add((copy_map[i], i))
            for nxt in succs[i]:
                waited_addrs = any_lane_wait_edges.get((i, nxt), ())
                edge_cp = (
                    {item for item in out_cp if item[0] not in waited_addrs}
                    if waited_addrs
                    else out_cp
                )
                edge_sp = (
                    {item for item in out_sp if item[0] not in waited_addrs}
                    if waited_addrs
                    else out_sp
                )
                nxt_pair = in_tx[nxt]
                if nxt_pair is None:
                    in_tx[nxt] = (set(edge_cp), set(edge_sp))
                    wl.append(nxt)
                    in_q.add(nxt)
                else:
                    b0, b1 = len(nxt_pair[0]), len(nxt_pair[1])
                    nxt_pair[0].update(edge_cp)
                    nxt_pair[1].update(edge_sp)
                    if (len(nxt_pair[0]) != b0 or len(nxt_pair[1]) != b1) and nxt not in in_q:
                        wl.append(nxt)
                        in_q.add(nxt)

        for cp2_idx, cp2_addr in complete_tx_copies:
            cur_pair = in_tx[cp2_idx]
            if cur_pair is None:
                continue
            matching_splits = sorted(
                (exp_i, cp1_i)
                for addr, exp_i, cp1_i in cur_pair[1]
                if addr == cp2_addr
            )
            if matching_splits:
                exp_idx, cp1_idx = matching_splits[0]
                exp_stmt = stmts[exp_idx]
                first_cp = stmts[cp1_idx]
                second_cp = stmts[cp2_idx]
                key = ("piecewise_tx", exp_stmt.lineno)
                if key not in reported_keys:
                    reported_keys.add(key)
                    findings.append(
                        PtxSafetyFinding(
                            rule_id="Evolith-PTX-11",
                            hazard_kind=PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD,
                            kernel_name=kernel.name,
                            lineno=exp_stmt.lineno,
                            instruction=exp_stmt.raw,
                            witness=(
                                f"`{exp_stmt.raw}` (line {exp_stmt.lineno}) splits `tx-count` between "
                                f"`{first_cp.opcode}` (line {first_cp.lineno}) and `{second_cp.opcode}` "
                                f"(line {second_cp.lineno}) on the same unawaited mbarrier phase"
                            ),
                            message=(
                                f"[Evolith-PTX-11] `{kernel.name}`:{exp_stmt.lineno}: `{exp_stmt.opcode}` "
                                f"adds `expect_tx` bytes between `{first_cp.opcode}` (line {first_cp.lineno}) and "
                                f"`{second_cp.opcode}` (line {second_cp.lineno}) on the same mbarrier phase "
                                "| B300 silicon applies `complete-tx` piecewise as TMA bytes land; splitting `expect_tx` across copies in one phase lets `tx-count` hit zero mid-transfer and fire the phase early (Lachesis D-TXP / T1318) "
                                "| Fix: issue a SINGLE total-byte `mbarrier.arrive.expect_tx` per phase strictly BEFORE launching all `cp.async.bulk` copies for that phase."
                            ),
                        )
                    )

    return findings


def _is_compile_time_const_operand(
    opnd: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    """Return True if `opnd` is a literal constant or a register defined solely by constant `mov`/`cvt`."""
    s = opnd.strip()
    if not s:
        return False
    if _INT_LIT_RE.match(s) or _FLOAT_HEX_LIT_RE.match(s) or _FLOAT_DEC_LIT_RE.match(s):
        return True
    if not _is_register_ident(s) or s in visited:
        return False
    defs = defs_all.get(s)
    if not defs:
        return False
    next_vis = visited | {s}
    for st in defs:
        if st.predicate is not None:
            return False
        if not st.opcode.startswith(("mov.", "cvt.")) or len(st.operands) < 2:
            return False
        if not all(_is_compile_time_const_operand(src, defs_all, next_vis) for src in st.operands[1:]):
            return False
    return True


_SPECIAL_INDEX_REG_PREFIXES: tuple[str, ...] = (
    "%tid.",
    "%ntid.",
    "%ctaid.",
    "%nctaid.",
    "%laneid",
    "%warpid",
    "%nwarpid",
    "%smid",
    "%nsmid",
    "%gridid",
    "%lanemask_",
    "%clock",
    "%globaltimer",
    "%clusterid.",
    "%nclusterid.",
    "%cluster_ctaid.",
    "%cluster_nctaid.",
    "%cluster_ctarank",
    "%cluster_nctarank",
    "%aggr_smem_size",
    "%dynamic_smem_size",
    "%total_smem_size",
)

_PURE_VALUE_ARITH_PREFIXES: tuple[str, ...] = (
    "mov.",
    "cvt.",
    "add.",
    "sub.",
    "mul.",
    "mad.",
    "fma.",
    "sad.",
    "shl.",
    "shr.",
    "shf.",
    "and.",
    "or.",
    "xor.",
    "not.",
    "cnot.",
    "neg.",
    "abs.",
    "min.",
    "max.",
    "rem.",
    "div.",
    "selp.",
    "slct.",
    "setp.",
    "set.",
    "bfe.",
    "bfi.",
    "clz.",
    "popc.",
    "brev.",
    "bfind.",
    "fns.",
    "prmt.",
    "shfl.",
    "vote.",
    "redux.",
    "elect.sync",
    "rcp.",
    "sqrt.",
    "rsqrt.",
    "lg2.",
    "ex2.",
    "tanh.",
)


def _ld_param_layout(opcode: str) -> tuple[int, int]:
    """Return `(vec_lanes, elem_bits)` for an `ld.param.*` opcode (fail-closed `64` on unknown width)."""
    vec_n = 1
    if ".v8." in opcode:
        vec_n = 8
    elif ".v4." in opcode:
        vec_n = 4
    elif ".v2." in opcode:
        vec_n = 2

    parts = opcode.split(".")
    tail = parts[-1] if parts else ""
    if tail.endswith("128"):
        elem_bits = 128
    elif tail.endswith("64"):
        elem_bits = 64
    elif tail.endswith("32"):
        elem_bits = 32
    elif tail.endswith("16"):
        elem_bits = 16
    elif tail.endswith("8"):
        elem_bits = 8
    else:
        elem_bits = 64
    return vec_n, elem_bits


def _is_narrow_scalar_param_load(opcode: str) -> bool:
    """Return True iff `opcode` is `ld.param.*` whose total loaded width `vec * elem_bits` is `< 64` bits."""
    if not opcode.startswith("ld.param."):
        return False
    vec_n, elem_bits = _ld_param_layout(opcode)
    return (vec_n * elem_bits) < 64


def _resolve_param_bracket_slice(
    br_op: str | None,
    defs_all: dict[str, list[_PtxStmt]],
    kernel_params: frozenset[str],
) -> tuple[str, int] | None:
    """Resolve `ld.param.* [param + const]` (including via `mov`/`cvta.param`/`add` ptr) to `(param_base, byte_offset)`."""
    if br_op is None:
        return None
    m_br = _BRACKET_EXPR_RE.search(br_op)
    if m_br is None:
        return None
    inner = m_br.group(1).strip()
    m_bo = _MBAR_BASE_OFFSET_RE.match(inner)
    if m_bo is None:
        return None
    base = m_bo.group(1)
    offset = 0
    if m_bo.group(2) is not None and m_bo.group(3) is not None:
        lit = int(m_bo.group(3), 0)
        offset = lit if m_bo.group(2) == "+" else -lit

    visited: set[str] = set()
    for _ in range(8):
        if base in kernel_params or base not in defs_all:
            return (base, offset)
        if base in visited:
            return None
        visited.add(base)
        defs = defs_all.get(base)
        if not defs or len(defs) != 1:
            return None
        st = defs[0]
        if st.predicate is not None:
            return None
        op = st.opcode
        if op.startswith(("mov.", "cvta.param.")) and len(st.operands) >= 2:
            src = st.operands[1].strip().strip("[]").strip()
            m_src = _MBAR_BASE_OFFSET_RE.match(src)
            if m_src is None:
                return None
            base = m_src.group(1)
            if m_src.group(2) is not None and m_src.group(3) is not None:
                lit = int(m_src.group(3), 0)
                offset += lit if m_src.group(2) == "+" else -lit
            continue
        if op.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            la = _const_int_value_of_operand(a, defs_all, set())
            lb = _const_int_value_of_operand(b, defs_all, set())
            if lb is not None and _is_register_ident(a):
                base = a
                offset += lb
                continue
            if la is not None and _is_register_ident(b):
                base = b
                offset += la
                continue
            return None
        if op.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            lb = _const_int_value_of_operand(b, defs_all, set())
            if lb is not None and _is_register_ident(a):
                base = a
                offset -= lb
                continue
            return None
        return None
    return (base, offset) if (base in kernel_params or base not in defs_all) else None


def _resolve_param_base_from_expr(
    br_op: str | None,
    defs_all: dict[str, list[_PtxStmt]],
    kernel_params: frozenset[str],
    visited: set[str] | None = None,
) -> str | None:
    """Resolve the underlying `.param` symbol of `[%rd_param_array + dyn_idx]` across `mov`/`cvta.param`/`add`."""
    if br_op is None:
        return None
    m_br = _BRACKET_EXPR_RE.search(br_op)
    inner = m_br.group(1).strip() if m_br is not None else br_op.strip()
    head = re.split(r"[+\-,]", inner, maxsplit=1)[0].strip()
    if not head:
        return None
    if head in kernel_params:
        return head
    vis = set() if visited is None else visited
    if head in vis or head not in defs_all:
        return None
    next_vis = vis | {head}
    found: set[str] = set()
    for st in defs_all[head]:
        op = st.opcode
        if op.startswith(("mov.", "cvta.param.")) and len(st.operands) >= 2:
            sub = _resolve_param_base_from_expr(
                st.operands[1], defs_all, kernel_params, next_vis
            )
            if sub is None:
                return None
            found.add(sub)
        elif op.startswith(("add.s64", "add.u64", "add.s32", "add.u32")) and len(st.operands) >= 3:
            cands = [
                sub
                for opnd in (st.operands[1], st.operands[2])
                if (sub := _resolve_param_base_from_expr(opnd, defs_all, kernel_params, next_vis))
                is not None
            ]
            if len(cands) != 1:
                return None
            found.add(cands[0])
        else:
            return None
    return next(iter(found)) if len(found) == 1 else None


def canonicalize_output_param_grant(raw_spec: str) -> tuple[str, int | None]:
    """Parse an output-parameter whitelist grant into `(param_base, exact_byte_offset | None)`.

    - `"params"` -> `("params", None)` (grants the entire parameter / descriptor struct `params`).
    - `"params+8"` / `"params + 0x8"` -> `("params", 8)` (grants ONLY byte offset `+8` of `params`).
    - `"params+0"` -> `("params", 0)` (grants ONLY byte offset `+0` of `params`, NOT `params+8`).
    """
    compact = re.sub(r"\s+", "", str(raw_spec).strip())
    m = _MBAR_BASE_OFFSET_RE.match(compact)
    if m is None:
        return (compact, None)
    base = m.group(1)
    if m.group(2) is None or m.group(3) is None:
        return (base, None)
    lit = int(m.group(3), 0)
    signed_off = lit if m.group(2) == "+" else -lit
    return (base, signed_off)


def format_canonical_output_param_grant(raw_spec: str) -> str:
    """Format an output-parameter grant into canonical string form (`params`, `params+0`, `params+8`)."""
    base, off = canonicalize_output_param_grant(raw_spec)
    if off is None:
        return base
    if off >= 0:
        return f"{base}+{off}"
    return f"{base}{off}"


def is_output_param_grant_subsumed(
    child_grant: str,
    parent_grants: Sequence[str] | frozenset[str] | set[str],
) -> bool:
    """Return True iff `child_grant` is equal to or strictly narrower than `parent_grants`.

    Whole-parameter `"params"` subsumes `"params+8"`, whereas `"params+8"` does NOT subsume
    `"params"` or `"params+16"`.
    """
    c_base, c_off = canonicalize_output_param_grant(child_grant)
    if not c_base:
        return False
    parent_parsed = {canonicalize_output_param_grant(p) for p in parent_grants}
    if c_off is None:
        return (c_base, None) in parent_parsed
    return (c_base, c_off) in parent_parsed or (c_base, None) in parent_parsed


def _format_param_qword_root(param_base: str, byte_offset: int | None) -> str:
    if byte_offset is None:
        return f"param_dynamic:{param_base}"
    qword_off = (byte_offset // 8) * 8
    if qword_off == 0:
        return f"param:{param_base}"
    if qword_off > 0:
        return f"param:{param_base}+{qword_off}"
    return f"param:{param_base}{qword_off}"


def _compute_pointer_tainted_regs(
    stmts: tuple[_PtxStmt, ...],
    defs_all: dict[str, list[_PtxStmt]],
    kernel_params: frozenset[str],
) -> tuple[
    frozenset[str],
    dict[str, frozenset[str]],
    dict[str, frozenset[tuple[str, int | None]]],
]:
    """Compute forward least-fixpoint pointer taint, tracking narrow `ld.param` slices & 64-bit reassembly.

    In addition to direct `>= 64-bit` `.param` loads (`ld.param.u64`, `ld.param.v2.u32`, `ld.param.v4.u16`),
    every `< 64-bit` `ld.param` slice `(param_base, byte_offset)` is tracked across register operations.
    Whenever narrow parameter slices are reassembled into the upper bits of a 64-bit value — via vector
    pack (`mov.b64 %rd, {%r_lo, %r_hi}`), `bfi.b64`, `brev.b64`, cumulative 64-bit left-shift / scaling
    reaching `>= 16` bits (`shl.b64`, `mul`, repeated self-`add.u64`), or shifting an upper sub-quadword
    slice (`byte_offset % 8 != 0`, e.g. `[p_in+4]`) in 64-bit arithmetic — pointer taint is restored and
    anchored back to `param:<param_base>` (`PR #156` P0-1).
    """
    tainted: set[str] = set()
    narrow_slices: dict[str, set[tuple[str, int | None]]] = {}
    shift64_bound: dict[str, int] = {}
    restored_roots: dict[str, set[str]] = {}

    stmt_defined: list[tuple[str, ...]] = [_stmt_defined_regs(st) for st in stmts]
    stmt_sources: list[tuple[bool, tuple[str, ...]]] = []
    for st, dsts in zip(stmts, stmt_defined, strict=True):
        if not dsts:
            stmt_sources.append((False, ()))
            continue
        op = st.opcode
        if op.startswith("clusterlaunchcontrol.query_cancel."):
            pred_toks = _extract_ident_tokens(st.predicate) if st.predicate is not None else ()
            stmt_sources.append((False, pred_toks))
            continue
        if _is_narrow_scalar_param_load(op):
            pred_toks = _extract_ident_tokens(st.predicate) if st.predicate is not None else ()
            br_first = _extract_first_bracket_operand(st.operands)
            resolved_slice = _resolve_param_bracket_slice(
                br_first,
                defs_all,
                kernel_params,
            )
            if resolved_slice is not None:
                p_base, base_off = resolved_slice
                _, elem_bits = _ld_param_layout(op)
                elem_bytes = max(1, elem_bits // 8)
                for j, d in enumerate(dsts):
                    narrow_slices.setdefault(d, set()).add((p_base, base_off + j * elem_bytes))
                stmt_sources.append((False, pred_toks))
            else:
                dyn_p_base = _resolve_param_base_from_expr(br_first, defs_all, kernel_params)
                if dyn_p_base is not None:
                    for d in dsts:
                        narrow_slices.setdefault(d, set()).add((dyn_p_base, None))
                    stmt_sources.append((False, pred_toks))
                else:
                    stmt_sources.append((True, pred_toks))
            continue
        if not op.startswith(_PURE_VALUE_ARITH_PREFIXES):
            stmt_sources.append((True, ()))
            continue
        dep_toks: list[str] = []
        if st.predicate is not None:
            dep_toks.extend(_extract_ident_tokens(st.predicate))
        src_ops = st.operands if op.startswith("elect.sync") else st.operands[1:]
        if not op.startswith("elect.sync"):
            for opnd in src_ops:
                s = opnd.strip()
                if _INT_LIT_RE.match(s) or _FLOAT_HEX_LIT_RE.match(s) or _FLOAT_DEC_LIT_RE.match(s):
                    continue
                toks = _extract_ident_tokens(s)
                if not toks:
                    stmt_sources.append((True, ()))
                    break
                dep_toks.extend(toks)
            else:
                seed_taint = any(
                    t in kernel_params
                    or (t not in defs_all and not t.startswith(_SPECIAL_INDEX_REG_PREFIXES))
                    for t in dep_toks
                )
                stmt_sources.append((seed_taint, tuple(dep_toks)))
                continue
        else:
            stmt_sources.append((False, tuple(dep_toks)))

    changed = True
    while changed:
        changed = False
        for st, dsts, (seed_taint, dep_toks) in zip(
            stmts, stmt_defined, stmt_sources, strict=True
        ):
            if not dsts:
                continue
            op = st.opcode

            in_slices: set[tuple[str, int | None]] = set()
            for t in dep_toks:
                t_sl = narrow_slices.get(t)
                if t_sl:
                    in_slices.update(t_sl)
            if in_slices:
                for d in dsts:
                    cur_sl = narrow_slices.setdefault(d, set())
                    before_n = len(cur_sl)
                    cur_sl.update(in_slices)
                    if len(cur_sl) != before_n:
                        changed = True

            reassembled_from_narrow = False
            if in_slices:
                is_64_or_wide = (
                    "64" in op or ".wide." in op or ".hi." in op
                )
                if op.startswith("mov.") and "64" in op and len(st.operands) >= 2 and "{" in st.operands[1]:
                    reassembled_from_narrow = True
                elif op.startswith(("bfi.", "brev.")) and "64" in op:
                    reassembled_from_narrow = True
                elif is_64_or_wide:
                    in_shift = max(
                        (shift64_bound.get(t, 0) for t in dep_toks if narrow_slices.get(t)),
                        default=0,
                    )
                    next_shift = in_shift
                    has_upper_subqword = any(off is None or (off % 8) != 0 for _, off in in_slices)
                    if op.startswith(("shl.", "shf.l")) and len(st.operands) >= 3:
                        sh_c = _const_int_value_of_operand(st.operands[2], defs_all, set())
                        if sh_c is None or sh_c < 0:
                            next_shift = 64
                        else:
                            next_shift = min(64, in_shift + sh_c)
                            if has_upper_subqword and sh_c >= 8:
                                reassembled_from_narrow = True
                    elif op.startswith(("mul.", "mad.")) and len(st.operands) >= 3:
                        m1, m2 = st.operands[1], st.operands[2]
                        m1_toks = _extract_ident_tokens(m1)
                        m2_toks = _extract_ident_tokens(m2)
                        m1_tainted = any(t in tainted for t in m1_toks)
                        m2_tainted = any(t in tainted for t in m2_toks)
                        if not (m1_tainted or m2_tainted):
                            m1_narrow = any(narrow_slices.get(t) for t in m1_toks)
                            m2_narrow = any(narrow_slices.get(t) for t in m2_toks)
                            c1 = _const_int_value_of_operand(m1, defs_all, set())
                            c2 = _const_int_value_of_operand(m2, defs_all, set())
                            for is_n, other_c in ((m1_narrow, c2), (m2_narrow, c1)):
                                if is_n and other_c is not None and abs(other_c) > 0:
                                    gain_bits = abs(other_c).bit_length() - 1
                                    next_shift = min(64, max(next_shift, in_shift + gain_bits))
                                    if has_upper_subqword and gain_bits >= 8:
                                        reassembled_from_narrow = True
                        if op.startswith("mad.") and len(st.operands) >= 4:
                            add_toks = _extract_ident_tokens(st.operands[3])
                            if any(narrow_slices.get(t) for t in add_toks):
                                next_shift = min(64, next_shift + 1)
                    elif op.startswith(("add.", "sub.")) and len(st.operands) >= 3:
                        a_has = any(narrow_slices.get(t) for t in _extract_ident_tokens(st.operands[1]))
                        b_has = any(narrow_slices.get(t) for t in _extract_ident_tokens(st.operands[2]))
                        if a_has and b_has:
                            next_shift = min(64, in_shift + 1)

                    for d in dsts:
                        if next_shift > shift64_bound.get(d, 0):
                            shift64_bound[d] = next_shift
                            changed = True
                    if next_shift >= 16:
                        reassembled_from_narrow = True

            if reassembled_from_narrow:
                rec_roots = {_format_param_qword_root(p, off) for p, off in in_slices}
                for d in dsts:
                    cur_rr = restored_roots.setdefault(d, set())
                    if not rec_roots.issubset(cur_rr):
                        cur_rr.update(rec_roots)
                        changed = True

            if seed_taint or reassembled_from_narrow or any(t in tainted for t in dep_toks):
                for d in dsts:
                    if d not in tainted:
                        tainted.add(d)
                        changed = True

    return (
        frozenset(tainted),
        {k: frozenset(v) for k, v in restored_roots.items()},
        {k: frozenset(v) for k, v in narrow_slices.items()},
    )


def _trace_global_pointer_roots(
    reg: str,
    *,
    kernel_params: frozenset[str],
    defs_all: dict[str, list[_PtxStmt]],
    tainted_regs: frozenset[str],
    restored_roots: dict[str, frozenset[str]],
    narrow_slices: dict[str, frozenset[tuple[str, int | None]]],
    visited: set[str],
) -> set[str]:
    """Trace all possible `.param`, module-symbol, or unanchored base-pointer roots of `reg`."""
    if reg in visited:
        return set()
    visited.add(reg)
    if reg in kernel_params:
        return {f"param:{reg}"}
    defs = defs_all.get(reg)
    if not defs:
        return {f"unanchored:{reg}"}

    roots: set[str] = set(restored_roots.get(reg, ()))
    for st in defs:
        op = st.opcode
        if op.startswith("ld.param."):
            br = _extract_first_bracket_operand(st.operands)
            resolved = _resolve_param_bracket_slice(br, defs_all, kernel_params)
            if resolved is not None:
                p_base, byte_off = resolved
                lanes, bits = _ld_param_layout(op)
                if lanes > 1:
                    dsts = _stmt_defined_regs(st)
                    if len(dsts) != lanes or dsts.count(reg) != 1:
                        roots.add(f"param_dynamic:{p_base}")
                        continue
                    byte_off += dsts.index(reg) * (bits // 8)
                if byte_off == 0:
                    roots.add(f"param:{p_base}")
                elif byte_off > 0:
                    roots.add(f"param:{p_base}+{byte_off}")
                else:
                    roots.add(f"param:{p_base}{byte_off}")
                continue
            dyn_base = _resolve_param_base_from_expr(br, defs_all, kernel_params)
            if dyn_base is not None:
                roots.add(f"param_dynamic:{dyn_base}")
                continue
            if br is not None:
                m_br = _BRACKET_EXPR_RE.search(br)
                if m_br is not None:
                    raw_param_expr = re.sub(r"\s+", "", m_br.group(1).strip())
                    if raw_param_expr in kernel_params or not _is_register_ident(raw_param_expr):
                        roots.add(f"param:{raw_param_expr}")
                        continue
            roots.add(f"unanchored:{reg}")
            continue

        if op.startswith("cvta.param.") and len(st.operands) >= 2:
            src_raw = st.operands[1].strip().strip("[]").strip()
            p_base = re.split(r"[+\-,]", src_raw, maxsplit=1)[0].strip()
            if p_base in kernel_params or p_base not in defs_all:
                roots.add(f"param:{p_base}")
            else:
                roots.update(
                    _trace_global_pointer_roots(
                        p_base,
                        kernel_params=kernel_params,
                        defs_all=defs_all,
                        tainted_regs=tainted_regs,
                        restored_roots=restored_roots,
                        narrow_slices=narrow_slices,
                        visited=visited,
                    )
                )
            continue

        if op.startswith(("cvta.shared.", "cvta.local.")):
            roots.add("non_global_space")
            continue

        if op.startswith("ld."):
            roots.add(f"indirect_load:{op}")
            continue

        # Value-selection / mux instructions (`selp`, `slct`, `min`, `max`): EVERY candidate value arm
        # can become the output pointer at runtime (not an additive integer offset!) and must be audited:
        if op.startswith(("selp.", "slct.", "min.", "max.")) and len(st.operands) >= 3:
            for opnd in (st.operands[1], st.operands[2]):
                s = opnd.strip()
                if _INT_LIT_RE.match(s):
                    roots.add(f"const_addr:{s}")
                    continue
                sub_toks = _extract_ident_tokens(s)
                if not sub_toks:
                    roots.add(f"unanchored:{s}")
                    continue
                for tok in sub_toks:
                    if tok in kernel_params:
                        roots.add(f"param:{tok}")
                    elif tok in tainted_regs and tok in defs_all:
                        roots.update(
                            _trace_global_pointer_roots(
                                tok,
                                kernel_params=kernel_params,
                                defs_all=defs_all,
                                tainted_regs=tainted_regs,
                                restored_roots=restored_roots,
                                narrow_slices=narrow_slices,
                                visited=visited,
                            )
                        )
                    elif tok in narrow_slices and narrow_slices[tok]:
                        for p_base, b_off in narrow_slices[tok]:
                            roots.add(_format_param_qword_root(p_base, b_off))
                        roots.add(f"unanchored_narrow_mux:{tok}")
                    elif tok not in defs_all and not tok.startswith(_SPECIAL_INDEX_REG_PREFIXES):
                        roots.add(f"symbol:{tok}")
                    else:
                        roots.add(f"unanchored:{tok}")
            continue

        if (
            op.startswith(
                (
                    "mov.",
                    "cvta.to.global.",
                    "cvta.global.",
                    "cvt.",
                    "add.",
                    "sub.",
                    "mul.",
                    "mad.",
                    "shl.",
                    "shr.",
                    "shf.",
                    "and.",
                    "or.",
                    "xor.",
                    "not.",
                    "neg.",
                    "bfi.",
                    "bfe.",
                    "brev.",
                    "prmt.",
                )
            )
            and len(st.operands) >= 2
        ):
            if op.startswith("mov.") and "64" in op and "{" in st.operands[1] and reg in restored_roots:
                roots.update(restored_roots[reg])
                continue
            src_operands = st.operands[1:]
            if op.startswith("sub.") and len(st.operands) >= 3:
                rhs_s = st.operands[2].strip()
                if not _INT_LIT_RE.match(rhs_s):
                    rhs_toks = _extract_ident_tokens(rhs_s)
                    if any(
                        t in tainted_regs
                        or t in kernel_params
                        or (t not in defs_all and not t.startswith(_SPECIAL_INDEX_REG_PREFIXES))
                        for t in rhs_toks
                    ):
                        roots.add("non_affine_ptr_sub")
            if op.startswith(("mul.", "and.")) and len(st.operands) >= 3:
                if any(_parse_int_lit(o) == 0 for o in st.operands[1:3]):
                    roots.add("const_addr:0")

            traced_any = bool(restored_roots.get(reg))
            saw_const_lit = False
            for opnd in src_operands:
                s = opnd.strip()
                if _INT_LIT_RE.match(s):
                    saw_const_lit = True
                    continue
                sub_toks = _extract_ident_tokens(s)
                for tok in sub_toks:
                    is_pointer_free = (
                        tok not in tainted_regs
                        and tok not in kernel_params
                        and (tok in defs_all or tok.startswith(_SPECIAL_INDEX_REG_PREFIXES))
                    )
                    if is_pointer_free:
                        continue
                    traced_any = True
                    if tok in kernel_params:
                        roots.add(f"param:{tok}")
                    elif tok in defs_all:
                        roots.update(
                            _trace_global_pointer_roots(
                                tok,
                                kernel_params=kernel_params,
                                defs_all=defs_all,
                                tainted_regs=tainted_regs,
                                restored_roots=restored_roots,
                                narrow_slices=narrow_slices,
                                visited=visited,
                            )
                        )
                    else:
                        roots.add(f"symbol:{tok}")
            if not traced_any:
                if saw_const_lit and op.startswith(("mov.", "cvta.to.global.", "cvta.global.")):
                    roots.add(f"const_addr:{src_operands[0].strip()}")
                else:
                    roots.add(f"unanchored:{reg}")
            continue

        roots.add(f"unanchored_op:{op}")
    return roots


def _audit_kernel_write_confinement_and_non_vacuity(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    succs: tuple[tuple[int, ...], ...],
    allowed_output_params: frozenset[str] | None,
) -> tuple[list[PtxSafetyFinding], tuple[str, ...]]:
    """Audit `[Evolith-PTX-13]` global write-set confinement (`confined`) & `[Evolith-PTX-14]` non-vacuity."""
    findings: list[PtxSafetyFinding] = []
    stmts = kernel.stmts
    n = len(stmts)
    if n == 0:
        return findings, ()

    # 1. `[Evolith-PTX-14]` Non-vacuity (`Realizable`): at least one normal kernel exit reachable from stmt 0:
    normal_exits: set[int] = set()
    for i, st in enumerate(stmts):
        op = st.opcode
        if op.startswith(("ret", "exit")):
            normal_exits.add(i)
        elif op.startswith("bra") and st.operands:
            t_idx = _resolve_label_for_stmt(kernel, st, st.operands[-1].strip())
            if t_idx is not None and t_idx >= n:
                normal_exits.add(i)
            elif i == n - 1 and st.predicate is not None:
                normal_exits.add(i)
        elif i == n - 1 and not op.startswith("trap"):
            normal_exits.add(i)

    visited_cfg: set[int] = {0}
    q: deque[int] = deque([0])
    reached_normal_exit = False
    while q:
        cur = q.popleft()
        if cur in normal_exits:
            reached_normal_exit = True
            break
        for nxt in succs[cur]:
            if nxt not in visited_cfg:
                visited_cfg.add(nxt)
                q.append(nxt)

    if not reached_normal_exit:
        findings.append(
            PtxSafetyFinding(
                rule_id="Evolith-PTX-14",
                hazard_kind=PtxHazardKind.VACUOUS_NO_REACHABLE_KERNEL_EXIT,
                kernel_name=kernel.name,
                lineno=stmts[0].lineno,
                instruction=stmts[0].raw,
                witness=f"entry `{kernel.name}` has 0 reachable `ret`/`exit` nodes across {len(visited_cfg)} reachable statements",
                message=(
                    f"[Evolith-PTX-14] `{kernel.name}`:{stmts[0].lineno}: kernel has no reachable normal `ret`/`exit` path from entry "
                    "| unconditional infinite loops or `trap`-only paths satisfy universal output claims vacuously while hanging or faulting on GPU (Lachesis Realizable) "
                    "| Fix: ensure every valid launch has a terminating CFG path reaching `ret;` or `exit;`."
                ),
            )
        )

    # 2. `[Evolith-PTX-13]` Static global write-set confinement (`confined`):
    if allowed_output_params is not None:
        for st in stmts:
            if st.opcode.startswith("call"):
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-13",
                        hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"un-inlined device call `{st.raw}` cannot be certified write-confined "
                            f"to {sorted(allowed_output_params)}"
                        ),
                        message=(
                            f"[Evolith-PTX-13] `{kernel.name}`:{st.lineno}: un-inlined device function call `{st.raw}` "
                            f"under active `allowed_output_params={sorted(allowed_output_params)}` "
                            "| device callees may write arbitrary `.global` addresses outside the `.entry` write-set analysis "
                            "| Fix: inline device helper functions (`__forceinline__`) before PTX write-set confinement audit."
                        ),
                    )
                )

    kernel_param_set = frozenset(kernel.params)
    tainted_regs, restored_roots, narrow_slices = _compute_pointer_tainted_regs(
        stmts, defs_all, kernel_param_set
    )
    all_kernel_roots: set[str] = set()
    for st in stmts:
        op = st.opcode
        is_explicit_non_global = any(
            sp in op for sp in (".shared", ".local", ".param", "st.bulk", "st.async")
        )
        is_global_or_generic_store = (
            (op.startswith(("st.", "red.", "atom.")) and not is_explicit_non_global)
            or (
                op.startswith(("cp.async.bulk", "cp.reduce.async.bulk"))
                and ".global.shared" in op
            )
        )
        if not is_global_or_generic_store:
            continue
        dst_br = _extract_first_bracket_operand(st.operands)
        if dst_br is None:
            continue
        m_br = _BRACKET_EXPR_RE.search(dst_br)
        if m_br is None:
            continue
        base_part = m_br.group(1).split("{", 1)[0].strip()
        addr_tokens = _extract_ident_tokens(base_part)
        if not addr_tokens:
            stmt_roots = {f"const_addr:{base_part}"}
        else:
            stmt_roots = set()
            for tok in addr_tokens:
                is_pointer_free = (
                    len(addr_tokens) > 1
                    and tok not in tainted_regs
                    and tok not in kernel_param_set
                    and (tok in defs_all or tok.startswith(_SPECIAL_INDEX_REG_PREFIXES))
                )
                if is_pointer_free:
                    continue
                if tok in kernel_param_set:
                    stmt_roots.add(f"param:{tok}")
                elif tok in defs_all:
                    traced = _trace_global_pointer_roots(
                        tok,
                        kernel_params=kernel_param_set,
                        defs_all=defs_all,
                        tainted_regs=tainted_regs,
                        restored_roots=restored_roots,
                        narrow_slices=narrow_slices,
                        visited=set(),
                    )
                    stmt_roots.update(traced or {f"unanchored:{tok}"})
                else:
                    stmt_roots.add(f"symbol:{tok}")
            if not stmt_roots:
                stmt_roots = {f"unanchored:{addr_tokens[0]}"}

        stmt_roots.discard("non_global_space")
        if not stmt_roots:
            continue

        all_kernel_roots.update(stmt_roots)
        if allowed_output_params is not None:
            parsed_allowed = {
                canonicalize_output_param_grant(p) for p in allowed_output_params
            }
            illegal_roots: list[str] = []
            for r_tag in sorted(stmt_roots):
                if r_tag.startswith("param_dynamic:"):
                    if (r_tag.split(":", 1)[1], None) not in parsed_allowed:
                        illegal_roots.append(r_tag)
                elif r_tag.startswith("param:"):
                    p_expr = r_tag.split(":", 1)[1]
                    r_base, r_off = canonicalize_output_param_grant(p_expr)
                    actual_off = 0 if r_off is None else r_off
                    if (
                        (r_base, None) not in parsed_allowed
                        and (r_base, actual_off) not in parsed_allowed
                    ):
                        illegal_roots.append(r_tag)
                else:
                    illegal_roots.append(r_tag)
            if illegal_roots:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-13",
                        hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"`.global` write `{st.raw}` targets root(s) {illegal_roots} "
                            f"outside declared output params {sorted(allowed_output_params)}"
                        ),
                        message=(
                            f"[Evolith-PTX-13] `{kernel.name}`:{st.lineno}: global write `{st.raw}` "
                            f"may target {illegal_roots}, outside declared output parameters {sorted(allowed_output_params)} "
                            "| mutating read-only input tensors, module globals, or unanchored pointers violates write-set confinement (Lachesis `confined` / AGENTS.md) "
                            "| Fix: confine all `.global` stores, reductions, atomics, and TMA bulk stores strictly to declared output buffers."
                        ),
                    )
                )

    return findings, tuple(sorted(all_kernel_roots))


def _audit_kernel_sync_discipline(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    check_before_thread_sync_fence: bool,
    fail_closed_unmodeled: bool,
    require_explicit_fp_rounding: bool,
    allowed_output_params: frozenset[str] | None = None,
) -> tuple[list[PtxSafetyFinding], list[str], int, int, int, tuple[str, ...]]:
    findings: list[PtxSafetyFinding] = []
    unmodeled: list[str] = []
    unmarked_fp_count = 0
    const_folded_approx_count = 0
    nondet_fp_atomic_count = 0
    stmts = kernel.stmts
    if not stmts:
        findings.append(
            PtxSafetyFinding(
                rule_id="Evolith-PTX-14",
                hazard_kind=PtxHazardKind.VACUOUS_NO_REACHABLE_KERNEL_EXIT,
                kernel_name=kernel.name,
                lineno=kernel.start_line,
                instruction=f".entry {kernel.name}",
                witness=f"entry `{kernel.name}` contains 0 executable statements (missing `ret;`/`exit;`)",
                message=(
                    f"[Evolith-PTX-14] `{kernel.name}`:{kernel.start_line}: empty `.entry` kernel body contains zero instructions "
                    "| stub or empty `.entry` declarations have no terminating `ret`/`exit` instruction and satisfy safety claims vacuously "
                    "| Fix: supply complete compiled kernel PTX ending with `ret;` or `exit;`."
                ),
            )
        )
        return findings, unmodeled, 0, 0, 0, ()

    succs = _build_kernel_cfg(kernel, defs_all)
    branch_leader_guards = _compute_branch_leader_guards(kernel, defs_all)
    all_lane_wait_edges, any_lane_wait_edges = _compute_confirmed_mbar_wait_edges(
        kernel,
        defs_all=defs_all,
        branch_leader_guards=branch_leader_guards,
    )

    # 1. Single-lane leader guard verification for `mbarrier.init` (FA-4 #3197):
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("mbarrier.init"):
            inline_orig = _inline_leader_guard_origin(st.predicate, defs_all)
            branch_orig = branch_leader_guards.get(idx)
            if inline_orig is None and branch_orig is None:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-02",
                        hazard_kind=PtxHazardKind.UNPREDICATED_MBARRIER_INIT,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"non-leader-guarded `{st.raw}` in `{kernel.name}` line {st.lineno}"
                        ),
                        message=(
                            f"[Evolith-PTX-02] `{kernel.name}`:{st.lineno}: `{st.raw}` is not guarded by a single-lane leader predicate "
                            "| initializing a shared `mbarrier` across multiple lanes (including inverted `elect.sync` branches or non-leader predicates) causes hardware UB (FA-4 #3197) "
                            "| Fix: guard `mbarrier.init` with positive `@%p_elect` (`elect.sync %r|%p_elect, -1`) or `@!%p_elect bra L_SKIP`."
                        ),
                    )
                )

    # 2. Backward loops: `elect.sync` + `mbarrier` missing warp/wait convergence (FA-3 deadlock):
    reported_elect_lines: set[int] = set()
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("bra") and st.operands:
            target_lbl = st.operands[-1].strip()
            target_idx = _resolve_label_for_stmt(kernel, st, target_lbl)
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
                        )
                    )
                    for s in loop_slice
                ) or any(target_idx <= u <= idx for u, _ in all_lane_wait_edges)
                if (
                    elect_stmt is not None
                    and has_mbar_op
                    and not has_warp_or_cta_sync
                    and elect_stmt.lineno not in reported_elect_lines
                ):
                    reported_elect_lines.add(elect_stmt.lineno)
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

    # 3. Whole-kernel CFG `may-reach` fixpoint audit (`st.bulk`, `cp.async`, `wait_group.read`, `tcgen05`, `PDL`):
    findings.extend(
        _audit_cfg_may_reach_sync_and_pdl(
            kernel,
            check_before_thread_sync_fence=check_before_thread_sync_fence,
            confirmed_wait_edges=any_lane_wait_edges,
            succs=succs,
        )
    )

    # 4. `[Evolith-PTX-04]` Single-lane `elect.sync` leader verification for TMA bulk tensor stores (`E3-lane0st`, `T846`, `T1385`):
    for idx, st in enumerate(stmts):
        if st.opcode.startswith("cp.async.bulk.tensor.") and ".global.shared" in st.opcode:
            inline_orig = _inline_leader_guard_origin(st.predicate, defs_all)
            branch_orig = branch_leader_guards.get(idx)
            eff_orig = inline_orig if inline_orig is not None else branch_orig
            if eff_orig is None:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-04",
                        hazard_kind=PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"non-leader-guarded 32-lane TMA tensor store `{st.raw}` at line {st.lineno}"
                        ),
                        message=(
                            f"[Evolith-PTX-04] `{kernel.name}`:{st.lineno}: `{st.raw}` is not guarded by a single-lane leader predicate "
                            "| issuing a uniform 4D/ND TMA tensor store across multiple warp lanes (including inverted `elect.sync` branches) causes an unordered weak write-write race (Lachesis E3-lane0st / T846) "
                            "| Fix: elect a single leader via `elect.sync _|%p, -1; @%p cp.async.bulk.tensor...` (avoid `%laneid == 0`, which triggers `ptxas` vote/elect peel loops, T1385)."
                        ),
                    )
                )
            elif eff_orig == "laneid":
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-04",
                        hazard_kind=PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"`{st.opcode}` guarded by `%laneid`-derived predicate at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-04] `{kernel.name}`:{st.lineno}: TMA store `{st.opcode}` predicated on `%laneid` "
                            "| `%laneid` predicates make `ptxas` wrap uniform-datapath TMA issues in a peeled vote/elect loop (Lachesis T1385) "
                            "| Fix: replace `%laneid == 0` guard with `elect.sync _|%p, -1; @%p cp.async.bulk.tensor...`."
                        ),
                    )
                )

    # 5. `[Evolith-PTX-06]` Divergent `bra.uni`/`ret.uni` (`T1286`) & unpredicated CLC `get_first_ctaid` (`E4-clcpred`):
    for st in stmts:
        if st.opcode in {"bra.uni", "brx.idx.uni", "ret.uni"} and st.predicate is not None:
            _neg, pred_reg = _parse_predicate_token(st.predicate)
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

    # 6. `[Evolith-PTX-08]` Dynamic warpgroup `setmaxnreg` directive & CTA register-pool deadlock (`T1353`, `T169`):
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

    # 7. `[Evolith-PTX-09..10..12]` Unmodeled construct refusal & bitwise batch-invariance auditing:
    _fp_atomic_types = (".f16", ".f16x2", ".bf16", ".bf16x2", ".f32", ".f32x2", ".f64")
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

        if ".approx" in op and len(st.operands) >= 2 and all(
            _is_compile_time_const_operand(src, defs_all, set()) for src in st.operands[1:]
        ):
            const_folded_approx_count += 1
            if require_explicit_fp_rounding:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-12",
                        hazard_kind=PtxHazardKind.BATCH_INVARIANCE_APPROX_FOLD_OR_FP_ATOMIC,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=(
                            f"compile-time constant operand(s) `{st.operands[1:]}` fed to `{op}` at line {st.lineno}"
                        ),
                        message=(
                            f"[Evolith-PTX-12] `{kernel.name}`:{st.lineno}: approximate transcendental `{st.raw}` "
                            "consumes compile-time constant operand(s) "
                            "| `ptxas` constant-folds `ex2.approx`/`rcp.approx`/`lg2.approx` to IEEE nearest-even while runtime `MUFU` returns 1 ULP lower on 72-75/128 inputs, breaking batch invariance across peeled vs dynamic paths (Lachesis T909 / T1363) "
                            "| Fix: precompute the constant on host/exact arithmetic or keep operand binding uniform across dynamic and peeled tiles."
                        ),
                    )
                )

        if (
            op.startswith(("atom.", "red."))
            and ".global" in op
            and any(ft in op for ft in _fp_atomic_types)
        ):
            nondet_fp_atomic_count += 1
            if require_explicit_fp_rounding:
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-12",
                        hazard_kind=PtxHazardKind.BATCH_INVARIANCE_APPROX_FOLD_OR_FP_ATOMIC,
                        kernel_name=kernel.name,
                        lineno=st.lineno,
                        instruction=st.raw,
                        witness=f"non-deterministic cross-CTA global FP atomic `{st.raw}` at line {st.lineno}",
                        message=(
                            f"[Evolith-PTX-12] `{kernel.name}`:{st.lineno}: global floating-point atomic `{st.raw}` "
                            "accumulates across CTAs in schedule-dependent order "
                            "| split-K / `tl.atomic_add` global FP reductions reorder non-associative floating-point additions across batch sizes and SM waves, causing floating-point drift "
                            "| Fix: use deterministic two-stage workspace reduction (fixed CTA partial-sum buffer + deterministic tree merge, e.g. SealKV) when batch invariance is required."
                        ),
                    )
                )

    # 8. `[Evolith-PTX-11]` Cyclic TMA ring `FULL` re-acquire (`E-reacquire`) & piecewise `expect_tx` (`D-TXP`):
    findings.extend(
        _audit_tma_ring_reacquire_and_piecewise_tx(
            kernel,
            defs_all=defs_all,
            succs=succs,
            branch_leader_guards=branch_leader_guards,
            all_lane_wait_edges=all_lane_wait_edges,
            any_lane_wait_edges=any_lane_wait_edges,
        )
    )

    # 9. `[Evolith-PTX-13..14]` Static global write-set confinement (`confined`) & non-vacuity (`Realizable`):
    conf_findings, write_roots = _audit_kernel_write_confinement_and_non_vacuity(
        kernel,
        defs_all=defs_all,
        succs=succs,
        allowed_output_params=allowed_output_params,
    )
    findings.extend(conf_findings)

    return (
        findings,
        unmodeled,
        unmarked_fp_count,
        const_folded_approx_count,
        nondet_fp_atomic_count,
        write_roots,
    )


def audit_ptx_safety(
    ptx_source: str,
    *,
    use_z3: bool = True,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
    check_before_thread_sync_fence: bool = True,
    fail_closed_unmodeled: bool = False,
    require_explicit_fp_rounding: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> PtxSafetyReport:
    """Audit compiled NVIDIA PTX assembly for 64-bit offset overflows & Lachesis CFG sync hazards.

    Address-window calibration regimes (`[Evolith-PTX-01]`):
      - Default unbounded host launch (`max_row_bound=4_194_304`, `max_stride_bound=1_048_576`,
        up to `2^42` elements): flags 32-bit `mul.lo.{s32,u32}` global-offset calculations that can
        wrap past `2^31` / `2^32` elements unless bounded by host launch preconditions (`9/13`
        proved Lachesis kernels pass without host bounds, including `sealkv-reduce`; `4/13` —
        `fa4-1cta`, `fa4-clc-causal`, `fi-routing-dsv3`, `te-fused-adam` — require `Pre` bounds).
      - Host `Pre`-bounded launch (e.g. Lachesis `Pre` `max_row_bound=4096`, `max_stride_bound=4096`):
        certifies `13/13` proved Lachesis kernels overflow-free with base-parameter grants. Dynamic
        descriptor indexing in `te-fused-adam` requires a whole-parameter grant. Enforces CFG sync, TMA `E-reacquire` /
        `D-TXP` (`152/152` incremental twin detections), and write-confinement rules.
    """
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

    allowed_out_set: frozenset[str] | None = (
        frozenset(
            format_canonical_output_param_grant(str(p))
            for p in allowed_output_params
            if str(p).strip()
        )
        if allowed_output_params is not None
        else None
    )
    allowed_out_base_set: frozenset[str] = (
        frozenset(
            base
            for p in allowed_out_set
            if (base := canonicalize_output_param_grant(p)[0])
        )
        if allowed_out_set
        else frozenset()
    )

    all_findings: list[PtxSafetyFinding] = []
    all_unmodeled: list[str] = []
    total_unmarked_fp = 0
    total_const_approx = 0
    total_nondet_fp_atomic = 0
    write_roots_by_kernel: dict[str, tuple[str, ...]] = {}
    any_z3_used = False

    if not kernels:
        if fail_closed_unmodeled:
            all_unmodeled.append("module:zero_entry_kernels")
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-09",
                    hazard_kind=PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
                    kernel_name="<module>",
                    lineno=1,
                    instruction="<no .entry kernel>",
                    witness="PTX module decoded 0 `.entry` kernels under `fail_closed_unmodeled=True`",
                    message=(
                        "[Evolith-PTX-09] `<module>`:1: PTX text contains zero `.entry` kernels "
                        "| empty, device-function-only, or truncated PTX cannot be certified SAFE under `fail_closed_unmodeled` "
                        "| Fix: pass complete compiled `.ptx` containing at least one `.entry` kernel."
                    ),
                )
            )
        if allowed_out_set is not None:
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-13",
                    hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                    kernel_name="<module>",
                    lineno=1,
                    instruction="<no .entry kernel>",
                    witness=(
                        f"PTX module contains 0 `.entry` kernels while `allowed_output_params={sorted(allowed_out_set)}` is active"
                    ),
                    message=(
                        f"[Evolith-PTX-13] `<module>`:1: PTX text contains zero `.entry` kernel entrypoints "
                        f"under active `allowed_output_params={sorted(allowed_out_set)}` write-confinement contract "
                        "| comment-only (`// no kernel`), header-only, or `.func`-only PTX cannot attest write-set confinement (`AGENTS.md`) "
                        "| Fix: supply compiled `.ptx` containing the target `.entry` kernel(s)."
                    ),
                )
            )
    elif allowed_out_set and not any(bool(allowed_out_base_set & set(k.params)) for k in kernels):
        all_findings.append(
            PtxSafetyFinding(
                rule_id="Evolith-PTX-13",
                hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                kernel_name=kernels[0].name,
                lineno=kernels[0].start_line,
                instruction=f".entry {kernels[0].name}",
                witness=(
                    f"audited `.entry` signature(s) {[list(k.params) for k in kernels]} declare none of "
                    f"trusted `allowed_output_params={sorted(allowed_out_set)}`"
                ),
                message=(
                    f"[Evolith-PTX-13] `{kernels[0].name}`:{kernels[0].start_line}: PTX `.entry` parameter list(s) "
                    f"declare none of trusted `allowed_output_params={sorted(allowed_out_set)}` "
                    "| decoy or unrelated no-op `.entry` stubs cannot satisfy the target kernel's write-confinement contract "
                    "| Fix: attach compiled `.ptx` for the actual kernel declaring the trusted output parameter(s)."
                ),
            )
        )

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
        (
            sync_findings,
            k_unmodeled,
            k_unmarked_fp,
            k_const_approx,
            k_nondet_atomic,
            k_write_roots,
        ) = _audit_kernel_sync_discipline(
            k,
            defs_all=defs_all,
            check_before_thread_sync_fence=check_before_thread_sync_fence,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
            allowed_output_params=allowed_out_set,
        )
        all_findings.extend(sync_findings)
        all_unmodeled.extend(k_unmodeled)
        total_unmarked_fp += k_unmarked_fp
        total_const_approx += k_const_approx
        total_nondet_fp_atomic += k_nondet_atomic
        write_roots_by_kernel[k.name] = k_write_roots

    return PtxSafetyReport(
        passed=(len(all_findings) == 0),
        target_arch=target_arch,
        ptx_version=ptx_ver,
        address_size=addr_size,
        kernels_audited=tuple(k.name for k in kernels),
        z3_used=any_z3_used,
        unmodeled_constructs=tuple(all_unmodeled),
        unmarked_fp_rounding_sites=total_unmarked_fp,
        constant_folded_approx_sites=total_const_approx,
        nondeterministic_fp_atomic_sites=total_nondet_fp_atomic,
        global_write_roots=write_roots_by_kernel,
        findings=tuple(all_findings),
    )

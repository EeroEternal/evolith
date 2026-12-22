"""PTX ISA parser, IR structures, report models, and module ABI signature inspector."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from evolith.formal.smt import strip_cpp_comments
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
    CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL = "clc_async_response_or_weak_mbarrier_inval"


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


class PtxModuleSignature(BaseModel):
    """Canonical structural & numerical signature of a compiled PTX module (`[Evolith-Drift-04]`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_arch: str = ""
    ptx_version: str = ""
    entry_params: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    entry_aggregate_params: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    has_global_fp_atomic: bool = False
    global_fp_atomic_instructions: tuple[str, ...] = ()
    narrow_mma_accum_dtypes: tuple[str, ...] = ()
    half_only_entries: tuple[str, ...] = ()
    has_fp32_or_fp64_accum_ops: bool = False
    has_half_precision_arith_ops: bool = False


_MMA_SHAPE_DTYPE_RE = re.compile(r"\.m\d+n\d+k\d+(?:\.[a-z0-9_]+)*?\.([fb]f?16|f32|f64)\.")


_AGGREGATE_PARAM_DECL_RE = re.compile(
    r"\.param\b[^,)]*?\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\[\s*\d+\s*\]"
)


def inspect_ptx_module_signature(ptx_source: str) -> PtxModuleSignature:
    """Extract `.entry` ABI signatures, global FP atomics, and MMA/FP accumulation width cues from PTX."""
    clean = strip_cpp_comments(ptx_source)
    tm = _TARGET_RE.search(clean)
    vm = _VERSION_RE.search(clean)
    kernels = _extract_ptx_kernels(clean)
    fp_atomic_types = (".f16", ".f16x2", ".bf16", ".bf16x2", ".f32", ".f64")

    agg_by_entry: dict[str, tuple[str, ...]] = {}
    clean_lines = clean.splitlines()
    for k in kernels:
        hdr_chunks: list[str] = []
        for l_idx in range(max(0, k.start_line - 1), len(clean_lines)):
            ln = clean_lines[l_idx]
            if "{" in ln:
                hdr_chunks.append(ln.split("{", 1)[0])
                break
            hdr_chunks.append(ln)
        agg_names = tuple(
            m_agg.group(1) for m_agg in _AGGREGATE_PARAM_DECL_RE.finditer("\n".join(hdr_chunks))
        )
        if agg_names:
            agg_by_entry[k.name] = agg_names

    entry_params: dict[str, tuple[str, ...]] = {}
    fp_atomics: list[str] = []
    narrow_mma: set[str] = set()
    half_only_entries: list[str] = []
    has_wide_acc = False
    has_half_arith = False

    for k in kernels:
        entry_params[k.name] = k.params
        k_wide = False
        k_half = False
        for st in k.stmts:
            op = st.opcode
            is_fp_atom = (
                op.startswith(("atom.", "red."))
                and not any(sp in op for sp in (".shared", ".local", ".param"))
                and any(ft in op for ft in fp_atomic_types)
            ) or (
                op.startswith("cp.reduce.async.bulk")
                and ".global.shared" in op
                and any(ft in op for ft in fp_atomic_types)
            )
            if is_fp_atom:
                fp_atomics.append(f"{k.name}:{st.lineno}:{st.raw}")

            if op.startswith(("mma.sync.", "wgmma.mma_async.")):
                m_dt = _MMA_SHAPE_DTYPE_RE.search(op)
                if m_dt is not None:
                    d_tok = m_dt.group(1)
                    if d_tok == "f16":
                        narrow_mma.add("fp16")
                        k_half = True
                    elif d_tok == "bf16":
                        narrow_mma.add("bf16")
                        k_half = True
                    elif d_tok in {"f32", "f64"}:
                        k_wide = True
            elif op.startswith("tcgen05.mma"):
                if "collector::f16" in op or ".acc::f16" in op:
                    narrow_mma.add("fp16")
                    k_half = True
                else:
                    k_wide = True
            elif op.startswith(("fma.", "add.", "sub.", "mad.")):
                if ".f32" in op or ".f64" in op:
                    k_wide = True
                elif ".f16" in op or ".bf16" in op:
                    k_half = True
        has_wide_acc = has_wide_acc or k_wide
        has_half_arith = has_half_arith or k_half
        if k_half and not k_wide:
            half_only_entries.append(k.name)

    return PtxModuleSignature(
        target_arch=tm.group(1) if tm else "",
        ptx_version=vm.group(1) if vm else "",
        entry_params=entry_params,
        entry_aggregate_params=agg_by_entry,
        has_global_fp_atomic=bool(fp_atomics),
        global_fp_atomic_instructions=tuple(fp_atomics),
        narrow_mma_accum_dtypes=tuple(sorted(narrow_mma)),
        half_only_entries=tuple(half_only_entries),
        has_fp32_or_fp64_accum_ops=has_wide_acc,
        has_half_precision_arith_ops=has_half_arith,
    )

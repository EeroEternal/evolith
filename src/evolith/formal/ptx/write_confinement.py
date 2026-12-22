"""PTX `.param` output grant canonicalization, pointer taint tracing, and write confinement."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

from evolith.formal.ptx.cfg import _const_int_value_of_operand
from evolith.formal.ptx.mbarrier_tma import _extract_first_bracket_operand
from evolith.formal.ptx.parser import (
    _BRACKET_EXPR_RE,
    _FLOAT_DEC_LIT_RE,
    _FLOAT_HEX_LIT_RE,
    _INT_LIT_RE,
    _MBAR_BASE_OFFSET_RE,
    PtxHazardKind,
    PtxSafetyFinding,
    _extract_ident_tokens,
    _is_register_ident,
    _parse_int_lit,
    _PtxKernel,
    _PtxStmt,
    _resolve_label_for_stmt,
    _stmt_defined_regs,
)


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
        for st, dsts, (seed_taint, src_dep_toks) in zip(
            stmts, stmt_defined, stmt_sources, strict=True
        ):
            if not dsts:
                continue
            op = st.opcode

            in_slices: set[tuple[str, int | None]] = set()
            for t in src_dep_toks:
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
                        (shift64_bound.get(t, 0) for t in src_dep_toks if narrow_slices.get(t)),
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

            if seed_taint or reassembled_from_narrow or any(t in tainted for t in src_dep_toks):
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

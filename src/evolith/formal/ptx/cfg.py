"""PTX kernel CFG builder, predicate polarity lattice, leader guards, and may-reach state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from evolith.formal.ptx.parser import (
    _extract_ident_tokens,
    _is_register_ident,
    _parse_int_lit,
    _PtxKernel,
    _PtxStmt,
    _resolve_label_for_stmt,
)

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

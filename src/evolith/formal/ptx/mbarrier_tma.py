"""PTX mbarrier address normalization, confirmed wait edges, and TMA ring/tx audits."""

from __future__ import annotations

from collections import deque

from evolith.formal.ptx.cfg import (
    _build_kernel_cfg,
    _const_int_value_of_operand,
    _inline_leader_guard_origin,
    _parse_predicate_token,
    _PredOrigin,
)
from evolith.formal.ptx.parser import (
    _BRACKET_EXPR_RE,
    _INT_LIT_RE,
    _MBAR_BASE_OFFSET_RE,
    _REG_TOKEN_RE,
    PtxHazardKind,
    PtxSafetyFinding,
    _is_register_ident,
    _PtxKernel,
    _PtxStmt,
    _resolve_label_for_stmt,
    _stmt_defined_regs,
)


def _can_fold_mbar_reg(
    cur_base: str,
    next_base: str,
    defs_all: dict[str, list[_PtxStmt]],
    stale_folds: frozenset[tuple[str, str]],
) -> bool:
    if not _is_register_ident(next_base):
        return True
    nxt_defs = defs_all.get(next_base, ())
    if len(nxt_defs) > 1:
        return False
    if len(nxt_defs) == 1 and nxt_defs[0].predicate is not None:
        return False
    return (cur_base, next_base) not in stale_folds


def _compute_stale_single_def_folds(
    stmts: tuple[_PtxStmt, ...],
    defs_all: dict[str, list[_PtxStmt]],
    succs: tuple[tuple[int, ...], ...],
) -> frozenset[tuple[str, str]]:
    """Identify `(dst_reg, src_reg)` single-def offset pairs where `src_reg` can mutate without refreshing `dst_reg`."""
    n = len(stmts)
    if n == 0:
        return frozenset()
    stmt_idx_by_id = {id(st): i for i, st in enumerate(stmts)}
    candidate_pairs: list[tuple[str, int, str, int, int | None]] = []
    for dst_reg, defs in defs_all.items():
        if len(defs) != 1:
            continue
        st = defs[0]
        if st.predicate is not None:
            continue
        idx_dst = stmt_idx_by_id.get(id(st))
        if idx_dst is None:
            continue
        op = st.opcode
        src_reg: str | None = None
        const_reg: str | None = None
        if op.startswith(("mov.", "cvta.shared.", "cvta.to.shared.")) and len(st.operands) >= 2:
            raw_s = st.operands[1].strip()
            if _is_register_ident(raw_s):
                src_reg = raw_s
            else:
                m_sym = _MBAR_BASE_OFFSET_RE.match(raw_s)
                if m_sym is not None and _is_register_ident(m_sym.group(1)):
                    src_reg = m_sym.group(1)
        elif op.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            if _const_int_value_of_operand(b, defs_all, set()) is not None and _is_register_ident(a):
                src_reg = a
                if _is_register_ident(b):
                    const_reg = b
            elif _const_int_value_of_operand(a, defs_all, set()) is not None and _is_register_ident(b):
                src_reg = b
                if _is_register_ident(a):
                    const_reg = a
        elif op.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            if _const_int_value_of_operand(b, defs_all, set()) is not None and _is_register_ident(a):
                src_reg = a
                if _is_register_ident(b):
                    const_reg = b
        if src_reg is None or src_reg == dst_reg:
            continue
        src_defs = defs_all.get(src_reg, ())
        if len(src_defs) != 1 or src_defs[0].predicate is not None:
            continue
        idx_src = stmt_idx_by_id.get(id(src_defs[0]))
        idx_const: int | None = None
        if const_reg is not None:
            c_defs = defs_all.get(const_reg, ())
            if len(c_defs) == 1:
                idx_const = stmt_idx_by_id.get(id(c_defs[0]))
        if idx_src is not None:
            candidate_pairs.append((dst_reg, idx_dst, src_reg, idx_src, idx_const))

    if not candidate_pairs:
        return frozenset()

    tracked_regs = {dst_reg for dst_reg, _, _, _, _ in candidate_pairs} | {
        src_reg for _, _, src_reg, _, _ in candidate_pairs
    }
    uses_by_reg: dict[str, set[int]] = {r_name: set() for r_name in tracked_regs}
    for u_idx, st_u in enumerate(stmts):
        for opnd in st_u.operands:
            if "%" not in opnd:
                continue
            for tok in _REG_TOKEN_RE.findall(opnd):
                if tok in uses_by_reg:
                    uses_by_reg[tok].add(u_idx)

    # Close transitive uses backwards up to `_normalize_mbar_addr`'s 8-hop limit (`R4-1`):
    for _ in range(min(8, len(candidate_pairs))):
        changed = False
        for dst_reg, idx_dst, src_reg, _, _ in candidate_pairs:
            extra = (uses_by_reg[dst_reg] - {idx_dst}) - uses_by_reg[src_reg]
            if extra:
                uses_by_reg[src_reg].update(extra)
                changed = True
        if not changed:
            break

    stale: set[tuple[str, str]] = set()
    for dst_reg, idx_dst, src_reg, idx_src, idx_const in candidate_pairs:
        uses = uses_by_reg[dst_reg] - {idx_dst}
        if not uses:
            continue
        # If `const_reg` can be uninitialized when `idx_dst` reads it, treat `(dst_reg, src_reg)` as stale:
        if idx_const is not None and idx_const != 0:
            vis_c: set[int] = {0}
            q_c: deque[int] = deque([0])
            uninit_const = False
            while q_c:
                cc = q_c.popleft()
                if cc == idx_dst:
                    uninit_const = True
                    break
                for nc in succs[cc]:
                    if 0 <= nc < n and nc != idx_const and nc not in vis_c:
                        vis_c.add(nc)
                        q_c.append(nc)
            if uninit_const:
                stale.add((dst_reg, src_reg))
                continue
        vis: set[int] = set()
        q: deque[int] = deque()
        if idx_dst != 0:
            vis.add(0)
            q.append(0)
        for sv in succs[idx_src]:
            if 0 <= sv < n and sv != idx_dst and sv not in vis:
                vis.add(sv)
                q.append(sv)
        if idx_const is not None:
            for cv in succs[idx_const]:
                if 0 <= cv < n and cv != idx_dst and cv not in vis:
                    vis.add(cv)
                    q.append(cv)
        is_stale = False
        while q:
            cur = q.popleft()
            if cur in uses:
                is_stale = True
                break
            for nv in succs[cur]:
                if 0 <= nv < n and nv != idx_dst and nv not in vis:
                    vis.add(nv)
                    q.append(nv)
        if is_stale:
            stale.add((dst_reg, src_reg))
    return frozenset(stale)


def _normalize_mbar_addr(
    opnd: str,
    defs_all: dict[str, list[_PtxStmt]],
    stale_folds: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[str, int] | None:
    """Canonicalize a shared `mbarrier` operand `[base + const]` across non-stale single-def `add`/`sub`/`mov`."""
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
                if not _can_fold_mbar_reg(base, src, defs_all, stale_folds):
                    break
                base = src
                continue
            m_sym = _MBAR_BASE_OFFSET_RE.match(src)
            if m_sym is not None and not _INT_LIT_RE.match(m_sym.group(1)):
                cand_base = m_sym.group(1)
                if not _can_fold_mbar_reg(base, cand_base, defs_all, stale_folds):
                    break
                base = cand_base
                if m_sym.group(2) is not None and m_sym.group(3) is not None:
                    lit = int(m_sym.group(3), 0)
                    offset += lit if m_sym.group(2) == "+" else -lit
            break
        if op.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            la = _const_int_value_of_operand(a, defs_all, set())
            lb = _const_int_value_of_operand(b, defs_all, set())
            if lb is not None and _is_register_ident(a):
                if not _can_fold_mbar_reg(base, a, defs_all, stale_folds):
                    break
                base = a
                offset += lb
                continue
            if la is not None and _is_register_ident(b):
                if not _can_fold_mbar_reg(base, b, defs_all, stale_folds):
                    break
                base = b
                offset += la
                continue
            break
        if op.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st.operands) >= 3:
            a, b = st.operands[1].strip(), st.operands[2].strip()
            lb = _const_int_value_of_operand(b, defs_all, set())
            if lb is not None and _is_register_ident(a):
                if not _can_fold_mbar_reg(base, a, defs_all, stale_folds):
                    break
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


def _stmt_mutates_mbar_phase(
    st: _PtxStmt,
    target_norm: tuple[str, int],
    defs_all: dict[str, list[_PtxStmt]],
) -> bool:
    """Return True if `st` starts, resets, or invalidates an `mbarrier` phase on `target_norm`."""
    op = st.opcode
    if op.startswith(
        (
            "mbarrier.init",
            "mbarrier.inval",
            "mbarrier.arrive",
            "mbarrier.expect_tx",
            "tcgen05.commit",
        )
    ):
        br = _extract_first_bracket_operand(st.operands)
        return target_norm in _possible_normalized_shared_addrs(br, defs_all)
    if (
        (op.startswith("cp.async.bulk") and "mbarrier::complete_tx" in op)
        or op.startswith("cp.async.mbarrier.arrive")
        or op.startswith("clusterlaunchcontrol.try_cancel")
    ):
        br = _extract_last_bracket_operand(st.operands)
        return target_norm in _possible_normalized_shared_addrs(br, defs_all)
    return False


def _cfg_can_retry_mbar_wait(
    start_false_idx: int,
    wait_idx: int,
    target_norm: tuple[str, int],
    stmts: tuple[_PtxStmt, ...],
    defs_all: dict[str, list[_PtxStmt]],
    succs: tuple[tuple[int, ...], ...],
) -> bool:
    """Return True iff the `waitComplete == False` branch can loop back to `wait_idx` without starting a new phase (`D-Q1`)."""
    n = len(stmts)
    if not (0 <= start_false_idx < n and 0 <= wait_idx < n):
        return False
    if start_false_idx == wait_idx:
        return True
    visited: set[int] = {start_false_idx}
    queue: deque[int] = deque([start_false_idx])
    while queue:
        u = queue.popleft()
        if _stmt_mutates_mbar_phase(stmts[u], target_norm, defs_all) or (
            _is_register_ident(target_norm[0]) and target_norm[0] in _stmt_defined_regs(stmts[u])
        ):
            continue
        for v in succs[u]:
            if v == wait_idx:
                return True
            if 0 <= v < n and v not in visited:
                visited.add(v)
                queue.append(v)
    return False


def _compute_confirmed_mbar_wait_edges(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    branch_leader_guards: dict[int, _PredOrigin],
    succs: tuple[tuple[int, ...], ...] | None = None,
    stale_folds: frozenset[tuple[str, str]] | None = None,
) -> tuple[
    dict[tuple[int, int], set[tuple[str, int]]],
    dict[tuple[int, int], set[tuple[str, int]]],
]:
    """Identify CFG edges `(u -> v)` dominated by a retry-loop acquiring `mbarrier.{try_wait,test_wait}` proven `True`.

    Neither `bar.sync` nor an unchecked/one-shot `mbarrier.{try_wait,test_wait}` outside a retry loop
    (or whose `.relaxed` qualifier omits `.acquire` ordering) establishes phase completion (`Lachesis`
    `E-reacquire` / `D-Q1`: "an mbarrier query outside a retry loop orders nothing"). An edge `(u -> v)`
    is certified for normalized mbarrier address `norm` iff:
      1. Statement `w_idx` is an unpredicated, non-`.relaxed` `mbarrier.{try_wait,test_wait}` on `norm`
         writing predicate `p_wait`.
      2. No incoming label or control transfer can enter `(w_idx, u]` without executing `w_idx`, and
         `p_wait` (or its `mov.pred` / `not.pred` alias) is not overwritten before conditional branch `u`.
      3. Branch `u` (`@[!]b_reg bra L_TARGET`, with `t_idx != u + 1`) enters `v` exclusively when
         `p_wait == True`, while its `p_wait == False` successor loops back to `w_idx` without
         re-initializing or re-arming `norm`.
    """
    stmts = kernel.stmts
    n = len(stmts)
    all_lane_edges: dict[tuple[int, int], set[tuple[str, int]]] = {}
    any_lane_edges: dict[tuple[int, int], set[tuple[str, int]]] = {}
    if n == 0:
        return all_lane_edges, any_lane_edges
    cfg_succs = succs if succs is not None else _build_kernel_cfg(kernel, defs_all)
    eff_stale = (
        stale_folds
        if stale_folds is not None
        else _compute_stale_single_def_folds(stmts, defs_all, cfg_succs)
    )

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
        norm = _normalize_mbar_addr(br_op, defs_all, eff_stale) if br_op is not None else None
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
                        v_true = t_idx
                        v_false = (k + 1) if (k + 1) < n else None
                    else:
                        v_true = (k + 1) if (k + 1) < n else None
                        v_false = t_idx
                    if (
                        v_true is not None
                        and 0 <= v_true < n
                        and t_idx != (k + 1)
                        and v_false is not None
                        and _cfg_can_retry_mbar_wait(
                            v_false, w_idx, norm, stmts, defs_all, cfg_succs
                        )
                    ):
                        any_lane_edges.setdefault((k, v_true), set()).add(norm)
                        if is_all_lane:
                            all_lane_edges.setdefault((k, v_true), set()).add(norm)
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
    stale_folds: frozenset[tuple[str, str]] | None = None,
) -> list[PtxSafetyFinding]:
    """Audit `[Evolith-PTX-11]` cyclic TMA ring `FULL` re-acquire (`E-reacquire`) & piecewise `expect_tx` (`D-TXP`)."""
    stmts = kernel.stmts
    n = len(stmts)
    if n == 0:
        return []
    findings: list[PtxSafetyFinding] = []
    reported_keys: set[tuple[str, int]] = set()
    eff_stale = (
        stale_folds
        if stale_folds is not None
        else _compute_stale_single_def_folds(stmts, defs_all, succs)
    )

    if all_lane_wait_edges is None or any_lane_wait_edges is None:
        all_lane_wait_edges, any_lane_wait_edges = _compute_confirmed_mbar_wait_edges(
            kernel,
            defs_all=defs_all,
            branch_leader_guards=branch_leader_guards,
            succs=succs,
            stale_folds=eff_stale,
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
            norm = _normalize_mbar_addr(br_op, defs_all, eff_stale) if br_op is not None else None
            if norm is not None and st.predicate is None:
                init_addrs[i] = norm
                if (
                    _inline_leader_guard_origin(st.predicate, defs_all) is None
                    and i not in branch_leader_guards
                ):
                    all_lane_init_addrs[i] = norm
        if op.startswith("cp.async.bulk") and "mbarrier::complete_tx" in op:
            mbar_op = _extract_last_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(mbar_op, defs_all, eff_stale) if mbar_op is not None else None
            if norm is not None:
                complete_tx_copies.append((i, norm))
                reacquire_async_arrives.append((i, norm))
        elif op.startswith("cp.async.mbarrier.arrive"):
            mbar_op = _extract_first_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(mbar_op, defs_all, eff_stale) if mbar_op is not None else None
            if norm is not None:
                reacquire_async_arrives.append((i, norm))
        if op.startswith(("mbarrier.expect_tx", "mbarrier.arrive.expect_tx")):
            br_op = _extract_first_bracket_operand(st.operands)
            norm = _normalize_mbar_addr(br_op, defs_all, eff_stale) if br_op is not None else None
            if norm is not None:
                expect_tx_sites[i] = norm

    # 11a. `E-reacquire`: a cyclic `cp.async.bulk...mbarrier::complete_tx` (or `cp.async.mbarrier.arrive`)
    # reaching itself across loop iterations without an active, un-clobbered confirmed-True all-lane wait
    # (`awaited` becomes True on an `all_lane_wait_edges` transition for `full_addr`, and resets to False
    # whenever `full_addr[0]` is redefined before the next refill):
    for c_idx, full_addr in reacquire_async_arrives:
        c_stmt = stmts[c_idx]
        seen: set[tuple[int, bool]] = set()
        q: deque[tuple[int, bool]] = deque()
        for nxt in succs[c_idx]:
            init_awaited = full_addr in all_lane_wait_edges.get((c_idx, nxt), ())
            seen.add((nxt, init_awaited))
            q.append((nxt, init_awaited))
        reaches_self_unreacquired = False
        while q:
            cur, awaited = q.popleft()
            if cur == c_idx:
                if not awaited:
                    reaches_self_unreacquired = True
                    break
                continue
            after_awaited = awaited
            if all_lane_init_addrs.get(cur) == full_addr:
                after_awaited = True
            elif _is_register_ident(full_addr[0]) and full_addr[0] in _stmt_defined_regs(stmts[cur]):
                after_awaited = False
            for nxt in succs[cur]:
                edge_awaited = after_awaited or (
                    full_addr in all_lane_wait_edges.get((cur, nxt), ())
                )
                if (nxt, edge_awaited) not in seen:
                    seen.add((nxt, edge_awaited))
                    q.append((nxt, edge_awaited))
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
    # waves (`cp.async.bulk [M]` -> `mbarrier.[arrive.]expect_tx [M]` -> `cp.async.bulk [M]` without a confirmed wait on `[M]`).
    # Flow-sensitive `in_env` resolves multi-def register aliases (`mov %r4, full_mbar`) to their concrete target
    # so dummy `mov`s cannot hide `D-TXP` (`R3-2b`) and switching `%r4` to a distinct barrier does not false-positive:
    if complete_tx_copies and expect_tx_sites:
        in_env: list[dict[str, tuple[str, int]] | None] = [None] * n
        in_env[0] = {}

        def _resolve_in_env(
            norm_addr: tuple[str, int],
            env_map: dict[str, tuple[str, int]],
        ) -> tuple[str, int]:
            bound = env_map.get(norm_addr[0])
            if bound is not None:
                return (bound[0], bound[1] + norm_addr[1])
            return norm_addr

        def _lookup_reg_root(
            reg_tok: str,
            env_map: dict[str, tuple[str, int]],
        ) -> tuple[str, int]:
            if reg_tok in env_map:
                return env_map[reg_tok]
            cand = _normalize_mbar_addr(f"[{reg_tok}]", defs_all, eff_stale)
            return cand if cand is not None else (reg_tok, 0)

        def _step_reg_env(
            st_cur: _PtxStmt,
            env_in: dict[str, tuple[str, int]],
        ) -> dict[str, tuple[str, int]]:
            defs_cur = _stmt_defined_regs(st_cur)
            if not defs_cur:
                return env_in
            out_e = {
                k: v
                for k, v in env_in.items()
                if k not in defs_cur and v[0] not in defs_cur
            }
            if st_cur.predicate is not None or len(defs_cur) != 1:
                return out_e
            dst = defs_cur[0]
            op_c = st_cur.opcode
            if op_c.startswith(("mov.", "cvta.shared.", "cvta.to.shared.")) and len(st_cur.operands) >= 2:
                src_tok = st_cur.operands[1].strip()
                if _is_register_ident(src_tok):
                    if src_tok != dst:
                        out_e[dst] = _lookup_reg_root(src_tok, env_in)
                else:
                    m_s = _MBAR_BASE_OFFSET_RE.match(src_tok)
                    if m_s is not None and not _INT_LIT_RE.match(m_s.group(1)):
                        off_s = (
                            (int(m_s.group(3), 0) if m_s.group(2) == "+" else -int(m_s.group(3), 0))
                            if (m_s.group(2) is not None and m_s.group(3) is not None)
                            else 0
                        )
                        sym_b = m_s.group(1)
                        if _is_register_ident(sym_b):
                            if sym_b != dst:
                                b_r, o_r = _lookup_reg_root(sym_b, env_in)
                                out_e[dst] = (b_r, o_r + off_s)
                        else:
                            out_e[dst] = (sym_b, off_s)
            elif op_c.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st_cur.operands) >= 3:
                a_t, b_t = st_cur.operands[1].strip(), st_cur.operands[2].strip()
                la_v = _const_int_value_of_operand(a_t, defs_all, set())
                lb_v = _const_int_value_of_operand(b_t, defs_all, set())
                if lb_v is not None and _is_register_ident(a_t) and a_t != dst:
                    b_r, o_r = _lookup_reg_root(a_t, env_in)
                    out_e[dst] = (b_r, o_r + lb_v)
                elif la_v is not None and _is_register_ident(b_t) and b_t != dst:
                    b_r, o_r = _lookup_reg_root(b_t, env_in)
                    out_e[dst] = (b_r, o_r + la_v)
            elif op_c.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st_cur.operands) >= 3:
                a_t, b_t = st_cur.operands[1].strip(), st_cur.operands[2].strip()
                lb_v = _const_int_value_of_operand(b_t, defs_all, set())
                if lb_v is not None and _is_register_ident(a_t) and a_t != dst:
                    b_r, o_r = _lookup_reg_root(a_t, env_in)
                    out_e[dst] = (b_r, o_r - lb_v)
            return out_e

        # First converge `in_env` to a clean fixpoint so loop/merge widening settles before `in_tx` propagation:
        wl_env: deque[int] = deque([0])
        in_q_env: set[int] = {0}
        while wl_env:
            ie = wl_env.popleft()
            in_q_env.discard(ie)
            cur_e = in_env[ie]
            if cur_e is None:
                continue
            nxt_e = _step_reg_env(stmts[ie], cur_e)
            for nxt in succs[ie]:
                if not (0 <= nxt < n):
                    continue
                existing_env = in_env[nxt]
                if existing_env is None:
                    in_env[nxt] = dict(nxt_e)
                    if nxt not in in_q_env:
                        wl_env.append(nxt)
                        in_q_env.add(nxt)
                else:
                    merged_e = {k: v for k, v in existing_env.items() if nxt_e.get(k) == v}
                    if len(merged_e) < len(existing_env):
                        in_env[nxt] = merged_e
                        if nxt not in in_q_env:
                            wl_env.append(nxt)
                            in_q_env.add(nxt)

        in_tx: list[
            tuple[
                set[tuple[tuple[str, int], int, bool]],
                set[tuple[tuple[str, int], int, int, bool]],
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
            cur_env = in_env[i] or {}
            out_cp = set(cur_pair[0])
            out_sp = set(cur_pair[1])
            if i in init_addrs:
                w_addr = _resolve_in_env(init_addrs[i], cur_env)
                out_cp = {item for item in out_cp if not (not item[2] and item[0] == w_addr)}
                out_sp = {item for item in out_sp if not (not item[3] and item[0] == w_addr)}
            if i in expect_tx_sites:
                e_addr = _resolve_in_env(expect_tx_sites[i], cur_env)
                for addr, first_cp_i, clob_cp in sorted(out_cp):
                    if not clob_cp and addr == e_addr:
                        out_sp.add((e_addr, i, first_cp_i, False))
            if i in copy_map:
                c_addr = _resolve_in_env(copy_map[i], cur_env)
                out_cp.add((c_addr, i, False))
            next_env = _step_reg_env(stmts[i], cur_env)
            defined_i = set(_stmt_defined_regs(stmts[i]))
            if defined_i:
                out_cp = {
                    (
                        addr,
                        cp_i,
                        clob
                        or (
                            _is_register_ident(addr[0])
                            and addr[0] in defined_i
                            and len(defs_all.get(addr[0], ())) > 1
                        ),
                    )
                    for addr, cp_i, clob in out_cp
                }
                out_sp = {
                    (
                        addr,
                        exp_i,
                        cp_i,
                        clob
                        or (
                            _is_register_ident(addr[0])
                            and addr[0] in defined_i
                            and len(defs_all.get(addr[0], ())) > 1
                        ),
                    )
                    for addr, exp_i, cp_i, clob in out_sp
                }
            for nxt in succs[i]:
                if not (0 <= nxt < n):
                    continue
                raw_waited = any_lane_wait_edges.get((i, nxt), ())
                waited_addrs = (
                    {_resolve_in_env(w_a, next_env) for w_a in raw_waited}
                    if raw_waited
                    else set()
                )
                edge_cp = (
                    {item for item in out_cp if not (not item[2] and item[0] in waited_addrs)}
                    if waited_addrs
                    else out_cp
                )
                edge_sp = (
                    {item for item in out_sp if not (not item[3] and item[0] in waited_addrs)}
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

        for cp2_idx, cp2_raw_addr in complete_tx_copies:
            cur_pair = in_tx[cp2_idx]
            if cur_pair is None:
                continue
            cp2_addr = _resolve_in_env(cp2_raw_addr, in_env[cp2_idx] or {})
            matching_splits = sorted(
                (exp_i, cp1_i)
                for addr, exp_i, cp1_i, clob_sp in cur_pair[1]
                if not clob_sp and addr == cp2_addr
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


def _extract_all_bracket_operands(operands: tuple[str, ...]) -> list[str]:
    return [opnd for opnd in operands if "[" in opnd and "]" in opnd]


def _shared_access_width_bytes(opcode: str) -> int:
    """Estimate byte footprint of a shared-memory instruction from its PTX type/vector qualifiers."""
    vec_mul = 1
    if ".v4." in opcode:
        vec_mul = 4
    elif ".v2." in opcode:
        vec_mul = 2
    if ".b128" in opcode:
        elem = 16
    elif any(t in opcode for t in (".b64", ".u64", ".s64", ".f64")):
        elem = 8
    elif any(t in opcode for t in (".b16", ".u16", ".s16", ".f16", ".bf16")):
        elem = 2
    elif any(t in opcode for t in (".b8", ".u8", ".s8")):
        elem = 1
    else:
        elem = 4
    return vec_mul * elem


def _shared_ranges_overlap(
    a: tuple[str, int] | None,
    a_bytes: int,
    b: tuple[str, int] | None,
    b_bytes: int,
) -> bool:
    if a is None or b is None or a[0] != b[0]:
        return False
    return max(a[1], b[1]) < min(a[1] + a_bytes, b[1] + b_bytes)


def _expand_shared_addrs_with_intermediates(
    opnd: str | None,
    defs_all: dict[str, list[_PtxStmt]],
    stale_folds: frozenset[tuple[str, str]] = frozenset(),
    *,
    stop_on_stale_folds: bool = False,
) -> tuple[set[tuple[str, int]], set[str]]:
    """Resolve candidate `(base, byte_offset)` shared slots and record intermediate expanded register bases."""
    if opnd is None:
        return set(), set()
    direct = _normalize_mbar_addr(opnd, defs_all, stale_folds)
    if direct is None:
        return set(), set()
    results: set[tuple[str, int]] = {direct}
    expanded_bases: set[str] = set()
    visited: set[tuple[str, int]] = set()
    work: deque[tuple[str, int]] = deque([direct])
    while work and len(results) < 16:
        base, off = work.popleft()
        if (base, off) in visited:
            continue
        visited.add((base, off))
        if not _is_register_ident(base):
            continue
        for st in defs_all.get(base, ()):
            op = st.opcode
            if op.startswith(("mov.", "cvta.shared.", "cvta.to.shared.")) and len(st.operands) >= 2:
                src_raw = st.operands[1].strip()
                if stop_on_stale_folds and _is_register_ident(src_raw) and (base, src_raw) in stale_folds:
                    continue
                cand = _normalize_mbar_addr(f"[{src_raw}]", defs_all, stale_folds)
                if cand is not None:
                    shifted = (cand[0], cand[1] + off)
                    if shifted != (base, off):
                        expanded_bases.add(base)
                    results.add(shifted)
                    work.append(shifted)
            elif op.startswith(("selp.", "slct.", "min.", "max.")) and len(st.operands) >= 3:
                for arm in (st.operands[1].strip(), st.operands[2].strip()):
                    if _INT_LIT_RE.match(arm):
                        continue
                    if stop_on_stale_folds and _is_register_ident(arm) and (base, arm) in stale_folds:
                        continue
                    cand = _normalize_mbar_addr(f"[{arm}]", defs_all, stale_folds)
                    if cand is not None:
                        shifted = (cand[0], cand[1] + off)
                        if shifted != (base, off):
                            expanded_bases.add(base)
                        results.add(shifted)
                        work.append(shifted)
            elif op.startswith(("add.s32", "add.u32", "add.s64", "add.u64")) and len(st.operands) >= 3:
                a, b = st.operands[1].strip(), st.operands[2].strip()
                la = _const_int_value_of_operand(a, defs_all, set())
                lb = _const_int_value_of_operand(b, defs_all, set())
                if lb is not None and _is_register_ident(a):
                    if stop_on_stale_folds and (base, a) in stale_folds:
                        continue
                    cand = _normalize_mbar_addr(f"[{a}]", defs_all, stale_folds)
                    if cand is not None:
                        shifted = (cand[0], cand[1] + off + lb)
                        if shifted != (base, off):
                            expanded_bases.add(base)
                        results.add(shifted)
                        work.append(shifted)
                elif la is not None and _is_register_ident(b):
                    if stop_on_stale_folds and (base, b) in stale_folds:
                        continue
                    cand = _normalize_mbar_addr(f"[{b}]", defs_all, stale_folds)
                    if cand is not None:
                        shifted = (cand[0], cand[1] + off + la)
                        if shifted != (base, off):
                            expanded_bases.add(base)
                        results.add(shifted)
                        work.append(shifted)
            elif op.startswith(("sub.s32", "sub.u32", "sub.s64", "sub.u64")) and len(st.operands) >= 3:
                a, b = st.operands[1].strip(), st.operands[2].strip()
                lb = _const_int_value_of_operand(b, defs_all, set())
                if lb is not None and _is_register_ident(a):
                    if stop_on_stale_folds and (base, a) in stale_folds:
                        continue
                    cand = _normalize_mbar_addr(f"[{a}]", defs_all, stale_folds)
                    if cand is not None:
                        shifted = (cand[0], cand[1] + off - lb)
                        if shifted != (base, off):
                            expanded_bases.add(base)
                        results.add(shifted)
                        work.append(shifted)
    return results, expanded_bases


def _possible_normalized_shared_addrs(
    opnd: str | None,
    defs_all: dict[str, list[_PtxStmt]],
    stale_folds: frozenset[tuple[str, str]] = frozenset(),
) -> set[tuple[str, int]]:
    """Resolve all candidate `(base, byte_offset)` shared slots reachable through multi-def / `selp` chains."""
    results, _ = _expand_shared_addrs_with_intermediates(opnd, defs_all, stale_folds)
    return results


def _is_unpredicated_cta_barrier(st: _PtxStmt, *, req_threads: int | None = None) -> bool:
    if st.predicate is not None:
        return False
    if not (
        st.opcode.startswith(("bar.sync", "barrier.sync", "barrier.cta.sync"))
        or st.opcode == "barrier.cta"
    ):
        return False
    if len(st.operands) <= 1:
        return True
    cnt_tok = st.operands[1].strip()
    return (
        req_threads is not None
        and bool(_INT_LIT_RE.match(cnt_tok))
        and int(cnt_tok, 0) == req_threads
    )

"""PTX clusterlaunchcontrol (CLC) async response & weak `mbarrier.inval` hazard verifier."""

from __future__ import annotations

from collections import deque

from evolith.formal.ptx.cfg import (
    _inline_leader_guard_origin,
    _parse_predicate_token,
    _PredOrigin,
)
from evolith.formal.ptx.mbarrier_tma import (
    _compute_stale_single_def_folds,
    _expand_shared_addrs_with_intermediates,
    _extract_all_bracket_operands,
    _extract_first_bracket_operand,
    _extract_last_bracket_operand,
    _is_unpredicated_cta_barrier,
    _normalize_mbar_addr,
    _possible_normalized_shared_addrs,
    _shared_access_width_bytes,
    _shared_ranges_overlap,
)
from evolith.formal.ptx.parser import (
    PtxHazardKind,
    PtxSafetyFinding,
    _is_register_ident,
    _PtxKernel,
    _PtxStmt,
    _resolve_label_for_stmt,
    _stmt_defined_regs,
)


def _audit_clc_and_mbarrier_inval_hazards(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    succs: tuple[tuple[int, ...], ...],
    any_lane_wait_edges: dict[tuple[int, int], set[tuple[str, int]]],
    branch_leader_guards: dict[int, _PredOrigin] | None = None,
    stale_folds: frozenset[tuple[str, str]] | None = None,
) -> list[PtxSafetyFinding]:
    """Audit `[Evolith-PTX-06]` CLC `E4-clcpred` provenance & `[Evolith-PTX-15]` CLC async / `mbarrier.inval` hazards.

    Enforces five Lachesis PTX ISA / B300 silicon rules:
      1. `E4-clcpred` (`S:30511-30512`, `NVIDIA/cutlass#3937`): `clusterlaunchcontrol.query_cancel.get_first_ctaid`
         must be positively guarded (via `@%p_ok` or CFG branch dominance) by `is_canceled` on the SAME
         128-bit response handle.
      2. Unawaited CLC async response read/overwrite (`S:30336-30357`): `clusterlaunchcontrol.try_cancel [resp], [mbar]`
         writes `[resp]` asynchronously; reading `ld.shared* [resp]` or re-issuing `try_cancel [resp], ...`
         before a retry-loop-confirmed acquiring wait on `[mbar]` races.
      3. Multicast CLC in-flight exit (`S:30367-30368`): `.multicast::cluster::all` `try_cancel` issuer CTA
         must wait on `[mbar]` before exiting (`ret`/`exit`).
      4. `try_cancel` after observed failure (`S:30378-30379`): after `query_cancel.is_canceled`, issuing a
         subsequent `try_cancel` on a path where `is_canceled` was not confirmed `True` is PTX UB.
      5. Weak `mbarrier.inval` & live-mbarrier reuse (`D-Q1` `S:7099-7119`, `T825` `S:28749-28750`):
         `mbarrier.inval [mb]` after a one-shot (non-looping) `test_wait`/`try_wait` or active unawaited
         phase without CTA barrier races against peer `arrive`, and `st.shared [mb]` on a live mbarrier
         without intervening `mbarrier.inval [mb]` loses writes to B300/H200 barrier write-back.
    """
    stmts = kernel.stmts
    n = len(stmts)
    if n == 0:
        return []

    findings: list[PtxSafetyFinding] = []
    reported_keys: set[tuple[str, int]] = set()
    eff_branch_leaders = branch_leader_guards or {}
    eff_stale = (
        stale_folds
        if stale_folds is not None
        else _compute_stale_single_def_folds(stmts, defs_all, succs)
    )
    all_clc_resp_norms: set[tuple[str, int]] = set()

    # --- Part A: Unawaited `clusterlaunchcontrol.try_cancel` response read, overwrite, or multicast exit ---
    for tc_idx, tc_stmt in enumerate(stmts):
        if not tc_stmt.opcode.startswith("clusterlaunchcontrol.try_cancel"):
            continue
        brackets = _extract_all_bracket_operands(tc_stmt.operands)
        resp_norms = (
            _possible_normalized_shared_addrs(brackets[0], defs_all, eff_stale)
            if len(brackets) >= 1
            else set()
        )
        all_clc_resp_norms.update(resp_norms)
        mbar_norms, expanded_mbar_bases = (
            _expand_shared_addrs_with_intermediates(
                brackets[-1], defs_all, eff_stale, stop_on_stale_folds=True
            )
            if len(brackets) >= 2
            else (set(), set())
        )
        mbar_direct = (
            _normalize_mbar_addr(brackets[-1], defs_all, eff_stale)
            if len(brackets) >= 2
            else None
        )
        concrete_wait_targets: set[tuple[str, int]] = set()
        for wt in mbar_norms:
            wt_base = wt[0]
            if _is_register_ident(wt_base):
                wt_defs = defs_all.get(wt_base, ())
                is_intermediate_mux = (
                    wt_base in expanded_mbar_bases
                    or len(wt_defs) > 1
                    or (
                        len(wt_defs) == 1
                        and wt_defs[0].opcode.startswith(("selp.", "slct.", "min.", "max."))
                    )
                )
                if is_intermediate_mux:
                    continue
            concrete_wait_targets.add(wt)
        if not concrete_wait_targets and mbar_direct is not None:
            concrete_wait_targets.add(mbar_direct)
        all_tracked_bases = {wt[0] for wt in concrete_wait_targets if _is_register_ident(wt[0])}
        if mbar_direct is not None and _is_register_ident(mbar_direct[0]):
            all_tracked_bases.add(mbar_direct[0])
        init_pending_targets = frozenset(concrete_wait_targets)
        is_multicast = ".multicast::cluster::all" in tc_stmt.opcode

        # BFS state: `(stmt_idx, pending_concrete_targets, clobbered_mbar_bases)` so:
        # 1. Overwriting `%r_mbar` before waiting invalidates subsequent wait edges on `("%r_mbar", off)`.
        # 2. When `[%r_mbar]` comes from `selp` / multi-def registers, EVERY concrete target must be awaited
        #    (unless the exact unclobbered `mbar_direct` register itself is awaited).
        visited_tc: set[tuple[int, frozenset[tuple[str, int]], frozenset[str]]] = set()
        queue_tc: deque[tuple[int, frozenset[tuple[str, int]], frozenset[str]]] = deque()
        unawaited_exit = False

        def _advance_clc_wait_edge(
            edge: tuple[int, int],
            pending_t: frozenset[tuple[str, int]],
            clobbered: frozenset[str],
            *,
            _mbar_direct: tuple[str, int] | None = mbar_direct,
            _init_pending_targets: frozenset[tuple[str, int]] = init_pending_targets,
        ) -> frozenset[tuple[str, int]] | None:
            """Return remaining unawaited concrete targets (`None` when the edge fully satisfies the wait)."""
            waited = any_lane_wait_edges.get(edge, ())
            if not waited:
                return pending_t
            if (
                _mbar_direct is not None
                and _mbar_direct in waited
                and _mbar_direct[0] not in clobbered
            ):
                return None
            if not _init_pending_targets:
                return pending_t
            rem = frozenset(
                wt for wt in pending_t if not (wt in waited and wt[0] not in clobbered)
            )
            return None if not rem else rem

        for first_v in succs[tc_idx]:
            rem_first = _advance_clc_wait_edge((tc_idx, first_v), init_pending_targets, frozenset())
            if rem_first is None:
                continue
            if first_v >= n:
                unawaited_exit = True
                continue
            init_key: tuple[int, frozenset[tuple[str, int]], frozenset[str]] = (
                first_v,
                rem_first,
                frozenset(),
            )
            if init_key not in visited_tc:
                visited_tc.add(init_key)
                queue_tc.append(init_key)

        if not succs[tc_idx] and not tc_stmt.opcode.startswith("trap"):
            unawaited_exit = True

        rep_resp = sorted(resp_norms)[0] if resp_norms else ("<resp>", 0)
        rep_mbar = mbar_direct if mbar_direct is not None else ("<mbar>", 0)

        while queue_tc:
            u, pending_t, clobbered = queue_tc.popleft()
            st_u = stmts[u]
            op_u = st_u.opcode

            if resp_norms and (
                (
                    op_u.startswith("ld.")
                    and not op_u.startswith(("ld.param", "ld.global", "ld.local", "ld.const"))
                )
                or (op_u.startswith("cp.async.bulk") and ".shared" in op_u)
            ):
                u_brackets = _extract_all_bracket_operands(st_u.operands)
                src_br = (
                    u_brackets[1]
                    if (op_u.startswith("cp.async.bulk.global.shared") and len(u_brackets) >= 2)
                    else (u_brackets[0] if u_brackets else None)
                )
                src_width = (
                    16
                    if op_u.startswith("cp.async.bulk")
                    else _shared_access_width_bytes(op_u)
                )
                src_norms = _possible_normalized_shared_addrs(src_br, defs_all)
                if any(
                    _shared_ranges_overlap(rn, 16, sn, src_width)
                    for rn in resp_norms
                    for sn in src_norms
                ):
                    key = ("clc_unawaited_read", st_u.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-15",
                                hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                                kernel_name=kernel.name,
                                lineno=st_u.lineno,
                                instruction=st_u.raw,
                                witness=(
                                    f"`{tc_stmt.opcode}` (line {tc_stmt.lineno}) writes `{rep_resp[0]}+{rep_resp[1]}` "
                                    f"asynchronously, reaching `{st_u.raw}` (line {st_u.lineno}) without confirmed "
                                    f"retry-loop wait on `{rep_mbar}`"
                                ),
                                message=(
                                    f"[Evolith-PTX-15] `{kernel.name}`:{st_u.lineno}: `{st_u.raw}` reads CLC response "
                                    f"slot `{rep_resp[0]}+{rep_resp[1]}` before a retry-loop-confirmed acquiring "
                                    f"`mbarrier.{{try_wait,test_wait}}` on `{rep_mbar}` (issued at line {tc_stmt.lineno}) "
                                    "| `clusterlaunchcontrol.try_cancel` writes its 16-byte response asynchronously via `complete_tx`; reading before acquiring barrier completion races (PTX S:30336-30357) "
                                    "| Fix: poll `mbarrier.try_wait.parity.acquire.cta.shared::cta.b64` in a retry loop on the CLC barrier before loading `[resp]`."
                                ),
                            )
                        )

            if (
                u != tc_idx
                and resp_norms
                and op_u.startswith("clusterlaunchcontrol.try_cancel")
            ):
                u_brs = _extract_all_bracket_operands(st_u.operands)
                u_resps = _possible_normalized_shared_addrs(u_brs[0] if u_brs else None, defs_all)
                if any(
                    _shared_ranges_overlap(rn, 16, ur, 16)
                    for rn in resp_norms
                    for ur in u_resps
                ):
                    key = ("clc_unawaited_overwrite", st_u.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-15",
                                hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                                kernel_name=kernel.name,
                                lineno=st_u.lineno,
                                instruction=st_u.raw,
                                witness=(
                                    f"`{st_u.raw}` (line {st_u.lineno}) overwrites in-flight CLC response buffer "
                                    f"`{rep_resp[0]}+{rep_resp[1]}` from line {tc_stmt.lineno} before barrier wait"
                                ),
                                message=(
                                    f"[Evolith-PTX-15] `{kernel.name}`:{st_u.lineno}: `{st_u.opcode}` re-uses CLC "
                                    f"response buffer `{rep_resp[0]}+{rep_resp[1]}` while prior `try_cancel` (line {tc_stmt.lineno}) is still unawaited "
                                    "| concurrent async `try_cancel` writes to the same 16-byte shared response slot corrupt the response handle (PTX S:30336-30357) "
                                    "| Fix: complete the retry-loop acquiring `mbarrier.try_wait` (or pipeline distinct `[resp_stage]` slots) before issuing another `try_cancel`."
                                ),
                            )
                        )

            if op_u.startswith(("ret", "exit")):
                unawaited_exit = True
                continue
            if not succs[u] and not op_u.startswith("trap"):
                unawaited_exit = True
                continue

            defined_u = set(_stmt_defined_regs(st_u))
            newly_clobbered = {b for b in all_tracked_bases if b in defined_u}
            next_clobbered = clobbered | frozenset(newly_clobbered)

            for v in succs[u]:
                rem_next = _advance_clc_wait_edge((u, v), pending_t, next_clobbered)
                if rem_next is None:
                    continue
                if v >= n:
                    unawaited_exit = True
                    continue
                nxt_state = (v, rem_next, next_clobbered)
                if nxt_state not in visited_tc:
                    visited_tc.add(nxt_state)
                    queue_tc.append(nxt_state)

        if is_multicast and unawaited_exit:
            key = ("clc_multicast_exit", tc_stmt.lineno)
            if key not in reported_keys:
                reported_keys.add(key)
                findings.append(
                    PtxSafetyFinding(
                        rule_id="Evolith-PTX-15",
                        hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                        kernel_name=kernel.name,
                        lineno=tc_stmt.lineno,
                        instruction=tc_stmt.raw,
                        witness=(
                            f"multicast `{tc_stmt.raw}` (line {tc_stmt.lineno}) can reach CTA exit without "
                            f"confirmed acquiring wait on `{rep_mbar}`"
                        ),
                        message=(
                            f"[Evolith-PTX-15] `{kernel.name}`:{tc_stmt.lineno}: `.multicast::cluster::all` "
                            f"`{tc_stmt.opcode}` issuer can exit CTA while multicast response/complete-tx is in flight "
                            "| PTX S:30367-30368 makes `.multicast::cluster::all` undefined if any cluster CTA exits before completion (`clc-multicast-try-cancel-issuer-exits-in-flight-bad`) "
                            "| Fix: wait on the local multicast `mbarrier` in a retry loop and synchronize the cluster (`barrier.cluster.{arrive,wait}`) before CTA exit."
                        ),
                    )
                )

    # --- Part B: Forward CFG dataflow for `E4-clcpred` (`get_first_ctaid`) & post-failure `try_cancel` ---
    has_clc_queries = any(
        s.opcode.startswith("clusterlaunchcontrol.") for s in stmts
    )
    if has_clc_queries:
        # State tuple:
        #   0 `h_prov`: `(handle_reg, cid, deps_tuple, load_q_tuple)`
        #   1 `pos_p`: `(pred_reg, cid, cleared_q_tuple, deps_tuple)`
        #   2 `neg_p`: `(pred_reg, cid, cleared_q_tuple, deps_tuple)`
        #   3 `conf_h`: `(cid, deps_tuple)`
        #   4 `pend_q`: `q_idx` (MAY-set: union on join; 0..3 MUST-sets: intersection on join)
        #   5 `reg_loads`: `(word_reg, load_q_idx)` (MAY-set tracking thread `ld.shared` reads of `[resp]`, Finding #10a)
        _ClcInState = tuple[
            frozenset[tuple[str, str, tuple[str, ...], tuple[int, ...]]],
            frozenset[tuple[str, str, tuple[int, ...], tuple[str, ...]]],
            frozenset[tuple[str, str, tuple[int, ...], tuple[str, ...]]],
            frozenset[tuple[str, tuple[str, ...]]],
            frozenset[int],
            frozenset[tuple[str, int]],
        ]
        in_states: dict[int, _ClcInState] = {
            0: (
                frozenset(),
                frozenset(),
                frozenset(),
                frozenset(),
                frozenset(),
                frozenset(),
            )
        }
        worklist: deque[int] = deque([0])

        def _lookup_handle_meta(
            h_reg: str,
            h_prov: frozenset[tuple[str, str, tuple[str, ...], tuple[int, ...]]],
            r_loads: frozenset[tuple[str, int]],
        ) -> tuple[str, tuple[str, ...], tuple[int, ...]]:
            for reg, cid, deps, lqs in h_prov:
                if reg == h_reg:
                    return cid, deps, lqs
            direct_lqs = tuple(sorted(lq for r_name, lq in r_loads if r_name == h_reg))
            return f"reg128:{h_reg}", (h_reg,), direct_lqs

        def _transfer_clc_node(
            u: int,
            state: _ClcInState,
        ) -> list[tuple[int, _ClcInState]]:
            h_prov, pos_p, neg_p, conf_h, pend_q, r_loads = state
            st = stmts[u]
            op = st.opcode

            if op.startswith("bra") and st.predicate is not None and st.operands:
                t_idx = _resolve_label_for_stmt(kernel, st, st.operands[-1].strip())
                negated, b_reg = _parse_predicate_token(st.predicate)
                matched_pos = [item for item in pos_p if item[0] == b_reg] if b_reg else []
                matched_neg = [item for item in neg_p if item[0] == b_reg] if b_reg else []
                if (matched_pos or matched_neg) and t_idx is not None and 0 <= t_idx < n and t_idx != (u + 1):
                    item_cid, item_qs, item_deps = (
                        (matched_pos[0][1], matched_pos[0][2], matched_pos[0][3])
                        if matched_pos
                        else (matched_neg[0][1], matched_neg[0][2], matched_neg[0][3])
                    )
                    taken_is_true = (bool(matched_pos) and not negated) or (
                        bool(matched_neg) and negated
                    )
                    true_state: _ClcInState = (
                        h_prov,
                        pos_p,
                        neg_p,
                        conf_h | {(item_cid, item_deps)},
                        pend_q - set(item_qs),
                        r_loads,
                    )
                    false_state: _ClcInState = (
                        h_prov,
                        pos_p,
                        neg_p,
                        conf_h,
                        pend_q,
                        r_loads,
                    )
                    out_edges: list[tuple[int, _ClcInState]] = []
                    for v in succs[u]:
                        if v == t_idx:
                            out_edges.append((v, true_state if taken_is_true else false_state))
                        else:
                            out_edges.append((v, false_state if taken_is_true else true_state))
                    return out_edges

            next_h = set(h_prov)
            next_pos = set(pos_p)
            next_neg = set(neg_p)
            next_conf = set(conf_h)
            next_pend = set(pend_q)
            next_rloads = set(r_loads)

            defined = _stmt_defined_regs(st)
            if defined:
                def_set = set(defined)
                invalidated_cids = {f"reg128:{d}" for d in def_set} | {
                    cid
                    for _reg, cid, deps, _lqs in next_h
                    if (set(deps) & def_set)
                }
                next_h = {
                    item
                    for item in next_h
                    if item[0] not in def_set and not (set(item[2]) & def_set)
                }
                next_pos = {
                    item
                    for item in next_pos
                    if item[0] not in def_set
                    and item[1] not in invalidated_cids
                    and not (set(item[3]) & def_set)
                }
                next_neg = {
                    item
                    for item in next_neg
                    if item[0] not in def_set
                    and item[1] not in invalidated_cids
                    and not (set(item[3]) & def_set)
                }
                next_conf = {
                    item
                    for item in next_conf
                    if item[0] not in invalidated_cids and not (set(item[1]) & def_set)
                }
                next_rloads = {
                    item for item in next_rloads if item[0] not in def_set
                }

            # Detect thread `ld.shared*` / generic `ld.*` reading any `try_cancel` `[resp]` slot (`S:30378-30379`):
            is_resp_thread_load = False
            if (
                all_clc_resp_norms
                and op.startswith("ld.")
                and not op.startswith(("ld.param", "ld.global", "ld.local", "ld.const"))
            ):
                u_brs = _extract_all_bracket_operands(st.operands)
                if u_brs:
                    src_norms = _possible_normalized_shared_addrs(u_brs[0], defs_all)
                    src_w = _shared_access_width_bytes(op)
                    if any(
                        _shared_ranges_overlap(rn, 16, sn, src_w)
                        for rn in all_clc_resp_norms
                        for sn in src_norms
                    ):
                        is_resp_thread_load = True
                        next_pend.add(u)
                        for d_reg in defined:
                            next_rloads.add((d_reg, u))

            if st.predicate is None:
                if op == "mov.b128" and len(st.operands) >= 2:
                    dst = st.operands[0].strip()
                    rhs = st.operands[1].strip()
                    if _is_register_ident(dst):
                        if rhs.startswith("{") and rhs.endswith("}"):
                            parts = tuple(p.strip() for p in rhs[1:-1].split(",") if p.strip())
                            cid = f"pack128:{':'.join(parts)}"
                            deps = tuple(p for p in parts if _is_register_ident(p))
                            part_lqs = tuple(
                                sorted(
                                    {
                                        lq
                                        for r_name, lq in next_rloads
                                        if r_name in deps
                                    }
                                )
                            )
                            next_h.add((dst, cid, deps, part_lqs))
                        elif _is_register_ident(rhs):
                            src_cid, src_deps, src_lqs = _lookup_handle_meta(
                                rhs, h_prov, r_loads
                            )
                            merged_deps = tuple(dict.fromkeys((*src_deps, rhs)))
                            next_h.add((dst, src_cid, merged_deps, src_lqs))
                elif (
                    op.startswith("ld.")
                    and not op.startswith(("ld.param", "ld.global", "ld.local", "ld.const"))
                    and ".b128" in op
                    and len(st.operands) >= 2
                ):
                    dst = st.operands[0].strip()
                    if _is_register_ident(dst):
                        lqs = (u,) if is_resp_thread_load else ()
                        next_h.add((dst, f"ld128:{u}:{dst}", (dst,), lqs))
                elif op in {"mov.pred", "not.pred"} and len(st.operands) >= 2:
                    dst_p = st.operands[0].strip()
                    src_p = st.operands[1].strip()
                    if _is_register_ident(dst_p):
                        src_pos = [item for item in pos_p if item[0] == src_p]
                        src_neg = [item for item in neg_p if item[0] == src_p]
                        if op == "mov.pred":
                            for _, cid, q_tup, deps in src_pos:
                                next_pos.add((dst_p, cid, q_tup, deps))
                            for _, cid, q_tup, deps in src_neg:
                                next_neg.add((dst_p, cid, q_tup, deps))
                        else:
                            for _, cid, q_tup, deps in src_pos:
                                next_neg.add((dst_p, cid, q_tup, deps))
                            for _, cid, q_tup, deps in src_neg:
                                next_pos.add((dst_p, cid, q_tup, deps))
                elif op.startswith("clusterlaunchcontrol.query_cancel.is_canceled") and len(st.operands) >= 2:
                    dst_p = st.operands[0].strip()
                    src_h = st.operands[-1].strip()
                    if _is_register_ident(dst_p) and _is_register_ident(src_h):
                        cid, deps, h_lqs = _lookup_handle_meta(src_h, h_prov, r_loads)
                        q_tup = tuple(sorted({*h_lqs, u}))
                        next_pos.add((dst_p, cid, q_tup, deps))
                        next_pend.add(u)
            elif op.startswith("clusterlaunchcontrol.query_cancel.is_canceled"):
                next_pend.add(u)

            out_st: _ClcInState = (
                frozenset(next_h),
                frozenset(next_pos),
                frozenset(next_neg),
                frozenset(next_conf),
                frozenset(next_pend),
                frozenset(next_rloads),
            )
            return [(v, out_st) for v in succs[u]]

        while worklist:
            u = worklist.popleft()
            cur_in = in_states[u]
            for v, cand_state in _transfer_clc_node(u, cur_in):
                if not (0 <= v < n):
                    continue
                prev = in_states.get(v)
                if prev is None:
                    in_states[v] = cand_state
                    worklist.append(v)
                else:
                    merged: _ClcInState = (
                        prev[0] & cand_state[0],
                        prev[1] & cand_state[1],
                        prev[2] & cand_state[2],
                        prev[3] & cand_state[3],
                        prev[4] | cand_state[4],
                        prev[5] | cand_state[5],
                    )
                    if merged != prev:
                        in_states[v] = merged
                        worklist.append(v)

        for idx, st in enumerate(stmts):
            if idx not in in_states:
                continue
            h_prov, pos_p, neg_p, conf_h, pend_q, r_loads = in_states[idx]
            op = st.opcode

            if op.startswith("clusterlaunchcontrol.query_cancel.get_first_ctaid") and st.operands:
                src_h = st.operands[-1].strip()
                cid, _h_deps, _h_lqs = _lookup_handle_meta(src_h, h_prov, r_loads)
                authorized = any(c == cid for c, _d in conf_h)
                if not authorized and st.predicate is not None:
                    negated, p_reg = _parse_predicate_token(st.predicate)
                    if p_reg is not None:
                        if not negated and any(
                            pr == p_reg and pcid == cid for pr, pcid, _q, _d in pos_p
                        ):
                            authorized = True
                        elif negated and any(
                            pr == p_reg and pcid == cid for pr, pcid, _q, _d in neg_p
                        ):
                            authorized = True
                if not authorized:
                    key = ("clc_get_first_ctaid", st.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-06",
                                hazard_kind=PtxHazardKind.DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC,
                                kernel_name=kernel.name,
                                lineno=st.lineno,
                                instruction=st.raw,
                                witness=(
                                    f"`{st.raw}` at line {st.lineno} executes without confirmed positive "
                                    f"`is_canceled` guard for response handle `{src_h}` (`{cid}`)"
                                ),
                                message=(
                                    f"[Evolith-PTX-06] `{kernel.name}`:{st.lineno}: `{st.raw}` is not guarded by a positive "
                                    f"`clusterlaunchcontrol.query_cancel.is_canceled` predicate/branch on `{src_h}` "
                                    "| decoding `get_first_ctaid` on a failed `try_cancel` response (including unpredicated fallthrough, inverted `@!%p_ok`, or unrelated predicate/handle) is PTX UB (S:30511-30512, Lachesis E4-clcpred, CUTLASS #3937) "
                                    "| Fix: zero-initialize destination and guard with the matching positive `is_canceled` predicate (`mov.b32 %dst, 0; @%p_ok clusterlaunchcontrol.query_cancel.get_first_ctaid...`)."
                                ),
                            )
                        )

            if op.startswith("clusterlaunchcontrol.try_cancel") and pend_q:
                cleared_by_inline: set[int] = set()
                if st.predicate is not None:
                    negated, p_reg = _parse_predicate_token(st.predicate)
                    if p_reg is not None:
                        if not negated:
                            for pr, _c, q_tup, _d in pos_p:
                                if pr == p_reg:
                                    cleared_by_inline.update(q_tup)
                        else:
                            for pr, _c, q_tup, _d in neg_p:
                                if pr == p_reg:
                                    cleared_by_inline.update(q_tup)
                remaining_failed = sorted(pend_q - cleared_by_inline)
                if remaining_failed:
                    q_stmt = stmts[remaining_failed[0]]
                    key = ("clc_retry_after_failure", st.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-15",
                                hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                                kernel_name=kernel.name,
                                lineno=st.lineno,
                                instruction=st.raw,
                                witness=(
                                    f"`{st.raw}` (line {st.lineno}) is reachable after `{q_stmt.raw}` "
                                    f"(line {q_stmt.lineno}) without confirming `is_canceled == True`"
                                ),
                                message=(
                                    f"[Evolith-PTX-15] `{kernel.name}`:{st.lineno}: `{st.opcode}` can execute after "
                                    f"`{q_stmt.opcode}` (line {q_stmt.lineno}) observed or loaded a failed cancellation response "
                                    "| issuing `clusterlaunchcontrol.try_cancel` after the executing CTA read/observed a failed `try_cancel` response is PTX UB (PTX S:30378-30379, `clc-try-cancel-again-after-observed-failure-bad`) "
                                    "| Fix: query `is_canceled` and exit the persistent tile-claim loop immediately when false (`@%p_ok bra L_NEXT_TILE;`)."
                                ),
                            )
                        )

    # --- Part C: Weak `mbarrier.inval` after unconfirmed wait (`D-Q1`) & live-mbarrier `st.shared` reuse (`T825`) ---
    known_mbar_addrs: set[tuple[str, int]] = set()
    for st in stmts:
        op_m = st.opcode
        if op_m.startswith(("mbarrier.", "tcgen05.commit")):
            br = _extract_first_bracket_operand(st.operands)
            known_mbar_addrs.update(_possible_normalized_shared_addrs(br, defs_all))
        elif (
            (op_m.startswith("cp.async.bulk") and "mbarrier::complete_tx" in op_m)
            or op_m.startswith("cp.async.mbarrier.arrive")
            or op_m.startswith("clusterlaunchcontrol.try_cancel")
        ):
            br = _extract_last_bracket_operand(st.operands)
            known_mbar_addrs.update(_possible_normalized_shared_addrs(br, defs_all))

    if known_mbar_addrs:
        label_positions_mbar = set(kernel.labels.values()) | set(kernel.scoped_labels.values())
        req_cta_threads = kernel.req_threads_per_cta

        # Precompute leader-guarded `mbarrier.inval` nodes & exact forward skip edges `(bra_idx, join_idx)`
        # so both Part C (cyclic loop post-inval `bar.sync`) and Part D (`T825` live-mbarrier `st.shared`)
        # track leader-guarded invalidation along exact CFG edges rather than spoofing merge labels:
        inline_leader_inval_nodes: dict[int, set[tuple[str, int]]] = {}
        leader_inval_skip_edges: dict[tuple[int, int], set[tuple[str, int]]] = {}
        confirmed_wait_inval_nodes: dict[int, set[tuple[str, int]]] = {}
        for u_i, st_i in enumerate(stmts):
            if not st_i.opcode.startswith("mbarrier.inval"):
                continue
            i_br = _extract_first_bracket_operand(st_i.operands)
            i_norms = _possible_normalized_shared_addrs(i_br, defs_all)
            if not i_norms:
                continue
            if u_i in eff_branch_leaders:
                inline_leader_inval_nodes.setdefault(u_i, set()).update(i_norms)
                for back in range(u_i - 1, max(-1, u_i - 513), -1):
                    if (back + 1) in label_positions_mbar:
                        break
                    st_b = stmts[back]
                    if st_b.opcode.startswith(("bra", "brx.", "ret", "exit", "trap", "bar.", "barrier.")):
                        if st_b.opcode.startswith("bra") and st_b.predicate is not None and st_b.operands:
                            m_target = _resolve_label_for_stmt(kernel, st_b, st_b.operands[-1].strip())
                            if m_target is not None and m_target > u_i:
                                leader_inval_skip_edges.setdefault((back, m_target), set()).update(i_norms)
                        break
            elif st_i.predicate is None:
                confirmed_wait_inval_nodes.setdefault(u_i, set()).update(i_norms)
            elif _inline_leader_guard_origin(st_i.predicate, defs_all) is not None:
                inline_leader_inval_nodes.setdefault(u_i, set()).update(i_norms)
            else:
                for mb_cand in i_norms:
                    if u_i > 0 and mb_cand in any_lane_wait_edges.get((u_i - 1, u_i), ()):
                        is_neg_p, p_tok = _parse_predicate_token(st_i.predicate)
                        is_neg_b, b_tok = _parse_predicate_token(stmts[u_i - 1].predicate)
                        if not is_neg_p and is_neg_b and p_tok is not None and p_tok == b_tok:
                            confirmed_wait_inval_nodes.setdefault(u_i, set()).update(i_norms)

        for inv_idx, inv_stmt in enumerate(stmts):
            if not inv_stmt.opcode.startswith("mbarrier.inval"):
                continue
            br = _extract_first_bracket_operand(inv_stmt.operands)
            inv_norms = _possible_normalized_shared_addrs(br, defs_all)
            if not inv_norms:
                continue

            # Collect all phase producers and wait queries on any `mb_norm` overlapping `inv_norms`:
            kernel_has_async_or_cluster_prod = False
            kernel_intra_cta_arrives: list[int] = []
            candidate_sources: list[tuple[int, tuple[str, int], bool]] = []
            init_sources: list[tuple[int, tuple[str, int]]] = []

            for src_idx, src_stmt in enumerate(stmts):
                if src_idx == inv_idx:
                    continue
                src_op = src_stmt.opcode
                matched_mbs: set[tuple[str, int]] = set()
                is_async_or_unconfirmed_query = False
                is_thread_cta_arrive = False
                is_init_stmt = False

                if src_op.startswith("mbarrier.init"):
                    s_br = _extract_first_bracket_operand(src_stmt.operands)
                    matched_mbs = _possible_normalized_shared_addrs(s_br, defs_all) & inv_norms
                    is_init_stmt = True
                elif src_op.startswith(("mbarrier.test_wait", "mbarrier.try_wait")):
                    s_br = _extract_first_bracket_operand(src_stmt.operands)
                    matched_mbs = _possible_normalized_shared_addrs(s_br, defs_all) & inv_norms
                    is_async_or_unconfirmed_query = True
                elif src_op.startswith(("mbarrier.arrive.expect_tx", "mbarrier.expect_tx", "tcgen05.commit")):
                    s_br = _extract_first_bracket_operand(src_stmt.operands)
                    matched_mbs = _possible_normalized_shared_addrs(s_br, defs_all) & inv_norms
                    is_async_or_unconfirmed_query = True
                elif src_op.startswith("mbarrier.arrive"):
                    s_br = _extract_first_bracket_operand(src_stmt.operands)
                    matched_mbs = _possible_normalized_shared_addrs(s_br, defs_all) & inv_norms
                    if ".cluster" in src_op:
                        is_async_or_unconfirmed_query = True
                    else:
                        is_thread_cta_arrive = True
                elif (
                    (src_op.startswith("cp.async.bulk") and "mbarrier::complete_tx" in src_op)
                    or src_op.startswith("cp.async.mbarrier.arrive")
                    or src_op.startswith("clusterlaunchcontrol.try_cancel")
                ):
                    s_br = _extract_last_bracket_operand(src_stmt.operands)
                    matched_mbs = _possible_normalized_shared_addrs(s_br, defs_all) & inv_norms
                    is_async_or_unconfirmed_query = True

                if not matched_mbs:
                    continue
                mb_pick = sorted(matched_mbs)[0]
                if is_init_stmt:
                    init_sources.append((src_idx, mb_pick))
                elif is_thread_cta_arrive:
                    kernel_intra_cta_arrives.append(src_idx)
                    candidate_sources.append((src_idx, mb_pick, False))
                elif is_async_or_unconfirmed_query:
                    if not src_op.startswith(("mbarrier.test_wait", "mbarrier.try_wait")):
                        kernel_has_async_or_cluster_prod = True
                    candidate_sources.append((src_idx, mb_pick, True))

            arrive_set = set(kernel_intra_cta_arrives)

            def _is_certified_closing_cta_bar(
                bar_u: int,
                mb_target: tuple[str, int],
                *,
                _has_async_prod: bool = kernel_has_async_or_cluster_prod,
                _arrive_set: set[int] = arrive_set,
                _inv_idx: int = inv_idx,
            ) -> bool:
                """Return True iff full-CTA barrier `bar_u` strictly post-dominates every intra-CTA `arrive` on `mb_target` before `_inv_idx`/exit and cannot reach an `arrive` in the same phase."""
                if _has_async_prod or not _is_unpredicated_cta_barrier(
                    stmts[bar_u], req_threads=req_cta_threads
                ):
                    return False
                if not _arrive_set:
                    return True
                # (i) Every intra-CTA `mbarrier.arrive` on `mb` must visit THIS `bar_u` before reaching
                # `_inv_idx` or kernel exit (rejects warp-divergent split `bar.sync` nodes):
                for arr_i in _arrive_set:
                    if arr_i == bar_u:
                        return False
                    vis_a: set[int] = set()
                    q_a: deque[int] = deque()
                    for fv in succs[arr_i]:
                        if fv == bar_u:
                            continue
                        if fv >= n or fv == _inv_idx:
                            return False
                        vis_a.add(fv)
                        q_a.append(fv)
                    if not succs[arr_i]:
                        return False
                    while q_a:
                        ca = q_a.popleft()
                        if ca == bar_u:
                            continue
                        st_ca = stmts[ca]
                        if st_ca.opcode.startswith(("ret", "exit")) or (
                            not succs[ca] and not st_ca.opcode.startswith("trap")
                        ):
                            return False
                        for nv in succs[ca]:
                            if nv == bar_u:
                                continue
                            if nv >= n or nv == _inv_idx:
                                return False
                            if nv not in vis_a:
                                vis_a.add(nv)
                                q_a.append(nv)
                # (ii) From `bar_u`, no CFG path can reach any `mbarrier.arrive` (or pre-sync `mbarrier.init`)
                # on `mb_target` without FIRST crossing `_inv_idx` (or its leader-skip edge) followed by a
                # post-inval full-CTA `bar.sync` (allows clean cyclic `init -> arrive -> bar -> inval -> bar` loops):
                vis_b: set[tuple[int, bool]] = set()
                q_b: deque[tuple[int, bool]] = deque()
                for nb in succs[bar_u]:
                    seen_inv0 = (nb == _inv_idx) or (
                        mb_target in leader_inval_skip_edges.get((bar_u, nb), ())
                    )
                    if nb in _arrive_set and not seen_inv0:
                        return False
                    if 0 <= nb < n and (nb, seen_inv0) not in vis_b:
                        vis_b.add((nb, seen_inv0))
                        q_b.append((nb, seen_inv0))
                while q_b:
                    cb, seen_inv = q_b.popleft()
                    st_cb = stmts[cb]
                    if seen_inv and _is_unpredicated_cta_barrier(st_cb, req_threads=req_cta_threads):
                        continue
                    if cb in _arrive_set:
                        return False
                    if seen_inv and st_cb.opcode.startswith("mbarrier.init"):
                        init_br = _extract_first_bracket_operand(st_cb.operands)
                        if mb_target in _possible_normalized_shared_addrs(init_br, defs_all):
                            return False
                    now_seen_inv = seen_inv or (cb == _inv_idx)
                    for nb in succs[cb]:
                        edge_seen_inv = now_seen_inv or (
                            mb_target in leader_inval_skip_edges.get((cb, nb), ())
                        )
                        if nb in _arrive_set and not edge_seen_inv:
                            return False
                        if 0 <= nb < n and (nb, edge_seen_inv) not in vis_b:
                            vis_b.add((nb, edge_seen_inv))
                            q_b.append((nb, edge_seen_inv))
                return True

            # Seed from `init` (or entry `0`) as well so peer-warp deleted-wait / split-`bar.sync` races are audited:
            if kernel_has_async_or_cluster_prod or kernel_intra_cta_arrives:
                if init_sources:
                    for i_idx, mb_pick in init_sources:
                        candidate_sources.append((i_idx, mb_pick, kernel_has_async_or_cluster_prod))
                else:
                    candidate_sources.append((0, sorted(inv_norms)[0], kernel_has_async_or_cluster_prod))

            for src_idx, mb_norm, requires_mbar_wait in candidate_sources:
                if src_idx == inv_idx:
                    continue
                src_stmt = stmts[src_idx]
                vis_inv: set[tuple[int, bool]] = set()
                q_inv: deque[tuple[int, bool]] = deque()
                reached_unconfirmed = False
                for first_v in succs[src_idx]:
                    if mb_norm in any_lane_wait_edges.get((src_idx, first_v), ()):
                        continue
                    if first_v == inv_idx:
                        reached_unconfirmed = True
                        break
                    if 0 <= first_v < n and (first_v, False) not in vis_inv:
                        vis_inv.add((first_v, False))
                        q_inv.append((first_v, False))

                while q_inv and not reached_unconfirmed:
                    u, clobbered_mb = q_inv.popleft()
                    st_u = stmts[u]
                    if not requires_mbar_wait and _is_certified_closing_cta_bar(u, mb_norm):
                        continue
                    if (
                        st_u.opcode.startswith(("mbarrier.inval", "mbarrier.init"))
                        and st_u.predicate is None
                        and u not in eff_branch_leaders
                    ):
                        u_br = _extract_first_bracket_operand(st_u.operands)
                        if mb_norm in _possible_normalized_shared_addrs(u_br, defs_all):
                            continue
                    next_clob = clobbered_mb or (
                        _is_register_ident(mb_norm[0]) and mb_norm[0] in _stmt_defined_regs(st_u)
                    )
                    for v in succs[u]:
                        if not next_clob and mb_norm in any_lane_wait_edges.get((u, v), ()):
                            continue
                        if v == inv_idx:
                            reached_unconfirmed = True
                            break
                        if 0 <= v < n and (v, next_clob) not in vis_inv:
                            vis_inv.add((v, next_clob))
                            q_inv.append((v, next_clob))

                if reached_unconfirmed:
                    key = ("weak_mbar_inval", inv_stmt.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-15",
                                hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                                kernel_name=kernel.name,
                                lineno=inv_stmt.lineno,
                                instruction=inv_stmt.raw,
                                witness=(
                                    f"`{src_stmt.raw}` (line {src_stmt.lineno}) reaches weak `{inv_stmt.raw}` "
                                    f"(line {inv_stmt.lineno}) without a retry-loop-confirmed acquiring wait or post-phase CTA `bar.sync`"
                                ),
                                message=(
                                    f"[Evolith-PTX-15] `{kernel.name}`:{inv_stmt.lineno}: `{inv_stmt.raw}` invalidates "
                                    f"`{mb_norm[0]}+{mb_norm[1]}` without a retry-loop-confirmed acquiring wait "
                                    f"(or closing CTA barrier) after `{src_stmt.opcode}` (line {src_stmt.lineno}) "
                                    "| one-shot `mbarrier.{test_wait,try_wait}` outside a retry loop and `bar.sync` across in-flight async operations do not order `mbarrier.inval`, causing races with peer/async arrivals (PTX S:7099-7119, S:29197-29209, Lachesis D-Q1) "
                                    "| Fix: spin-retry `mbarrier.{test_wait,try_wait}` (`LW: mbarrier.test_wait %p, [mb], parity; @!%p bra LW;`) on the completed phase before `mbarrier.inval`."
                                ),
                            )
                        )
                    break

        for st_idx, st_s in enumerate(stmts):
            op_s = st_s.opcode
            is_shared_plain_write = (
                (
                    op_s.startswith("st.")
                    and not op_s.startswith(("st.global", "st.local", "st.param", "st.async"))
                )
                or (
                    op_s.startswith("cp.async")
                    and not op_s.startswith("cp.async.mbarrier")
                    and ".global.shared" not in op_s
                )
            )
            if not is_shared_plain_write:
                continue
            br = _extract_first_bracket_operand(st_s.operands)
            dst_norms = _possible_normalized_shared_addrs(br, defs_all)
            if not dst_norms:
                continue
            st_width = (
                16
                if op_s.startswith(("cp.async.bulk", "st.bulk"))
                else _shared_access_width_bytes(op_s)
            )
            overlapping_mbars = [
                mb_addr
                for mb_addr in sorted(known_mbar_addrs)
                if any(_shared_ranges_overlap(mb_addr, 8, dn, st_width) for dn in dst_norms)
            ]
            if not overlapping_mbars:
                continue
            target_mb = overlapping_mbars[0]
            for src_idx, src_stmt in enumerate(stmts):
                if src_idx == st_idx:
                    continue
                src_op = src_stmt.opcode
                if src_op.startswith(
                    (
                        "mbarrier.init",
                        "mbarrier.arrive",
                        "mbarrier.expect_tx",
                        "mbarrier.try_wait",
                        "mbarrier.test_wait",
                        "tcgen05.commit",
                    )
                ):
                    s_br = _extract_first_bracket_operand(src_stmt.operands)
                elif (
                    (src_op.startswith("cp.async.bulk") and "mbarrier::complete_tx" in src_op)
                    or src_op.startswith("cp.async.mbarrier.arrive")
                    or src_op.startswith("clusterlaunchcontrol.try_cancel")
                ):
                    s_br = _extract_last_bracket_operand(src_stmt.operands)
                else:
                    continue
                if target_mb not in _possible_normalized_shared_addrs(s_br, defs_all):
                    continue

                # State `(node_idx, leader_inval_seen_awaiting_bar_sync)`:
                vis_live: set[tuple[int, bool]] = set()
                q_live: deque[tuple[int, bool]] = deque()
                reached_live_store = False
                for first_v in succs[src_idx]:
                    if first_v == st_idx:
                        reached_live_store = True
                        break
                    edge_pend0 = target_mb in leader_inval_skip_edges.get((src_idx, first_v), ())
                    if 0 <= first_v < n and (first_v, edge_pend0) not in vis_live:
                        vis_live.add((first_v, edge_pend0))
                        q_live.append((first_v, edge_pend0))
                while q_live and not reached_live_store:
                    u, pend_cta_sync = q_live.popleft()
                    st_u = stmts[u]
                    if target_mb in confirmed_wait_inval_nodes.get(u, ()):
                        continue
                    if pend_cta_sync and _is_unpredicated_cta_barrier(st_u, req_threads=req_cta_threads):
                        continue
                    now_pend_sync = pend_cta_sync or (
                        target_mb in inline_leader_inval_nodes.get(u, ())
                    )
                    for v in succs[u]:
                        if v == st_idx:
                            reached_live_store = True
                            break
                        edge_pend = now_pend_sync or (
                            target_mb in leader_inval_skip_edges.get((u, v), ())
                        )
                        if 0 <= v < n and (v, edge_pend) not in vis_live:
                            vis_live.add((v, edge_pend))
                            q_live.append((v, edge_pend))
                if reached_live_store:
                    key = ("live_mbar_store", st_s.lineno)
                    if key not in reported_keys:
                        reported_keys.add(key)
                        findings.append(
                            PtxSafetyFinding(
                                rule_id="Evolith-PTX-15",
                                hazard_kind=PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,
                                kernel_name=kernel.name,
                                lineno=st_s.lineno,
                                instruction=st_s.raw,
                                witness=(
                                    f"`{st_s.raw}` (line {st_s.lineno}) writes plain shared data overlapping live mbarrier "
                                    f"`{target_mb[0]}+{target_mb[1]}` (used at line {src_stmt.lineno}) without `mbarrier.inval`"
                                ),
                                message=(
                                    f"[Evolith-PTX-15] `{kernel.name}`:{st_s.lineno}: `{st_s.raw}` reuses live `mbarrier` "
                                    f"slot `{target_mb[0]}+{target_mb[1]}` as plain shared memory without CTA-ordered `mbarrier.inval` "
                                    "| PTX S:28749-28750 forbids non-mbarrier access before `mbarrier.inval`, and B300/H200 barrier hardware writes back `0xfffff800001ffffe` overwriting the store (Lachesis T825) "
                                    "| Fix: execute leader-guarded `@%p_elect mbarrier.inval.shared::cta.b64 [mb]; bar.sync 0;` (after phase completion) before reusing `[mb]`."
                                ),
                            )
                        )
                    break

    return findings

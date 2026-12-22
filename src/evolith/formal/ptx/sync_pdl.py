"""PTX CFG may-reach sync/PDL audit and whole-kernel synchronization discipline."""

from __future__ import annotations

from collections import deque

from evolith.core.register_wall import evaluate_setmaxnreg_pool_conservation
from evolith.formal.ptx.cfg import (
    _branch_edge_fact,
    _build_kernel_cfg,
    _compute_branch_leader_guards,
    _compute_nodes_reaching_before_thread_sync_fence,
    _filter_killed_by_fence,
    _GuardFact,
    _inline_leader_guard_origin,
    _is_barrier_or_sync_opcode,
    _is_thread_handoff_sync_opcode,
    _MayReachSyncState,
    _origin_indices,
    _parse_predicate_token,
    _reg_depends_on_lane_divergence,
)
from evolith.formal.ptx.clc_inval import _audit_clc_and_mbarrier_inval_hazards
from evolith.formal.ptx.mbarrier_tma import (
    _audit_tma_ring_reacquire_and_piecewise_tx,
    _compute_confirmed_mbar_wait_edges,
    _compute_stale_single_def_folds,
)
from evolith.formal.ptx.parser import (
    _FP_CONTRACTION_OP_RE,
    _UNMODELED_OPCODE_PREFIXES,
    PtxHazardKind,
    PtxSafetyFinding,
    _parse_int_lit,
    _PtxKernel,
    _PtxStmt,
    _resolve_label_for_stmt,
    _stmt_defined_regs,
)
from evolith.formal.ptx.write_confinement import (
    _audit_kernel_write_confinement_and_non_vacuity,
    _is_compile_time_const_operand,
)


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
    stale_folds = _compute_stale_single_def_folds(stmts, defs_all, succs)
    branch_leader_guards = _compute_branch_leader_guards(kernel, defs_all)
    all_lane_wait_edges, any_lane_wait_edges = _compute_confirmed_mbar_wait_edges(
        kernel,
        defs_all=defs_all,
        branch_leader_guards=branch_leader_guards,
        succs=succs,
        stale_folds=stale_folds,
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

    # 5. `[Evolith-PTX-06]` Divergent `bra.uni`/`ret.uni` (`T1286`):
    #    (CLC `get_first_ctaid` `E4-clcpred` provenance & `[Evolith-PTX-15]` are audited via CFG dataflow below)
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

        is_global_or_generic_fp_atomic = (
            op.startswith(("atom.", "red."))
            and not any(sp in op for sp in (".shared", ".local", ".param"))
            and any(ft in op for ft in _fp_atomic_types)
        ) or (
            op.startswith("cp.reduce.async.bulk")
            and ".global.shared" in op
            and any(ft in op for ft in _fp_atomic_types)
        )
        if is_global_or_generic_fp_atomic:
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
            stale_folds=stale_folds,
        )
    )

    # 8b. `[Evolith-PTX-06]` CLC `E4-clcpred` provenance & `[Evolith-PTX-15]` CLC async / `mbarrier.inval` hazards:
    findings.extend(
        _audit_clc_and_mbarrier_inval_hazards(
            kernel,
            defs_all=defs_all,
            succs=succs,
            any_lane_wait_edges=any_lane_wait_edges,
            branch_leader_guards=branch_leader_guards,
            stale_folds=stale_folds,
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

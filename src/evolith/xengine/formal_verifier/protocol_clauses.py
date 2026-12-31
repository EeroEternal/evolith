"""vstack-style Formal Verification & Source-Calibrated Gate for Evolith × xengine.

Implements strict fail-stop (fail-closed) static & SMT verification anchored to
real candidate source files (supporting both split ``csrc/`` files in ``g0013+``
and legacy inline ``_CPP_SOURCE`` / ``_CUDA_SOURCE`` strings in ``g0001``–``g0012``),
plus honest capability boundaries for design-level protocol state machines:

1. ``STATIC_PXB_RING_BYTES_BOUND`` (Exact AST evaluation + consensus check, enforced):
   Evaluates ``HostMappedShmAllReduce._init_pxb_ipc`` directly from Python AST
   with zero silent fallback defaults. Verifies 4 KiB alignment, ``dist.all_gather``
   TP=8 allocation/open consensus before ``self._pxb_enabled = True``, and static
   PXB IPC ring footprint ``<= 180 MiB`` (catching historical ``g0001`` 320.125 MiB
   and ``g0002`` 240.125 MiB Rank-6 OOMs). Note: bounds the static IPC ring buffer
   only, not dynamic model activation allocations.
2. ``Z3_FUSED_AR_3WAY_SOUNDNESS`` (Z3 SMT-LIB2 cross-language proof, enforced):
   Extracts exact guards across Python ``can_fuse_add_rmsnorm`` (``.py``),
   C++ ``launch_shm_v5_[pxb_]allreduce_add_rmsnorm`` (``.cpp``), and CUDA
   ``launch_shm_v5_allreduce_add_rmsnorm_cuda`` + ``launch_shm_v5_allreduce_cuda``
   (``.cu``). Fails closed if any expected function or guard expression cannot be
   parsed. Proves over all valid ``(rows, hidden, blocks, threads, world_size, pxb)``:
   - ``PyCanFuse => CppPrecond`` (catching ``g0004`` / ``g0009`` ``eff_blocks % rows`` drift),
   - ``PyCanFuse => (py_eff_blocks == cu_fused_launch_blocks)``, and
   - ``cu_ar_small_pxb <=> cu_fused_small_pxb`` when dual-grid ``small_pxb`` is active
     on both launchers (catching ``g0010`` ``10240 vs 40960`` ``control`` lockstep crash).
3. ``SM_DOUBLE_BUFFER_RING_MODEL`` & ``SM_KV_PREFIX_SPEC_MODEL`` (Explicit-state BFS,
   ``MODEL_ONLY``, non-gating):
   Reference protocol state machines for async double-buffer slot parity and
   APC/speculative KV page conservation. Explicitly marked ``enforced=False`` and
   ``verdict="MODEL_ONLY"`` because candidate Rust/Python write sites are not yet
   writer-census anchored to state transitions.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

from evolith.formal import (
    ClauseResult,
)


def model_check_double_buffer_ring(
    *,
    num_slots: int = 2,
    max_inflight_steps: int = 2,
    enforce_slot_wait: bool = True,
    enforce_allgather_pxb_consensus: bool = True,
    max_steps: int = 5,
    enforced: bool = False,
    anchored_sites: list[str] | None = None,
) -> ClauseResult:
    """Reference explicit-state BFS protocol model for double-buffer parity & TP8 consensus."""
    init_slots = tuple(("free", -1) for _ in range(num_slots))
    init_states = []
    for all_ranks_alloc_ok in (True, False):
        if enforce_allgather_pxb_consensus:
            rank0_pxb = all_ranks_alloc_ok
            rank1_pxb = all_ranks_alloc_ok
        else:
            rank0_pxb = True
            rank1_pxb = all_ranks_alloc_ok
        init_states.append((0, 0, 0, init_slots, (rank0_pxb, rank1_pxb)))

    visited: set[tuple[Any, ...]] = set(init_states)
    queue: deque[tuple[tuple[Any, ...], tuple[str, ...]]] = deque((st, ()) for st in init_states)

    while queue:
        state, trace = queue.popleft()
        n_launch, n_gpu, n_fin, slots, (r0_pxb, r1_pxb) = state

        if r0_pxb != r1_pxb:
            return ClauseResult(
                clause_id="SM_DOUBLE_BUFFER_RING_MODEL",
                pillar="Agreement",
                method="explicit_bfs_model",
                enforced=enforced,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites or [],
                explored_states=len(visited),
                counterexample=(
                    f"TP8 Agreement violated: rank0_pxb={r0_pxb} != rank1_pxb={r1_pxb} "
                    f"after trace={list(trace)}"
                ),
            )

        within_window = ((n_launch - n_fin) < max_inflight_steps) if enforce_slot_wait else True
        if n_launch < max_steps and within_window:
            s_idx = n_launch % num_slots
            slot_state, prev_step = slots[s_idx]
            can_acquire = (slot_state == "free") if enforce_slot_wait else True
            if can_acquire:
                if slot_state != "free":
                    return ClauseResult(
                        clause_id="SM_DOUBLE_BUFFER_RING_MODEL",
                        pillar="Isolation",
                        method="explicit_bfs_model",
                        enforced=enforced,
                        verdict="VIOLATION",
                        passed=False,
                        anchored_sites=anchored_sites or [],
                        explored_states=len(visited),
                        counterexample=(
                            f"WAR hazard on slot[{s_idx}]: launch(step={n_launch}) overwrote "
                            f"{slot_state}(step={prev_step}); trace={[*trace, f'launch({n_launch})']}"
                        ),
                    )
                next_slots = list(slots)
                next_slots[s_idx] = ("inflight_gpu", n_launch)
                nxt = (n_launch + 1, n_gpu, n_fin, tuple(next_slots), (r0_pxb, r1_pxb))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*trace, f"launch({n_launch})")))

        if n_gpu < n_launch:
            s_idx = n_gpu % num_slots
            slot_state, owner_step = slots[s_idx]
            if slot_state == "inflight_gpu" and owner_step == n_gpu:
                next_slots = list(slots)
                next_slots[s_idx] = ("await_finish", n_gpu)
                nxt = (n_launch, n_gpu + 1, n_fin, tuple(next_slots), (r0_pxb, r1_pxb))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*trace, f"gpu_done({n_gpu})")))

        if n_fin < n_gpu:
            s_idx = n_fin % num_slots
            slot_state, owner_step = slots[s_idx]
            if slot_state == "await_finish" and owner_step == n_fin:
                next_slots = list(slots)
                next_slots[s_idx] = ("free", -1)
                nxt = (n_launch, n_gpu, n_fin + 1, tuple(next_slots), (r0_pxb, r1_pxb))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*trace, f"finish({n_fin})")))

    return ClauseResult(
        clause_id="SM_DOUBLE_BUFFER_RING_MODEL",
        pillar="Isolation",
        method="explicit_bfs_model",
        enforced=enforced,
        verdict="PASS" if enforced else "MODEL_ONLY",
        passed=True,
        anchored_sites=anchored_sites or [],
        explored_states=len(visited),
        detail="Design-level protocol model (not writer-census anchored to candidate code; non-gating)",
    )


def model_check_kv_prefix_spec_lifecycle(
    *,
    total_pages: int = 4,
    trim_kv_leases_on_spec_rewind: bool = True,
    guard_zero_init_restore_slot: bool = True,
    release_checkpoint_on_cancel: bool = True,
    enforced: bool = False,
    anchored_sites: list[str] | None = None,
) -> ClauseResult:
    """Reference explicit-state BFS protocol model for APC + speculative KV page leases."""
    init_states = [
        ("idle", False, 0, 0, 0, total_pages, 0, 0),
        ("idle", True, 0, 0, 0, total_pages, 0, -1),
    ]
    visited: set[tuple[Any, ...]] = set(init_states)
    queue: deque[tuple[tuple[Any, ...], tuple[str, ...]]] = deque((st, ()) for st in init_states)

    while queue:
        st, trace = queue.popleft()
        phase, apc_on, p_len, pref_p, kv_p, free_p, ckpt, raw_slot = st

        if p_len != pref_p + kv_p:
            return ClauseResult(
                clause_id="SM_KV_PREFIX_SPEC_MODEL",
                pillar="Conservation",
                method="explicit_bfs_model",
                enforced=enforced,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites or [],
                explored_states=len(visited),
                counterexample=(
                    f"Page lease mismatch: page_ids_len={p_len} != prefix_lease({pref_p}) + "
                    f"kv_leases({kv_p}); trace={list(trace)}"
                ),
            )

        if free_p + pref_p + kv_p != total_pages:
            return ClauseResult(
                clause_id="SM_KV_PREFIX_SPEC_MODEL",
                pillar="Conservation",
                method="explicit_bfs_model",
                enforced=enforced,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites or [],
                explored_states=len(visited),
                counterexample=(
                    f"Physical KV pool leak/overcommit: free({free_p}) + prefix({pref_p}) + "
                    f"kv({kv_p}) != total({total_pages}); trace={list(trace)}"
                ),
            )

        would_restore = (apc_on and raw_slot >= 0) if guard_zero_init_restore_slot else (raw_slot >= 0)
        if would_restore and not apc_on:
            return ClauseResult(
                clause_id="SM_KV_PREFIX_SPEC_MODEL",
                pillar="Isolation",
                method="explicit_bfs_model",
                enforced=enforced,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites or [],
                explored_states=len(visited),
                counterexample=(
                    f"Zero-init SHM sentinel collision: restore triggered at raw_slot={raw_slot} "
                    f"with apc_enabled=False; trace={list(trace)}"
                ),
            )

        if phase == "retired" and (p_len != 0 or free_p != total_pages or ckpt != 0):
            return ClauseResult(
                clause_id="SM_KV_PREFIX_SPEC_MODEL",
                pillar="Finality",
                method="explicit_bfs_model",
                enforced=enforced,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites or [],
                explored_states=len(visited),
                counterexample=(
                    f"Post-retirement leak: p_len={p_len}, free_pages={free_p}/{total_pages}, "
                    f"ckpt={ckpt}; trace={list(trace)}"
                ),
            )

        transitions: list[tuple[str, tuple[Any, ...]]] = []
        if phase == "idle" and free_p >= 2:
            transitions.append(
                (
                    "admit_prefill_2pages",
                    ("prefilled", apc_on, 2, 0, 2, free_p - 2, 1 if apc_on else 0, 0),
                )
            )
        elif phase == "prefilled":
            if apc_on and kv_p >= 1:
                transitions.append(
                    (
                        "promote_completed_prefix",
                        ("promoted", apc_on, p_len, pref_p + 1, kv_p - 1, free_p, ckpt, raw_slot),
                    )
                )
            rem_ckpt = 0 if release_checkpoint_on_cancel else ckpt
            transitions.append(
                ("cancel_prefill", ("retired", apc_on, 0, 0, 0, total_pages, rem_ckpt, -1))
            )
        elif phase == "promoted":
            if free_p >= 1:
                transitions.append(
                    (
                        "spec_draft_cross_page",
                        ("drafted", apc_on, p_len + 1, pref_p, kv_p + 1, free_p - 1, ckpt, raw_slot),
                    )
                )
            transitions.append(
                (
                    "compact_context_rewrite",
                    ("prefilled", apc_on, 1, 0, 1, total_pages - 1, ckpt, raw_slot),
                )
            )
            rem_ckpt = 0 if release_checkpoint_on_cancel else ckpt
            transitions.append(
                ("cancel_promoted", ("retired", apc_on, 0, 0, 0, total_pages, rem_ckpt, -1))
            )
        elif phase == "drafted":
            new_kv_p = (kv_p - 1) if trim_kv_leases_on_spec_rewind else kv_p
            new_free_p = (free_p + 1) if trim_kv_leases_on_spec_rewind else free_p
            transitions.append(
                (
                    "spec_reject_cross_page_rewind",
                    ("promoted", apc_on, p_len - 1, pref_p, new_kv_p, new_free_p, ckpt, raw_slot),
                )
            )
            rem_ckpt = 0 if release_checkpoint_on_cancel else ckpt
            transitions.append(
                ("cancel_drafted", ("retired", apc_on, 0, 0, 0, total_pages, rem_ckpt, -1))
            )

        for act_name, nxt in transitions:
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, (*trace, act_name)))

    return ClauseResult(
        clause_id="SM_KV_PREFIX_SPEC_MODEL",
        pillar="Conservation",
        method="explicit_bfs_model",
        enforced=enforced,
        verdict="PASS" if enforced else "MODEL_ONLY",
        passed=True,
        anchored_sites=anchored_sites or [],
        explored_states=len(visited),
        detail="Design-level protocol model (not writer-census anchored to candidate code; non-gating)",
    )


def _extract_rust_fn_body(source: str, fn_name: str) -> str | None:
    """Extract the balanced `{...}` body of a Rust function `fn <fn_name>(...)`."""
    match = re.search(rf"\bfn\s+{re.escape(fn_name)}\s*(?:<[^>]*>)?\s*\(", source)
    if not match:
        return None
    brace_start = source.find("{", match.end())
    if brace_start < 0:
        return None
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace_start : idx + 1]
    return None


def verify_rust_ledger_writer_census(
    candidate_dir: Path,
    *,
    clause_cls: type[ClauseResult],
    enforce_protocol_models: bool = False,
) -> ClauseResult:
    """Fast (<10ms) static writer-census anchoring Rust scheduler & ledger safety invariants.

    Verifies without requiring `cargo`:
    1. `crates/xe-kv/src/ledger.rs` preserves `KvPageState::Draining` fence handling
       in `cancel_private_page` and `finish_slot`.
    2. `crates/xe-scheduler/src/serving.rs` `rewind_rejected_suffix_pages` preserves
       prefix-lease conservation (`prefix_lease`), ledger cancellation (`cancel_private_page`),
       and atomic dirty-slot marking (`clear_suffix` / `mark_dirty_pt_slot`).
    """
    rel_ledger = "crates/xe-kv/src/ledger.rs"
    rel_sched = "crates/xe-scheduler/src/serving.rs"
    ledger_path = candidate_dir / rel_ledger
    sched_path = candidate_dir / rel_sched

    has_ledger = ledger_path.is_file()
    has_sched = sched_path.is_file()
    if not has_ledger and not has_sched:
        if enforce_protocol_models:
            return clause_cls(
                clause_id="STATIC_RUST_LEDGER_WRITER_CENSUS",
                pillar="Isolation",
                method="rust_static_writer_census",
                enforced=True,
                verdict="INCONCLUSIVE_MISSING_FILE",
                passed=False,
                anchored_sites=[f"{rel_ledger}:1", f"{rel_sched}:1"],
                counterexample=(
                    "enforce_protocol_models=True requires Rust ledger/scheduler sources for writer-census"
                ),
            )
        return clause_cls(
            clause_id="STATIC_RUST_LEDGER_WRITER_CENSUS",
            pillar="Isolation",
            method="rust_static_writer_census",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[],
            detail="Candidate tree contains neither crates/xe-kv/src/ledger.rs nor crates/xe-scheduler/src/serving.rs",
        )

    anchored: list[str] = []
    violations: list[str] = []
    checked_any_fn = False

    if has_ledger:
        ledger_src = ledger_path.read_text(encoding="utf-8", errors="replace")
        cancel_body = _extract_rust_fn_body(ledger_src, "cancel_private_page")
        finish_body = _extract_rust_fn_body(ledger_src, "finish_slot")
        if cancel_body is not None or finish_body is not None or enforce_protocol_models:
            anchored.append(f"{rel_ledger}:1")
            checked_any_fn = True
            if cancel_body is None or "KvPageState::Draining" not in cancel_body:
                violations.append(
                    "[FV-WC-01] `crates/xe-kv/src/ledger.rs::cancel_private_page` missing `KvPageState::Draining` "
                    "fence transition | allows premature KV page reuse while GPU/DMA step is in flight "
                    "| Fix: transition fenced pages to `KvPageState::Draining { fence }` until `finish_slot`."
                )
            if finish_body is None or "KvPageState::Draining" not in finish_body:
                violations.append(
                    "[FV-WC-02] `crates/xe-kv/src/ledger.rs::finish_slot` missing `KvPageState::Draining` "
                    "release transition | leaks draining KV pages permanently after GPU completion "
                    "| Fix: retire `Draining` pages bound to the finished `SlotToken` back to `Free`."
                )

    if has_sched:
        sched_src = sched_path.read_text(encoding="utf-8", errors="replace")
        rewind_body = _extract_rust_fn_body(sched_src, "rewind_rejected_suffix_pages")
        if rewind_body is not None or enforce_protocol_models:
            anchored.append(f"{rel_sched}:1")
            checked_any_fn = True
            if rewind_body is None:
                violations.append(
                    "[FV-WC-03] `crates/xe-scheduler/src/serving.rs` missing `rewind_rejected_suffix_pages` "
                    "| cannot verify speculative cross-page KV conservation "
                    "| Fix: preserve `rewind_rejected_suffix_pages` with prefix-lease accounting."
                )
            else:
                if "prefix_lease" not in rewind_body:
                    violations.append(
                        "[FV-WC-04] `rewind_rejected_suffix_pages` omits `prefix_lease` accounting "
                        "| leaks physical KV pages on cross-page speculative rejection after prefix promotion "
                        "| Fix: compute `keep_private = needed_pages.saturating_sub(prefix_pages)`."
                    )
                if "cancel_private_page" not in rewind_body:
                    violations.append(
                        "[FV-WC-05] `rewind_rejected_suffix_pages` omits `cancel_private_page` ledger notification "
                        "| desynchronizes `XeLedger` ownership counts from truncated `kv_leases` "
                        "| Fix: call `l.cancel_private_page(pid, seq.request_id as u64)` for every truncated lease."
                    )
                if "clear_suffix" not in rewind_body and "mark_dirty_pt_slot" not in rewind_body:
                    violations.append(
                        "[FV-WC-06] `rewind_rejected_suffix_pages` mutates page table without dirty-slot sync "
                        "| leaves stale GPU SHM page table entries after speculative rejection "
                        "| Fix: clear suffix pages through `ShadowPageTableHandle::clear_suffix(...)`."
                    )

    if not checked_any_fn:
        return clause_cls(
            clause_id="STATIC_RUST_LEDGER_WRITER_CENSUS",
            pillar="Isolation",
            method="rust_static_writer_census",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[],
            detail="Candidate Rust stub does not define ledger/rewind entrypoints",
        )

    if violations:
        return clause_cls(
            clause_id="STATIC_RUST_LEDGER_WRITER_CENSUS",
            pillar="Isolation",
            method="rust_static_writer_census",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=anchored,
            counterexample="\n".join(violations),
        )
    return clause_cls(
        clause_id="STATIC_RUST_LEDGER_WRITER_CENSUS",
        pillar="Isolation",
        method="rust_static_writer_census",
        enforced=True,
        verdict="PROVED",
        passed=True,
        anchored_sites=anchored,
        detail="Rust XeLedger Draining fences & scheduler rewind writer-census invariants verified",
    )


def verify_xe_ledger_trace_conformance(
    candidate_dir: Path,
    *,
    clause_cls: type[ClauseResult],
    enforce_protocol_models: bool = False,
    timeout_sec: float = 90.0,
) -> ClauseResult:
    """Candidate-anchored VS-1 trace validation against real Rust `crates/xe-kv/src/ledger.rs`.

    Unlike the design-only `SM_*_MODEL` clauses, this gate executes the candidate's
    actual compiled Rust `xe-kv` ledger trace emitter (`xe_ledger_emit_verification_traces`)
    and independently validates every emitted `XE_LEDGER_TRACE_JSON:` event against
    all six VS-1 safety invariants + mandatory anti-vacuity witness coverage.
    """
    from evolith.core.formal_replay import validate_xe_ledger_traces

    rel_ledger = "crates/xe-kv/src/ledger.rs"
    rel_sched = "crates/xe-scheduler/src/serving.rs"
    rel_sched_tests = "crates/xe-scheduler/src/serving/tests.rs"
    ledger_path = candidate_dir / rel_ledger
    cargo_toml = candidate_dir / "Cargo.toml"

    if not ledger_path.is_file() or not cargo_toml.is_file():
        if enforce_protocol_models:
            return clause_cls(
                clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                pillar="Isolation",
                method="rust_cargo_trace_replay",
                enforced=True,
                verdict="INCONCLUSIVE_MISSING_FILE",
                passed=False,
                anchored_sites=[f"{rel_ledger}:1"],
                counterexample=(
                    f"enforce_protocol_models=True requires candidate {rel_ledger} and Cargo.toml "
                    "(refusing vacuous protocol pass)"
                ),
            )
        return clause_cls(
            clause_id="TRACE_XE_LEDGER_CONFORMANCE",
            pillar="Isolation",
            method="rust_cargo_trace_replay",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_ledger}:1"],
            detail="Candidate tree does not contain crates/xe-kv/src/ledger.rs",
        )

    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        if enforce_protocol_models:
            return clause_cls(
                clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                pillar="Isolation",
                method="rust_cargo_trace_replay",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=[f"{rel_ledger}:1"],
                counterexample="cargo binary not found; cannot execute candidate XeLedger trace replay",
            )
        return clause_cls(
            clause_id="TRACE_XE_LEDGER_CONFORMANCE",
            pillar="Isolation",
            method="rust_cargo_trace_replay",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_ledger}:1"],
            detail="cargo binary not installed; XeLedger trace replay skipped",
        )

    # Always run VS-1 xe-kv ledger trace emitter; when candidate also includes the VS-2
    # scheduler-anchored emitter, run BOTH so serving.rs / prefix_cache.rs mutations are
    # directly validated against XeLedger invariants.
    trace_cmds: list[tuple[str, list[str]]] = [
        (
            "xe-kv",
            [
                cargo_bin,
                "test",
                "-p",
                "xe-kv",
                "xe_ledger_emit_verification_traces",
                "--",
                "--nocapture",
            ],
        )
    ]
    anchored_sites = [f"{rel_ledger}:1"]
    sched_tests_path = candidate_dir / rel_sched_tests
    if sched_tests_path.is_file():
        try:
            sched_tests_text = sched_tests_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            sched_tests_text = ""
        if "xe_scheduler_emit_ledger_verification_traces" in sched_tests_text:
            trace_cmds.append(
                (
                    "xe-scheduler",
                    [
                        cargo_bin,
                        "test",
                        "-p",
                        "xe-scheduler",
                        "xe_scheduler_emit_ledger_verification_traces",
                        "--",
                        "--nocapture",
                    ],
                )
            )
            anchored_sites.append(f"{rel_sched}:1")

    all_lines: list[str] = []
    executed_crates: list[str] = []
    for crate_name, cmd in trace_cmds:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(candidate_dir),
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return clause_cls(
                clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                pillar="Isolation",
                method="rust_cargo_trace_replay",
                enforced=True,
                verdict="INCONCLUSIVE_TIMEOUT",
                passed=False,
                anchored_sites=anchored_sites,
                counterexample=(
                    f"Candidate {crate_name} XeLedger trace emission timed out after {timeout_sec:.1f}s"
                ),
            )

        crate_lines = (proc.stdout + "\n" + proc.stderr).splitlines()
        if proc.returncode != 0:
            trace_res = validate_xe_ledger_traces(crate_lines, require_witness_coverage=False)
            if trace_res.verdict == "VIOLATION":
                return clause_cls(
                    clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                    pillar="Isolation",
                    method="rust_cargo_trace_replay",
                    enforced=True,
                    verdict="VIOLATION",
                    passed=False,
                    anchored_sites=anchored_sites,
                    explored_states=trace_res.events_checked,
                    counterexample=f"[{crate_name}] {trace_res.violated_invariant}: {trace_res.counterexample}",
                )
            tail = "\n".join(crate_lines[-8:])[:360]
            return clause_cls(
                clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                pillar="Isolation",
                method="rust_cargo_trace_replay",
                enforced=True,
                verdict="VIOLATION",
                passed=False,
                anchored_sites=anchored_sites,
                counterexample=f"Candidate {crate_name} XeLedger trace test failed (rc={proc.returncode}): {tail}",
            )
        # Validate each crate's emitted trace stream individually so neither can be vacuous.
        crate_res = validate_xe_ledger_traces(crate_lines, require_witness_coverage=True)
        if not crate_res.passed:
            return clause_cls(
                clause_id="TRACE_XE_LEDGER_CONFORMANCE",
                pillar="Isolation",
                method="rust_cargo_trace_replay",
                enforced=True,
                verdict="VIOLATION" if crate_res.verdict == "VIOLATION" else "INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=anchored_sites,
                explored_states=crate_res.events_checked,
                counterexample=(
                    f"[{crate_name}] {crate_res.violated_invariant}: {crate_res.counterexample}"
                    if crate_res.violated_invariant
                    else f"[{crate_name}] {crate_res.counterexample or 'XeLedger trace validation failed'}"
                ),
            )
        all_lines.extend(crate_lines)
        executed_crates.append(crate_name)

    trace_res = validate_xe_ledger_traces(all_lines, require_witness_coverage=True)
    if trace_res.passed:
        return clause_cls(
            clause_id="TRACE_XE_LEDGER_CONFORMANCE",
            pillar="Isolation",
            method="rust_cargo_trace_replay",
            enforced=True,
            verdict="CLOSED_TRACE",
            passed=True,
            anchored_sites=anchored_sites,
            explored_states=trace_res.events_checked,
            detail=(
                f"Validated {trace_res.events_checked} real Rust XeLedger trace events across "
                f"{trace_res.traces_checked} trace(s) ({'+'.join(executed_crates)}); "
                f"coverage={trace_res.witness_coverage}"
            ),
        )

    return clause_cls(
        clause_id="TRACE_XE_LEDGER_CONFORMANCE",
        pillar="Isolation",
        method="rust_cargo_trace_replay",
        enforced=True,
        verdict="VIOLATION" if trace_res.verdict == "VIOLATION" else "INCONCLUSIVE_PARSE_ERROR",
        passed=False,
        anchored_sites=anchored_sites,
        explored_states=trace_res.events_checked,
        counterexample=(
            f"{trace_res.violated_invariant}: {trace_res.counterexample}"
            if trace_res.violated_invariant
            else (trace_res.counterexample or "XeLedger trace validation failed")
        ),
    )


# ---------------------------------------------------------------------------
# Top-Level Candidate Gate & Real Source / Historical Calibration
# ---------------------------------------------------------------------------

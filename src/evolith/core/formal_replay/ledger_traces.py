"""Bounded Explicit-State Protocol Verification + SHA-256 Trace Replay & Mutant Calibration.

Upgrades Evolith's protocol models from design-only (`MODEL_ONLY`) to RSInfer-style
closed-loop protocol verification:
1. Normal Models: exhaustive BFS state exploration with zero invariant violations.
2. Directed Bug Mutants: each mutant MUST violate its exact expected invariant ID
   (arbitrary crashes or different invariants fail calibration).
3. Reachability Witnesses: prove the model is non-vacuous by generating concrete
   witness traces with SHA-256 digests.
4. Real Handler Trace Replay + In-Memory Guard Mutation: replays witness and
   mutant counterexample traces step-by-step against real Python runtime state
   handlers (`DoubleBufferSlotTracker`, `KvPrefixSpecLedger`, and
   `WorkbenchTxParticipant`) and verifies in-memory guard removal is 100% caught.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

# Phase 3 (Issue #38 / VS-1): Candidate-Anchored Rust XeLedger Trace Validator
# ============================================================================

XE_LEDGER_TRACE_PREFIX = "XE_LEDGER_TRACE_JSON:"


class XeLedgerTraceValidationResult(BaseModel):
    """Result of replaying real Rust `XeLedger` traces against independent VS-1 invariants."""

    passed: bool
    verdict: str  # "CLOSED_TRACE" | "VIOLATION" | "INCONCLUSIVE_VACUOUS_TRACE" | "INCONCLUSIVE_PARSE_ERROR"
    traces_checked: int = 0
    events_checked: int = 0
    violated_invariant: str | None = None
    counterexample: str | None = None
    witness_coverage: dict[str, int] = Field(default_factory=dict)


def validate_xe_ledger_traces(
    raw_lines: list[str],
    *,
    require_witness_coverage: bool = True,
) -> XeLedgerTraceValidationResult:
    """Validate structured `XE_LEDGER_TRACE_JSON:{...}` lines emitted by candidate `xe-kv`.

    Independently replays every event through a Python shadow ledger and checks
    six VS-1 safety invariants plus mandatory anti-vacuity witness coverage:
    1. ``INV_PAGE_CONSERVATION``: ``free + private + shared + draining + quarantined == capacity``.
    2. ``INV_NO_PREMATURE_FREE_WHILE_INFLIGHT``: ``cancel_inflight`` MUST move the page
       to ``Draining`` (never increasing ``free`` while a slot fence is active).
    3. ``INV_NO_CROSS_REQUEST_REUSE_BEFORE_FENCE``: ``allocate_private`` MUST NOT hand
       out a page currently in ``draining``, ``quarantined``, or active ``private``.
    4. ``INV_QUARANTINE_FINALITY``: ``quarantine_page`` is irreversible (page never
       re-allocated or drained to ``Free``; ``quarantined`` count never decreases).
    5. ``INV_SLOT_DOUBLE_BUFFER_ISOLATION``: ``0 <= inflight_slots <= num_slots``,
       no WAR overwrite on busy slot, monotonic ``(slot, generation)`` per slot.
    6. ``INV_ZERO_RESTORE_SENTINEL_ISOLATION``: when ``apc_enabled`` is False,
       ``raw_restore_slot`` MUST be ``-1`` (never ``>= 0``).
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in raw_lines:
        idx = line.find(XE_LEDGER_TRACE_PREFIX)
        if idx < 0:
            continue
        payload_str = line[idx + len(XE_LEDGER_TRACE_PREFIX) :].strip()
        try:
            ev = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            return XeLedgerTraceValidationResult(
                passed=False,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                counterexample=f"Malformed XeLedger trace JSON: {exc}",
            )
        if not isinstance(ev, dict) or "trace_id" not in ev or "action" not in ev:
            return XeLedgerTraceValidationResult(
                passed=False,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                counterexample=f"Missing required trace fields in event: {ev!r}",
            )
        grouped.setdefault(str(ev["trace_id"]), []).append(ev)

    if not grouped:
        return XeLedgerTraceValidationResult(
            passed=False,
            verdict="INCONCLUSIVE_VACUOUS_TRACE",
            counterexample="Candidate emitted zero XE_LEDGER_TRACE_JSON records (vacuous trace)",
        )

    coverage: dict[str, int] = {
        "cancel_inflight": 0,
        "drained_to_free": 0,
        "quarantine_page": 0,
        "restore_slot_guard": 0,
    }
    total_events = 0

    for trace_id, events in grouped.items():
        events_sorted = sorted(events, key=lambda e: int(e.get("seq", -1)))
        # Per-trace independent shadow state
        prev_counts: dict[str, int] | None = None
        draining_pages: dict[int, tuple[int, int]] = {}
        quarantined_pages: set[int] = set()
        private_owners: dict[int, int] = {}
        private_fences: dict[int, tuple[int, int]] = {}
        slot_states: dict[int, tuple[str, int]] = {}  # slot -> (state, gen)

        for expected_seq, ev in enumerate(events_sorted):
            total_events += 1
            seq = int(ev.get("seq", -1))
            if seq != expected_seq:
                return XeLedgerTraceValidationResult(
                    passed=False,
                    verdict="INCONCLUSIVE_PARSE_ERROR",
                    traces_checked=len(grouped),
                    events_checked=total_events,
                    counterexample=f"trace={trace_id}: non-contiguous seq {seq} != {expected_seq}",
                )

            action = str(ev["action"])
            if action in coverage:
                coverage[action] += 1

            free_c = int(ev["free"])
            priv_c = int(ev["private"])
            sh_c = int(ev["shared"])
            drain_c = int(ev["draining"])
            quar_c = int(ev["quarantined"])
            cap = int(ev["capacity"])
            inflight_slots = int(ev["inflight_slots"])
            num_slots = int(ev["num_slots"])
            apc_on = bool(ev["apc_enabled"])
            raw_slot = int(ev["raw_restore_slot"])
            pid = ev.get("page_id")
            req_id = ev.get("req_id")
            slot = ev.get("slot")
            gen = ev.get("generation")

            # Invariant 1: 5-state physical page conservation
            if (
                min(free_c, priv_c, sh_c, drain_c, quar_c) < 0
                or free_c + priv_c + sh_c + drain_c + quar_c != cap
            ):
                return XeLedgerTraceValidationResult(
                    passed=False,
                    verdict="VIOLATION",
                    traces_checked=len(grouped),
                    events_checked=total_events,
                    violated_invariant="INV_PAGE_CONSERVATION",
                    counterexample=(
                        f"trace={trace_id} seq={seq} action={action}: "
                        f"free({free_c})+private({priv_c})+shared({sh_c})+draining({drain_c})"
                        f"+quarantined({quar_c}) != capacity({cap})"
                    ),
                    witness_coverage=coverage,
                )

            # Invariant 6: Zero-init SHM restore-slot sentinel isolation
            if not apc_on and raw_slot >= 0:
                return XeLedgerTraceValidationResult(
                    passed=False,
                    verdict="VIOLATION",
                    traces_checked=len(grouped),
                    events_checked=total_events,
                    violated_invariant="INV_ZERO_RESTORE_SENTINEL_ISOLATION",
                    counterexample=(
                        f"trace={trace_id} seq={seq} action={action}: "
                        f"raw_restore_slot={raw_slot} >= 0 while apc_enabled=False"
                    ),
                    witness_coverage=coverage,
                )

            # Invariant 5: Double-buffer slot bounds & generation monotonicity
            if inflight_slots < 0 or inflight_slots > num_slots:
                return XeLedgerTraceValidationResult(
                    passed=False,
                    verdict="VIOLATION",
                    traces_checked=len(grouped),
                    events_checked=total_events,
                    violated_invariant="INV_SLOT_DOUBLE_BUFFER_ISOLATION",
                    counterexample=(
                        f"trace={trace_id} seq={seq} action={action}: "
                        f"inflight_slots={inflight_slots} exceeds num_slots={num_slots}"
                    ),
                    witness_coverage=coverage,
                )

            if prev_counts is not None and quar_c < prev_counts["quarantined"]:
                return XeLedgerTraceValidationResult(
                    passed=False,
                    verdict="VIOLATION",
                    traces_checked=len(grouped),
                    events_checked=total_events,
                    violated_invariant="INV_QUARANTINE_FINALITY",
                    counterexample=(
                        f"trace={trace_id} seq={seq} action={action}: "
                        f"quarantined count decreased {prev_counts['quarantined']} -> {quar_c}"
                    ),
                    witness_coverage=coverage,
                )

            # Action-specific shadow transitions & isolation checks
            if action == "acquire_slot" and slot is not None and gen is not None:
                s_int, g_int = int(slot), int(gen)
                prev_st = slot_states.get(s_int)
                if prev_st is not None and (prev_st[0] != "free" or g_int <= prev_st[1]):
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_SLOT_DOUBLE_BUFFER_ISOLATION",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: WAR/non-monotonic slot acquire "
                            f"slot={s_int} gen={g_int} over {prev_st}"
                        ),
                        witness_coverage=coverage,
                    )
                slot_states[s_int] = ("inflight", g_int)

            elif action == "gpu_done" and slot is not None and gen is not None:
                s_int, g_int = int(slot), int(gen)
                prev_st = slot_states.get(s_int)
                if prev_st != ("inflight", g_int):
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_SLOT_DOUBLE_BUFFER_ISOLATION",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: gpu_done({s_int}, {g_int}) "
                            f"against slot state {prev_st}"
                        ),
                        witness_coverage=coverage,
                    )
                slot_states[s_int] = ("await_finish", g_int)

            elif action == "finish_slot" and slot is not None and gen is not None:
                s_int, g_int = int(slot), int(gen)
                prev_st = slot_states.get(s_int)
                if prev_st != ("await_finish", g_int):
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_SLOT_DOUBLE_BUFFER_ISOLATION",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: finish_slot({s_int}, {g_int}) "
                            f"against slot state {prev_st}"
                        ),
                        witness_coverage=coverage,
                    )
                slot_states[s_int] = ("free", g_int)
                token_pair = (s_int, g_int)
                for p_id in [k for k, v in draining_pages.items() if v == token_pair]:
                    del draining_pages[p_id]
                for p_id in [k for k, v in private_fences.items() if v == token_pair]:
                    del private_fences[p_id]

            elif action == "allocate_private" and pid is not None and req_id is not None:
                p_int, r_int = int(pid), int(req_id)
                if p_int in draining_pages:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_NO_CROSS_REQUEST_REUSE_BEFORE_FENCE",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: allocated page {p_int} to req {r_int} "
                            f"while still Draining on fence {draining_pages[p_int]}"
                        ),
                        witness_coverage=coverage,
                    )
                if p_int in quarantined_pages:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_QUARANTINE_FINALITY",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: quarantined page {p_int} was reallocated "
                            f"to req {r_int}"
                        ),
                        witness_coverage=coverage,
                    )
                if p_int in private_owners:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_NO_CROSS_REQUEST_REUSE_BEFORE_FENCE",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: double allocation of page {p_int} "
                            f"(already owned by req {private_owners[p_int]})"
                        ),
                        witness_coverage=coverage,
                    )
                private_owners[p_int] = r_int

            elif (
                action == "bind_fence" and pid is not None and slot is not None and gen is not None
            ):
                private_fences[int(pid)] = (int(slot), int(gen))

            elif action == "cancel_quiescent" and pid is not None:
                p_int = int(pid)
                if p_int in private_fences:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_NO_PREMATURE_FREE_WHILE_INFLIGHT",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: page {p_int} freed via cancel_quiescent "
                            f"while fence {private_fences[p_int]} was still in-flight"
                        ),
                        witness_coverage=coverage,
                    )
                private_owners.pop(p_int, None)

            elif action == "cancel_inflight" and pid is not None:
                p_int = int(pid)
                if prev_counts is not None and (
                    free_c > prev_counts["free"] or drain_c <= prev_counts["draining"]
                ):
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_NO_PREMATURE_FREE_WHILE_INFLIGHT",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: cancel_inflight on page {p_int} "
                            f"freed page prematurely (free {prev_counts['free']}->{free_c}, "
                            f"draining {prev_counts['draining']}->{drain_c})"
                        ),
                        witness_coverage=coverage,
                    )
                private_owners.pop(p_int, None)
                fence_pair = (
                    (int(slot), int(gen))
                    if (slot is not None and gen is not None)
                    else private_fences.get(p_int, (-1, -1))
                )
                private_fences.pop(p_int, None)
                draining_pages[p_int] = fence_pair

            elif action == "promote_shared" and pid is not None:
                p_int = int(pid)
                if p_int in private_fences:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_NO_PREMATURE_FREE_WHILE_INFLIGHT",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: page {p_int} promoted to Shared "
                            f"while write fence {private_fences[p_int]} was active"
                        ),
                        witness_coverage=coverage,
                    )
                private_owners.pop(p_int, None)

            elif action == "quarantine_page" and pid is not None:
                p_int = int(pid)
                private_owners.pop(p_int, None)
                private_fences.pop(p_int, None)
                draining_pages.pop(p_int, None)
                quarantined_pages.add(p_int)

            elif action == "drained_to_free" and pid is not None:
                p_int = int(pid)
                if p_int in quarantined_pages:
                    return XeLedgerTraceValidationResult(
                        passed=False,
                        verdict="VIOLATION",
                        traces_checked=len(grouped),
                        events_checked=total_events,
                        violated_invariant="INV_QUARANTINE_FINALITY",
                        counterexample=(
                            f"trace={trace_id} seq={seq}: quarantined page {p_int} "
                            "illegally drained back to Free"
                        ),
                        witness_coverage=coverage,
                    )

            prev_counts = {
                "free": free_c,
                "private": priv_c,
                "shared": sh_c,
                "draining": drain_c,
                "quarantined": quar_c,
            }

    if require_witness_coverage:
        missing = [k for k, v in coverage.items() if v < 1]
        if missing:
            return XeLedgerTraceValidationResult(
                passed=False,
                verdict="INCONCLUSIVE_VACUOUS_TRACE",
                traces_checked=len(grouped),
                events_checked=total_events,
                counterexample=(
                    f"Anti-vacuity trace coverage check failed: missing required VS-1 witness "
                    f"event(s) {missing} (observed={coverage})"
                ),
                witness_coverage=coverage,
            )

    return XeLedgerTraceValidationResult(
        passed=True,
        verdict="CLOSED_TRACE",
        traces_checked=len(grouped),
        events_checked=total_events,
        witness_coverage=coverage,
    )


# ============================================================================
# Lachesis `Tools/Cert.lean` Pattern: Search-Independent Witness Certificates
# ============================================================================

ProtocolCertificateDomain = Literal["kv_prefix_spec", "workbench_2pc", "double_buffer_ring"]
ProtocolClaimKind = Literal["admits_safe_run", "not_safe_counterexample"]

_TRUSTED_GUARD_FLAGS: dict[ProtocolCertificateDomain, tuple[str, ...]] = {
    "kv_prefix_spec": (
        "trim_kv_on_rewind",
        "guard_zero_restore_slot",
        "release_ckpt_on_cancel",
    ),
    "workbench_2pc": (
        "require_pause_before_swap",
        "require_graph_recapture_on_fills_or_ver",
        "require_persist_before_commit",
    ),
    "double_buffer_ring": (
        "enforce_slot_wait",
        "enforce_consensus",
    ),
}

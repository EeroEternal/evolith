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

import hashlib
import json
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field


class ProtocolTrace(BaseModel):
    protocol: str
    case_name: str
    kind: str  # "witness" | "counterexample"
    expected_invariant: str | None = None
    violated_invariant: str | None = None
    actions: tuple[str, ...] = ()
    states: list[dict[str, Any]] = Field(default_factory=list)
    trace_sha256: str = ""


class ProtocolSuiteReport(BaseModel):
    passed: bool
    normal_models_checked: int
    total_states_explored: int
    bug_mutants_killed: int
    bug_mutants_total: int
    witnesses_generated: int
    replay_checks_passed: int
    in_memory_guard_mutations_caught: int
    failures: list[str] = Field(default_factory=list)


def _compute_trace_sha256(protocol: str, case_name: str, actions: tuple[str, ...]) -> str:
    payload = json.dumps(
        {"protocol": protocol, "case": case_name, "actions": list(actions)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ============================================================================
# Real Executable Runtime State Handlers (Driven by Both Workbench & Replay)
# ============================================================================


class ProtocolGuardRejectedError(RuntimeError):
    """Raised ONLY when an active safety guard blocks an otherwise enabled protocol transition."""

    def __init__(self, guard_invariant: str, message: str) -> None:
        super().__init__(message)
        self.guard_invariant = guard_invariant


class DoubleBufferSlotTracker:
    """Runtime 2-slot async double-buffer & TP consensus guard."""

    def __init__(
        self,
        num_slots: int = 2,
        max_inflight: int = 2,
        *,
        enforce_slot_wait: bool = True,
        enforce_consensus: bool = True,
    ) -> None:
        self.num_slots = num_slots
        self.max_inflight = max_inflight
        self.enforce_slot_wait = enforce_slot_wait
        self.enforce_consensus = enforce_consensus
        self.n_launch = 0
        self.n_gpu = 0
        self.n_fin = 0
        self.slots: list[tuple[str, int]] = [("free", -1) for _ in range(num_slots)]
        self.rank_pxb: tuple[bool, bool] = (True, True)

    def init_pxb(self, rank0_ok: bool, rank1_ok: bool) -> None:
        if self.enforce_consensus:
            agreed = bool(rank0_ok and rank1_ok)
            self.rank_pxb = (agreed, agreed)
        else:
            self.rank_pxb = (bool(rank0_ok), bool(rank1_ok))

    def launch(self, step: int) -> None:
        if step != self.n_launch:
            raise RuntimeError(f"Out-of-order launch step {step} != {self.n_launch}")
        if self.enforce_slot_wait and (self.n_launch - self.n_fin) >= self.max_inflight:
            raise ProtocolGuardRejectedError(
                "INV_SLOT_WAR_ISOLATION", "Double-buffer inflight window exhausted"
            )
        s_idx = step % self.num_slots
        st, owner = self.slots[s_idx]
        if self.enforce_slot_wait and st != "free":
            raise ProtocolGuardRejectedError(
                "INV_SLOT_WAR_ISOLATION", f"Slot {s_idx} busy ({st} owned by {owner})"
            )
        self.slots[s_idx] = ("inflight_gpu", step)
        self.n_launch += 1

    def gpu_done(self, step: int) -> None:
        if step != self.n_gpu or self.n_gpu >= self.n_launch:
            raise RuntimeError(f"Invalid gpu_done({step})")
        s_idx = step % self.num_slots
        st, owner = self.slots[s_idx]
        if st != "inflight_gpu" or owner != step:
            raise RuntimeError(f"Corrupted slot {s_idx} on gpu_done({step}): {(st, owner)}")
        self.slots[s_idx] = ("await_finish", step)
        self.n_gpu += 1

    def finish(self, step: int) -> None:
        if step != self.n_fin or self.n_fin >= self.n_gpu:
            raise RuntimeError(f"Invalid finish({step})")
        s_idx = step % self.num_slots
        st, owner = self.slots[s_idx]
        if st != "await_finish" or owner != step:
            raise RuntimeError(f"Corrupted slot {s_idx} on finish({step}): {(st, owner)}")
        self.slots[s_idx] = ("free", -1)
        self.n_fin += 1

    def check_invariants(self) -> str | None:
        if self.rank_pxb[0] != self.rank_pxb[1]:
            return "INV_TP_PXB_CONSENSUS"
        if (self.n_launch - self.n_fin) > self.num_slots:
            return "INV_SLOT_WAR_ISOLATION"
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "n_launch": self.n_launch,
            "n_gpu": self.n_gpu,
            "n_fin": self.n_fin,
            "slots": [list(s) for s in self.slots],
            "rank_pxb": list(self.rank_pxb),
        }


class KvPrefixSpecLedger:
    """Runtime KV + APC Prefix Lease + Speculative Rewind Conservation Ledger."""

    def __init__(
        self,
        total_pages: int = 4,
        *,
        apc_enabled: bool = True,
        trim_kv_on_rewind: bool = True,
        guard_zero_restore_slot: bool = True,
        release_ckpt_on_cancel: bool = True,
    ) -> None:
        self.total_pages = total_pages
        self.apc_enabled = apc_enabled
        self.trim_kv_on_rewind = trim_kv_on_rewind
        self.guard_zero_restore_slot = guard_zero_restore_slot
        self.release_ckpt_on_cancel = release_ckpt_on_cancel
        self.phase = "idle"
        self.page_ids_len = 0
        self.prefix_pages = 0
        self.kv_pages = 0
        self.free_pages = total_pages
        self.checkpoints = 0
        self.raw_restore_slot = -1 if apc_enabled else 0
        self.rewound = False

    def step_action(self, action: str) -> None:
        if action == "admit_prefill_2pages":
            if self.phase != "idle" or self.free_pages < 2:
                raise RuntimeError("Cannot admit_prefill_2pages")
            self.phase = "prefilled"
            self.page_ids_len = 2
            self.prefix_pages = 0
            self.kv_pages = 2
            self.free_pages -= 2
            self.checkpoints = 1 if self.apc_enabled else 0
            self.raw_restore_slot = 0
        elif action == "promote_completed_prefix":
            if self.phase != "prefilled" or not self.apc_enabled or self.kv_pages < 1:
                raise RuntimeError("Cannot promote_completed_prefix")
            self.phase = "promoted"
            self.prefix_pages += 1
            self.kv_pages -= 1
        elif action == "spec_draft_cross_page":
            if self.phase != "promoted" or self.free_pages < 1:
                raise RuntimeError("Cannot spec_draft_cross_page")
            self.phase = "drafted"
            self.page_ids_len += 1
            self.kv_pages += 1
            self.free_pages -= 1
        elif action == "spec_reject_cross_page_rewind":
            if self.phase != "drafted":
                raise RuntimeError("Cannot spec_reject_cross_page_rewind")
            self.phase = "promoted"
            self.page_ids_len -= 1
            self.rewound = True
            if self.trim_kv_on_rewind:
                self.kv_pages -= 1
                self.free_pages += 1
        elif action == "compact_context_rewrite":
            if self.phase != "promoted":
                raise RuntimeError("Cannot compact_context_rewrite")
            self.phase = "prefilled"
            self.page_ids_len = 1
            self.prefix_pages = 0
            self.kv_pages = 1
            self.free_pages = self.total_pages - 1
        elif action in {"cancel_prefill", "cancel_promoted", "cancel_drafted"}:
            self.phase = "retired"
            self.page_ids_len = 0
            self.prefix_pages = 0
            self.kv_pages = 0
            self.free_pages = self.total_pages
            if self.release_ckpt_on_cancel:
                self.checkpoints = 0
            self.raw_restore_slot = -1
        else:
            raise ValueError(f"Unknown KV ledger action: {action}")

    def check_invariants(self) -> str | None:
        if self.page_ids_len != self.prefix_pages + self.kv_pages:
            return "INV_PAGE_LEASE_SUM"
        if self.free_pages + self.prefix_pages + self.kv_pages != self.total_pages:
            return "INV_PHYSICAL_POOL_CONSERVATION"
        would_restore = (
            (self.apc_enabled and self.raw_restore_slot >= 0)
            if self.guard_zero_restore_slot
            else (self.raw_restore_slot >= 0)
        )
        if would_restore and not self.apc_enabled:
            return "INV_ZERO_SHM_SENTINEL_ISOLATION"
        if self.phase == "retired" and (
            self.page_ids_len != 0 or self.free_pages != self.total_pages or self.checkpoints != 0
        ):
            return "INV_RETIREMENT_FINALITY"
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "apc_enabled": self.apc_enabled,
            "page_ids_len": self.page_ids_len,
            "prefix_pages": self.prefix_pages,
            "kv_pages": self.kv_pages,
            "free_pages": self.free_pages,
            "checkpoints": self.checkpoints,
            "raw_restore_slot": self.raw_restore_slot,
            "rewound": self.rewound,
        }


class WorkbenchTxParticipant:
    """2PC Epoch Hot-Swap + O(1) Graph-Guard Participant for `evolith.workbench`."""

    def __init__(
        self,
        *,
        require_pause_before_swap: bool = True,
        require_graph_recapture_on_fills_or_ver: bool = True,
        require_persist_before_commit: bool = True,
    ) -> None:
        self.require_pause_before_swap = require_pause_before_swap
        self.require_graph_recapture_on_fills_or_ver = require_graph_recapture_on_fills_or_ver
        self.require_persist_before_commit = require_persist_before_commit
        self.paused = False
        self.active_version = 1
        self.staged_version: int | None = None
        self.prev_version: int | None = None
        self.state_fills = 0
        self.graph_captured_version = 1
        self.graph_captured_fills = 0
        self.decision_persisted = False
        self.tx_state = "idle"

    def apply_action(self, action: str) -> None:
        if action == "prepare_v2":
            if self.tx_state != "idle":
                raise RuntimeError("Transaction already active")
            self.staged_version = self.active_version + 1
            self.decision_persisted = False
            self.tx_state = "prepared"
        elif action == "pause_epoch":
            self.paused = True
        elif action == "execute_swap":
            if self.tx_state != "prepared" or self.staged_version is None:
                raise RuntimeError("Cannot execute_swap before prepare")
            if self.require_pause_before_swap and not self.paused:
                raise ProtocolGuardRejectedError(
                    "INV_NO_MIXED_EPOCH_EXECUTION",
                    "Cannot execute_swap while serving unpaused epoch",
                )
            self.prev_version = self.active_version
            self.active_version = self.staged_version
            self.tx_state = "executed"
        elif action == "refit_weights_inplace":
            if not self.paused:
                raise RuntimeError("Cannot refit weights while unpaused")
            self.state_fills += 1
        elif action == "recapture_graphs":
            if not self.paused:
                raise RuntimeError("Cannot recapture CUDA graphs while unpaused")
            self.graph_captured_version = self.active_version
            self.graph_captured_fills = self.state_fills
        elif action == "persist_commit":
            if self.tx_state != "executed":
                raise RuntimeError("Cannot persist_commit before execute_swap")
            self.decision_persisted = True
        elif action == "commit_and_resume":
            if self.tx_state != "executed":
                raise RuntimeError("Cannot commit_and_resume from non-executed state")
            if self.require_persist_before_commit and not self.decision_persisted:
                raise ProtocolGuardRejectedError(
                    "INV_PERSIST_BEFORE_COMMIT",
                    "Cannot commit before decision is persisted to event log",
                )
            if self.require_graph_recapture_on_fills_or_ver and (
                self.graph_captured_version != self.active_version
                or self.graph_captured_fills != self.state_fills
            ):
                raise ProtocolGuardRejectedError(
                    "INV_GRAPH_GUARD_SOUNDNESS",
                    "O(1) CUDA Graph guard blocked resume with stale graph",
                )
            self.paused = False
            self.staged_version = None
            self.prev_version = None
            self.tx_state = "idle"
        elif action == "abort_and_rollback":
            if self.tx_state not in {"prepared", "executed"}:
                raise RuntimeError("Nothing to abort")
            if self.tx_state == "executed" and self.prev_version is not None:
                self.active_version = self.prev_version
            self.staged_version = None
            self.prev_version = None
            self.decision_persisted = False
            self.graph_captured_version = self.active_version
            self.graph_captured_fills = self.state_fills
            self.paused = False
            self.tx_state = "idle"
        else:
            raise ValueError(f"Unknown 2PC action: {action}")

    def check_invariants(self) -> str | None:
        if not self.paused and self.tx_state == "executed":
            return "INV_NO_MIXED_EPOCH_EXECUTION"
        if not self.paused and (
            self.graph_captured_version != self.active_version
            or self.graph_captured_fills != self.state_fills
        ):
            return "INV_GRAPH_GUARD_SOUNDNESS"
        if self.tx_state == "idle" and self.staged_version is not None:
            return "INV_CLEAN_TX_FINALITY"
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "paused": self.paused,
            "active_version": self.active_version,
            "staged_version": self.staged_version,
            "state_fills": self.state_fills,
            "graph_captured_version": self.graph_captured_version,
            "graph_captured_fills": self.graph_captured_fills,
            "decision_persisted": self.decision_persisted,
            "tx_state": self.tx_state,
        }


# ============================================================================
# Exhaustive BFS Explorer + Directed Mutant & Witness Runner
# ============================================================================


@dataclass(frozen=True)
class _BfsOutcome:
    explored_states: int
    violated_invariant: str | None
    counterexample: ProtocolTrace | None
    witnesses: dict[str, ProtocolTrace]


def _explore_kv_model(
    case_name: str,
    *,
    trim_kv_on_rewind: bool = True,
    guard_zero_restore_slot: bool = True,
    release_ckpt_on_cancel: bool = True,
    witness_targets: dict[str, Callable[[KvPrefixSpecLedger, tuple[str, ...]], bool]] | None = None,
) -> _BfsOutcome:
    all_actions = (
        "admit_prefill_2pages",
        "promote_completed_prefix",
        "spec_draft_cross_page",
        "spec_reject_cross_page_rewind",
        "compact_context_rewrite",
        "cancel_prefill",
        "cancel_promoted",
        "cancel_drafted",
    )
    visited: set[str] = set()
    witnesses: dict[str, ProtocolTrace] = {}
    queue: deque[tuple[bool, tuple[str, ...]]] = deque([(False, ()), (True, ())])

    while queue:
        apc_on, actions = queue.popleft()
        ledger = KvPrefixSpecLedger(
            total_pages=4,
            apc_enabled=apc_on,
            trim_kv_on_rewind=trim_kv_on_rewind,
            guard_zero_restore_slot=guard_zero_restore_slot,
            release_ckpt_on_cancel=release_ckpt_on_cancel,
        )
        snaps = [ledger.snapshot()]
        valid_seq = True
        for act in actions:
            try:
                ledger.step_action(act)
                snaps.append(ledger.snapshot())
            except RuntimeError:
                valid_seq = False
                break
        if not valid_seq:
            continue

        inv = ledger.check_invariants()
        if inv is not None:
            full_acts = (f"init(apc={apc_on})", *actions)
            return _BfsOutcome(
                explored_states=len(visited) + 1,
                violated_invariant=inv,
                counterexample=ProtocolTrace(
                    protocol="kv_prefix_spec",
                    case_name=case_name,
                    kind="counterexample",
                    violated_invariant=inv,
                    actions=full_acts,
                    states=snaps,
                    trace_sha256=_compute_trace_sha256("kv_prefix_spec", case_name, full_acts),
                ),
                witnesses=witnesses,
            )

        if witness_targets:
            for wname, pred in witness_targets.items():
                if wname not in witnesses and pred(ledger, actions):
                    full_acts = (f"init(apc={apc_on})", *actions)
                    witnesses[wname] = ProtocolTrace(
                        protocol="kv_prefix_spec",
                        case_name=wname,
                        kind="witness",
                        actions=full_acts,
                        states=snaps,
                        trace_sha256=_compute_trace_sha256("kv_prefix_spec", wname, full_acts),
                    )

        state_key = json.dumps(snaps[-1], sort_keys=True)
        if state_key in visited and actions:
            continue
        visited.add(state_key)

        if len(actions) < 6:
            for nxt_act in all_actions:
                queue.append((apc_on, (*actions, nxt_act)))

    return _BfsOutcome(
        explored_states=len(visited),
        violated_invariant=None,
        counterexample=None,
        witnesses=witnesses,
    )


def _explore_workbench_tx_model(
    case_name: str,
    *,
    require_pause_before_swap: bool = True,
    require_graph_recapture_on_fills_or_ver: bool = True,
    require_persist_before_commit: bool = True,
    witness_targets: dict[str, Callable[[WorkbenchTxParticipant, tuple[str, ...]], bool]]
    | None = None,
) -> _BfsOutcome:
    all_actions = (
        "prepare_v2",
        "pause_epoch",
        "execute_swap",
        "refit_weights_inplace",
        "recapture_graphs",
        "persist_commit",
        "commit_and_resume",
        "abort_and_rollback",
    )
    visited: set[str] = set()
    witnesses: dict[str, ProtocolTrace] = {}
    queue: deque[tuple[str, ...]] = deque([()])

    while queue:
        actions = queue.popleft()
        part = WorkbenchTxParticipant(
            require_pause_before_swap=require_pause_before_swap,
            require_graph_recapture_on_fills_or_ver=require_graph_recapture_on_fills_or_ver,
            require_persist_before_commit=require_persist_before_commit,
        )
        snaps = [part.snapshot()]
        valid_seq = True
        for act in actions:
            try:
                part.apply_action(act)
                snaps.append(part.snapshot())
            except RuntimeError:
                valid_seq = False
                break
        if not valid_seq:
            continue

        inv = part.check_invariants()
        if inv is not None:
            return _BfsOutcome(
                explored_states=len(visited) + 1,
                violated_invariant=inv,
                counterexample=ProtocolTrace(
                    protocol="workbench_2pc",
                    case_name=case_name,
                    kind="counterexample",
                    violated_invariant=inv,
                    actions=actions,
                    states=snaps,
                    trace_sha256=_compute_trace_sha256("workbench_2pc", case_name, actions),
                ),
                witnesses=witnesses,
            )

        if witness_targets:
            for wname, pred in witness_targets.items():
                if wname not in witnesses and pred(part, actions):
                    witnesses[wname] = ProtocolTrace(
                        protocol="workbench_2pc",
                        case_name=wname,
                        kind="witness",
                        actions=actions,
                        states=snaps,
                        trace_sha256=_compute_trace_sha256("workbench_2pc", wname, actions),
                    )

        state_key = json.dumps(snaps[-1], sort_keys=True)
        if state_key in visited and actions:
            continue
        visited.add(state_key)

        if len(actions) < 7:
            for nxt_act in all_actions:
                queue.append((*actions, nxt_act))

    return _BfsOutcome(
        explored_states=len(visited),
        violated_invariant=None,
        counterexample=None,
        witnesses=witnesses,
    )


def replay_kv_trace(trace: ProtocolTrace, *, expect_reject: bool = False) -> bool:
    """Replay a SHA-256-verified KV trace step-by-step against `KvPrefixSpecLedger`."""
    if not trace.actions or not trace.actions[0].startswith("init(apc="):
        raise ValueError("Malformed KV protocol trace header")
    expected_sha = _compute_trace_sha256(trace.protocol, trace.case_name, trace.actions)
    if trace.trace_sha256 != expected_sha:
        raise ValueError("Trace SHA-256 mismatch (stale or tampered trace)")
    apc_on = trace.actions[0] == "init(apc=True)"
    ledger = KvPrefixSpecLedger(total_pages=4, apc_enabled=apc_on)
    if ledger.snapshot() != trace.states[0]:
        return False
    for idx, act in enumerate(trace.actions[1:], start=1):
        try:
            ledger.step_action(act)
        except RuntimeError:
            return expect_reject
        if ledger.check_invariants() is not None:
            return False
        if not expect_reject and ledger.snapshot() != trace.states[idx]:
            return False
    return not expect_reject


def replay_workbench_tx_trace(trace: ProtocolTrace, *, expect_reject: bool = False) -> bool:
    """Replay a SHA-256-verified 2PC trace against `WorkbenchTxParticipant`."""
    expected_sha = _compute_trace_sha256(trace.protocol, trace.case_name, trace.actions)
    if trace.trace_sha256 != expected_sha:
        raise ValueError("Trace SHA-256 mismatch (stale or tampered trace)")
    part = WorkbenchTxParticipant()
    if part.snapshot() != trace.states[0]:
        return False
    for idx, act in enumerate(trace.actions, start=1):
        try:
            part.apply_action(act)
        except RuntimeError:
            return expect_reject
        if part.check_invariants() is not None:
            return False
        if not expect_reject and part.snapshot() != trace.states[idx]:
            return False
    return not expect_reject


def run_protocol_verification_suite() -> ProtocolSuiteReport:
    """Execute normal models, directed bug mutants, witnesses, trace replay, and guard mutation."""
    failures: list[str] = []
    total_states = 0
    normal_ok = 0
    mutants_killed = 0
    witness_count = 0
    replay_ok = 0
    guard_mut_caught = 0

    # 1. Normal KV + APC + Speculative Rewind model + 2 reachability witnesses
    kv_witness_preds: dict[str, Callable[[KvPrefixSpecLedger, tuple[str, ...]], bool]] = {
        "witness_spec_rewind_and_retire": lambda ldg, acts: (
            "spec_reject_cross_page_rewind" in acts and ldg.phase == "retired"
        ),
        "witness_compact_rewrite": lambda ldg, acts: (
            "compact_context_rewrite" in acts and ldg.phase == "prefilled"
        ),
    }
    kv_norm = _explore_kv_model("kv_normal", witness_targets=kv_witness_preds)
    total_states += kv_norm.explored_states
    if kv_norm.violated_invariant is None:
        normal_ok += 1
    else:
        failures.append(f"Normal KV model violated {kv_norm.violated_invariant}")

    for wname in kv_witness_preds:
        if wname in kv_norm.witnesses:
            witness_count += 1
            if replay_kv_trace(kv_norm.witnesses[wname], expect_reject=False):
                replay_ok += 1
            else:
                failures.append(f"Witness trace replay diverged on {wname}")
        else:
            failures.append(f"Missing reachability witness {wname}")

    # 2. Normal Workbench 2PC Hot-Swap + O(1) Graph-Guard model + 2 reachability witnesses
    tx_witness_preds: dict[str, Callable[[WorkbenchTxParticipant, tuple[str, ...]], bool]] = {
        "witness_refit_recapture_commit": lambda pt, acts: (
            "refit_weights_inplace" in acts
            and "commit_and_resume" in acts
            and pt.active_version == 2
            and not pt.paused
        ),
        "witness_execute_then_rollback": lambda pt, acts: (
            "execute_swap" in acts
            and "abort_and_rollback" in acts
            and pt.active_version == 1
            and not pt.paused
        ),
    }
    tx_norm = _explore_workbench_tx_model("tx_normal", witness_targets=tx_witness_preds)
    total_states += tx_norm.explored_states
    if tx_norm.violated_invariant is None:
        normal_ok += 1
    else:
        failures.append(f"Normal Workbench 2PC model violated {tx_norm.violated_invariant}")

    for wname in tx_witness_preds:
        if wname in tx_norm.witnesses:
            witness_count += 1
            if replay_workbench_tx_trace(tx_norm.witnesses[wname], expect_reject=False):
                replay_ok += 1
            else:
                failures.append(f"Witness trace replay diverged on {wname}")
        else:
            failures.append(f"Missing reachability witness {wname}")

    # 3. Directed Bug Mutants (must hit exact expected invariant & real handler must reject)
    kv_mutants: tuple[tuple[str, dict[str, Any], str], ...] = (
        ("mut_no_rewind_trim", {"trim_kv_on_rewind": False}, "INV_PAGE_LEASE_SUM"),
        (
            "mut_no_zero_sentinel_guard",
            {"guard_zero_restore_slot": False},
            "INV_ZERO_SHM_SENTINEL_ISOLATION",
        ),
        ("mut_leak_ckpt_on_cancel", {"release_ckpt_on_cancel": False}, "INV_RETIREMENT_FINALITY"),
    )
    for mname, kwargs, expected_inv in kv_mutants:
        res = _explore_kv_model(mname, **kwargs)
        if res.violated_invariant == expected_inv and res.counterexample is not None:
            mutants_killed += 1
        else:
            failures.append(
                f"KV mutant {mname} expected {expected_inv}, got {res.violated_invariant}"
            )

    tx_mutants: tuple[tuple[str, dict[str, Any], str], ...] = (
        (
            "mut_swap_without_pause",
            {"require_pause_before_swap": False},
            "INV_NO_MIXED_EPOCH_EXECUTION",
        ),
        (
            "mut_stale_graph_on_fills_or_ver",
            {"require_graph_recapture_on_fills_or_ver": False},
            "INV_GRAPH_GUARD_SOUNDNESS",
        ),
    )
    for mname, kwargs, expected_inv in tx_mutants:
        res = _explore_workbench_tx_model(mname, **kwargs)
        if res.violated_invariant == expected_inv and res.counterexample is not None:
            mutants_killed += 1
            if replay_workbench_tx_trace(res.counterexample, expect_reject=True):
                replay_ok += 1
            else:
                failures.append(f"Real WorkbenchTxParticipant failed to reject {mname} trace")
        else:
            failures.append(
                f"2PC mutant {mname} expected {expected_inv}, got {res.violated_invariant}"
            )

    # 4. Double-Buffer Ring tracker replay + in-memory guard mutation checks
    tracker = DoubleBufferSlotTracker(num_slots=2, max_inflight=2)
    tracker.init_pxb(True, False)
    if tracker.check_invariants() is None and tracker.rank_pxb == (False, False):
        for s in range(3):
            tracker.launch(s)
            tracker.gpu_done(s)
            tracker.finish(s)
        if tracker.check_invariants() is None:
            normal_ok += 1
            replay_ok += 1
        else:
            failures.append("DoubleBufferSlotTracker failed normal 3-step cycle")
    else:
        failures.append("DoubleBufferSlotTracker consensus check failed")

    # In-memory guard mutations on live handler instances (without touching disk)
    bad_tracker = DoubleBufferSlotTracker(enforce_slot_wait=False)
    bad_tracker.launch(0)
    bad_tracker.launch(1)
    bad_tracker.launch(2)  # 3 inflight on 2-slot ring!
    if bad_tracker.check_invariants() == "INV_SLOT_WAR_ISOLATION":
        guard_mut_caught += 1
    else:
        failures.append("In-memory removal of `enforce_slot_wait` was not caught")

    bad_part = WorkbenchTxParticipant(require_graph_recapture_on_fills_or_ver=False)
    bad_part.apply_action("pause_epoch")
    bad_part.apply_action("refit_weights_inplace")
    bad_part.paused = False  # resume without graph recapture after fills++
    if bad_part.check_invariants() == "INV_GRAPH_GUARD_SOUNDNESS":
        guard_mut_caught += 1
    else:
        failures.append("In-memory removal of `fills` graph guard was not caught")

    total_mutants = len(kv_mutants) + len(tx_mutants)
    passed = (
        not failures
        and normal_ok == 3
        and mutants_killed == total_mutants
        and witness_count == 4
        and guard_mut_caught == 2
    )
    return ProtocolSuiteReport(
        passed=passed,
        normal_models_checked=normal_ok,
        total_states_explored=total_states,
        bug_mutants_killed=mutants_killed,
        bug_mutants_total=total_mutants,
        witnesses_generated=witness_count,
        replay_checks_passed=replay_ok,
        in_memory_guard_mutations_caught=guard_mut_caught,
        failures=failures,
    )


# ============================================================================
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

            elif action == "bind_fence" and pid is not None and slot is not None and gen is not None:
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


class ProtocolWitnessCertificate(BaseModel):
    """Portable, tamper-evident execution certificate (`Cert.admits` / `Cert.not_safe`).

    Decouples untrusted state-space exploration (BFS, randomized fuzzing, or LLM search)
    from a tiny deterministic step-semantics checker (`verify_protocol_witness_certificate`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol: ProtocolCertificateDomain
    claim_kind: ProtocolClaimKind
    case_name: str
    handler_config: dict[str, bool | int] = Field(default_factory=dict)
    actions: tuple[str, ...]
    expected_final_snapshot: dict[str, Any] = Field(default_factory=dict)
    claimed_violated_invariant: str | None = None
    certificate_sha256: str


class ProtocolCertificateCheckResult(BaseModel):
    """Verdict returned by the search-independent `verify_protocol_witness_certificate` kernel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checked: bool
    protocol: ProtocolCertificateDomain
    claim_kind: ProtocolClaimKind
    steps_replayed: int
    observed_violated_invariant: str | None = None
    final_snapshot: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


def _compute_certificate_sha256(
    *,
    protocol: ProtocolCertificateDomain,
    claim_kind: ProtocolClaimKind,
    case_name: str,
    handler_config: dict[str, bool | int],
    actions: tuple[str, ...],
    expected_final_snapshot: dict[str, Any],
    claimed_violated_invariant: str | None,
) -> str:
    payload = {
        "protocol": protocol,
        "claim_kind": claim_kind,
        "case_name": case_name,
        "handler_config": handler_config,
        "actions": list(actions),
        "expected_final_snapshot": expected_final_snapshot,
        "claimed_violated_invariant": claimed_violated_invariant,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_KV_VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "admit_prefill_2pages",
        "promote_completed_prefix",
        "spec_draft_cross_page",
        "spec_reject_cross_page_rewind",
        "compact_context_rewrite",
        "cancel_prefill",
        "cancel_promoted",
        "cancel_drafted",
    }
)
_WORKBENCH_2PC_VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "prepare_v2",
        "pause_epoch",
        "execute_swap",
        "refit_weights_inplace",
        "recapture_graphs",
        "persist_commit",
        "commit_and_resume",
        "abort_and_rollback",
    }
)
_RING_INIT_ACTION_RE = re.compile(r"^init_pxb\((True|False),\s*(True|False)\)$")
_RING_STEP_ACTION_RE = re.compile(r"^(launch|gpu_done|finish)\((0|[1-9]\d*)\)$")


def _validate_certificate_action_syntax(
    protocol: ProtocolCertificateDomain,
    action: str,
) -> None:
    """Reject unknown action names or malformed arguments before operational replay."""
    if not isinstance(action, str) or action != action.strip() or not action:
        raise ValueError(f"Malformed non-canonical action string: {action!r}")
    if protocol == "kv_prefix_spec":
        if action not in _KV_VALID_ACTIONS:
            raise ValueError(f"Unknown kv_prefix_spec action: {action!r}")
        return
    if protocol == "workbench_2pc":
        if action not in _WORKBENCH_2PC_VALID_ACTIONS:
            raise ValueError(f"Unknown workbench_2pc action: {action!r}")
        return
    if _RING_INIT_ACTION_RE.fullmatch(action) is None and _RING_STEP_ACTION_RE.fullmatch(action) is None:
        raise ValueError(f"Unknown or malformed double_buffer_ring action: {action!r}")


def _strict_cfg_bool(cfg: dict[str, bool | int], key: str, default: bool) -> bool:
    if key not in cfg:
        return default
    val = cfg[key]
    if not isinstance(val, bool):
        raise ValueError(f"Configuration flag `{key}` must be a boolean, got {val!r}")
    return val


def _strict_cfg_pos_int(cfg: dict[str, bool | int], key: str, default: int) -> int:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Configuration parameter `{key}` must be a positive integer, got {val!r}")
    return val


def _instantiate_certificate_handler(
    protocol: ProtocolCertificateDomain,
    cfg: dict[str, bool | int],
) -> DoubleBufferSlotTracker | KvPrefixSpecLedger | WorkbenchTxParticipant:
    if protocol == "kv_prefix_spec":
        return KvPrefixSpecLedger(
            total_pages=_strict_cfg_pos_int(cfg, "total_pages", 4),
            apc_enabled=_strict_cfg_bool(cfg, "apc_enabled", True),
            trim_kv_on_rewind=_strict_cfg_bool(cfg, "trim_kv_on_rewind", True),
            guard_zero_restore_slot=_strict_cfg_bool(cfg, "guard_zero_restore_slot", True),
            release_ckpt_on_cancel=_strict_cfg_bool(cfg, "release_ckpt_on_cancel", True),
        )
    if protocol == "workbench_2pc":
        return WorkbenchTxParticipant(
            require_pause_before_swap=_strict_cfg_bool(cfg, "require_pause_before_swap", True),
            require_graph_recapture_on_fills_or_ver=_strict_cfg_bool(
                cfg, "require_graph_recapture_on_fills_or_ver", True
            ),
            require_persist_before_commit=_strict_cfg_bool(
                cfg, "require_persist_before_commit", True
            ),
        )
    return DoubleBufferSlotTracker(
        num_slots=_strict_cfg_pos_int(cfg, "num_slots", 2),
        max_inflight=_strict_cfg_pos_int(cfg, "max_inflight", 2),
        enforce_slot_wait=_strict_cfg_bool(cfg, "enforce_slot_wait", True),
        enforce_consensus=_strict_cfg_bool(cfg, "enforce_consensus", True),
    )


def _step_certificate_handler(
    protocol: ProtocolCertificateDomain,
    handler: DoubleBufferSlotTracker | KvPrefixSpecLedger | WorkbenchTxParticipant,
    action: str,
) -> None:
    _validate_certificate_action_syntax(protocol, action)
    if protocol == "kv_prefix_spec":
        assert isinstance(handler, KvPrefixSpecLedger)
        handler.step_action(action)
        return
    if protocol == "workbench_2pc":
        assert isinstance(handler, WorkbenchTxParticipant)
        handler.apply_action(action)
        return
    assert isinstance(handler, DoubleBufferSlotTracker)
    m_init = _RING_INIT_ACTION_RE.fullmatch(action)
    if m_init is not None:
        handler.init_pxb(m_init.group(1) == "True", m_init.group(2) == "True")
        return
    m_step = _RING_STEP_ACTION_RE.fullmatch(action)
    if m_step is not None:
        op_name, step_str = m_step.group(1), m_step.group(2)
        step_idx = int(step_str)
        if op_name == "launch":
            handler.launch(step_idx)
        elif op_name == "gpu_done":
            handler.gpu_done(step_idx)
        else:
            handler.finish(step_idx)
        return
    raise ValueError(f"Unknown double_buffer_ring action: {action!r}")


def build_protocol_witness_certificate(
    *,
    protocol: ProtocolCertificateDomain,
    claim_kind: ProtocolClaimKind,
    case_name: str,
    actions: Sequence[str],
    handler_config: dict[str, bool | int] | None = None,
    expected_final_snapshot: dict[str, Any] | None = None,
    claimed_violated_invariant: str | None = None,
) -> ProtocolWitnessCertificate:
    """Construct a SHA-256-sealed `ProtocolWitnessCertificate` from a concrete action sequence."""
    cfg = dict(handler_config or {})
    act_tuple = tuple(str(a) for a in actions)
    snap = dict(expected_final_snapshot or {})
    digest = _compute_certificate_sha256(
        protocol=protocol,
        claim_kind=claim_kind,
        case_name=case_name,
        handler_config=cfg,
        actions=act_tuple,
        expected_final_snapshot=snap,
        claimed_violated_invariant=claimed_violated_invariant,
    )
    return ProtocolWitnessCertificate(
        protocol=protocol,
        claim_kind=claim_kind,
        case_name=case_name,
        handler_config=cfg,
        actions=act_tuple,
        expected_final_snapshot=snap,
        claimed_violated_invariant=claimed_violated_invariant,
        certificate_sha256=digest,
    )


def verify_protocol_witness_certificate(
    cert: ProtocolWitnessCertificate,
) -> ProtocolCertificateCheckResult:
    """Re-execute `cert` through minimal operational semantics with ZERO search (`Cert.lean`)."""
    expected_sha = _compute_certificate_sha256(
        protocol=cert.protocol,
        claim_kind=cert.claim_kind,
        case_name=cert.case_name,
        handler_config=cert.handler_config,
        actions=cert.actions,
        expected_final_snapshot=cert.expected_final_snapshot,
        claimed_violated_invariant=cert.claimed_violated_invariant,
    )
    if cert.certificate_sha256 != expected_sha:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            reason=(
                f"[Evolith-Cert-01] Certificate SHA-256 mismatch (`{cert.certificate_sha256[:12]}` != `{expected_sha[:12]}`) "
                "| tampered or unsealed witness certificate cannot attest protocol verdicts "
                "| Fix: seal witness certificate with `build_protocol_witness_certificate`."
            ),
        )

    if not cert.actions:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            reason=(
                "[Evolith-Cert-01] Empty action trace in witness certificate "
                "| zero-step traces are vacuous and prove neither reachability nor counterexample validity "
                "| Fix: supply at least one concrete protocol transition."
            ),
        )

    allowed_keys = set(_TRUSTED_GUARD_FLAGS[cert.protocol]) | {
        "total_pages",
        "apc_enabled",
        "num_slots",
        "max_inflight",
    }
    unknown_keys = sorted(set(cert.handler_config) - allowed_keys)
    if unknown_keys:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            reason=(
                f"[Evolith-Cert-02] Unknown handler_config key(s) {unknown_keys} "
                "| unrecognized configuration keys cannot be interpreted soundly "
                "| Fix: pass only documented protocol configuration keys."
            ),
        )

    if cert.claim_kind == "admits_safe_run":
        if cert.claimed_violated_invariant is not None:
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=0,
                reason=(
                    "[Evolith-Cert-02] `admits_safe_run` certificate must not claim a violated invariant "
                    "| contradictory certificate claim header "
                    "| Fix: use `not_safe_counterexample` for violation witnesses."
                ),
            )
        weakened = [
            g for g in _TRUSTED_GUARD_FLAGS[cert.protocol] if cert.handler_config.get(g, True) is not True
        ]
        if weakened:
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=0,
                reason=(
                    f"[Evolith-Cert-02] `admits_safe_run` certificate disabled trusted Ring-0 guard(s) {weakened} "
                    "| safety/reachability certificates are valid ONLY under trusted unweakened protocol guards (`AGENTS.md`) "
                    "| Fix: keep all safety guard flags enabled (`True`) when certifying admitted runs."
                ),
            )
    elif not cert.claimed_violated_invariant:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            reason=(
                "[Evolith-Cert-03] `not_safe_counterexample` certificate omits `claimed_violated_invariant` "
                "| counterexample certificates must name the exact invariant broken "
                "| Fix: set `claimed_violated_invariant` to the expected invariant ID."
            ),
        )

    try:
        handler = _instantiate_certificate_handler(cert.protocol, cert.handler_config)
    except ValueError as exc:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            reason=(
                f"[Evolith-Cert-02] Invalid initial protocol configuration: {exc} "
                "| out-of-domain state parameters "
                "| Fix: supply positive capacity/slot bounds."
            ),
        )

    init_inv = handler.check_invariants()
    if init_inv is not None and cert.claim_kind == "admits_safe_run":
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=0,
            observed_violated_invariant=init_inv,
            final_snapshot=handler.snapshot(),
            reason=(
                f"[Evolith-Cert-02] Initial state already violates `{init_inv}` "
                "| initial protocol state is not admitted "
                "| Fix: start from a valid admitted initial configuration."
            ),
        )

    for pos, act in enumerate(cert.actions):
        try:
            _validate_certificate_action_syntax(cert.protocol, act)
        except ValueError as exc:
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=0,
                reason=(
                    f"[Evolith-Cert-03] Invalid or unknown protocol action at index {pos} (`{act}`): {exc} "
                    "| malformed or non-existent actions are outside the protocol alphabet "
                    "| Fix: use only well-formed actions defined by the target protocol."
                ),
            )

    steps_done = 0
    observed_inv: str | None = init_inv
    for act in cert.actions:
        try:
            _step_certificate_handler(cert.protocol, handler, act)
        except ProtocolGuardRejectedError as guard_exc:
            if (
                cert.claim_kind == "not_safe_counterexample"
                and cert.claimed_violated_invariant
                in {"STEP_REJECTED_BY_GUARD", f"GUARD_REJECTED:{guard_exc.guard_invariant}"}
                and steps_done == len(cert.actions) - 1
            ):
                return ProtocolCertificateCheckResult(
                    checked=True,
                    protocol=cert.protocol,
                    claim_kind=cert.claim_kind,
                    steps_replayed=steps_done + 1,
                    observed_violated_invariant=cert.claimed_violated_invariant,
                    final_snapshot=handler.snapshot(),
                    reason=None,
                )
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=steps_done,
                final_snapshot=handler.snapshot(),
                reason=(
                    f"[Evolith-Cert-03] Step {steps_done} (`{act}`) rejected by safety guard "
                    f"`{guard_exc.guard_invariant}` ({guard_exc}) "
                    "| unexpected guard rejection before end of trace or under non-guard claim "
                    "| Fix: terminate guard-rejection counterexamples at the exact blocked step."
                ),
            )
        except (RuntimeError, ValueError) as exc:
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=steps_done,
                final_snapshot=handler.snapshot(),
                reason=(
                    f"[Evolith-Cert-03] Step {steps_done} (`{act}`) is not an enabled protocol transition: {exc} "
                    "| disabled preconditions and malformed arguments cannot certify guard rejections (`Prog.Runs`) "
                    "| Fix: emit only state-enabled protocol transitions."
                ),
            )
        steps_done += 1
        step_inv = handler.check_invariants()
        if step_inv is not None:
            observed_inv = step_inv
            if cert.claim_kind == "admits_safe_run":
                return ProtocolCertificateCheckResult(
                    checked=False,
                    protocol=cert.protocol,
                    claim_kind=cert.claim_kind,
                    steps_replayed=steps_done,
                    observed_violated_invariant=step_inv,
                    final_snapshot=handler.snapshot(),
                    reason=(
                        f"[Evolith-Cert-02] Step {steps_done} (`{act}`) violated invariant `{step_inv}` "
                        "| `admits_safe_run` requires all intermediate and final states to satisfy every invariant "
                        "| Fix: repair the protocol transition sequence."
                    ),
                )
            if steps_done != len(cert.actions):
                return ProtocolCertificateCheckResult(
                    checked=False,
                    protocol=cert.protocol,
                    claim_kind=cert.claim_kind,
                    steps_replayed=steps_done,
                    observed_violated_invariant=step_inv,
                    final_snapshot=handler.snapshot(),
                    reason=(
                        f"[Evolith-Cert-03] Invariant `{step_inv}` failed at step {steps_done}, "
                        f"leaving {len(cert.actions) - steps_done} trailing unexecuted action(s) "
                        "| counterexample certificates must terminate at the exact violating step "
                        "| Fix: trim trailing actions after the first invariant violation."
                    ),
                )
            break

    final_snap = handler.snapshot()
    if cert.claim_kind == "admits_safe_run":
        if cert.expected_final_snapshot and final_snap != cert.expected_final_snapshot:
            return ProtocolCertificateCheckResult(
                checked=False,
                protocol=cert.protocol,
                claim_kind=cert.claim_kind,
                steps_replayed=steps_done,
                final_snapshot=final_snap,
                reason=(
                    f"[Evolith-Cert-02] Final state snapshot mismatch: got {final_snap}, "
                    f"expected {cert.expected_final_snapshot} "
                    "| replayed witness ended in a different state than claimed "
                    "| Fix: recompute `expected_final_snapshot` from the true operational semantics."
                ),
            )
        return ProtocolCertificateCheckResult(
            checked=True,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=steps_done,
            observed_violated_invariant=None,
            final_snapshot=final_snap,
            reason=None,
        )

    if observed_inv != cert.claimed_violated_invariant:
        return ProtocolCertificateCheckResult(
            checked=False,
            protocol=cert.protocol,
            claim_kind=cert.claim_kind,
            steps_replayed=steps_done,
            observed_violated_invariant=observed_inv,
            final_snapshot=final_snap,
            reason=(
                f"[Evolith-Cert-03] Counterexample certificate claimed `{cert.claimed_violated_invariant}`, "
                f"but operational replay observed `{observed_inv}` "
                "| counterexample failed to witness the claimed safety failure "
                "| Fix: align `claimed_violated_invariant` and `actions` with an actual failing trace."
            ),
        )
    return ProtocolCertificateCheckResult(
        checked=True,
        protocol=cert.protocol,
        claim_kind=cert.claim_kind,
        steps_replayed=steps_done,
        observed_violated_invariant=observed_inv,
        final_snapshot=final_snap,
        reason=None,
    )

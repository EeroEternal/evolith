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
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.formal_replay.ledger_traces import (
    _TRUSTED_GUARD_FLAGS,
    ProtocolCertificateDomain,
    ProtocolClaimKind,
)
from evolith.core.formal_replay.models_and_bfs import (
    DoubleBufferSlotTracker,
    KvPrefixSpecLedger,
    ProtocolGuardRejectedError,
    WorkbenchTxParticipant,
)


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
    if (
        _RING_INIT_ACTION_RE.fullmatch(action) is None
        and _RING_STEP_ACTION_RE.fullmatch(action) is None
    ):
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
            g
            for g in _TRUSTED_GUARD_FLAGS[cert.protocol]
            if cert.handler_config.get(g, True) is not True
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

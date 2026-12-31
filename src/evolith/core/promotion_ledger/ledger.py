"""Trusted Promotion Ledger, Raw-Receipt Adjudication, AB/BA Manifests, and Baseline Verification.

Architectural principle:
    Knowledge packs may only *record* adjudication outcomes; they never *decide* them.
    Only the Trusted Adjudicator operating on SHA-256-verified raw `EvalithReceiptV1`
    files together with the hash-chained append-only Promotion Ledger (`ledger/promotions.jsonl`)
    can establish `is_incumbent`, `is_verified_winner`, or `is_deployment_approved`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithVerdictStatus,
    adjudicate_evalith_receipt,
)
from evolith.core.promotion_ledger.abba import (
    ABBAExperimentManifest,
    ABBAExperimentVerdict,
    validate_abba_experiment,
)
from evolith.core.promotion_ledger.contracts import (
    _SHA256_HEX_RE,
    BENCHMARK_RECEIPTS_DIRNAME,
    EXPERIMENTS_DIRNAME,
    GENESIS_PREV_SHA256,
    PROMOTABLE_APPROVAL_STATES,
    VERDICTS_DIRNAME,
    VERIFIED_WINNER_APPROVAL_STATES,
    BenchmarkContract,
    CandidateApprovalState,
    FailStopReceiptWitness,
    ReceiptVerificationError,
    RunRegistryEntry,
    RunsRegistry,
    canonical_json_sha256,
    load_verified_receipt,
    trusted_policy_sha256,
    validate_benchmark_contract,
)

LedgerEventKind = Literal[
    "genesis_baseline",
    "single_run_adjudication",
    "abba_experiment_adjudication",
    "lossy_track_record",
    "historical_migration",
    "external_reference_record",
]
LedgerVerdictKind = Literal[
    "ACCEPTED",
    "REJECTED",
    "INCONCLUSIVE",
    "RETEST_REQUIRED",
    "NOT_APPLICABLE",
]


class PromotionLedgerEvent(BaseModel):
    """Single immutable hash-chained event in `ledger/promotions.jsonl`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=0)
    previous_event_sha256: str
    event_kind: LedgerEventKind
    candidate_run_key: str = Field(min_length=1)
    candidate_run_id: str = Field(min_length=1)
    candidate_receipt_sha256: str
    incumbent_run_key: str | None = None
    incumbent_run_id: str | None = None
    incumbent_receipt_sha256: str | None = None
    policy_sha256: str
    benchmark_contract_sha256: str
    verdict: LedgerVerdictKind
    approval_state: CandidateApprovalState
    experiment_id: str | None = None
    migration_from_run_key: str | None = None
    reason: str = Field(min_length=1)
    event_sha256: str

    def payload_without_hash(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data.pop("event_sha256", None)
        return data

    def compute_event_sha256(self) -> str:
        return canonical_json_sha256(self.payload_without_hash())

    @model_validator(mode="after")
    def _validate_event_seal(self) -> PromotionLedgerEvent:
        for field_name in (
            "previous_event_sha256",
            "candidate_receipt_sha256",
            "policy_sha256",
            "benchmark_contract_sha256",
            "event_sha256",
        ):
            val = getattr(self, field_name)
            if not _SHA256_HEX_RE.match(val):
                raise ValueError(
                    f"[Evolith-Ledger-01] Event seq={self.sequence} invalid `{field_name}` `{val}`"
                )
        if self.incumbent_receipt_sha256 is not None and not _SHA256_HEX_RE.match(
            self.incumbent_receipt_sha256
        ):
            raise ValueError(
                f"[Evolith-Ledger-01] Event seq={self.sequence} invalid `incumbent_receipt_sha256`"
            )
        expected = self.compute_event_sha256()
        if self.event_sha256 != expected:
            raise ValueError(
                f"[Evolith-Ledger-01] Event seq={self.sequence} hash mismatch "
                f"(`{self.event_sha256[:12]}` != `{expected[:12]}`) | "
                "promotion ledger entries are immutable and hash-chained | "
                "Fix: rebuild ledger strictly from raw receipts via the trusted adjudicator."
            )
        if self.verdict != "ACCEPTED" and self.approval_state in PROMOTABLE_APPROVAL_STATES:
            raise ValueError(
                f"[Evolith-Ledger-02] Event seq={self.sequence} (`{self.candidate_run_key}`) has "
                f"`verdict={self.verdict}` yet claims promotable state `{self.approval_state.value}` | "
                "only ACCEPTED raw adjudications may establish promotable states | "
                "Fix: downgrade approval_state to REJECTED / INCONCLUSIVE / RETEST_REQUIRED."
            )
        return self


def make_ledger_event(
    *,
    sequence: int,
    previous_event_sha256: str,
    event_kind: LedgerEventKind,
    candidate_run_key: str,
    candidate_run_id: str,
    candidate_receipt_sha256: str,
    incumbent_run_key: str | None,
    incumbent_run_id: str | None,
    incumbent_receipt_sha256: str | None,
    policy_sha256: str,
    benchmark_contract_sha256: str,
    verdict: LedgerVerdictKind,
    approval_state: CandidateApprovalState,
    reason: str,
    experiment_id: str | None = None,
    migration_from_run_key: str | None = None,
) -> PromotionLedgerEvent:
    """Construct a sealed `PromotionLedgerEvent` with computed `event_sha256`."""
    unsigned: dict[str, Any] = {
        "sequence": sequence,
        "previous_event_sha256": previous_event_sha256,
        "event_kind": event_kind,
        "candidate_run_key": candidate_run_key,
        "candidate_run_id": candidate_run_id,
        "candidate_receipt_sha256": candidate_receipt_sha256,
        "incumbent_run_key": incumbent_run_key,
        "incumbent_run_id": incumbent_run_id,
        "incumbent_receipt_sha256": incumbent_receipt_sha256,
        "policy_sha256": policy_sha256,
        "benchmark_contract_sha256": benchmark_contract_sha256,
        "verdict": verdict,
        "approval_state": approval_state.value,
        "experiment_id": experiment_id,
        "migration_from_run_key": migration_from_run_key,
        "reason": reason,
    }
    digest = canonical_json_sha256(unsigned)
    return PromotionLedgerEvent.model_validate({**unsigned, "event_sha256": digest})


class PromotionLedger:
    """In-memory view and trusted evaluator over an append-only `ledger/promotions.jsonl`."""

    def __init__(self, events: Sequence[PromotionLedgerEvent]) -> None:
        self.events: tuple[PromotionLedgerEvent, ...] = tuple(events)
        self._active_inc_key: str | None = None
        self._active_inc_id: str | None = None
        self._active_inc_sha: str | None = None
        self._predecessor_by_key: dict[str, str] = {}
        self._historical_incumbents: dict[str, tuple[str, str]] = {}
        self._permanently_non_promotable_ids: set[str] = set()
        self._state_by_key: dict[str, CandidateApprovalState] = {}
        self._state_by_id: dict[str, CandidateApprovalState] = {}
        self._key_by_id: dict[str, str] = {}
        self._accepted_promotable_keys: set[str] = set()
        self._verified_winner_keys: set[str] = set()
        self._deployment_approved_keys: set[str] = set()
        self._migrated_legacy_keys: set[str] = set()
        self._abba_events_by_experiment: dict[str, PromotionLedgerEvent] = {}
        self._replay_index()

    def _replay_index(self) -> None:
        for ev in self.events:
            self._key_by_id[ev.candidate_run_id] = ev.candidate_run_key
            if ev.event_kind == "historical_migration":
                if ev.migration_from_run_key:
                    self._migrated_legacy_keys.add(ev.migration_from_run_key)
                self._migrated_legacy_keys.add(ev.candidate_run_key)
                if ev.candidate_run_key not in self._state_by_key:
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
                continue

            if ev.event_kind in ("external_reference_record", "lossy_track_record"):
                self._permanently_non_promotable_ids.add(ev.candidate_run_id)
                self._state_by_key[ev.candidate_run_key] = ev.approval_state
                self._state_by_id[ev.candidate_run_id] = ev.approval_state
                continue

            if ev.event_kind in ("genesis_baseline", "single_run_adjudication"):
                if (
                    ev.verdict == "ACCEPTED"
                    and ev.approval_state in PROMOTABLE_APPROVAL_STATES
                    and ev.candidate_run_id not in self._permanently_non_promotable_ids
                ):
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
                    if ev.incumbent_run_key is not None:
                        self._predecessor_by_key[ev.candidate_run_key] = ev.incumbent_run_key
                    self._active_inc_key = ev.candidate_run_key
                    self._active_inc_id = ev.candidate_run_id
                    self._active_inc_sha = ev.candidate_receipt_sha256
                    self._historical_incumbents[ev.candidate_run_id] = (
                        ev.candidate_run_key,
                        ev.candidate_receipt_sha256,
                    )
                    self._accepted_promotable_keys.add(ev.candidate_run_key)
                elif ev.verdict == "RETEST_REQUIRED" or ev.approval_state == CandidateApprovalState.RETEST_REQUIRED:
                    self._state_by_key[ev.candidate_run_key] = CandidateApprovalState.RETEST_REQUIRED
                    self._state_by_id[ev.candidate_run_id] = CandidateApprovalState.RETEST_REQUIRED
                else:
                    self._permanently_non_promotable_ids.add(ev.candidate_run_id)
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
            elif ev.event_kind == "abba_experiment_adjudication":
                if ev.experiment_id:
                    self._abba_events_by_experiment[ev.experiment_id] = ev
                if (
                    ev.verdict == "ACCEPTED"
                    and ev.approval_state in VERIFIED_WINNER_APPROVAL_STATES
                    and ev.candidate_run_id not in self._permanently_non_promotable_ids
                ):
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
                    self._verified_winner_keys.add(ev.candidate_run_key)
                    self._accepted_promotable_keys.add(ev.candidate_run_key)
                    if ev.approval_state == CandidateApprovalState.DEPLOYMENT_APPROVED:
                        self._deployment_approved_keys.add(ev.candidate_run_key)
                    if ev.incumbent_run_key is not None and ev.candidate_run_key != self._active_inc_key:
                        self._predecessor_by_key[ev.candidate_run_key] = ev.incumbent_run_key
                    self._active_inc_key = ev.candidate_run_key
                    self._active_inc_id = ev.candidate_run_id
                    self._active_inc_sha = ev.candidate_receipt_sha256
                    self._historical_incumbents[ev.candidate_run_id] = (
                        ev.candidate_run_key,
                        ev.candidate_receipt_sha256,
                    )
                elif ev.candidate_run_key != self._active_inc_key and ev.candidate_run_id not in self._permanently_non_promotable_ids:
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
                elif ev.candidate_run_id in self._permanently_non_promotable_ids and ev.approval_state not in PROMOTABLE_APPROVAL_STATES:
                    self._state_by_key[ev.candidate_run_key] = ev.approval_state
                    self._state_by_id[ev.candidate_run_id] = ev.approval_state
            else:
                self._state_by_key[ev.candidate_run_key] = ev.approval_state
                self._state_by_id[ev.candidate_run_id] = ev.approval_state

    def _resolve_key(self, run_id_or_key: str) -> str:
        if run_id_or_key in self._state_by_key:
            return run_id_or_key
        return self._key_by_id.get(run_id_or_key, run_id_or_key)

    def _resolve_id(self, run_id_or_key: str) -> str | None:
        if run_id_or_key in self._key_by_id:
            return run_id_or_key
        for rid, rkey in self._key_by_id.items():
            if rkey == run_id_or_key:
                return rid
        return None

    @property
    def head_sha256(self) -> str:
        return self.events[-1].event_sha256 if self.events else GENESIS_PREV_SHA256

    def active_incumbent_run_key(self) -> str | None:
        return self._active_inc_key

    def active_incumbent_run_id(self) -> str | None:
        return self._active_inc_id

    def active_incumbent_receipt_sha256(self) -> str | None:
        return self._active_inc_sha

    def predecessor_for(self, run_key: str) -> str | None:
        return self._predecessor_by_key.get(run_key)

    def abba_event_for(self, experiment_id: str) -> PromotionLedgerEvent | None:
        return self._abba_events_by_experiment.get(experiment_id)

    def approval_state_for(self, run_id_or_key: str) -> CandidateApprovalState:
        key = self._resolve_key(run_id_or_key)
        return self._state_by_key.get(key, CandidateApprovalState.PROPOSED)

    def can_promote(self, run_id_or_key: str) -> bool:
        rid = self._resolve_id(run_id_or_key)
        if rid is not None and rid in self._permanently_non_promotable_ids:
            return False
        key = self._resolve_key(run_id_or_key)
        return key in self._accepted_promotable_keys

    def is_incumbent(self, run_id_or_key: str) -> bool:
        rid = self._resolve_id(run_id_or_key)
        if rid is not None and rid in self._permanently_non_promotable_ids:
            return False
        key = self._resolve_key(run_id_or_key)
        return self._active_inc_key is not None and key == self._active_inc_key

    def is_verified_winner(self, run_id_or_key: str) -> bool:
        rid = self._resolve_id(run_id_or_key)
        if rid is not None and rid in self._permanently_non_promotable_ids:
            return False
        key = self._resolve_key(run_id_or_key)
        return key in self._verified_winner_keys

    def is_deployment_approved(self, run_id_or_key: str) -> bool:
        rid = self._resolve_id(run_id_or_key)
        if rid is not None and rid in self._permanently_non_promotable_ids:
            return False
        key = self._resolve_key(run_id_or_key)
        return key in self._deployment_approved_keys

    def has_historical_migration_for(self, run_key: str) -> bool:
        return run_key in self._migrated_legacy_keys

    def to_jsonl(self) -> str:
        lines = [
            json.dumps(ev.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
            for ev in self.events
        ]
        return ("\n".join(lines) + "\n") if lines else ""

    @classmethod
    def from_jsonl_text(cls, raw_text: str) -> PromotionLedger:
        events: list[PromotionLedgerEvent] = []
        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            events.append(PromotionLedgerEvent.model_validate_json(line))
        return cls(events)

    @classmethod
    def load(cls, path: Path) -> PromotionLedger:
        return cls.from_jsonl_text(path.read_text(encoding="utf-8"))

    def evaluate_promotion_request(
        self,
        *,
        candidate_run_key: str,
        candidate_run_id: str,
        candidate_receipt_sha256: str,
        evaluated_against_incumbent_run_id: str,
        receipts_dir: Path,
        expected_contract: BenchmarkContract,
        policy: EvalithRegressionPolicy | None = None,
    ) -> PromotionLedgerEvent:
        """Evaluate a candidate promotion request with strict concurrent-incumbent conflict protection.

        If the ledger's active incumbent has already moved from `A` to `B != A`, verifies `A` was a
        genuine prior incumbent and emits `verdict="RETEST_REQUIRED"` recording `A` as the stale
        comparison baseline so `verify_promotion_ledger()` deterministically verifies the round-trip.
        """
        pol = policy or EvalithRegressionPolicy()
        pol_sha = trusted_policy_sha256(pol)
        contract_sha = expected_contract.canonical_sha256()
        seq = len(self.events)
        prev_sha = self.head_sha256
        active_id = self._active_inc_id
        active_key = self._active_inc_key
        active_sha = self._active_inc_sha

        if active_id is not None and evaluated_against_incumbent_run_id != active_id:
            stale_inc = self._historical_incumbents.get(evaluated_against_incumbent_run_id)
            if stale_inc is None:
                return make_ledger_event(
                    sequence=seq,
                    previous_event_sha256=prev_sha,
                    event_kind="single_run_adjudication",
                    candidate_run_key=candidate_run_key,
                    candidate_run_id=candidate_run_id,
                    candidate_receipt_sha256=candidate_receipt_sha256,
                    incumbent_run_key=active_key,
                    incumbent_run_id=active_id,
                    incumbent_receipt_sha256=active_sha,
                    policy_sha256=pol_sha,
                    benchmark_contract_sha256=contract_sha,
                    verdict="REJECTED",
                    approval_state=CandidateApprovalState.INVALID_EVIDENCE,
                    reason=(
                        f"Invalid incumbent reference `{evaluated_against_incumbent_run_id}`: "
                        f"not a prior active incumbent in the ledger (active is `{active_id}`)."
                    ),
                )
            stale_key, stale_sha = stale_inc
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=stale_key,
                incumbent_run_id=evaluated_against_incumbent_run_id,
                incumbent_receipt_sha256=stale_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="RETEST_REQUIRED",
                approval_state=CandidateApprovalState.RETEST_REQUIRED,
                reason=(
                    f"Concurrent promotion conflict: candidate evaluated against stale incumbent "
                    f"`{evaluated_against_incumbent_run_id}` (`{stale_key}`), but active incumbent is now "
                    f"`{active_id}` (`{active_key}`); re-evaluation against `{active_id}` is required."
                ),
            )

        if candidate_run_id in self._permanently_non_promotable_ids:
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=active_key,
                incumbent_run_id=active_id,
                incumbent_receipt_sha256=active_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="REJECTED",
                approval_state=CandidateApprovalState.REJECTED,
                reason=(
                    f"Run `{candidate_run_id}` is permanently non-promotable after an earlier rejection "
                    "or non-lossless classification."
                ),
            )

        try:
            cand_raw = load_verified_receipt(
                candidate_run_id, candidate_receipt_sha256, receipts_dir
            )
        except ReceiptVerificationError as exc:
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=active_key,
                incumbent_run_id=active_id,
                incumbent_receipt_sha256=active_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="REJECTED",
                approval_state=CandidateApprovalState.INVALID_EVIDENCE,
                reason=str(exc),
            )

        if not isinstance(cand_raw, EvalithReceiptV1):
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=active_key,
                incumbent_run_id=active_id,
                incumbent_receipt_sha256=active_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="REJECTED",
                approval_state=CandidateApprovalState.REJECTED,
                reason="Failstop witness cannot advance past REJECTED.",
            )

        contract_errs = validate_benchmark_contract(
            cand_raw,
            expected_contract=expected_contract,
            is_external_reference=False,
            check_apc90_contract=True,
        )
        if contract_errs:
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=active_key,
                incumbent_run_id=active_id,
                incumbent_receipt_sha256=active_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="REJECTED",
                approval_state=CandidateApprovalState.INVALID_EVIDENCE,
                reason="; ".join(contract_errs),
            )

        inc_raw: EvalithReceiptV1 | None = None
        if active_id is not None and active_sha is not None:
            loaded_inc = load_verified_receipt(active_id, active_sha, receipts_dir)
            if not isinstance(loaded_inc, EvalithReceiptV1):
                raise ReceiptVerificationError(
                    f"[Evolith-Ledger-03] Active incumbent `{active_id}` is not a valid EvalithReceiptV1"
                )
            inc_raw = loaded_inc

        verdict = adjudicate_evalith_receipt(cand_raw, incumbent=inc_raw, policy=pol)
        if verdict.status == EvalithVerdictStatus.ACCEPTED:
            return make_ledger_event(
                sequence=seq,
                previous_event_sha256=prev_sha,
                event_kind="genesis_baseline" if inc_raw is None else "single_run_adjudication",
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                incumbent_run_key=active_key,
                incumbent_run_id=active_id,
                incumbent_receipt_sha256=active_sha,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="ACCEPTED",
                approval_state=CandidateApprovalState.SINGLE_RUN_ACCEPTED,
                reason=verdict.metric_delta_summary(),
            )
        state = (
            CandidateApprovalState.INCONCLUSIVE
            if verdict.status == EvalithVerdictStatus.INCONCLUSIVE
            else CandidateApprovalState.REJECTED
        )
        return make_ledger_event(
            sequence=seq,
            previous_event_sha256=prev_sha,
            event_kind="single_run_adjudication",
            candidate_run_key=candidate_run_key,
            candidate_run_id=candidate_run_id,
            candidate_receipt_sha256=candidate_receipt_sha256,
            incumbent_run_key=active_key,
            incumbent_run_id=active_id,
            incumbent_receipt_sha256=active_sha,
            policy_sha256=pol_sha,
            benchmark_contract_sha256=contract_sha,
            verdict=verdict.status.value,
            approval_state=state,
            reason=verdict.failure_summary() or f"status={verdict.status.value}",
        )

    def append_candidate_adjudication(
        self,
        *,
        candidate_run_key: str,
        candidate_run_id: str,
        candidate_receipt_sha256: str,
        evaluated_against_incumbent_run_id: str,
        receipts_dir: Path,
        expected_contract: BenchmarkContract,
        policy: EvalithRegressionPolicy | None = None,
    ) -> tuple[PromotionLedger, PromotionLedgerEvent]:
        """Evaluate and return `(new_ledger, appended_event)` without mutating self."""
        event = self.evaluate_promotion_request(
            candidate_run_key=candidate_run_key,
            candidate_run_id=candidate_run_id,
            candidate_receipt_sha256=candidate_receipt_sha256,
            evaluated_against_incumbent_run_id=evaluated_against_incumbent_run_id,
            receipts_dir=receipts_dir,
            expected_contract=expected_contract,
            policy=policy,
        )
        return PromotionLedger([*self.events, event]), event


def load_abba_manifests(pack_dir: Path) -> tuple[ABBAExperimentManifest, ...]:
    """Load all `*_abba.json` AB/BA experiment manifests under `<pack_dir>/experiments/`."""
    exp_dir = pack_dir / EXPERIMENTS_DIRNAME
    if not exp_dir.is_dir():
        return ()
    manifests: list[ABBAExperimentManifest] = []
    for path in sorted(exp_dir.glob("*_abba.json")):
        manifests.append(ABBAExperimentManifest.model_validate_json(path.read_text(encoding="utf-8")))
    return tuple(manifests)


def load_abba_manifests_raw(pack_dir: Path) -> dict[str, str]:
    """Read raw text of all `*_abba.json` manifests under `<pack_dir>/experiments/`."""
    exp_dir = pack_dir / EXPERIMENTS_DIRNAME
    if not exp_dir.is_dir():
        return {}
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(exp_dir.glob("*_abba.json"))
        if path.is_file()
    }


class PromotionLedgerStateMachine:
    """Unified state machine for ledger bootstrap, append-only sync, and strict verification."""

    def __init__(
        self,
        *,
        pack_dir: Path,
        registry: RunsRegistry,
        loaded_receipts: Mapping[str, EvalithReceiptV1 | FailStopReceiptWitness],
        manifests_by_id: Mapping[str, ABBAExperimentManifest],
        policy: EvalithRegressionPolicy | None = None,
    ) -> None:
        self.pack_dir = pack_dir
        self.receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
        self.registry = registry
        self.contract = registry.contract
        self.contract_sha = self.contract.canonical_sha256()
        self.policy = policy or EvalithRegressionPolicy()
        self.policy_sha = trusted_policy_sha256(self.policy)
        self.reg_by_id: dict[str, RunRegistryEntry] = {r.run_id: r for r in registry.runs}
        self.receipt_sha_by_id: dict[str, str] = {r.run_id: r.receipt_sha256 for r in registry.runs}
        self.loaded_receipts = loaded_receipts
        self.manifests_by_id = manifests_by_id

        self.active_inc_key: str | None = None
        self.active_inc_id: str | None = None
        self.active_inc_sha: str | None = None
        self.active_inc_rec: EvalithReceiptV1 | None = None
        self.predecessor_by_id: dict[str, tuple[str, str, str, EvalithReceiptV1]] = {}
        self.historical_incumbents: dict[str, tuple[str, str, EvalithReceiptV1]] = {}
        self.permanently_non_promotable_run_ids: set[str] = set()
        self.audited_run_ids: set[str] = set()
        self.adjudicated_experiment_ids: set[str] = set()
        self.events: list[PromotionLedgerEvent] = []
        self.verdicts: dict[str, ABBAExperimentVerdict] = {}
        self.prev_sha: str = GENESIS_PREV_SHA256

    def _set_active_incumbent(
        self,
        *,
        run_key: str,
        run_id: str,
        receipt_sha256: str,
        receipt: EvalithReceiptV1,
    ) -> None:
        if (
            self.active_inc_id is not None
            and self.active_inc_key is not None
            and self.active_inc_sha is not None
            and self.active_inc_rec is not None
            and self.active_inc_id != run_id
        ):
            self.predecessor_by_id[run_id] = (
                self.active_inc_key,
                self.active_inc_id,
                self.active_inc_sha,
                self.active_inc_rec,
            )
        self.active_inc_key = run_key
        self.active_inc_id = run_id
        self.active_inc_sha = receipt_sha256
        self.active_inc_rec = receipt
        self.historical_incumbents[run_id] = (run_key, receipt_sha256, receipt)

    def _resolve_live_abba_reference(
        self,
        manifest: ABBAExperimentManifest,
    ) -> tuple[str | None, str | None, str | None, EvalithReceiptV1 | None]:
        """Resolve the mandatory live reference incumbent for `manifest` without historical overrides.

        If `active_inc_id` is `B1` or `B2` (because `B1` just became `SINGLE_RUN_ACCEPTED`),
        both `B1` and `B2` must beat `predecessor(active_inc)` rather than comparing against itself.
        Otherwise both `B1` and `B2` must beat the current live `active_inc`.
        """
        if manifest.precision_track != "lossless":
            return self.active_inc_key, self.active_inc_id, self.active_inc_sha, self.active_inc_rec
        b1_id = manifest.legs["B1"]
        b2_id = manifest.legs["B2"]
        if self.active_inc_id in (b1_id, b2_id):
            pred = self.predecessor_by_id.get(self.active_inc_id)
            if pred is not None:
                return pred
            return None, None, None, None
        return self.active_inc_key, self.active_inc_id, self.active_inc_sha, self.active_inc_rec

    def emit_entry_events(self, entry: RunRegistryEntry) -> list[PromotionLedgerEvent]:
        """Deterministically adjudicate one `RunRegistryEntry` and append its event(s)."""
        emitted: list[PromotionLedgerEvent] = []
        loaded = self.loaded_receipts[entry.run_id]

        def _append(ev: PromotionLedgerEvent) -> None:
            self.events.append(ev)
            self.prev_sha = ev.event_sha256
            emitted.append(ev)

        self.audited_run_ids.add(entry.run_id)

        if entry.is_external_reference:
            if not isinstance(loaded, EvalithReceiptV1):
                raise ReceiptVerificationError(
                    f"External reference `{entry.run_id}` must be EvalithReceiptV1"
                )
            errs = validate_benchmark_contract(
                loaded,
                expected_contract=self.contract,
                is_external_reference=True,
                check_apc90_contract=False,
            )
            if errs:
                raise ReceiptVerificationError("; ".join(errs))
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            _append(
                make_ledger_event(
                    sequence=len(self.events),
                    previous_event_sha256=self.prev_sha,
                    event_kind="external_reference_record",
                    candidate_run_key=entry.run_key,
                    candidate_run_id=entry.run_id,
                    candidate_receipt_sha256=entry.receipt_sha256,
                    incumbent_run_key=None,
                    incumbent_run_id=None,
                    incumbent_receipt_sha256=None,
                    policy_sha256=self.policy_sha,
                    benchmark_contract_sha256=self.contract_sha,
                    verdict="NOT_APPLICABLE",
                    approval_state=CandidateApprovalState.EXTERNAL_BASELINE_REFERENCE,
                    reason=f"External non-promotable baseline reference ({loaded.fingerprint.engine}).",
                )
            )
            return emitted

        if entry.is_failstop_witness:
            if not isinstance(loaded, FailStopReceiptWitness):
                raise ReceiptVerificationError(
                    f"Failstop entry `{entry.run_id}` must be FailStopReceiptWitness"
                )
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            _append(
                make_ledger_event(
                    sequence=len(self.events),
                    previous_event_sha256=self.prev_sha,
                    event_kind="single_run_adjudication",
                    candidate_run_key=entry.run_key,
                    candidate_run_id=entry.run_id,
                    candidate_receipt_sha256=entry.witness_receipt_sha256 or entry.receipt_sha256,
                    incumbent_run_key=self.active_inc_key,
                    incumbent_run_id=self.active_inc_id,
                    incumbent_receipt_sha256=self.active_inc_sha,
                    policy_sha256=self.policy_sha,
                    benchmark_contract_sha256=self.contract_sha,
                    verdict="REJECTED",
                    approval_state=CandidateApprovalState.REJECTED,
                    reason=(
                        f"Fail-stop gate rejection ({loaded.gate_passed_cases}/{loaded.gate_total_cases}): "
                        f"{loaded.reason}"
                    ),
                )
            )
            return emitted

        if not isinstance(loaded, EvalithReceiptV1):
            raise ReceiptVerificationError(f"Run `{entry.run_id}` must be EvalithReceiptV1")

        if entry.precision_track == "calibrated_lossy":
            errs = validate_benchmark_contract(
                loaded,
                expected_contract=self.contract,
                is_external_reference=False,
                check_apc90_contract=True,
            )
            if errs:
                raise ReceiptVerificationError(
                    f"Lossy run `{entry.run_id}` contract error: {'; '.join(errs)}"
                )
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            _append(
                make_ledger_event(
                    sequence=len(self.events),
                    previous_event_sha256=self.prev_sha,
                    event_kind="lossy_track_record",
                    candidate_run_key=entry.run_key,
                    candidate_run_id=entry.run_id,
                    candidate_receipt_sha256=entry.receipt_sha256,
                    incumbent_run_key=self.active_inc_key,
                    incumbent_run_id=self.active_inc_id,
                    incumbent_receipt_sha256=self.active_inc_sha,
                    policy_sha256=self.policy_sha,
                    benchmark_contract_sha256=self.contract_sha,
                    verdict="NOT_APPLICABLE",
                    approval_state=CandidateApprovalState.CALIBRATED_LOSSY_EXPERIMENT,
                    reason="Calibrated-lossy FP8 KV experiment isolated from default lossless promotion track.",
                )
            )
            return emitted

        contract_errs = validate_benchmark_contract(
            loaded,
            expected_contract=self.contract,
            is_external_reference=False,
            check_apc90_contract=True,
        )
        if self.active_inc_rec is None:
            if contract_errs:
                raise ReceiptVerificationError(
                    f"Genesis run `{entry.run_key}` failed contract: {'; '.join(contract_errs)}"
                )
            verdict = adjudicate_evalith_receipt(loaded, incumbent=None, policy=self.policy)
            if verdict.status != EvalithVerdictStatus.ACCEPTED:
                raise ReceiptVerificationError(
                    f"Genesis run `{entry.run_key}` failed adjudication: {verdict.failure_summary()}"
                )
            _append(
                make_ledger_event(
                    sequence=len(self.events),
                    previous_event_sha256=self.prev_sha,
                    event_kind="genesis_baseline",
                    candidate_run_key=entry.run_key,
                    candidate_run_id=entry.run_id,
                    candidate_receipt_sha256=entry.receipt_sha256,
                    incumbent_run_key=None,
                    incumbent_run_id=None,
                    incumbent_receipt_sha256=None,
                    policy_sha256=self.policy_sha,
                    benchmark_contract_sha256=self.contract_sha,
                    verdict="ACCEPTED",
                    approval_state=CandidateApprovalState.SINGLE_RUN_ACCEPTED,
                    reason="Genesis lossless single-run comparison baseline (7/7 gates passed).",
                )
            )
            self._set_active_incumbent(
                run_key=entry.run_key,
                run_id=entry.run_id,
                receipt_sha256=entry.receipt_sha256,
                receipt=loaded,
            )
            return emitted

        raw_verdict = adjudicate_evalith_receipt(
            loaded, incumbent=self.active_inc_rec, policy=self.policy
        )
        if contract_errs or raw_verdict.status != EvalithVerdictStatus.ACCEPTED:
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            reason_parts: list[str] = []
            if contract_errs:
                reason_parts.extend(contract_errs)
            if raw_verdict.failure_summary():
                reason_parts.append(raw_verdict.failure_summary())
            state = (
                CandidateApprovalState.INVALID_EVIDENCE
                if contract_errs and raw_verdict.status == EvalithVerdictStatus.ACCEPTED
                else (
                    CandidateApprovalState.INCONCLUSIVE
                    if raw_verdict.status == EvalithVerdictStatus.INCONCLUSIVE
                    else CandidateApprovalState.REJECTED
                )
            )
            v_str: LedgerVerdictKind = (
                "REJECTED"
                if contract_errs
                else (
                    "INCONCLUSIVE"
                    if raw_verdict.status == EvalithVerdictStatus.INCONCLUSIVE
                    else "REJECTED"
                )
            )
            _append(
                make_ledger_event(
                    sequence=len(self.events),
                    previous_event_sha256=self.prev_sha,
                    event_kind="single_run_adjudication",
                    candidate_run_key=entry.run_key,
                    candidate_run_id=entry.run_id,
                    candidate_receipt_sha256=entry.receipt_sha256,
                    incumbent_run_key=self.active_inc_key,
                    incumbent_run_id=self.active_inc_id,
                    incumbent_receipt_sha256=self.active_inc_sha,
                    policy_sha256=self.policy_sha,
                    benchmark_contract_sha256=self.contract_sha,
                    verdict=v_str,
                    approval_state=state,
                    reason="; ".join(reason_parts) or "Rejected by raw receipt adjudicator.",
                )
            )
            if entry.historical_migration_note:
                _append(
                    make_ledger_event(
                        sequence=len(self.events),
                        previous_event_sha256=self.prev_sha,
                        event_kind="historical_migration",
                        candidate_run_key=entry.run_key,
                        candidate_run_id=entry.run_id,
                        candidate_receipt_sha256=entry.receipt_sha256,
                        incumbent_run_key=self.active_inc_key,
                        incumbent_run_id=self.active_inc_id,
                        incumbent_receipt_sha256=self.active_inc_sha,
                        policy_sha256=self.policy_sha,
                        benchmark_contract_sha256=self.contract_sha,
                        verdict="NOT_APPLICABLE",
                        approval_state=CandidateApprovalState.HISTORICAL_MIGRATION_AUDIT,
                        migration_from_run_key=entry.run_key,
                        reason=entry.historical_migration_note,
                    )
                )
            return emitted

        _append(
            make_ledger_event(
                sequence=len(self.events),
                previous_event_sha256=self.prev_sha,
                event_kind="single_run_adjudication",
                candidate_run_key=entry.run_key,
                candidate_run_id=entry.run_id,
                candidate_receipt_sha256=entry.receipt_sha256,
                incumbent_run_key=self.active_inc_key,
                incumbent_run_id=self.active_inc_id,
                incumbent_receipt_sha256=self.active_inc_sha,
                policy_sha256=self.policy_sha,
                benchmark_contract_sha256=self.contract_sha,
                verdict="ACCEPTED",
                approval_state=CandidateApprovalState.SINGLE_RUN_ACCEPTED,
                reason=(
                    f"Single-run raw receipt ACCEPTED vs `{self.active_inc_key}` "
                    f"({raw_verdict.metric_delta_summary()})."
                ),
            )
        )
        self._set_active_incumbent(
            run_key=entry.run_key,
            run_id=entry.run_id,
            receipt_sha256=entry.receipt_sha256,
            receipt=loaded,
        )
        return emitted

    def emit_abba_event(self, manifest: ABBAExperimentManifest) -> PromotionLedgerEvent:
        """Deterministically adjudicate one `ABBAExperimentManifest` against live incumbent."""
        ref_key, ref_id, ref_sha, ref_rec = self._resolve_live_abba_reference(manifest)
        if (
            manifest.precision_track == "lossless"
            and manifest.reference_incumbent_run_id is not None
            and manifest.reference_incumbent_run_id != ref_id
        ):
            raise ReceiptVerificationError(
                f"[Evolith-KDG-14] AB/BA manifest `{manifest.experiment_id}` declares "
                f"`reference_incumbent_run_id={manifest.reference_incumbent_run_id!r}` != "
                f"required live reference incumbent `{ref_id!r}` | "
                "overriding live active incumbent with a historical baseline is forbidden | "
                f"Fix: evaluate against live incumbent `{ref_id}`."
            )
        abba_v = validate_abba_experiment(
            manifest,
            self.receipts_dir,
            self.receipt_sha_by_id,
            expected_contract=self.contract,
            run_by_id=self.reg_by_id,
            approved_incumbent_receipt=ref_rec,
            policy=self.policy,
        )
        self.verdicts[manifest.experiment_id] = abba_v
        self.adjudicated_experiment_ids.add(manifest.experiment_id)
        b1_id = manifest.legs["B1"]
        b1_entry = self.reg_by_id[b1_id]
        ev = make_ledger_event(
            sequence=len(self.events),
            previous_event_sha256=self.prev_sha,
            event_kind="abba_experiment_adjudication",
            candidate_run_key=b1_entry.run_key,
            candidate_run_id=b1_entry.run_id,
            candidate_receipt_sha256=b1_entry.receipt_sha256,
            incumbent_run_key=ref_key,
            incumbent_run_id=ref_id,
            incumbent_receipt_sha256=ref_sha,
            policy_sha256=self.policy_sha,
            benchmark_contract_sha256=self.contract_sha,
            verdict=abba_v.verdict,
            approval_state=abba_v.approval_state,
            experiment_id=manifest.experiment_id,
            reason="; ".join(abba_v.reasons),
        )
        self.events.append(ev)
        self.prev_sha = ev.event_sha256
        if (
            abba_v.verdict == "ACCEPTED"
            and abba_v.approval_state in VERIFIED_WINNER_APPROVAL_STATES
            and b1_id not in self.permanently_non_promotable_run_ids
        ):
            b1_loaded = self.loaded_receipts.get(b1_id)
            if isinstance(b1_loaded, EvalithReceiptV1):
                self._set_active_incumbent(
                    run_key=b1_entry.run_key,
                    run_id=b1_entry.run_id,
                    receipt_sha256=b1_entry.receipt_sha256,
                    receipt=b1_loaded,
                )
        return ev

    def step_verify(self, ev: PromotionLedgerEvent, *, check_verdict_files: bool = True) -> list[str]:
        """Verify one existing ledger event against raw receipts, live incumbent, and monotonicity."""
        violations: list[str] = []
        expected_seq = len(self.events)
        if ev.sequence != expected_seq:
            violations.append(
                f"[Evolith-Ledger-01] Non-contiguous sequence {ev.sequence} (expected {expected_seq})"
            )
        if ev.previous_event_sha256 != self.prev_sha:
            violations.append(
                f"[Evolith-Ledger-01] Broken hash chain at seq={ev.sequence}: "
                f"`previous_event_sha256={ev.previous_event_sha256[:12]}` != `{self.prev_sha[:12]}`"
            )
        self.events.append(ev)
        self.prev_sha = ev.event_sha256

        if ev.policy_sha256 != self.policy_sha:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} `policy_sha256` mismatch "
                f"(`{ev.policy_sha256[:12]}` != trusted `{self.policy_sha[:12]}`)"
            )
        if ev.benchmark_contract_sha256 != self.contract_sha:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} `benchmark_contract_sha256` mismatch"
            )

        entry = self.reg_by_id.get(ev.candidate_run_id)
        if entry is None:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} references unknown run_id `{ev.candidate_run_id}`"
            )
            return violations
        if entry.run_key != ev.candidate_run_key:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} run_key `{ev.candidate_run_key}` != registry `{entry.run_key}`"
            )

        loaded = self.loaded_receipts[entry.run_id]
        expected_ev_sha = (
            entry.witness_receipt_sha256 if entry.is_failstop_witness else entry.receipt_sha256
        )
        if ev.candidate_receipt_sha256 != expected_ev_sha:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} `candidate_receipt_sha256` mismatch for `{entry.run_id}`"
            )

        is_inherently_non_promotable = (
            entry.is_external_reference
            or entry.is_failstop_witness
            or entry.precision_track != "lossless"
        )
        if is_inherently_non_promotable and ev.approval_state in PROMOTABLE_APPROVAL_STATES:
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) places "
                f"non-lossless/external/failstop run into promotable state `{ev.approval_state.value}`"
            )
        if (
            entry.run_id in self.permanently_non_promotable_run_ids
            and ev.approval_state in PROMOTABLE_APPROVAL_STATES
        ):
            violations.append(
                f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) violates global "
                f"per-run monotonicity: previously rejected/non-promotable run `{entry.run_id}` "
                f"cannot enter `{ev.approval_state.value}`"
            )

        if ev.event_kind == "historical_migration":
            if (
                ev.approval_state != CandidateApprovalState.HISTORICAL_MIGRATION_AUDIT
                or ev.verdict != "NOT_APPLICABLE"
            ):
                violations.append(
                    f"[Evolith-Ledger-02] Event seq={ev.sequence} `historical_migration` must record "
                    "verdict=NOT_APPLICABLE and approval_state=HISTORICAL_MIGRATION_AUDIT"
                )
            return violations

        self.audited_run_ids.add(entry.run_id)

        if ev.event_kind == "external_reference_record":
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            if (
                not entry.is_external_reference
                or ev.approval_state != CandidateApprovalState.EXTERNAL_BASELINE_REFERENCE
            ):
                violations.append(
                    f"[Evolith-Ledger-02] Event seq={ev.sequence} invalid external reference classification"
                )
            return violations

        if ev.event_kind == "lossy_track_record":
            self.permanently_non_promotable_run_ids.add(entry.run_id)
            if (
                entry.precision_track != "calibrated_lossy"
                or ev.approval_state != CandidateApprovalState.CALIBRATED_LOSSY_EXPERIMENT
            ):
                violations.append(
                    f"[Evolith-Ledger-02] Event seq={ev.sequence} invalid lossy track classification"
                )
            return violations

        if ev.event_kind == "genesis_baseline":
            if self.active_inc_rec is not None:
                violations.append(
                    f"[Evolith-Ledger-02] Duplicate `genesis_baseline` at seq={ev.sequence}"
                )
                return violations
            if not isinstance(loaded, EvalithReceiptV1):
                violations.append(
                    f"[Evolith-Ledger-02] Genesis baseline `{entry.run_id}` cannot be a failstop witness"
                )
                return violations
            c_errs = validate_benchmark_contract(loaded, expected_contract=self.contract)
            recomp = adjudicate_evalith_receipt(loaded, incumbent=None, policy=self.policy)
            if c_errs or recomp.status != EvalithVerdictStatus.ACCEPTED:
                violations.append(
                    f"[Evolith-Ledger-02] Genesis baseline `{entry.run_id}` failed raw adjudication: "
                    f"{'; '.join(c_errs) or recomp.failure_summary()}"
                )
                return violations
            if ev.verdict != "ACCEPTED" or ev.approval_state != CandidateApprovalState.SINGLE_RUN_ACCEPTED:
                violations.append(
                    f"[Evolith-Ledger-02] Genesis baseline `{entry.run_id}` must record ACCEPTED / SINGLE_RUN_ACCEPTED"
                )
                return violations
            self._set_active_incumbent(
                run_key=entry.run_key,
                run_id=entry.run_id,
                receipt_sha256=entry.receipt_sha256,
                receipt=loaded,
            )
            return violations

        if ev.event_kind == "single_run_adjudication":
            if ev.incumbent_run_id != self.active_inc_id:
                hist = (
                    self.historical_incumbents.get(ev.incumbent_run_id)
                    if ev.incumbent_run_id is not None
                    else None
                )
                if hist is None:
                    violations.append(
                        f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) compared against "
                        f"unknown incumbent `{ev.incumbent_run_key}` (`{ev.incumbent_run_id}`) instead of "
                        f"active incumbent `{self.active_inc_key}` (`{self.active_inc_id}`)"
                    )
                    return violations
                hist_key, hist_sha, _ = hist
                if ev.incumbent_run_key != hist_key or ev.incumbent_receipt_sha256 != hist_sha:
                    violations.append(
                        f"[Evolith-Ledger-03] Event seq={ev.sequence} (`{entry.run_key}`) stale incumbent "
                        f"provenance mismatch (`{ev.incumbent_run_key}` / `{ev.incumbent_receipt_sha256}` != "
                        f"`{hist_key}` / `{hist_sha}`)"
                    )
                    return violations
                if (
                    ev.verdict != "RETEST_REQUIRED"
                    or ev.approval_state != CandidateApprovalState.RETEST_REQUIRED
                ):
                    violations.append(
                        f"[Evolith-Ledger-03] Event seq={ev.sequence} (`{entry.run_key}`) evaluated against "
                        f"stale incumbent `{ev.incumbent_run_id}` (active is `{self.active_inc_id}`) must record "
                        f"`RETEST_REQUIRED` (got `{ev.verdict}` / `{ev.approval_state.value}`) | "
                        "skipping an approved incumbent is forbidden | "
                        f"Fix: re-evaluate against active incumbent `{self.active_inc_id}`."
                    )
                return violations

            if (
                ev.incumbent_run_key != self.active_inc_key
                or ev.incumbent_receipt_sha256 != self.active_inc_sha
            ):
                violations.append(
                    f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) incumbent metadata "
                    f"mismatch (`{ev.incumbent_run_key}` != active `{self.active_inc_key}`)"
                )
                return violations

            if (
                ev.verdict == "RETEST_REQUIRED"
                or ev.approval_state == CandidateApprovalState.RETEST_REQUIRED
            ):
                violations.append(
                    f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) recorded "
                    f"`RETEST_REQUIRED` despite matching active incumbent `{self.active_inc_id}`"
                )
                return violations

            if isinstance(loaded, FailStopReceiptWitness):
                self.permanently_non_promotable_run_ids.add(entry.run_id)
                if ev.verdict != "REJECTED" or ev.approval_state != CandidateApprovalState.REJECTED:
                    violations.append(
                        f"[Evolith-Ledger-02] Failstop witness `{entry.run_id}` at seq={ev.sequence} "
                        "cannot advance past REJECTED"
                    )
                return violations

            c_errs = validate_benchmark_contract(loaded, expected_contract=self.contract)
            recomp = adjudicate_evalith_receipt(
                loaded, incumbent=self.active_inc_rec, policy=self.policy
            )
            if c_errs or recomp.status != EvalithVerdictStatus.ACCEPTED:
                self.permanently_non_promotable_run_ids.add(entry.run_id)
                if ev.verdict == "ACCEPTED" or ev.approval_state in PROMOTABLE_APPROVAL_STATES:
                    violations.append(
                        f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) falsely claims "
                        f"`{ev.verdict}` / `{ev.approval_state.value}` despite raw receipt outcome "
                        f"`{recomp.status.value}` ({'; '.join(c_errs) or recomp.failure_summary()})"
                    )
            else:
                if entry.run_id in self.permanently_non_promotable_run_ids:
                    if ev.verdict == "ACCEPTED" or ev.approval_state in PROMOTABLE_APPROVAL_STATES:
                        violations.append(
                            f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) cannot promote "
                            f"previously rejected run `{entry.run_id}`"
                        )
                elif (
                    ev.verdict != "ACCEPTED"
                    or ev.approval_state != CandidateApprovalState.SINGLE_RUN_ACCEPTED
                ):
                    violations.append(
                        f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{entry.run_key}`) suppressed ACCEPTED "
                        f"raw adjudication ({ev.verdict} / {ev.approval_state.value})"
                    )
                else:
                    self._set_active_incumbent(
                        run_key=entry.run_key,
                        run_id=entry.run_id,
                        receipt_sha256=entry.receipt_sha256,
                        receipt=loaded,
                    )
            return violations

        if ev.event_kind == "abba_experiment_adjudication":
            if not ev.experiment_id or ev.experiment_id not in self.manifests_by_id:
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} missing AB/BA manifest `{ev.experiment_id}`"
                )
                return violations
            manifest = self.manifests_by_id[ev.experiment_id]
            self.adjudicated_experiment_ids.add(manifest.experiment_id)
            b1_id = manifest.legs["B1"]
            b1_entry = self.reg_by_id.get(b1_id)
            if b1_entry is None:
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} (`{ev.experiment_id}`) leg B1 `{b1_id}` "
                    "is missing from `runs_registry.json`"
                )
                return violations
            if (
                ev.candidate_run_id != b1_id
                or ev.candidate_run_key != b1_entry.run_key
                or ev.candidate_receipt_sha256 != b1_entry.receipt_sha256
            ):
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} (`{ev.experiment_id}`) candidate "
                    f"(`{ev.candidate_run_id}` / `{ev.candidate_run_key}`) does not match manifest leg B1 "
                    f"(`{b1_id}` / `{b1_entry.run_key}`) | "
                    "attaching an unrelated candidate to another AB/BA experiment is forbidden | "
                    f"Fix: bind `abba_experiment_adjudication` strictly to manifest leg B1 `{b1_id}`."
                )

            req_key, req_id, req_sha, req_rec = self._resolve_live_abba_reference(manifest)
            if manifest.precision_track == "lossless" and req_rec is None:
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} (`{ev.experiment_id}`) has no live "
                    "lossless reference incumbent available"
                )
            if (
                manifest.precision_track == "lossless"
                and manifest.reference_incumbent_run_id is not None
                and manifest.reference_incumbent_run_id != req_id
            ):
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} (`{ev.experiment_id}`) manifest "
                    f"`reference_incumbent_run_id={manifest.reference_incumbent_run_id!r}` != "
                    f"required live reference incumbent `{req_id!r}` | "
                    "overriding the live active incumbent with a weaker historical baseline is forbidden | "
                    f"Fix: compare against live reference incumbent `{req_id}`."
                )
            if (
                ev.incumbent_run_id != req_id
                or ev.incumbent_run_key != req_key
                or ev.incumbent_receipt_sha256 != req_sha
            ):
                violations.append(
                    f"[Evolith-KDG-14] Event seq={ev.sequence} (`{ev.experiment_id}`) incumbent "
                    f"(`{ev.incumbent_run_id}` / `{ev.incumbent_run_key}`) != required live reference "
                    f"incumbent (`{req_id}` / `{req_key}`)"
                )

            abba_v = validate_abba_experiment(
                manifest,
                self.receipts_dir,
                self.receipt_sha_by_id,
                expected_contract=self.contract,
                run_by_id=self.reg_by_id,
                approved_incumbent_receipt=req_rec,
                policy=self.policy,
            )
            self.verdicts[manifest.experiment_id] = abba_v
            if ev.verdict != abba_v.verdict or ev.approval_state != abba_v.approval_state:
                violations.append(
                    f"[Evolith-KDG-14] AB/BA ledger event seq={ev.sequence} (`{ev.experiment_id}`) "
                    f"({ev.verdict}/{ev.approval_state.value}) != raw recomputed "
                    f"({abba_v.verdict}/{abba_v.approval_state.value})"
                )

            if ev.approval_state in PROMOTABLE_APPROVAL_STATES:
                b1_loaded = self.loaded_receipts.get(b1_id)
                if not isinstance(b1_loaded, EvalithReceiptV1):
                    violations.append(
                        f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{ev.experiment_id}`) cannot promote "
                        f"non-receipt B1 `{b1_id}`"
                    )
                else:
                    b1_c_errs = validate_benchmark_contract(
                        b1_loaded, expected_contract=self.contract
                    )
                    b1_raw_v = adjudicate_evalith_receipt(
                        b1_loaded, incumbent=req_rec, policy=self.policy
                    )
                    if b1_c_errs or b1_raw_v.status != EvalithVerdictStatus.ACCEPTED:
                        violations.append(
                            f"[Evolith-Ledger-02] Event seq={ev.sequence} (`{ev.experiment_id}`) violates "
                            f"global monotonicity: B1 `{b1_id}` failed raw adjudication "
                            f"({'; '.join(b1_c_errs) or b1_raw_v.failure_summary()})"
                        )
                    elif (
                        not violations
                        and abba_v.verdict == "ACCEPTED"
                        and abba_v.approval_state in VERIFIED_WINNER_APPROVAL_STATES
                        and b1_id not in self.permanently_non_promotable_run_ids
                    ):
                        self._set_active_incumbent(
                            run_key=b1_entry.run_key,
                            run_id=b1_entry.run_id,
                            receipt_sha256=b1_entry.receipt_sha256,
                            receipt=b1_loaded,
                        )

            if check_verdict_files:
                verdict_file = (
                    self.pack_dir
                    / VERDICTS_DIRNAME
                    / f"{manifest.experiment_id.replace('-', '_')}.verdict.json"
                )
                if verdict_file.is_file():
                    try:
                        stored_v = ABBAExperimentVerdict.model_validate_json(
                            verdict_file.read_text(encoding="utf-8")
                        )
                        if stored_v != abba_v:
                            violations.append(
                                f"[Evolith-KDG-14] `{verdict_file.name}` drifted from raw 4-leg AB/BA recomputation | "
                                "Fix: run `evolith knowledge rebuild`."
                            )
                    except Exception as exc:
                        violations.append(
                            f"[Evolith-KDG-14] Malformed `{verdict_file.name}`: {exc}"
                        )
                else:
                    violations.append(
                        f"[Evolith-KDG-14] Missing `{VERDICTS_DIRNAME}/{verdict_file.name}` for AB/BA manifest `{manifest.experiment_id}`"
                    )
            return violations

        return violations

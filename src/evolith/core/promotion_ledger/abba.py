"""Trusted Promotion Ledger, Raw-Receipt Adjudication, AB/BA Manifests, and Baseline Verification.

Architectural principle:
    Knowledge packs may only *record* adjudication outcomes; they never *decide* them.
    Only the Trusted Adjudicator operating on SHA-256-verified raw `EvalithReceiptV1`
    files together with the hash-chained append-only Promotion Ledger (`ledger/promotions.jsonl`)
    can establish `is_incumbent`, `is_verified_winner`, or `is_deployment_approved`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithVerdictStatus,
    adjudicate_evalith_receipt,
)
from evolith.core.promotion_ledger.contracts import (
    _SHA256_HEX_RE,
    BenchmarkContract,
    CandidateApprovalState,
    ReceiptVerificationError,
    RunRegistryEntry,
    _canonical_engine_name,
    canonical_json_sha256,
    load_verified_receipt,
    parse_utc_timestamp,
    trusted_policy_sha256,
    validate_benchmark_contract,
)

_ABBA_LEG_MID_A_RE = re.compile(r"_a\d+_")
_ABBA_LEG_END_A_RE = re.compile(r"_a\d+$")
_ABBA_LEG_MID_B_RE = re.compile(r"_b\d+_")
_ABBA_LEG_END_B_RE = re.compile(r"_b\d+$")
_ABBA_REP_MID_RE = re.compile(r"_rep\d+_")
_ABBA_REP_END_RE = re.compile(r"_rep\d+$")


def normalize_receipt_version_for_abba(version: str) -> str:
    """Normalize explicit AB/BA leg and repeat counters (`_a1_`/`_a2_`/`_b1_`/`_b2_`/`_rep1`) only."""
    norm = version.strip()
    norm = _ABBA_LEG_MID_A_RE.sub("_a_", norm)
    norm = _ABBA_LEG_END_A_RE.sub("_a", norm)
    norm = _ABBA_LEG_MID_B_RE.sub("_b_", norm)
    norm = _ABBA_LEG_END_B_RE.sub("_b", norm)
    norm = _ABBA_REP_MID_RE.sub("_rep_", norm)
    norm = _ABBA_REP_END_RE.sub("_rep", norm)
    return norm


def compute_canonical_receipt_config_fingerprint(rec: EvalithReceiptV1) -> str:
    """Compute canonical SHA-256 config fingerprint from a raw receipt's engine/model/hw/flags."""
    payload = {
        "engine": _canonical_engine_name(rec.fingerprint.engine),
        "extra_flags": {k: rec.fingerprint.extra_flags[k] for k in sorted(rec.fingerprint.extra_flags)},
        "hardware": rec.fingerprint.hardware.strip(),
        "model": rec.fingerprint.model.strip(),
        "tp_size": int(rec.fingerprint.tp_size),
        "version": normalize_receipt_version_for_abba(rec.fingerprint.version),
    }
    return canonical_json_sha256(payload)


def compute_abba_registration_sha256(
    *,
    experiment_id: str,
    abba_group_id: str,
    protocol: str,
    precision_track: str,
    execution_order: Sequence[str],
    baseline_config_fingerprint: str,
    candidate_config_fingerprint: str,
    hardware_target: str,
    model_id: str,
    suite_id: str,
    preregistered_at_utc: str,
) -> str:
    """Compute canonical SHA-256 pre-execution registration digest for an AB/BA manifest."""
    payload = {
        "abba_group_id": abba_group_id,
        "baseline_config_fingerprint": baseline_config_fingerprint,
        "candidate_config_fingerprint": candidate_config_fingerprint,
        "execution_order": list(execution_order),
        "experiment_id": experiment_id,
        "hardware_target": hardware_target,
        "model_id": model_id,
        "precision_track": precision_track,
        "preregistered_at_utc": preregistered_at_utc,
        "protocol": protocol,
        "suite_id": suite_id,
    }
    return canonical_json_sha256(payload)


class ABBAExperimentManifest(BaseModel):
    """Pre-registered 4-leg AB/BA experiment manifest (`experiments/<id>.json`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.abba_manifest.v1"] = "evolith.abba_manifest.v1"
    experiment_id: str = Field(min_length=1)
    abba_group_id: str = Field(min_length=1)
    protocol: Literal["ABBA"] = "ABBA"
    precision_track: Literal["lossless", "calibrated_lossy"]
    execution_order: tuple[Literal["A1"], Literal["B1"], Literal["B2"], Literal["A2"]] = (
        "A1",
        "B1",
        "B2",
        "A2",
    )
    legs: dict[Literal["A1", "B1", "B2", "A2"], str]
    baseline_config_fingerprint: str = Field(min_length=1)
    candidate_config_fingerprint: str = Field(min_length=1)
    hardware_target: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)
    preregistered_at_utc: str = Field(min_length=1)
    registration_sha256: str = Field(min_length=64, max_length=64)
    reference_incumbent_run_id: str | None = None
    candidate_tradeoff_note: str = ""

    def compute_registration_sha256(self) -> str:
        return compute_abba_registration_sha256(
            experiment_id=self.experiment_id,
            abba_group_id=self.abba_group_id,
            protocol=self.protocol,
            precision_track=self.precision_track,
            execution_order=self.execution_order,
            baseline_config_fingerprint=self.baseline_config_fingerprint,
            candidate_config_fingerprint=self.candidate_config_fingerprint,
            hardware_target=self.hardware_target,
            model_id=self.model_id,
            suite_id=self.suite_id,
            preregistered_at_utc=self.preregistered_at_utc,
        )

    @model_validator(mode="after")
    def _validate_legs(self) -> ABBAExperimentManifest:
        if set(self.legs.keys()) != {"A1", "B1", "B2", "A2"}:
            raise ValueError(
                f"[Evolith-KDG-14] AB/BA manifest `{self.experiment_id}` must define exact legs A1, B1, B2, A2"
            )
        ordered = [self.legs[role].strip() for role in self.execution_order]
        if any(not rid for rid in ordered) or len(set(ordered)) != 4:
            raise ValueError(
                f"[Evolith-KDG-14] AB/BA manifest `{self.experiment_id}` requires 4 distinct non-empty run_ids"
            )
        if self.baseline_config_fingerprint.strip() == self.candidate_config_fingerprint.strip():
            raise ValueError(
                f"[Evolith-KDG-14] AB/BA manifest `{self.experiment_id}` must distinguish "
                "`baseline_config_fingerprint` from `candidate_config_fingerprint`"
            )
        parse_utc_timestamp(self.preregistered_at_utc)
        if not _SHA256_HEX_RE.match(self.registration_sha256):
            raise ValueError(
                f"[Evolith-KDG-14] AB/BA manifest `{self.experiment_id}` has invalid `registration_sha256`"
            )
        expected_reg = self.compute_registration_sha256()
        if self.registration_sha256 != expected_reg:
            raise ValueError(
                f"[Evolith-KDG-14] AB/BA manifest `{self.experiment_id}` `registration_sha256` "
                f"(`{self.registration_sha256[:12]}` != `{expected_reg[:12]}`) | "
                "pre-registered AB/BA metadata cannot be mutated post-hoc | "
                "Fix: restore canonical registration payload and digest."
            )
        return self

    def ordered_run_ids(self) -> tuple[str, str, str, str]:
        return (
            self.legs["A1"],
            self.legs["B1"],
            self.legs["B2"],
            self.legs["A2"],
        )


class ABBAExperimentVerdict(BaseModel):
    """Deterministic verdict generated strictly from 4 raw `EvalithReceiptV1` files."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.abba_verdict.v1"] = "evolith.abba_verdict.v1"
    experiment_id: str
    abba_group_id: str
    legs: dict[Literal["A1", "B1", "B2", "A2"], str]
    leg_receipt_sha256: dict[Literal["A1", "B1", "B2", "A2"], str]
    leg_timestamps_utc: dict[Literal["A1", "B1", "B2", "A2"], str]
    policy_sha256: str
    benchmark_contract_sha256: str
    verdict: Literal["ACCEPTED", "REJECTED", "INCONCLUSIVE"]
    approval_state: CandidateApprovalState
    b1_vs_a1_status: str
    b2_vs_a2_status: str
    b1_vs_incumbent_status: str | None = None
    b2_vs_incumbent_status: str | None = None
    reasons: tuple[str, ...] = ()


def validate_abba_experiment(
    manifest: ABBAExperimentManifest,
    receipts_dir: Path,
    receipt_sha_by_id: Mapping[str, str],
    *,
    expected_contract: BenchmarkContract,
    run_by_id: Mapping[str, RunRegistryEntry] | None = None,
    approved_incumbent_receipt: EvalithReceiptV1 | None = None,
    policy: EvalithRegressionPolicy | None = None,
) -> ABBAExperimentVerdict:
    """Validate and adjudicate a 4-leg AB/BA experiment strictly from raw verified receipts."""
    pol = policy or EvalithRegressionPolicy()
    pol_sha = trusted_policy_sha256(pol)
    contract_sha = expected_contract.canonical_sha256()
    a1_id, b1_id, b2_id, a2_id = manifest.ordered_run_ids()
    structural_reasons: list[str] = []
    adjudication_reasons: list[str] = []

    if run_by_id is None:
        return ABBAExperimentVerdict(
            experiment_id=manifest.experiment_id,
            abba_group_id=manifest.abba_group_id,
            legs=dict(manifest.legs),
            leg_receipt_sha256={},
            leg_timestamps_utc={},
            policy_sha256=pol_sha,
            benchmark_contract_sha256=contract_sha,
            verdict="REJECTED",
            approval_state=CandidateApprovalState.INVALID_EVIDENCE,
            b1_vs_a1_status="UNAVAILABLE",
            b2_vs_a2_status="UNAVAILABLE",
            reasons=(
                "[Evolith-KDG-14] `run_by_id` registry mapping is required to enforce AB/BA cohort, "
                "role, and precision-track binding.",
            ),
        )

    if manifest.suite_id != expected_contract.suite_id:
        structural_reasons.append(
            f"manifest suite_id `{manifest.suite_id}` != contract `{expected_contract.suite_id}`"
        )
    if manifest.model_id != expected_contract.model:
        structural_reasons.append(
            f"manifest model_id `{manifest.model_id}` != contract `{expected_contract.model}`"
        )
    if manifest.hardware_target != expected_contract.hardware:
        structural_reasons.append(
            f"manifest hardware_target `{manifest.hardware_target}` != contract `{expected_contract.hardware}`"
        )
    if manifest.registration_sha256 != manifest.compute_registration_sha256():
        structural_reasons.append("manifest registration_sha256 mismatch")
    if manifest.baseline_config_fingerprint == manifest.candidate_config_fingerprint:
        structural_reasons.append(
            "baseline_config_fingerprint and candidate_config_fingerprint must differ"
        )

    loaded: dict[Literal["A1", "B1", "B2", "A2"], EvalithReceiptV1] = {}
    shas: dict[Literal["A1", "B1", "B2", "A2"], str] = {}
    timestamps: dict[Literal["A1", "B1", "B2", "A2"], str] = {}
    for role in manifest.execution_order:
        rid = manifest.legs[role]
        reg_entry = run_by_id.get(rid)
        if reg_entry is None:
            structural_reasons.append(
                f"[Evolith-KDG-14] leg {role} (`{rid}`) is absent from `runs_registry.json`"
            )
        else:
            if reg_entry.abba_group_id != manifest.abba_group_id:
                structural_reasons.append(
                    f"[Evolith-KDG-14] leg {role} (`{rid}`) registry `abba_group_id={reg_entry.abba_group_id!r}` "
                    f"!= manifest `{manifest.abba_group_id!r}` (post-hoc leg splicing forbidden)"
                )
            if reg_entry.abba_role != role:
                structural_reasons.append(
                    f"[Evolith-KDG-14] leg {role} (`{rid}`) registry `abba_role={reg_entry.abba_role!r}` "
                    f"!= `{role!r}` (role reassignment forbidden)"
                )
            if reg_entry.precision_track != manifest.precision_track:
                structural_reasons.append(
                    f"[Evolith-KDG-14] leg {role} (`{rid}`) precision_track `{reg_entry.precision_track!r}` "
                    f"!= manifest `{manifest.precision_track!r}`"
                )
            if reg_entry.is_external_reference or reg_entry.is_failstop_witness:
                structural_reasons.append(
                    f"[Evolith-KDG-14] leg {role} (`{rid}`) is an external reference or failstop witness"
                )

        expected_sha = receipt_sha_by_id.get(rid)
        if not expected_sha:
            structural_reasons.append(f"leg {role} (`{rid}`) has no pinned SHA-256 in run registry")
            continue
        shas[role] = expected_sha
        try:
            rec = load_verified_receipt(rid, expected_sha, receipts_dir)
        except ReceiptVerificationError as exc:
            structural_reasons.append(f"leg {role} (`{rid}`): {exc}")
            continue
        if not isinstance(rec, EvalithReceiptV1):
            structural_reasons.append(
                f"leg {role} (`{rid}`) is a failstop witness, not an EvalithReceiptV1"
            )
            continue
        loaded[role] = rec
        timestamps[role] = rec.created_at_utc
        contract_errs = validate_benchmark_contract(
            rec,
            expected_contract=expected_contract,
            is_external_reference=False,
            check_apc90_contract=True,
        )
        for err in contract_errs:
            structural_reasons.append(f"leg {role} (`{rid}`): {err}")
        if not rec.gates.passed:
            structural_reasons.append(
                f"leg {role} (`{rid}`) failed Evalith gates ({rec.gates.failed_case_ids})"
            )

    if len(loaded) < 4:
        return ABBAExperimentVerdict(
            experiment_id=manifest.experiment_id,
            abba_group_id=manifest.abba_group_id,
            legs=dict(manifest.legs),
            leg_receipt_sha256=shas,
            leg_timestamps_utc=timestamps,
            policy_sha256=pol_sha,
            benchmark_contract_sha256=contract_sha,
            verdict="REJECTED",
            approval_state=CandidateApprovalState.INVALID_EVIDENCE,
            b1_vs_a1_status="UNAVAILABLE",
            b2_vs_a2_status="UNAVAILABLE",
            reasons=tuple(structural_reasons),
        )

    r_a1, r_b1, r_b2, r_a2 = loaded["A1"], loaded["B1"], loaded["B2"], loaded["A2"]
    scenario_sets = [frozenset(s.scenario_id for s in rec.scenarios) for rec in (r_a1, r_b1, r_b2, r_a2)]
    if len(set(scenario_sets)) != 1:
        structural_reasons.append("AB/BA legs do not share an identical scenario_id set")

    fp_a1 = compute_canonical_receipt_config_fingerprint(r_a1)
    fp_a2 = compute_canonical_receipt_config_fingerprint(r_a2)
    fp_b1 = compute_canonical_receipt_config_fingerprint(r_b1)
    fp_b2 = compute_canonical_receipt_config_fingerprint(r_b2)
    if fp_a1 != manifest.baseline_config_fingerprint or fp_a2 != manifest.baseline_config_fingerprint:
        structural_reasons.append(
            f"[Evolith-KDG-14] Baseline config fingerprint mismatch: "
            f"A1={fp_a1[:12]}, A2={fp_a2[:12]}, manifest={manifest.baseline_config_fingerprint[:12]}"
        )
    if fp_b1 != manifest.candidate_config_fingerprint or fp_b2 != manifest.candidate_config_fingerprint:
        structural_reasons.append(
            f"[Evolith-KDG-14] Candidate config fingerprint mismatch: "
            f"B1={fp_b1[:12]}, B2={fp_b2[:12]}, manifest={manifest.candidate_config_fingerprint[:12]}"
        )

    try:
        t_reg = parse_utc_timestamp(manifest.preregistered_at_utc)
        t_a1 = parse_utc_timestamp(r_a1.created_at_utc)
        t_b1 = parse_utc_timestamp(r_b1.created_at_utc)
        t_b2 = parse_utc_timestamp(r_b2.created_at_utc)
        t_a2 = parse_utc_timestamp(r_a2.created_at_utc)
        if t_reg > t_a1:
            structural_reasons.append(
                f"[Evolith-KDG-14] Manifest `preregistered_at_utc={manifest.preregistered_at_utc}` "
                f"is after leg A1 `{r_a1.created_at_utc}` (post-hoc registration forbidden)"
            )
        if not (t_a1 < t_b1 < t_b2 < t_a2):
            structural_reasons.append(
                f"AB/BA raw timestamps are not strictly ordered A1 < B1 < B2 < A2 "
                f"({r_a1.created_at_utc}, {r_b1.created_at_utc}, {r_b2.created_at_utc}, {r_a2.created_at_utc})"
            )
    except ValueError as exc:
        structural_reasons.append(f"AB/BA timestamp parse error: {exc}")

    v_b1_a1 = adjudicate_evalith_receipt(r_b1, incumbent=r_a1, policy=pol)
    v_b2_a2 = adjudicate_evalith_receipt(r_b2, incumbent=r_a2, policy=pol)
    if v_b1_a1.status != EvalithVerdictStatus.ACCEPTED:
        adjudication_reasons.append(
            f"B1 (`{b1_id}`) vs A1 (`{a1_id}`)={v_b1_a1.status.value}: {v_b1_a1.failure_summary()}"
        )
    if v_b2_a2.status != EvalithVerdictStatus.ACCEPTED:
        adjudication_reasons.append(
            f"B2 (`{b2_id}`) vs A2 (`{a2_id}`)={v_b2_a2.status.value}: {v_b2_a2.failure_summary()}"
        )

    b1_inc_status: str | None = None
    b2_inc_status: str | None = None
    if manifest.precision_track == "lossless":
        if approved_incumbent_receipt is None:
            structural_reasons.append(
                "[Evolith-KDG-14] Lossless AB/BA promotion requires a verified `approved_incumbent_receipt`."
            )
        else:
            v_b1_inc = adjudicate_evalith_receipt(
                r_b1, incumbent=approved_incumbent_receipt, policy=pol
            )
            v_b2_inc = adjudicate_evalith_receipt(
                r_b2, incumbent=approved_incumbent_receipt, policy=pol
            )
            b1_inc_status = v_b1_inc.status.value
            b2_inc_status = v_b2_inc.status.value
            if v_b1_inc.status != EvalithVerdictStatus.ACCEPTED:
                adjudication_reasons.append(
                    f"B1 (`{b1_id}`) vs incumbent (`{approved_incumbent_receipt.run_id}`)="
                    f"{v_b1_inc.status.value}: {v_b1_inc.failure_summary()}"
                )
            if v_b2_inc.status != EvalithVerdictStatus.ACCEPTED:
                adjudication_reasons.append(
                    f"B2 (`{b2_id}`) vs incumbent (`{approved_incumbent_receipt.run_id}`)="
                    f"{v_b2_inc.status.value}: {v_b2_inc.failure_summary()}"
                )

    all_reasons = [*structural_reasons, *adjudication_reasons]
    if manifest.precision_track != "lossless":
        if structural_reasons:
            return ABBAExperimentVerdict(
                experiment_id=manifest.experiment_id,
                abba_group_id=manifest.abba_group_id,
                legs=dict(manifest.legs),
                leg_receipt_sha256=shas,
                leg_timestamps_utc=timestamps,
                policy_sha256=pol_sha,
                benchmark_contract_sha256=contract_sha,
                verdict="REJECTED",
                approval_state=CandidateApprovalState.INVALID_EVIDENCE,
                b1_vs_a1_status=v_b1_a1.status.value,
                b2_vs_a2_status=v_b2_a2.status.value,
                b1_vs_incumbent_status=b1_inc_status,
                b2_vs_incumbent_status=b2_inc_status,
                reasons=tuple(all_reasons),
            )
        lossy_reasons = (
            *adjudication_reasons,
            "Calibrated-lossy AB/BA experiment is isolated from the lossless incumbent promotion track.",
        )
        return ABBAExperimentVerdict(
            experiment_id=manifest.experiment_id,
            abba_group_id=manifest.abba_group_id,
            legs=dict(manifest.legs),
            leg_receipt_sha256=shas,
            leg_timestamps_utc=timestamps,
            policy_sha256=pol_sha,
            benchmark_contract_sha256=contract_sha,
            verdict="REJECTED",
            approval_state=CandidateApprovalState.CALIBRATED_LOSSY_EXPERIMENT,
            b1_vs_a1_status=v_b1_a1.status.value,
            b2_vs_a2_status=v_b2_a2.status.value,
            b1_vs_incumbent_status=b1_inc_status,
            b2_vs_incumbent_status=b2_inc_status,
            reasons=lossy_reasons,
        )

    if not all_reasons:
        return ABBAExperimentVerdict(
            experiment_id=manifest.experiment_id,
            abba_group_id=manifest.abba_group_id,
            legs=dict(manifest.legs),
            leg_receipt_sha256=shas,
            leg_timestamps_utc=timestamps,
            policy_sha256=pol_sha,
            benchmark_contract_sha256=contract_sha,
            verdict="ACCEPTED",
            approval_state=CandidateApprovalState.ABBA_VERIFIED,
            b1_vs_a1_status=v_b1_a1.status.value,
            b2_vs_a2_status=v_b2_a2.status.value,
            b1_vs_incumbent_status=b1_inc_status,
            b2_vs_incumbent_status=b2_inc_status,
            reasons=("All 4 raw AB/BA legs passed contract, pre-registration, fingerprint, timestamp, gate, and live incumbent adjudication.",),
        )

    if structural_reasons:
        outcome_state = CandidateApprovalState.INVALID_EVIDENCE
    elif manifest.candidate_tradeoff_note:
        outcome_state = CandidateApprovalState.MULTI_REGIME_TRADEOFF
    else:
        outcome_state = CandidateApprovalState.REJECTED
    return ABBAExperimentVerdict(
        experiment_id=manifest.experiment_id,
        abba_group_id=manifest.abba_group_id,
        legs=dict(manifest.legs),
        leg_receipt_sha256=shas,
        leg_timestamps_utc=timestamps,
        policy_sha256=pol_sha,
        benchmark_contract_sha256=contract_sha,
        verdict="REJECTED",
        approval_state=outcome_state,
        b1_vs_a1_status=v_b1_a1.status.value,
        b2_vs_a2_status=v_b2_a2.status.value,
        b1_vs_incumbent_status=b1_inc_status,
        b2_vs_incumbent_status=b2_inc_status,
        reasons=tuple(all_reasons),
    )

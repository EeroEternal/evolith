"""Trusted Promotion Ledger, Raw-Receipt Adjudication, AB/BA Manifests, and Baseline Verification.

Architectural principle:
    Knowledge packs may only *record* adjudication outcomes; they never *decide* them.
    Only the Trusted Adjudicator operating on SHA-256-verified raw `EvalithReceiptV1`
    files together with the hash-chained append-only Promotion Ledger (`ledger/promotions.jsonl`)
    can establish `is_incumbent`, `is_verified_winner`, or `is_deployment_approved`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithScenarioMetrics,
    EvalithVerdictStatus,
    _validate_scenario_numeric_and_completion,
    adjudicate_evalith_receipt,
)
from evolith.core.knowledge import scan_privacy_leaks

MANDATORY_EVIDENCE_PACKS: frozenset[str] = frozenset({"ascend_950pr"})
BENCHMARK_RECEIPTS_DIRNAME = "receipts"
PROMOTION_LEDGER_DIRNAME = "ledger"
PROMOTION_LEDGER_FILENAME = "promotions.jsonl"
PROMOTION_LEDGER_RELPATH = f"{PROMOTION_LEDGER_DIRNAME}/{PROMOTION_LEDGER_FILENAME}"
EXPERIMENTS_DIRNAME = "experiments"
RUNS_REGISTRY_FILENAME = "runs_registry.json"
VERDICTS_DIRNAME = "verdicts"
TRUSTED_BASELINE_BUNDLE_FILENAME = ".evolith_trusted_baseline.json"
GENESIS_PREV_SHA256 = "0" * 64

PRIOR_SCENARIO_SPECS: tuple[tuple[str, str], ...] = (
    ("b1", "B1 Single Stream"),
    ("c10", "C10 Medium Concurrency"),
    ("c32", "C32 High Concurrency"),
    ("c64", "C64 Saturation Concurrency"),
    ("l4k", "L4K Long Context"),
    ("l32k_apc90", "L32K APC90 Prefix Cache"),
)

_SCENARIO_METRIC_SUFFIXES: tuple[str, ...] = (
    "_tps",
    "_ttft_ms",
    "_tpot_ms",
    "_p99_itl_ms",
)
_FORBIDDEN_REGISTRY_METRIC_KEYS: frozenset[str] = frozenset(
    f"{prefix}{suffix}"
    for prefix, _ in PRIOR_SCENARIO_SPECS
    for suffix in _SCENARIO_METRIC_SUFFIXES
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_COLD_CACHE_NOTE_RE = re.compile(
    r"\b(cold[_\s-]?cache|apc[_\s-]?disabled|cache[_\s-]?hit[_\s-]?rate\s*=\s*0(?:\.0+)?%?)\b",
    re.IGNORECASE,
)


class ReceiptVerificationError(ValueError):
    """Raised when a raw receipt file is missing, tampered, or violates schema/privacy rules."""


class CandidateApprovalState(str, Enum):
    """Explicit lifecycle & governance states for every evaluated candidate."""

    PROPOSED = "PROPOSED"
    MEASURED = "MEASURED"
    CORRECTNESS_VERIFIED = "CORRECTNESS_VERIFIED"
    SINGLE_RUN_ACCEPTED = "SINGLE_RUN_ACCEPTED"
    ABBA_VERIFIED = "ABBA_VERIFIED"
    DEPLOYMENT_APPROVED = "DEPLOYMENT_APPROVED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    RETEST_REQUIRED = "RETEST_REQUIRED"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"
    MULTI_REGIME_TRADEOFF = "MULTI_REGIME_TRADEOFF"
    CALIBRATED_LOSSY_EXPERIMENT = "CALIBRATED_LOSSY_EXPERIMENT"
    HISTORICAL_MIGRATION_AUDIT = "HISTORICAL_MIGRATION_AUDIT"
    EXTERNAL_BASELINE_REFERENCE = "EXTERNAL_BASELINE_REFERENCE"


PROMOTABLE_APPROVAL_STATES: frozenset[CandidateApprovalState] = frozenset(
    {
        CandidateApprovalState.SINGLE_RUN_ACCEPTED,
        CandidateApprovalState.ABBA_VERIFIED,
        CandidateApprovalState.DEPLOYMENT_APPROVED,
    }
)
VERIFIED_WINNER_APPROVAL_STATES: frozenset[CandidateApprovalState] = frozenset(
    {
        CandidateApprovalState.ABBA_VERIFIED,
        CandidateApprovalState.DEPLOYMENT_APPROVED,
    }
)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a JSON-compatible payload into canonical UTF-8 bytes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_json_sha256(payload: Any) -> str:
    """Return lowercase 64-hex SHA-256 digest of canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def trusted_policy_sha256(policy: EvalithRegressionPolicy | None = None) -> str:
    """Compute canonical SHA-256 digest of the trusted Evalith admission policy."""
    return (policy or EvalithRegressionPolicy()).canonical_sha256()


def match_receipt_scenario(
    rec: EvalithReceiptV1,
    prefix: str,
) -> EvalithScenarioMetrics | None:
    """Match a logical scenario prefix (e.g. `b1`, `l32k_apc90`) in a raw `EvalithReceiptV1`."""
    by_sid = {s.scenario_id: s for s in rec.scenarios}
    if prefix in by_sid:
        return by_sid[prefix]
    for sid, sc in by_sid.items():
        if sid.startswith(f"{prefix}_"):
            return sc
    if prefix == "l32k_apc90":
        for sid, sc in by_sid.items():
            if sid.startswith("l32k_"):
                return sc
    return None


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string (supporting `Z` or `+00:00`)."""
    cleaned = ts.strip()
    if not cleaned:
        raise ValueError("empty created_at_utc timestamp")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp `{ts}` lacks UTC timezone offset")
    return dt


class FailStopReceiptWitness(BaseModel):
    """Tracked witness file for historical gate-fail-stopped runs that aborted before scenario JSON."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.failstop_witness.v1"] = "evolith.failstop_witness.v1"
    run_id: str = Field(min_length=1)
    run_key: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    hardware: str = Field(min_length=1)
    gate_passed_cases: int = Field(ge=0)
    gate_total_cases: int = Field(ge=1)
    gates_passed: Literal[False] = False
    failed_case_ids: tuple[str, ...] = Field(min_length=1)
    legacy_stdout_sha256: str
    extra_metrics: dict[str, float | int] = Field(default_factory=dict)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_witness(self) -> FailStopReceiptWitness:
        if not _SHA256_HEX_RE.match(self.legacy_stdout_sha256):
            raise ValueError(
                f"[Evolith-KDG-11] Invalid `legacy_stdout_sha256` on failstop witness `{self.run_id}`"
            )
        if self.gate_passed_cases >= self.gate_total_cases:
            raise ValueError(
                f"[Evolith-KDG-11] Failstop witness `{self.run_id}` must have `gate_passed_cases < gate_total_cases`"
            )
        return self


class BenchmarkContract(BaseModel):
    """Target suite/engine/model/hardware & APC90 contract for raw receipt verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_id: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    model: str = Field(min_length=1)
    hardware: str = Field(min_length=1)
    tp_size: int = Field(default=8, ge=1)
    evalith_version: str = Field(default="0.4.0", min_length=1)
    required_scenarios: tuple[str, ...] = tuple(p for p, _ in PRIOR_SCENARIO_SPECS)
    required_scenario_ids: tuple[str, ...] = ()
    min_gate_cases: int = Field(default=1, ge=1)
    min_external_gate_cases: int = Field(default=1, ge=1)
    min_l32k_apc90_input_tokens: float = Field(default=24000.0, ge=0.0)
    min_l32k_apc90_cache_hit_rate: float = Field(default=0.50, ge=0.0, le=1.0)

    def canonical_sha256(self) -> str:
        return canonical_json_sha256(self.model_dump(mode="json"))


def load_verified_receipt(
    run_id: str,
    expected_sha256: str,
    receipts_dir: Path,
    *,
    allow_failstop_witness: bool = False,
    expected_witness_sha256: str | None = None,
) -> EvalithReceiptV1 | FailStopReceiptWitness:
    """Load and SHA-256-verify a raw receipt file from `receipts_dir`.

    Never synthesizes metrics; fails deterministically if missing, modified, or malformed.
    """
    if allow_failstop_witness:
        witness_path = receipts_dir / f"{run_id}.failstop.json"
        if not witness_path.is_file():
            raise ReceiptVerificationError(
                f"[Evolith-KDG-11] Missing failstop witness receipt `{witness_path.name}` for `run_id={run_id}` | "
                "every archived run (including gate-fail-stopped runs) must have a tracked SHA-verified file in `receipts/` | "
                f"Fix: restore `{witness_path.name}` matching `witness_receipt_sha256`."
            )
        raw_bytes = witness_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if expected_witness_sha256 and actual_sha != expected_witness_sha256:
            raise ReceiptVerificationError(
                f"[Evolith-KDG-11] SHA-256 mismatch on failstop witness `{witness_path.name}` "
                f"(`{actual_sha[:12]}` != pinned `{expected_witness_sha256[:12]}`) | "
                "failstop witness bytes are immutable | "
                f"Fix: restore verbatim `{witness_path.name}`."
            )
        raw_text = raw_bytes.decode("utf-8")
        leaks = scan_privacy_leaks(raw_text, witness_path.name)
        if leaks:
            raise ReceiptVerificationError(leaks[0])
        try:
            witness = FailStopReceiptWitness.model_validate_json(raw_text)
        except Exception as exc:
            raise ReceiptVerificationError(
                f"[Evolith-KDG-11] Malformed failstop witness `{witness_path.name}`: {exc}"
            ) from exc
        if witness.run_id != run_id:
            raise ReceiptVerificationError(
                f"[Evolith-KDG-11] Failstop witness `{witness_path.name}` has `run_id={witness.run_id!r}` != `{run_id!r}`"
            )
        if witness.legacy_stdout_sha256 != expected_sha256:
            raise ReceiptVerificationError(
                f"[Evolith-KDG-11] Failstop witness `{witness_path.name}` `legacy_stdout_sha256` "
                f"`{witness.legacy_stdout_sha256[:12]}` != pinned `{expected_sha256[:12]}`"
            )
        return witness

    receipt_path = receipts_dir / f"{run_id}.json"
    if not receipt_path.is_file():
        raise ReceiptVerificationError(
            f"[Evolith-KDG-11] Missing raw receipt `{receipt_path.name}` for `run_id={run_id}` | "
            "formal adjudication requires the exact SHA-256-verified raw EvalithReceiptV1 JSON file | "
            f"Fix: restore `{receipt_path.name}` matching `receipt_sha256={expected_sha256[:12]}`."
        )
    raw_bytes = receipt_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ReceiptVerificationError(
            f"[Evolith-KDG-11] Raw receipt `{receipt_path.name}` SHA-256 mismatch "
            f"(`{actual_sha[:12]}` != pinned `{expected_sha256[:12]}`) | "
            "archived raw receipt bytes must match the pinned digest verbatim | "
            f"Fix: restore unmodified `{receipt_path.name}`."
        )
    raw_text = raw_bytes.decode("utf-8")
    leaks = scan_privacy_leaks(raw_text, receipt_path.name)
    if leaks:
        raise ReceiptVerificationError(leaks[0])
    try:
        receipt = EvalithReceiptV1.model_validate_json(raw_text)
    except Exception as exc:
        raise ReceiptVerificationError(
            f"[Evolith-KDG-11] Failed to parse raw EvalithReceiptV1 `{receipt_path.name}`: {exc}"
        ) from exc
    if receipt.run_id != run_id:
        raise ReceiptVerificationError(
            f"[Evolith-KDG-11] Raw receipt `{receipt_path.name}` has `run_id={receipt.run_id!r}` != `{run_id!r}` | "
            "receipt filename, internal run_id, and SHA-256 binding must match one single run | "
            "Fix: archive the exact matching receipt JSON."
        )
    return receipt


def _canonical_engine_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def _alnum_norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def _scenario_matches_prefix(scenario_id: str, prefix: str) -> bool:
    if scenario_id == prefix or scenario_id.startswith(f"{prefix}_"):
        return True
    if prefix == "l32k_apc90" and scenario_id.startswith("l32k_"):
        return True
    return False


def validate_benchmark_contract_identity(
    receipt: EvalithReceiptV1,
    *,
    expected_contract: BenchmarkContract,
    is_external_reference: bool = False,
) -> list[str]:
    """Validate immutable suite/version/model/hardware/tp_size/engine contract identity."""
    violations: list[str] = []
    rid = receipt.run_id

    if not receipt.suite_id.strip():
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` has empty `suite_id` | "
            "unanchored receipts cannot be compared across benchmark suites | "
            f"Fix: record `suite_id={expected_contract.suite_id!r}` in the Evalith receipt."
        )
    elif receipt.suite_id.strip() != expected_contract.suite_id:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` `suite_id={receipt.suite_id!r}` != "
            f"expected `{expected_contract.suite_id!r}` | "
            "cross-suite comparisons invalidate promotion verdicts | "
            f"Fix: run suite `{expected_contract.suite_id}`."
        )

    if receipt.evalith_version.strip() != expected_contract.evalith_version:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` `evalith_version={receipt.evalith_version!r}` != "
            f"expected `{expected_contract.evalith_version!r}` | "
            "mixing evaluator versions invalidates apples-to-apples comparisons | "
            f"Fix: evaluate with Evalith `{expected_contract.evalith_version}`."
        )

    if receipt.fingerprint.model.strip() != expected_contract.model:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` model `{receipt.fingerprint.model!r}` != "
            f"expected `{expected_contract.model!r}` | "
            "substituting a receipt from another model cannot pass admission | "
            f"Fix: evaluate model `{expected_contract.model}`."
        )
    if receipt.fingerprint.hardware.strip() != expected_contract.hardware:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` hardware `{receipt.fingerprint.hardware!r}` != "
            f"expected `{expected_contract.hardware!r}` | "
            "cross-hardware receipts cannot be compared in the same pack contract | "
            f"Fix: evaluate on `{expected_contract.hardware}`."
        )
    if receipt.fingerprint.tp_size != expected_contract.tp_size:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` `tp_size={receipt.fingerprint.tp_size}` != "
            f"expected `{expected_contract.tp_size}` | "
            "changing tensor-parallel world size invalidates hardware comparability | "
            f"Fix: run with `tp_size={expected_contract.tp_size}`."
        )

    cand_eng = _canonical_engine_name(receipt.fingerprint.engine)
    exp_eng = _canonical_engine_name(expected_contract.engine)
    if not is_external_reference and cand_eng != exp_eng:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` engine `{receipt.fingerprint.engine!r}` != "
            f"expected `{expected_contract.engine!r}` | "
            "external engine receipts are non-promotable references only and cannot act as Evolith candidates | "
            f"Fix: evaluate `{expected_contract.engine}` or mark external reference rows explicitly."
        )
    if is_external_reference and cand_eng == exp_eng:
        violations.append(
            f"[Evolith-KDG-13] External reference `{rid}` unexpectedly uses target engine `{receipt.fingerprint.engine!r}`"
        )
    return violations


def validate_benchmark_contract(
    receipt: EvalithReceiptV1,
    *,
    expected_contract: BenchmarkContract,
    is_external_reference: bool = False,
    expected_gates_passed: str | None = None,
    prior_metrics: Mapping[str, float | int] | None = None,
    check_apc90_contract: bool = True,
) -> list[str]:
    """Validate suite, fingerprint, gate counts, scenario telemetry, and APC90 contract integrity."""
    violations: list[str] = validate_benchmark_contract_identity(
        receipt,
        expected_contract=expected_contract,
        is_external_reference=is_external_reference,
    )
    rid = receipt.run_id

    passed_cases = sum(1 for c in receipt.gates.cases if c.passed)
    total_cases = len(receipt.gates.cases)
    min_cases = max(
        1,
        expected_contract.min_external_gate_cases
        if is_external_reference
        else expected_contract.min_gate_cases,
    )
    if total_cases < min_cases:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` executed {total_cases} gate case(s) < "
            f"required minimum {min_cases} | "
            "empty or stripped correctness gate suites cannot pass contract verification | "
            f"Fix: execute all {min_cases} required Evalith correctness/APC gate cases."
        )
    derived_passed = (
        total_cases >= min_cases
        and passed_cases == total_cases
        and not receipt.gates.failed_case_ids
    )
    if receipt.gates.passed != derived_passed:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` `gates.passed={receipt.gates.passed}` contradicts "
            f"case results ({passed_cases}/{total_cases}, min={min_cases}, failed={receipt.gates.failed_case_ids})"
        )
    if expected_gates_passed is not None:
        actual_frac = f"{passed_cases}/{total_cases}"
        if actual_frac != expected_gates_passed:
            violations.append(
                f"[Evolith-KDG-11] Receipt `{rid}` gate fraction `{actual_frac}` != "
                f"recorded `{expected_gates_passed}`"
            )

    if not receipt.scenarios:
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` contains zero measured scenarios | "
            "empty receipts cannot pass formal adjudication | "
            "Fix: capture complete scenario measurements."
        )
        return violations

    sids = [sc.scenario_id for sc in receipt.scenarios]
    if len(sids) != len(set(sids)):
        violations.append(
            f"[Evolith-KDG-13] Receipt `{rid}` contains duplicate scenario_id(s): {sids} | "
            "duplicating scenarios biases weighted TPS adjudication | "
            "Fix: record each scenario exactly once."
        )
    for prefix, _ in PRIOR_SCENARIO_SPECS:
        matched_ids = [sid for sid in sids if _scenario_matches_prefix(sid, prefix)]
        if len(matched_ids) > 1:
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` has multiple scenarios {matched_ids} matching canonical "
                f"prefix `{prefix}` | duplicate or aliased scenarios cannot bias adjudication | "
                "Fix: keep one canonical scenario per contract slot."
            )
    if expected_contract.required_scenario_ids:
        req_set = set(expected_contract.required_scenario_ids)
        if set(sids) != req_set or len(sids) != len(req_set):
            missing = sorted(req_set - set(sids))
            extra = sorted(set(sids) - req_set)
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` scenario_id set mismatch "
                f"(missing={missing}, extra={extra}) | "
                "exact required scenario_id membership is mandatory | "
                f"Fix: run exact suite `{expected_contract.suite_id}` scenarios."
            )

    for sc in receipt.scenarios:
        for num_err in _validate_scenario_numeric_and_completion(sc):
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` scenario `{sc.scenario_id}` {num_err}"
            )

    for prefix in expected_contract.required_scenarios:
        req_sc = match_receipt_scenario(receipt, prefix)
        if req_sc is None:
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` is missing required scenario `{prefix}` | "
                "all required benchmark contract scenarios must be present in the raw receipt | "
                f"Fix: run full suite `{expected_contract.suite_id}`."
            )
            continue
        if prefix == "b1" and req_sc.avg_input_tokens > 1024.0:
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` scenario `{sc.scenario_id}` has `avg_input_tokens={sc.avg_input_tokens}` "
                "(expected short B1 prompt <= 1024 tokens; possible scenario swap)"
            )
        if prefix == "l4k" and sc.avg_input_tokens > 0.0 and sc.avg_input_tokens < 2048.0:
            violations.append(
                f"[Evolith-KDG-13] Receipt `{rid}` scenario `{sc.scenario_id}` has `avg_input_tokens={sc.avg_input_tokens}` "
                "(expected L4K prompt >= 2048 tokens; possible scenario swap)"
            )
        if prefix == "l32k_apc90" and check_apc90_contract and not is_external_reference:
            if "apc90" not in sc.scenario_id.lower() and sc.scenario_id.lower() != "l32k_apc90":
                violations.append(
                    f"[Evolith-KDG-13] Receipt `{rid}` `l32k_apc90` slot bound to non-APC90 scenario `{sc.scenario_id}` | "
                    "cold-cache or non-APC90 scenarios cannot spoof the L32K APC90 contract | "
                    "Fix: execute the genuine `l32k_32768_256_apc90_c2` APC90 scenario."
                )
            if sc.avg_input_tokens < expected_contract.min_l32k_apc90_input_tokens:
                violations.append(
                    f"[Evolith-KDG-13] Receipt `{rid}` `l32k_apc90` `avg_input_tokens={sc.avg_input_tokens:.1f}` "
                    f"< contract floor {expected_contract.min_l32k_apc90_input_tokens:.1f} | "
                    "stalled, cold, or swapped short-context runs violate the 32K APC90 contract | "
                    "Fix: record a valid 32K APC90 scenario."
                )
            else:
                cache_hit_rate = sc.avg_cached_tokens / sc.avg_input_tokens
                if cache_hit_rate < expected_contract.min_l32k_apc90_cache_hit_rate:
                    violations.append(
                        f"[Evolith-KDG-13] Receipt `{rid}` `l32k_apc90` cache hit rate "
                        f"`{cache_hit_rate:.3f}` (`avg_cached_tokens={sc.avg_cached_tokens:.1f}` / "
                        f"`avg_input_tokens={sc.avg_input_tokens:.1f}`) < required "
                        f"`{expected_contract.min_l32k_apc90_cache_hit_rate:.2f}` | "
                        "cold-cache receipts cannot spoof the L32K APC90 prefix-cache contract | "
                        "Fix: enable APC and verify warm prefix-cache hits on `l32k_apc90`."
                    )
            if _COLD_CACHE_NOTE_RE.search(receipt.notes or ""):
                violations.append(
                    f"[Evolith-KDG-13] Receipt `{rid}` notes carry cold-cache marker while claiming L32K APC90 contract"
                )

    if prior_metrics is not None:
        for prefix, _ in PRIOR_SCENARIO_SPECS:
            prior_sc = match_receipt_scenario(receipt, prefix)
            if prior_sc is None:
                continue
            for metric_key, expected_val in (
                (f"{prefix}_tps", float(prior_sc.output_tps)),
                (f"{prefix}_ttft_ms", float(prior_sc.ttft_mean_ms)),
                (f"{prefix}_tpot_ms", float(prior_sc.tpot_mean_ms)),
                (f"{prefix}_p99_itl_ms", float(prior_sc.itl_p99_ms)),
            ):
                if metric_key in prior_metrics:
                    actual_val = float(prior_metrics[metric_key])
                    if not math.isclose(actual_val, expected_val, rel_tol=0.0, abs_tol=1e-2):
                        violations.append(
                            f"[Evolith-KDG-11] Receipt `{rid}` metric `{metric_key}={actual_val}` "
                            f"!= raw receipt `{expected_val}`"
                        )
    return violations


class RunRegistryEntry(BaseModel):
    """Human/system experiment registry row (strictly excludes adjudication state & scenario metrics)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_key: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    wave: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    precision_track: Literal["lossless", "calibrated_lossy", "external_reference"]
    topology: str = Field(min_length=1)
    receipt_relpath: str = Field(min_length=1)
    receipt_sha256: str
    witness_receipt_sha256: str | None = None
    is_failstop_witness: bool = False
    is_external_reference: bool = False
    paired_group_id: str | None = None
    abba_group_id: str | None = None
    abba_role: Literal["A1", "B1", "B2", "A2"] | None = None
    config_summary: str = ""
    auxiliary_metrics: dict[str, float | int] = Field(default_factory=dict)
    historical_migration_note: str | None = None

    @model_validator(mode="after")
    def _validate_registry_entry(self) -> RunRegistryEntry:
        if not _SHA256_HEX_RE.match(self.receipt_sha256):
            raise ValueError(
                f"[Evolith-KDG-11] Invalid `receipt_sha256` on registry run `{self.run_key}`"
            )
        if self.is_failstop_witness:
            if not self.witness_receipt_sha256 or not _SHA256_HEX_RE.match(
                self.witness_receipt_sha256
            ):
                raise ValueError(
                    f"[Evolith-KDG-11] Failstop witness `{self.run_key}` must pin 64-hex `witness_receipt_sha256`"
                )
        forbidden = sorted(
            k for k in self.auxiliary_metrics if k in _FORBIDDEN_REGISTRY_METRIC_KEYS
        )
        if forbidden:
            raise ValueError(
                f"[Evolith-KDG-15] Registry entry `{self.run_key}` contains hand-typed scenario metrics "
                f"{forbidden} | scenario TPS/TTFT/TPOT/P99 must be extracted solely from `receipts/<run_id>.json` | "
                "Fix: remove scenario metrics from `runs_registry.json` and run `evolith knowledge rebuild`."
            )
        if (self.abba_group_id is None) != (self.abba_role is None):
            raise ValueError(
                f"[Evolith-KDG-14] Incomplete AB/BA metadata on registry entry `{self.run_key}`"
            )
        return self


class RunsRegistry(BaseModel):
    """Canonical experiment run input registry (`experiments/runs_registry.json`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.runs_registry.v1"] = "evolith.runs_registry.v1"
    gpu_arch: str = Field(min_length=1)
    soc: str = ""
    cann_version: str = ""
    aic_cores: int = Field(default=0, ge=0)
    aiv_cores: int = Field(default=0, ge=0)
    hbm_gib_per_die: int = Field(default=0, ge=0)
    interconnect: str = ""
    topology_key: str = ""
    model_family: str = ""
    model: str = ""
    evalith_suite: str = ""
    contract: BenchmarkContract
    min_archived_runs: int = Field(default=1, ge=1)
    runs: tuple[RunRegistryEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_registry_consistency(self) -> RunsRegistry:
        if self.model.strip() != self.contract.model.strip():
            raise ValueError(
                f"[Evolith-KDG-13] Registry top-level `model={self.model!r}` != "
                f"`contract.model={self.contract.model!r}` | "
                "registry metadata must match its benchmark contract verbatim | "
                f"Fix: set `model={self.contract.model!r}` in `runs_registry.json`."
            )
        if self.evalith_suite.strip() != self.contract.suite_id.strip():
            raise ValueError(
                f"[Evolith-KDG-13] Registry top-level `evalith_suite={self.evalith_suite!r}` != "
                f"`contract.suite_id={self.contract.suite_id!r}` | "
                "registry suite metadata must match its benchmark contract verbatim | "
                f"Fix: set `evalith_suite={self.contract.suite_id!r}` in `runs_registry.json`."
            )
        if self.model_family.strip():
            norm_mf = _alnum_norm(self.model_family)
            norm_model = _alnum_norm(self.model)
            if not norm_mf or norm_mf not in norm_model:
                raise ValueError(
                    f"[Evolith-KDG-13] Registry `model_family={self.model_family!r}` is inconsistent "
                    f"with `model={self.model!r}` | "
                    "mismatched model_family labels misroute knowledge pack priors | "
                    "Fix: align `model_family` with `contract.model`."
                )
        norm_arch = _alnum_norm(self.gpu_arch)
        norm_hw = _alnum_norm(self.contract.hardware)
        if norm_arch and norm_hw and norm_arch not in norm_hw:
            raise ValueError(
                f"[Evolith-KDG-13] Registry `gpu_arch={self.gpu_arch!r}` is inconsistent "
                f"with `contract.hardware={self.contract.hardware!r}`"
            )
        run_keys = [r.run_key for r in self.runs]
        if len(run_keys) != len(set(run_keys)):
            raise ValueError("[Evolith-KDG-11] Duplicate `run_key` entries in `runs_registry.json`")
        run_ids = [r.run_id for r in self.runs]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("[Evolith-KDG-11] Duplicate `run_id` entries in `runs_registry.json`")
        return self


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


def _load_pack_registry_and_receipts(
    pack_dir: Path,
) -> tuple[
    RunsRegistry,
    dict[str, EvalithReceiptV1 | FailStopReceiptWitness],
    dict[str, ABBAExperimentManifest],
]:
    registry_path = pack_dir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME
    registry = RunsRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    loaded_receipts: dict[str, EvalithReceiptV1 | FailStopReceiptWitness] = {}
    for entry in registry.runs:
        loaded_receipts[entry.run_id] = load_verified_receipt(
            entry.run_id,
            entry.receipt_sha256,
            receipts_dir,
            allow_failstop_witness=entry.is_failstop_witness,
            expected_witness_sha256=entry.witness_receipt_sha256,
        )
    manifests_by_id = {m.experiment_id: m for m in load_abba_manifests(pack_dir)}
    return registry, loaded_receipts, manifests_by_id


def build_promotion_ledger_from_registry(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
) -> tuple[PromotionLedger, dict[str, ABBAExperimentVerdict]]:
    """Bootstrap the hash-chained Promotion Ledger & AB/BA verdicts from scratch."""
    registry, loaded_receipts, manifests_by_id = _load_pack_registry_and_receipts(pack_dir)
    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    for entry in registry.runs:
        sm.emit_entry_events(entry)
    for exp_id in sorted(manifests_by_id):
        sm.emit_abba_event(manifests_by_id[exp_id])
    return PromotionLedger(sm.events), sm.verdicts


def _write_abba_verdict_files(
    pack_dir: Path,
    verdicts: Mapping[str, ABBAExperimentVerdict],
) -> None:
    verdicts_dir = pack_dir / VERDICTS_DIRNAME
    verdicts_dir.mkdir(parents=True, exist_ok=True)
    for exp_id, verdict_obj in sorted(verdicts.items()):
        v_path = verdicts_dir / f"{exp_id.replace('-', '_')}.verdict.json"
        tmp_v = v_path.with_suffix(".json.tmp")
        tmp_v.write_text(
            json.dumps(verdict_obj.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_v.replace(v_path)


def sync_promotion_ledger_append_only(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
    bootstrap_from_scratch: bool = False,
) -> tuple[PromotionLedger, dict[str, ABBAExperimentVerdict]]:
    """Preserve existing `ledger/promotions.jsonl` lines `0..N-1` byte-for-byte and append new events only."""
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH
    if bootstrap_from_scratch or not ledger_path.is_file():
        ledger, verdicts = build_promotion_ledger_from_registry(pack_dir, policy=policy)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_l = ledger_path.with_suffix(".jsonl.tmp")
        tmp_l.write_text(ledger.to_jsonl(), encoding="utf-8")
        tmp_l.replace(ledger_path)
        _write_abba_verdict_files(pack_dir, verdicts)
        return ledger, verdicts

    registry, loaded_receipts, manifests_by_id = _load_pack_registry_and_receipts(pack_dir)
    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    existing_raw_lines = [
        ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    replay_violations: list[str] = []
    for raw_ln in existing_raw_lines:
        ev = PromotionLedgerEvent.model_validate_json(raw_ln)
        replay_violations.extend(sm.step_verify(ev, check_verdict_files=False))
    if replay_violations:
        raise ReceiptVerificationError(
            "Cannot append-only sync over corrupted existing ledger: "
            + "; ".join(replay_violations)
        )

    new_events: list[PromotionLedgerEvent] = []
    for entry in registry.runs:
        if entry.run_id not in sm.audited_run_ids:
            new_events.extend(sm.emit_entry_events(entry))
    for exp_id in sorted(manifests_by_id):
        if exp_id not in sm.adjudicated_experiment_ids:
            new_events.append(sm.emit_abba_event(manifests_by_id[exp_id]))

    new_lines = [
        json.dumps(ev.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for ev in new_events
    ]
    all_lines = [*existing_raw_lines, *new_lines]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_l = ledger_path.with_suffix(".jsonl.tmp")
    tmp_l.write_text(("\n".join(all_lines) + "\n") if all_lines else "", encoding="utf-8")
    tmp_l.replace(ledger_path)
    _write_abba_verdict_files(pack_dir, sm.verdicts)
    return PromotionLedger(sm.events), sm.verdicts


def append_candidate_adjudication_to_pack(
    pack_dir: Path,
    *,
    candidate_run_key: str,
    candidate_run_id: str,
    candidate_receipt_sha256: str,
    evaluated_against_incumbent_run_id: str,
    policy: EvalithRegressionPolicy | None = None,
) -> tuple[PromotionLedger, PromotionLedgerEvent]:
    """Append a single-run candidate adjudication (including `RETEST_REQUIRED`) to persisted pack ledger."""
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH
    registry_path = pack_dir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME
    registry = RunsRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    reg_by_id = {r.run_id: r for r in registry.runs}
    entry = reg_by_id.get(candidate_run_id)
    if entry is None:
        raise ReceiptVerificationError(
            f"[Evolith-Ledger-02] Candidate `{candidate_run_id}` must be registered in `runs_registry.json` first"
        )
    if entry.run_key != candidate_run_key or entry.receipt_sha256 != candidate_receipt_sha256:
        raise ReceiptVerificationError(
            f"[Evolith-Ledger-02] Candidate `{candidate_run_id}` metadata mismatches `runs_registry.json`"
        )

    existing_raw_lines = [
        ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    ledger, pre_errs = verify_promotion_ledger(
        pack_dir,
        policy=policy,
        allow_unaudited_run_ids={candidate_run_id},
    )
    if pre_errs or ledger is None:
        raise ReceiptVerificationError(
            f"Refusing to append to unverified ledger: {'; '.join(pre_errs)}"
        )

    new_ledger, ev = ledger.append_candidate_adjudication(
        candidate_run_key=candidate_run_key,
        candidate_run_id=candidate_run_id,
        candidate_receipt_sha256=candidate_receipt_sha256,
        evaluated_against_incumbent_run_id=evaluated_against_incumbent_run_id,
        receipts_dir=pack_dir / BENCHMARK_RECEIPTS_DIRNAME,
        expected_contract=registry.contract,
        policy=policy,
    )
    new_line = json.dumps(ev.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    tmp_l = ledger_path.with_suffix(".jsonl.tmp")
    tmp_l.write_text("\n".join([*existing_raw_lines, new_line]) + "\n", encoding="utf-8")
    tmp_l.replace(ledger_path)
    return new_ledger, ev


def verify_promotion_ledger(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
    allow_unaudited_run_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[PromotionLedger | None, list[str]]:
    """Independently verify `ledger/promotions.jsonl` against raw receipts and manifests."""
    violations: list[str] = []
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    exp_dir = pack_dir / EXPERIMENTS_DIRNAME
    registry_path = exp_dir / RUNS_REGISTRY_FILENAME
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH

    if not receipts_dir.is_dir():
        violations.append(
            f"[Evolith-KDG-11] `{pack_dir.name}/{BENCHMARK_RECEIPTS_DIRNAME}/` directory is missing | "
            "mandatory raw receipts directory cannot be deleted | "
            "Fix: restore all raw receipt files."
        )
        return None, violations
    if not exp_dir.is_dir() or not registry_path.is_file():
        violations.append(
            f"[Evolith-KDG-15] `{pack_dir.name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` is missing | "
            "experiment registry is required to verify raw receipts and rebuild benchmark_priors.json | "
            "Fix: restore `experiments/runs_registry.json`."
        )
        return None, violations
    if not ledger_path.is_file():
        violations.append(
            f"[Evolith-Ledger-01] `{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}` is missing | "
            "append-only promotion ledger is mandatory for trusted promotion governance | "
            "Fix: restore `ledger/promotions.jsonl`."
        )
        return None, violations

    try:
        registry_raw_text = registry_path.read_text(encoding="utf-8")
        violations.extend(
            scan_privacy_leaks(
                registry_raw_text, f"{pack_dir.name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}"
            )
        )
        registry = RunsRegistry.model_validate_json(registry_raw_text)
    except Exception as exc:
        violations.append(f"[Evolith-KDG-15] Invalid `runs_registry.json`: {exc}")
        return None, violations

    try:
        ledger_raw_text = ledger_path.read_text(encoding="utf-8")
        violations.extend(
            scan_privacy_leaks(ledger_raw_text, f"{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}")
        )
        ledger = PromotionLedger.from_jsonl_text(ledger_raw_text)
    except Exception as exc:
        violations.append(f"[Evolith-Ledger-01] Invalid `ledger/promotions.jsonl`: {exc}")
        return None, violations

    if not ledger.events:
        violations.append(
            f"[Evolith-Ledger-01] `{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}` is empty"
        )
        return None, violations

    try:
        manifests_by_id = {m.experiment_id: m for m in load_abba_manifests(pack_dir)}
    except Exception as exc:
        violations.append(f"[Evolith-KDG-14] Invalid AB/BA manifest in `{pack_dir.name}/experiments/`: {exc}")
        return ledger, violations

    loaded_receipts: dict[str, EvalithReceiptV1 | FailStopReceiptWitness] = {}
    for entry in registry.runs:
        try:
            loaded_receipts[entry.run_id] = load_verified_receipt(
                entry.run_id,
                entry.receipt_sha256,
                receipts_dir,
                allow_failstop_witness=entry.is_failstop_witness,
                expected_witness_sha256=entry.witness_receipt_sha256,
            )
        except ReceiptVerificationError as exc:
            violations.append(str(exc))

    if violations:
        return ledger, violations

    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    for ev in ledger.events:
        violations.extend(sm.step_verify(ev, check_verdict_files=True))

    missing_audited = [
        r.run_id
        for r in registry.runs
        if r.run_id not in sm.audited_run_ids and r.run_id not in allow_unaudited_run_ids
    ]
    if missing_audited:
        violations.append(
            f"[Evolith-Ledger-02] Runs {missing_audited} in `runs_registry.json` are missing from `ledger/promotions.jsonl`"
        )

    missing_manifests = sorted(set(manifests_by_id) - sm.adjudicated_experiment_ids)
    if missing_manifests:
        violations.append(
            f"[Evolith-KDG-14] AB/BA manifests {missing_manifests} are missing `abba_experiment_adjudication` events in `ledger/promotions.jsonl`"
        )

    return ledger, violations


# ---------------------------------------------------------------------------
# Trusted Historical Baseline Bundle (`29D` — local Git + remote CI bundle)
# ---------------------------------------------------------------------------


class TrustedBaselinePackSnapshot(BaseModel):
    """Raw (schema-evolution-safe) baseline snapshot for one knowledge pack."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_name: str = Field(min_length=1)
    benchmark_priors_raw: dict[str, Any] | None = None
    benchmark_priors_sha256: str | None = None
    runs_registry_raw: dict[str, Any] | None = None
    runs_registry_sha256: str | None = None
    abba_manifests_raw: dict[str, str] = Field(default_factory=dict)
    ledger_lines: tuple[str, ...] = ()
    ledger_sha256: str | None = None
    manifest_sha256: str

    def compute_manifest_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("manifest_sha256", None)
        return canonical_json_sha256(payload)

    @model_validator(mode="after")
    def _validate_manifest_hash(self) -> TrustedBaselinePackSnapshot:
        expected = self.compute_manifest_sha256()
        if self.manifest_sha256 != expected:
            raise ValueError(
                f"[Evolith-KDG-12-BASELINE] Corrupted pack snapshot `{self.pack_name}` "
                f"(`{self.manifest_sha256[:12]}` != `{expected[:12]}`)"
            )
        return self


class TrustedBaselineBundle(BaseModel):
    """Portable trusted historical baseline bundle transferred by `scripts/ci_linux.sh`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.trusted_baseline.v1"] = "evolith.trusted_baseline.v1"
    baseline_ref: str = Field(min_length=1)
    commit_sha: str = Field(min_length=7)
    packs: dict[str, TrustedBaselinePackSnapshot] = Field(default_factory=dict)
    bundle_sha256: str

    def compute_bundle_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("bundle_sha256", None)
        return canonical_json_sha256(payload)

    @model_validator(mode="after")
    def _validate_bundle_hash(self) -> TrustedBaselineBundle:
        expected = self.compute_bundle_sha256()
        if self.bundle_sha256 != expected:
            raise ValueError(
                f"[Evolith-KDG-12-BASELINE] Corrupted trusted baseline bundle "
                f"(`{self.bundle_sha256[:12]}` != `{expected[:12]}`)"
            )
        return self


def _git_is_repo_root(project_root: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    try:
        return Path(proc.stdout.strip()).resolve() == project_root.resolve()
    except OSError:
        return False


def _git_show_optional_file(project_root: Path, ref: str, relpath: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "-C", str(project_root), "show", f"{ref}:{relpath}"],
        capture_output=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_list_tree_files(project_root: Path, ref: str, rel_dir: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(project_root), "ls-tree", "--name-only", ref, f"{rel_dir}/"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return []
    return sorted(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())


def _build_pack_snapshot_from_git(
    project_root: Path,
    commit_sha: str,
    pack_name: str,
) -> TrustedBaselinePackSnapshot | None:
    base_rel = f"knowledge_packs/{pack_name}"
    priors_bytes = _git_show_optional_file(project_root, commit_sha, f"{base_rel}/benchmark_priors.json")
    reg_bytes = _git_show_optional_file(
        project_root, commit_sha, f"{base_rel}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}"
    )
    ledger_bytes = _git_show_optional_file(project_root, commit_sha, f"{base_rel}/{PROMOTION_LEDGER_RELPATH}")

    abba_manifests_raw: dict[str, str] = {}
    for rel_path in _git_list_tree_files(project_root, commit_sha, f"{base_rel}/{EXPERIMENTS_DIRNAME}"):
        fname = Path(rel_path).name
        if fname.endswith("_abba.json"):
            m_bytes = _git_show_optional_file(project_root, commit_sha, rel_path)
            if m_bytes is not None:
                abba_manifests_raw[fname] = m_bytes.decode("utf-8")

    if priors_bytes is None and reg_bytes is None and ledger_bytes is None and not abba_manifests_raw:
        return None

    priors_raw: dict[str, Any] | None = None
    priors_sha: str | None = None
    if priors_bytes is not None:
        priors_sha = hashlib.sha256(priors_bytes).hexdigest()
        try:
            parsed_priors = json.loads(priors_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Malformed historical `{base_rel}/benchmark_priors.json` "
                f"at `{commit_sha[:10]}`: {exc}"
            ) from exc
        if not isinstance(parsed_priors, dict):
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Historical `{base_rel}/benchmark_priors.json` at `{commit_sha[:10]}` is not a JSON object"
            )
        priors_raw = parsed_priors

    reg_raw: dict[str, Any] | None = None
    reg_sha: str | None = None
    if reg_bytes is not None:
        reg_sha = hashlib.sha256(reg_bytes).hexdigest()
        try:
            parsed_reg = json.loads(reg_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Malformed historical `{base_rel}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` "
                f"at `{commit_sha[:10]}`: {exc}"
            ) from exc
        if not isinstance(parsed_reg, dict):
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Historical runs_registry at `{commit_sha[:10]}` is not a JSON object"
            )
        reg_raw = parsed_reg

    ledger_lines: tuple[str, ...] = ()
    ledger_sha: str | None = None
    if ledger_bytes is not None:
        ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()
        ledger_lines = tuple(
            ln.strip() for ln in ledger_bytes.decode("utf-8").splitlines() if ln.strip()
        )

    unsigned_snap: dict[str, Any] = {
        "pack_name": pack_name,
        "benchmark_priors_raw": priors_raw,
        "benchmark_priors_sha256": priors_sha,
        "runs_registry_raw": reg_raw,
        "runs_registry_sha256": reg_sha,
        "abba_manifests_raw": abba_manifests_raw,
        "ledger_lines": list(ledger_lines),
        "ledger_sha256": ledger_sha,
    }
    manifest_sha = canonical_json_sha256(unsigned_snap)
    return TrustedBaselinePackSnapshot.model_validate(
        {**unsigned_snap, "manifest_sha256": manifest_sha}
    )


def _is_head_self_ref(ref: str) -> bool:
    return ref.strip() in {"HEAD", "@"}


def export_trusted_baseline_bundle(
    project_root: Path,
    *,
    baseline_ref: str = "origin/main",
    output_path: Path | None = None,
    require_trusted_baseline: bool = False,
) -> TrustedBaselineBundle:
    """Export a raw historical baseline bundle from Git without degrading `origin/main` to `HEAD`."""
    if not _git_is_repo_root(project_root):
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] `{project_root}` is not a Git repository root; cannot export baseline bundle"
        )
    if require_trusted_baseline and _is_head_self_ref(baseline_ref):
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] Refusing to use `{baseline_ref}` self-comparison under "
            "`require_trusted_baseline=True` | "
            "comparing HEAD against itself hides committed tampering | "
            "Fix: fetch `origin/main` and pass `--baseline-ref origin/main`."
        )
    rev_proc = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "--verify", f"{baseline_ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    if rev_proc.returncode != 0:
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] Refusing to fall back to HEAD self-comparison when trusted "
            f"baseline ref `{baseline_ref}` is unavailable | "
            "shallow clones or missing remotes must fail closed rather than silently self-comparing | "
            f"Fix: fetch `{baseline_ref}` before running verification."
        )
    commit_sha = rev_proc.stdout.strip()

    pack_names: set[str] = set(MANDATORY_EVIDENCE_PACKS)
    kp_dir = project_root / "knowledge_packs"
    if kp_dir.is_dir():
        for child in kp_dir.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                pack_names.add(child.name)

    packs: dict[str, TrustedBaselinePackSnapshot] = {}
    for pname in sorted(pack_names):
        snap = _build_pack_snapshot_from_git(project_root, commit_sha, pname)
        if snap is not None:
            packs[pname] = snap

    unsigned_bundle: dict[str, Any] = {
        "schema_version": "evolith.trusted_baseline.v1",
        "baseline_ref": baseline_ref,
        "commit_sha": commit_sha,
        "packs": {k: v.model_dump(mode="json") for k, v in packs.items()},
    }
    bundle_sha = canonical_json_sha256(unsigned_bundle)
    bundle = TrustedBaselineBundle.model_validate({**unsigned_bundle, "bundle_sha256": bundle_sha})
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(bundle.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(output_path)
    return bundle


def _load_bundle_file(
    bundle_path: Path,
    *,
    must_have_baseline: bool,
) -> tuple[TrustedBaselineBundle | None, list[str]]:
    if not bundle_path.is_file():
        return None, [
            f"[Evolith-KDG-12-BASELINE] Trusted baseline bundle `{bundle_path}` does not exist | "
            "cannot verify append-only historical lineage without trusted baseline | "
            "Fix: generate a trusted baseline bundle via `scripts/ci_linux.sh`."
        ]
    try:
        bundle = TrustedBaselineBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [
            f"[Evolith-KDG-12-BASELINE] Invalid trusted baseline bundle `{bundle_path}`: {exc}"
        ]
    if must_have_baseline and _is_head_self_ref(bundle.baseline_ref):
        return None, [
            f"[Evolith-KDG-12-BASELINE] Refusing trusted baseline bundle `{bundle_path}` exported from "
            f"`{bundle.baseline_ref}` under `require_trusted_baseline=True` | "
            "Fix: export baseline from `origin/main` (never HEAD)."
        ]
    return bundle, []


def load_raw_historical_baseline_snapshots(
    project_root: Path,
    *,
    baseline_path: Path | None = None,
    require_trusted_baseline: bool = False,
    baseline_ref: str | None = None,
) -> tuple[list[TrustedBaselineBundle], list[str]]:
    """Load trusted baseline bundle(s) with Git history precedence over workspace files.

    When `.git` is present, never auto-discovers `.evolith_trusted_baseline.json` from inside
    `project_root` (preventing workspace shadowing); always loads from Git, and if an explicit
    `baseline_path` was ALSO passed, verifies BOTH Git and `baseline_path`.
    """
    violations: list[str] = []
    env_root_raw = os.environ.get("EVOLITH_TRUSTED_BASELINE_ROOT", "").strip()
    env_applies_to_root = True
    if env_root_raw:
        try:
            env_applies_to_root = Path(env_root_raw).resolve() == project_root.resolve()
        except OSError:
            env_applies_to_root = False

    env_require = env_applies_to_root and (
        os.environ.get("EVOLITH_REQUIRE_TRUSTED_BASELINE", "").strip().lower()
        in ("1", "true", "yes")
    )
    must_have_baseline = require_trusted_baseline or env_require

    eff_baseline_ref = (
        baseline_ref
        or (os.environ.get("EVOLITH_BASELINE_GIT_REF", "").strip() if env_applies_to_root else "")
        or "origin/main"
    )

    if _git_is_repo_root(project_root):
        bundles: list[TrustedBaselineBundle] = []
        if must_have_baseline:
            if _is_head_self_ref(eff_baseline_ref):
                violations.append(
                    f"[Evolith-KDG-12-BASELINE] Refusing to use `{eff_baseline_ref}` self-comparison "
                    "when `require_trusted_baseline=True` | "
                    "Fix: set `--baseline-ref origin/main`."
                )
            else:
                try:
                    bundles.append(
                        export_trusted_baseline_bundle(
                            project_root,
                            baseline_ref=eff_baseline_ref,
                            require_trusted_baseline=True,
                        )
                    )
                except Exception as exc:
                    violations.append(str(exc))
        else:
            refs: list[str] = []
            mb_proc = subprocess.run(
                ["git", "-C", str(project_root), "merge-base", "HEAD", eff_baseline_ref],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if mb_proc.returncode == 0 and mb_proc.stdout.strip():
                refs.append(mb_proc.stdout.strip())
            else:
                refs.append("HEAD")
            for ref in refs:
                try:
                    bundles.append(export_trusted_baseline_bundle(project_root, baseline_ref=ref))
                except Exception as exc:
                    violations.append(str(exc))

        if baseline_path is not None:
            file_bundle, file_errs = _load_bundle_file(
                baseline_path, must_have_baseline=must_have_baseline
            )
            violations.extend(file_errs)
            if file_bundle is not None:
                bundles.append(file_bundle)
        return bundles, violations

    resolved_path = baseline_path
    if resolved_path is None:
        env_path = (
            os.environ.get("EVOLITH_TRUSTED_BASELINE_PATH", "").strip()
            if env_applies_to_root
            else ""
        )
        if env_path:
            resolved_path = Path(env_path)

    if resolved_path is not None:
        file_bundle, file_errs = _load_bundle_file(
            resolved_path, must_have_baseline=must_have_baseline
        )
        violations.extend(file_errs)
        return ([file_bundle] if file_bundle is not None else []), violations

    if must_have_baseline:
        violations.append(
            "[Evolith-KDG-12-BASELINE] Missing trusted baseline: neither local `.git` repository nor "
            "`EVOLITH_TRUSTED_BASELINE_PATH` bundle is available while `require_trusted_baseline=True` | "
            "remote CI workspaces stripped of `.git` cannot detect historical deletions or reorderings without a trusted baseline | "
            "Fix: export trusted baseline bundle before `rsync` or pass `--baseline-ref origin/main` to `./scripts/ci_linux.sh`."
        )
    return [], violations


def verify_pack_against_trusted_baseline(
    *,
    pack_name: str,
    baseline_ref: str,
    baseline_snap: TrustedBaselinePackSnapshot,
    current_priors_runs: Sequence[Any],
    current_min_archived_runs: int,
    current_ledger: PromotionLedger | None,
    current_ledger_lines: Sequence[str],
    current_abba_manifests_raw: Mapping[str, str] | None = None,
) -> list[str]:
    """Verify exact prefix order, immutability, predecessor lineage, AB/BA manifests, and ledger append-only prefix."""
    violations: list[str] = []
    ref_tag = baseline_ref[:12]

    if baseline_snap.benchmark_priors_raw is not None:
        base_raw = baseline_snap.benchmark_priors_raw
        base_min = base_raw.get("min_archived_runs")
        if isinstance(base_min, int) and current_min_archived_runs < base_min:
            violations.append(
                f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): `min_archived_runs` lowered "
                f"from {base_min} to {current_min_archived_runs}"
            )
        base_runs_raw = base_raw.get("runs")
        if not isinstance(base_runs_raw, list):
            violations.append(
                f"[Evolith-KDG-12-MIGRATION] {pack_name} (vs baseline `{ref_tag}`): baseline `runs` is not a list"
            )
            return violations

        legacy_inc_rows = [
            row
            for row in base_runs_raw
            if isinstance(row, dict) and bool(row.get("is_incumbent"))
        ]
        legacy_inc_key = (
            str(legacy_inc_rows[0]["run_key"])
            if len(legacy_inc_rows) == 1 and "run_key" in legacy_inc_rows[0]
            else None
        )
        legacy_inc_migrated = (
            legacy_inc_key is not None
            and current_ledger is not None
            and current_ledger.has_historical_migration_for(legacy_inc_key)
        )
        if (
            legacy_inc_key == "zstep_wave24a_async_admit_persistent_rep1"
            and not legacy_inc_migrated
        ):
            violations.append(
                f"[Evolith-KDG-12-MIGRATION] MIGRATION REQUIRED for `{pack_name}` (vs baseline `{ref_tag}`): "
                f"legacy incumbent `{legacy_inc_key}` was replaced without a verified `historical_migration` "
                "event in `ledger/promotions.jsonl` | "
                "Fix: record an explicit `historical_migration` audit event in `ledger/promotions.jsonl`."
            )

        base_keys = [
            str(row["run_key"]) for row in base_runs_raw if isinstance(row, dict) and "run_key" in row
        ]
        cur_keys = [str(r.run_key) for r in current_priors_runs]
        cur_by_key = {str(r.run_key): r for r in current_priors_runs}

        for rk in base_keys:
            if rk not in cur_by_key:
                violations.append(
                    f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` was deleted"
                )

        if len(cur_keys) >= len(base_keys) and cur_keys[: len(base_keys)] != base_keys:
            violations.append(
                f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): historical run prefix order was modified | "
                "reordering historical runs alters chronological incumbent adjudication | "
                "Fix: preserve exact append-only prefix order of all prior runs."
            )

        for row in base_runs_raw:
            if not isinstance(row, dict) or "run_key" not in row:
                continue
            rk = str(row["run_key"])
            if rk not in cur_by_key:
                continue
            cur = cur_by_key[rk]
            if (
                cur.run_id != row.get("run_id")
                or cur.receipt_sha256 != row.get("receipt_sha256")
                or cur.engine != row.get("engine")
                or cur.gates_passed != row.get("gates_passed")
            ):
                violations.append(
                    f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                    "immutable provenance (`run_id`/`receipt_sha256`/`engine`/`gates_passed`)"
                )
            old_metrics = row.get("metrics")
            if isinstance(old_metrics, dict):
                changed_keys = sorted(
                    k
                    for k, old_v in old_metrics.items()
                    if k not in cur.metrics or cur.metrics[k] != old_v
                )
                if changed_keys:
                    violations.append(
                        f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                        f"historical `metrics` keys {changed_keys}"
                    )
            for meta_field in ("abba_group_id", "abba_role", "paired_group_id"):
                old_val = row.get(meta_field)
                cur_val = getattr(cur, meta_field, None)
                if old_val is not None and cur_val != old_val:
                    violations.append(
                        f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                        f"immutable `{meta_field}` ({old_val!r} -> {cur_val!r}) | "
                        "modifying historical AB/BA or paired cohort metadata is forbidden | "
                        f"Fix: restore `{meta_field}={old_val!r}` on `{rk}`."
                    )
            old_prev = row.get("previous_incumbent_run_key")
            cur_prev = getattr(cur, "previous_incumbent_run_key", None)
            if old_prev is not None and cur_prev != old_prev and not legacy_inc_migrated:
                violations.append(
                    f"[Evolith-KDG-12] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                    f"immutable `previous_incumbent_run_key` ({old_prev!r} -> {cur_prev!r}) | "
                    "rewriting historical predecessor lineage is forbidden | "
                    f"Fix: restore `previous_incumbent_run_key={old_prev!r}` on `{rk}`."
                )

    if baseline_snap.abba_manifests_raw:
        cur_manifests = current_abba_manifests_raw or {}
        for fname, base_text in sorted(baseline_snap.abba_manifests_raw.items()):
            cur_text = cur_manifests.get(fname)
            if cur_text is None:
                violations.append(
                    f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): pre-registered AB/BA "
                    f"manifest `experiments/{fname}` was deleted"
                )
                continue
            try:
                base_obj = json.loads(base_text)
                cur_obj = json.loads(cur_text)
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): malformed AB/BA manifest "
                    f"`experiments/{fname}` ({exc})"
                )
                continue
            for mfield in (
                "experiment_id",
                "abba_group_id",
                "protocol",
                "precision_track",
                "execution_order",
                "legs",
                "baseline_config_fingerprint",
                "candidate_config_fingerprint",
                "hardware_target",
                "model_id",
                "suite_id",
                "preregistered_at_utc",
                "registration_sha256",
            ):
                if mfield in base_obj and cur_obj.get(mfield) != base_obj.get(mfield):
                    violations.append(
                        f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): pre-registered AB/BA "
                        f"manifest `experiments/{fname}` mutated immutable field `{mfield}` | "
                        "retroactive mutation of AB/BA manifests is forbidden | "
                        f"Fix: restore original `experiments/{fname}`."
                    )

    if baseline_snap.ledger_lines:
        base_n = len(baseline_snap.ledger_lines)
        if (
            len(current_ledger_lines) < base_n
            or tuple(current_ledger_lines[:base_n]) != baseline_snap.ledger_lines
        ):
            violations.append(
                f"[Evolith-Ledger-01] {pack_name} (vs baseline `{ref_tag}`): `ledger/promotions.jsonl` "
                "violated append-only prefix equality | "
                "historical promotion ledger entries cannot be deleted or rewritten | "
                "Fix: preserve all prior ledger lines verbatim and append new events only."
            )

    return violations

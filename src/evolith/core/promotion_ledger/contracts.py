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
import re
from collections.abc import Mapping
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithScenarioMetrics,
    _validate_scenario_numeric_and_completion,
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

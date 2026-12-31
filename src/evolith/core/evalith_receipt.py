"""Evalith Receipt v1 (`evalith.receipt.v1`) consumer contract, adjudicator, and CLI bridge.

Decouples Evolith (the optimizer) from Evalith (the independent evaluator) via the
frozen `evalith.receipt.v1` JSON wire contract without requiring torch/CUDA or tight
Python-level coupling.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from evolith.core.knowledge import scan_privacy_leaks


class EvalithVerdictStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvalithEngineFingerprint(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: str = Field(min_length=1)
    version: str = "unknown"
    model: str = Field(min_length=1)
    hardware: str = "unknown"
    tp_size: int = Field(default=1, ge=1)
    extra_flags: dict[str, str | int | float | bool] = Field(default_factory=dict)


class EvalithGateCaseResult(BaseModel):
    case_id: str
    kind: str
    passed: bool
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    reason: str = ""
    sample_excerpt: str = ""


class EvalithGateSuiteResult(BaseModel):
    passed: bool
    cases: list[EvalithGateCaseResult] = Field(default_factory=list)
    failed_case_ids: list[str] = Field(default_factory=list)


class EvalithScenarioMetrics(BaseModel):
    scenario_id: str
    title: str
    num_requests: int
    completed_requests: int
    avg_input_tokens: float
    avg_cached_tokens: float
    total_output_tokens: int
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    itl_p99_ms: float
    output_tps: float
    wall_s: float
    completion_rate: float


class EvalithColdJitFinding(BaseModel):
    scenario_id: str
    cold_ttft_ms: float
    warm_ttft_ms: float
    ratio: float
    message: str


class EvalithTelemetryAnomaly(BaseModel):
    """Streaming telemetry defect flagged by Evalith v0.4.0 (e.g., TPOT_NEAR_ZERO)."""

    scenario_id: str
    code: Literal["TPOT_NEAR_ZERO", "TTFT_DOMINATES_WALL", "ZERO_OUTPUT_TOKENS"]
    message: str
    source: Literal["candidate", "incumbent", "competitor"] = "candidate"


class EvalithLogprobDriftResult(BaseModel):
    """Token distribution drift metrics emitted by Evalith `logprob-probe`."""

    passed: bool
    mode: Literal["free_running", "teacher_forced"] = "free_running"
    num_prompts: int = 0
    num_tokens_compared: int = 0
    exact_top1_match_rate: float = 1.0
    mean_js_divergence: float = 0.0
    max_token_kl: float = 0.0
    mean_abs_logprob_diff: float = 0.0
    prefix_aligned_tokens: int = 0
    prefix_mean_js_divergence: float = 0.0
    prefix_max_token_kl: float = 0.0
    cascading_drift_detected: bool = False
    reason: str = ""


class EvalithReceiptV1(BaseModel):
    """Frozen `evalith.receipt.v1` wire contract produced by external Evalith runs."""

    schema_version: Literal["evalith.receipt.v1"] = "evalith.receipt.v1"
    evalith_version: str = "0.4.0"
    run_id: str
    created_at_utc: str = ""
    suite_id: str
    suite_digest: str | None = None
    protocol_version: str | None = None
    receipt_kind: Literal["certification", "measurement", "diagnostic"] = "certification"
    certification_eligible: bool = True
    certification_block_reasons: list[str] = Field(default_factory=list)
    fingerprint: EvalithEngineFingerprint
    gates: EvalithGateSuiteResult
    scenarios: list[EvalithScenarioMetrics] = Field(default_factory=list)
    cold_jit_findings: list[EvalithColdJitFinding] = Field(default_factory=list)
    telemetry_anomalies: list[EvalithTelemetryAnomaly] = Field(default_factory=list)
    logprob_drift: EvalithLogprobDriftResult | None = None
    notes: str = ""

    def scenario_map(self) -> dict[str, EvalithScenarioMetrics]:
        return {s.scenario_id: s for s in self.scenarios}

    def contract_sha256(self) -> str:
        payload = f"{self.schema_version}:{self.evalith_version}:{self.suite_id}:{self.fingerprint.model}:{self.fingerprint.hardware}:tp={self.fingerprint.tp_size}"
        if self.suite_digest is not None or self.protocol_version is not None:
            payload = json.dumps([payload, self.suite_digest, self.protocol_version])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EvalithRegressionPolicy(BaseModel):
    max_tps_regression_pct: float = Field(default=3.0, ge=0.0)
    max_ttft_regression_pct: float = Field(default=5.0, ge=0.0)
    max_tpot_regression_pct: float = Field(default=5.0, ge=0.0)
    max_itl_p99_regression_pct: float = Field(default=25.0, ge=0.0)
    min_itl_p99_gate_ms: float = Field(default=50.0, ge=0.0)
    max_itl_p99_absolute_ms: float | None = Field(default=None, gt=0.0)
    min_weighted_tps_gain_pct: float = Field(default=1.0, ge=0.0)
    min_completion_rate: float = Field(default=0.99, gt=0.0, le=1.0)
    require_gates_pass: bool = True
    require_logprob_drift_pass: bool = True
    reject_telemetry_anomalies: bool = True

    def canonical_sha256(self) -> str:
        import json

        raw = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class EvalithScenarioDelta(BaseModel):
    scenario_id: str
    title: str
    candidate_ttft_ms: float
    candidate_tpot_ms: float
    candidate_itl_p99_ms: float = 0.0
    candidate_tps: float
    incumbent_ttft_ms: float | None = None
    incumbent_tpot_ms: float | None = None
    incumbent_itl_p99_ms: float | None = None
    incumbent_tps: float | None = None
    vs_incumbent_ttft_pct: float | None = None
    vs_incumbent_tpot_pct: float | None = None
    vs_incumbent_itl_p99_pct: float | None = None
    vs_incumbent_tps_pct: float | None = None
    competitor_ttft_ms: float | None = None
    competitor_tpot_ms: float | None = None
    competitor_itl_p99_ms: float | None = None
    competitor_tps: float | None = None
    vs_competitor_tps_pct: float | None = None
    regressed: bool = False
    regression_reasons: list[str] = Field(default_factory=list)


class EvalithVerdictV1(BaseModel):
    """Evolith admission decision derived strictly from verified Evalith Receipt v1 artifacts."""

    schema_version: Literal["evalith.verdict.v1"] = "evalith.verdict.v1"
    status: EvalithVerdictStatus
    geomean_gain: float = 0.0
    weighted_tps_gain_pct: float | None = None
    gates_passed: bool
    reasons: list[str] = Field(default_factory=list)
    cold_jit_warnings: list[EvalithColdJitFinding] = Field(default_factory=list)
    telemetry_anomalies: list[EvalithTelemetryAnomaly] = Field(default_factory=list)
    deltas: list[EvalithScenarioDelta] = Field(default_factory=list)

    def metric_delta_summary(self) -> str:
        parts: list[str] = []
        if self.weighted_tps_gain_pct is not None:
            parts.append(f"tps={self.weighted_tps_gain_pct:+.2f}%")
        if self.geomean_gain != 0.0:
            parts.append(f"geomean={self.geomean_gain:+.2%}")
        if self.cold_jit_warnings:
            parts.append(f"cold_jit={len(self.cold_jit_warnings)}")
        return ", ".join(parts) if parts else self.status.value

    def failure_summary(self) -> str:
        if self.status == EvalithVerdictStatus.ACCEPTED:
            return ""
        return "; ".join(self.reasons) if self.reasons else f"evalith status={self.status.value}"


def _pct_change(new: float, old: float | None) -> float | None:
    if old is None or old <= 0.0:
        return None
    return round(((new - old) / old) * 100.0, 2)


def load_evalith_receipt(path: Path, *, enforce_privacy: bool = True) -> EvalithReceiptV1:
    """Load, schema-validate, and optionally privacy-scan an `evalith.receipt.v1` JSON file."""
    raw = path.read_text(encoding="utf-8")
    if enforce_privacy:
        leaks = scan_privacy_leaks(raw, str(path))
        if leaks:
            raise ValueError(
                "[Evolith-Evalith-Priv-01] Unsanitized Evalith receipt rejected | "
                f"violations: {'; '.join(leaks)} | "
                "Fix: scrub receipt via `evalith scrub-check` before ingesting into Evolith."
            )
    return EvalithReceiptV1.model_validate_json(raw)


_POSITIVE_SCENARIO_METRIC_FIELDS: tuple[str, ...] = (
    "output_tps",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p99_ms",
    "tpot_mean_ms",
    "tpot_p90_ms",
    "tpot_p99_ms",
    "itl_p99_ms",
    "wall_s",
    "avg_input_tokens",
)


def _validate_scenario_numeric_and_completion(
    sc: EvalithScenarioMetrics,
    *,
    min_completion_rate: float | None = None,
) -> list[str]:
    """Return numeric/completion integrity errors for one scenario row."""
    errs: list[str] = []
    for field_name in _POSITIVE_SCENARIO_METRIC_FIELDS:
        val = float(getattr(sc, field_name))
        if not math.isfinite(val) or val <= 0.0:
            errs.append(f"{field_name}={val!r} must be finite and > 0.0")
    cached_val = float(sc.avg_cached_tokens)
    if not math.isfinite(cached_val) or cached_val < 0.0:
        errs.append(f"avg_cached_tokens={cached_val!r} must be finite and >= 0.0")

    if sc.num_requests <= 0 or sc.completed_requests < 0 or sc.completed_requests > sc.num_requests:
        errs.append(
            f"invalid request counts ({sc.completed_requests}/{sc.num_requests})"
        )
    else:
        actual_cr = sc.completed_requests / sc.num_requests
        if not math.isfinite(sc.completion_rate) or not math.isclose(
            sc.completion_rate,
            actual_cr,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            errs.append(
                f"completion_rate={sc.completion_rate} contradicts "
                f"completed_requests/num_requests={actual_cr:.6f}"
            )
        if min_completion_rate is not None and (
            actual_cr < min_completion_rate or sc.completion_rate < min_completion_rate
        ):
            errs.append(
                f"completion_rate={actual_cr:.4f} (reported {sc.completion_rate:.4f}) "
                f"< {min_completion_rate:.3f}"
            )
    return errs


def adjudicate_evalith_receipt(
    candidate: EvalithReceiptV1,
    *,
    incumbent: EvalithReceiptV1 | None = None,
    competitor: EvalithReceiptV1 | None = None,
    policy: EvalithRegressionPolicy | None = None,
    scenario_weights: dict[str, float] | None = None,
) -> EvalithVerdictV1:
    """Adjudicate a candidate ReceiptV1 against incumbent/competitor under Evolith rules."""
    pol = policy or EvalithRegressionPolicy()
    weights = scenario_weights or {}
    inc_map = incumbent.scenario_map() if incumbent is not None else {}
    comp_map = competitor.scenario_map() if competitor is not None else {}

    reasons: list[str] = []
    deltas: list[EvalithScenarioDelta] = []
    any_regression = False

    gate_failures: list[str] = []
    if pol.require_gates_pass:
        for side, receipt in (("candidate", candidate), ("incumbent", incumbent)):
            if receipt is None:
                continue
            gates = receipt.gates
            failed = sorted(set(gates.failed_case_ids) | {c.case_id for c in gates.cases if not c.passed})
            if not gates.passed or failed:
                detail = ", ".join(failed) or "gates.passed=False"
                label = "Evalith" if side == "candidate" else "Evalith incumbent"
                gate_failures.append(f"{label} correctness/APC gate failed: {detail}")
            ids = [case.case_id.strip() for case in gates.cases]
            if not ids:
                gate_failures.append(f"Evalith {side} gates.cases is empty (0 executed cases)")
            elif not all(ids) or len(set(ids)) != len(ids) or any(not c.kind.strip() for c in gates.cases):
                gate_failures.append(f"Evalith {side} has duplicate or empty gate identities")
        if incumbent is not None:
            required = {(c.case_id, c.kind) for c in incumbent.gates.cases}
            executed = {(c.case_id, c.kind) for c in candidate.gates.cases}
            if missing_gates := required - executed:
                gate_failures.append(f"Evalith gate coverage regression: missing {sorted(missing_gates)}")
    if gate_failures:
        reasons.extend(gate_failures)
    effective_gates_passed = candidate.gates.passed and not gate_failures

    if incumbent is not None:
        for field in ("suite_digest", "protocol_version"):
            left, right = getattr(candidate, field), getattr(incumbent, field)
            if left != right or (left is not None and not left.strip()):
                any_regression = True
                reasons.append(f"Evalith {field} mismatch or incomplete identity evidence")
        if candidate.suite_id.strip() != incumbent.suite_id.strip():
            any_regression = True
            reasons.append(
                f"Suite mismatch: candidate `{candidate.suite_id}` != incumbent `{incumbent.suite_id}`"
            )
        if candidate.fingerprint.model.strip() != incumbent.fingerprint.model.strip():
            any_regression = True
            reasons.append(
                f"Model mismatch: candidate `{candidate.fingerprint.model}` != incumbent `{incumbent.fingerprint.model}`"
            )
        if candidate.fingerprint.hardware.strip() != incumbent.fingerprint.hardware.strip():
            any_regression = True
            reasons.append(
                f"Hardware mismatch: candidate `{candidate.fingerprint.hardware}` != incumbent `{incumbent.fingerprint.hardware}`"
            )
        if candidate.fingerprint.tp_size != incumbent.fingerprint.tp_size:
            any_regression = True
            reasons.append(
                f"TP size mismatch: candidate tp_size={candidate.fingerprint.tp_size} "
                f"!= incumbent tp_size={incumbent.fingerprint.tp_size}"
            )

    if not candidate.scenarios:
        any_regression = True
        reasons.append("Candidate receipt contains zero scenarios.")

    cand_sids = [s.scenario_id for s in candidate.scenarios]
    if len(cand_sids) != len(set(cand_sids)):
        any_regression = True
        reasons.append(
            f"Duplicate scenario_id(s) in candidate receipt: {cand_sids}"
        )

    if incumbent is not None:
        inc_sids = [s.scenario_id for s in incumbent.scenarios]
        if len(inc_sids) != len(set(inc_sids)):
            any_regression = True
            reasons.append(f"Duplicate scenario_id(s) in incumbent receipt: {inc_sids}")
        if set(cand_sids) != set(inc_sids):
            any_regression = True
            missing = sorted(set(inc_sids) - set(cand_sids))
            extra = sorted(set(cand_sids) - set(inc_sids))
            reasons.append(
                f"Scenario set mismatch vs incumbent (missing={missing}, extra={extra})"
            )

    logprob_failed = (
        pol.require_logprob_drift_pass
        and candidate.logprob_drift is not None
        and not candidate.logprob_drift.passed
    )
    if logprob_failed and candidate.logprob_drift is not None:
        reasons.append(
            f"Evalith logprob drift failed: {candidate.logprob_drift.reason or 'distribution drift exceeded threshold'}"
        )

    cand_anomalies = list(candidate.telemetry_anomalies)
    if pol.reject_telemetry_anomalies and cand_anomalies:
        any_regression = True
        codes = ", ".join(f"{a.scenario_id}:{a.code}" for a in cand_anomalies)
        reasons.append(f"Evalith candidate telemetry anomaly detected ({codes})")

    weighted_num = 0.0
    weighted_den = 0.0
    tps_ratios: list[float] = []

    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        comp = comp_map.get(sc.scenario_id)

        inc_ttft_pct = _pct_change(sc.ttft_mean_ms, inc.ttft_mean_ms if inc else None)
        inc_tpot_pct = _pct_change(sc.tpot_mean_ms, inc.tpot_mean_ms if inc else None)
        inc_itl_pct = _pct_change(sc.itl_p99_ms, inc.itl_p99_ms if inc else None)
        inc_tps_pct = _pct_change(sc.output_tps, inc.output_tps if inc else None)
        comp_tps_pct = _pct_change(sc.output_tps, comp.output_tps if comp else None)

        reg_reasons: list[str] = _validate_scenario_numeric_and_completion(
            sc,
            min_completion_rate=pol.min_completion_rate,
        )
        if inc is not None:
            reg_reasons.extend(
                f"incumbent {err}" for err in _validate_scenario_numeric_and_completion(
                    inc, min_completion_rate=pol.min_completion_rate
                )
            )
        if inc_tps_pct is not None and inc_tps_pct < -pol.max_tps_regression_pct:
            reg_reasons.append(
                f"TPS regressed {inc_tps_pct:+.2f}% (limit -{pol.max_tps_regression_pct:.1f}%)"
            )
        if inc_ttft_pct is not None and inc_ttft_pct > pol.max_ttft_regression_pct:
            reg_reasons.append(
                f"TTFT regressed {inc_ttft_pct:+.2f}% (limit +{pol.max_ttft_regression_pct:.1f}%)"
            )
        if inc_tpot_pct is not None and inc_tpot_pct > pol.max_tpot_regression_pct:
            reg_reasons.append(
                f"TPOT regressed {inc_tpot_pct:+.2f}% (limit +{pol.max_tpot_regression_pct:.1f}%)"
            )
        if (
            inc is not None
            and inc_itl_pct is not None
            and sc.itl_p99_ms >= pol.min_itl_p99_gate_ms
            and inc.itl_p99_ms >= pol.min_itl_p99_gate_ms
            and inc_itl_pct > pol.max_itl_p99_regression_pct
        ):
            reg_reasons.append(
                f"ITL p99 regressed {inc_itl_pct:+.2f}% "
                f"({inc.itl_p99_ms:.1f}ms -> {sc.itl_p99_ms:.1f}ms, "
                f"limit +{pol.max_itl_p99_regression_pct:.1f}%)"
            )
        if (
            pol.max_itl_p99_absolute_ms is not None
            and sc.itl_p99_ms > pol.max_itl_p99_absolute_ms
        ):
            reg_reasons.append(
                f"ITL p99={sc.itl_p99_ms:.1f}ms exceeds cap {pol.max_itl_p99_absolute_ms:.1f}ms"
            )

        if reg_reasons:
            any_regression = True
            reasons.append(f"{sc.scenario_id}: {'; '.join(reg_reasons)}")

        if inc is not None and inc.output_tps > 0.0 and sc.output_tps > 0.0:
            w = weights.get(sc.scenario_id, 1.0)
            if inc_tps_pct is not None:
                weighted_num += w * inc_tps_pct
                weighted_den += w
            tps_ratios.append(sc.output_tps / inc.output_tps)

        deltas.append(
            EvalithScenarioDelta(
                scenario_id=sc.scenario_id,
                title=sc.title,
                candidate_ttft_ms=sc.ttft_mean_ms,
                candidate_tpot_ms=sc.tpot_mean_ms,
                candidate_itl_p99_ms=sc.itl_p99_ms,
                candidate_tps=sc.output_tps,
                incumbent_ttft_ms=inc.ttft_mean_ms if inc else None,
                incumbent_tpot_ms=inc.tpot_mean_ms if inc else None,
                incumbent_itl_p99_ms=inc.itl_p99_ms if inc else None,
                incumbent_tps=inc.output_tps if inc else None,
                vs_incumbent_ttft_pct=inc_ttft_pct,
                vs_incumbent_tpot_pct=inc_tpot_pct,
                vs_incumbent_itl_p99_pct=inc_itl_pct,
                vs_incumbent_tps_pct=inc_tps_pct,
                competitor_ttft_ms=comp.ttft_mean_ms if comp else None,
                competitor_tpot_ms=comp.tpot_mean_ms if comp else None,
                competitor_itl_p99_ms=comp.itl_p99_ms if comp else None,
                competitor_tps=comp.output_tps if comp else None,
                vs_competitor_tps_pct=comp_tps_pct,
                regressed=bool(reg_reasons),
                regression_reasons=reg_reasons,
            )
        )

    weighted_tps_gain = (
        round(weighted_num / weighted_den, 2) if weighted_den > 0.0 else None
    )
    geomean_gain = (
        round(math.exp(sum(math.log(r) for r in tps_ratios) / len(tps_ratios)) - 1.0, 4)
        if tps_ratios
        else 0.0
    )

    cand_not_cert_eligible = (
        candidate.receipt_kind == "diagnostic"
        or bool(candidate.certification_block_reasons)
        or not candidate.certification_eligible
        or bool(candidate.fingerprint.extra_flags.get("diagnostic_only"))
    )
    inc_not_cert_eligible = incumbent is not None and (
        incumbent.receipt_kind == "diagnostic"
        or bool(incumbent.certification_block_reasons)
        or not incumbent.certification_eligible
        or bool(incumbent.fingerprint.extra_flags.get("diagnostic_only"))
    )

    if (pol.require_gates_pass and not effective_gates_passed) or logprob_failed or any_regression:
        status = EvalithVerdictStatus.REJECTED
    elif cand_not_cert_eligible:
        status = EvalithVerdictStatus.INCONCLUSIVE
        block_detail = (
            "; ".join(candidate.certification_block_reasons)
            if candidate.certification_block_reasons
            else f"receipt_kind={candidate.receipt_kind}"
        )
        reasons.append(f"Candidate receipt is not certification-eligible ({block_detail}).")
    elif inc_not_cert_eligible:
        status = EvalithVerdictStatus.INCONCLUSIVE
        reasons.append("Incumbent receipt is diagnostic or not certification-eligible.")
    elif candidate.receipt_kind == "measurement" or (
        incumbent is not None and incumbent.receipt_kind == "measurement"
    ):
        status = EvalithVerdictStatus.INCONCLUSIVE
        reasons.append(
            "Single-run measurement receipts cannot certify promotion directly; "
            "run repeated AB/BA endurance comparison (`evalith endurance-compare --cert-out`) "
            "and adjudicate via `adjudicate_endurance_certification()`."
        )
    elif incumbent is None:
        status = (
            EvalithVerdictStatus.ACCEPTED
            if effective_gates_passed
            else EvalithVerdictStatus.REJECTED
        )
        if not reasons:
            reasons.append("Gates passed; accepted without incumbent baseline.")
    elif weighted_tps_gain is None:
        status = EvalithVerdictStatus.INCONCLUSIVE
        reasons.append("No overlapping scenarios between candidate and incumbent receipts.")
    elif weighted_tps_gain >= pol.min_weighted_tps_gain_pct:
        status = EvalithVerdictStatus.ACCEPTED
        reasons.append(
            f"Weighted TPS gain {weighted_tps_gain:+.2f}% (geomean {geomean_gain:+.2%}) "
            "with zero regressions and 100% Evalith gate pass."
        )
    else:
        status = EvalithVerdictStatus.REJECTED
        reasons.append(
            f"Weighted TPS gain {weighted_tps_gain:+.2f}% < required {pol.min_weighted_tps_gain_pct:.1f}%."
        )

    return EvalithVerdictV1(
        status=status,
        geomean_gain=geomean_gain,
        weighted_tps_gain_pct=weighted_tps_gain,
        gates_passed=effective_gates_passed,
        reasons=reasons,
        cold_jit_warnings=list(candidate.cold_jit_findings),
        telemetry_anomalies=cand_anomalies,
        deltas=deltas,
    )


def resolve_evalith_executable(evalith_bin: str = "evalith") -> str:
    """Resolve the `evalith` CLI binary path or raise actionable installation guidance."""
    resolved = shutil.which(evalith_bin)
    if resolved is None:
        raise FileNotFoundError(
            f"[Evolith-Evalith-CLI-01] `{evalith_bin}` binary not found in PATH | "
            "why: Evolith delegates live benchmarking to the standalone Evalith judge | "
            "Fix: install Evalith (`pip install -e ~/github/evalith`) or pass --evalith-bin."
        )
    return resolved


def run_evalith_subprocess(
    args: list[str],
    *,
    receipt_out: Path,
    evalith_bin: str = "evalith",
    timeout_s: int = 3600,
) -> tuple[int, str, EvalithReceiptV1 | None]:
    """Execute `evalith <args>` and load the resulting ReceiptV1 if written."""
    exe = resolve_evalith_executable(evalith_bin)
    cmd = [exe, *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    receipt = load_evalith_receipt(receipt_out) if receipt_out.is_file() else None
    return proc.returncode, output, receipt


# =============================================================================
# Endurance Comparative Certification Receipt (`evalith.endurance_certification.v1`)
# =============================================================================


class CandidateArtifactIdentity(BaseModel):
    """Immutable tested candidate implementation identity bound to certification evidence."""

    engine: str = Field(min_length=1)
    upstream_commit: str = Field(min_length=1)
    candidate_commit: str = Field(min_length=1)
    patch_sha256: str = Field(min_length=64, max_length=64)
    source_tree_sha256: str = ""
    build_artifact_sha256: str = ""


class EvalithEndurancePairedEvidence(BaseModel):
    """Immutable AB/BA pair provenance inside an Evalith endurance certification receipt."""

    model_config = ConfigDict(extra="allow")

    order: Literal["AB", "BA"]
    candidate_run_id: str = Field(min_length=1)
    candidate_content_sha256: str = Field(min_length=16)
    candidate_integrity_sha256: str = ""
    candidate_started_epoch_s: float = 0.0
    candidate_finished_epoch_s: float = 0.0
    incumbent_run_id: str = Field(min_length=1)
    incumbent_content_sha256: str = Field(min_length=16)
    incumbent_integrity_sha256: str = ""
    incumbent_started_epoch_s: float = 0.0
    incumbent_finished_epoch_s: float = 0.0
    workload_id: str = ""
    schedule_sha256: str = ""


class EvalithEnduranceSeriesVerdict(BaseModel):
    """Per-series AB/BA comparison verdict inside an endurance certification receipt."""

    model_config = ConfigDict(extra="allow")

    series: Literal["tool_use", "synthetic_replay"]
    status: EvalithVerdictStatus
    diagnostic_blocked: bool = False
    pair_count: int = 0
    orders_observed: list[str] = Field(default_factory=list)
    cold_ttft: dict[str, Any] | None = None
    warm_ttft: dict[str, Any] | None = None
    tpot_p95_delta_pct: float | None = None
    task_completion_p95_delta_pct: float | None = None
    goodput_delta_pct: float | None = None
    cold_faster_warm_tail_worse: bool = False
    phase_deltas: list[dict[str, Any]] = Field(default_factory=list)
    gate_or_resource_failures: list[str] = Field(default_factory=list)
    regression_reasons: list[str] = Field(default_factory=list)
    compatibility_issues: list[str] = Field(default_factory=list)
    insufficiency_issues: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class EvalithEnduranceVerdictPayload(BaseModel):
    """Embedded `evalith.endurance_verdict.v1` payload inside a certification receipt."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["evalith.endurance_verdict.v1"] = "evalith.endurance_verdict.v1"
    status: EvalithVerdictStatus
    policy: dict[str, Any]
    series_verdicts: dict[str, EvalithEnduranceSeriesVerdict] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class EvalithEnduranceCertificationV1(BaseModel):
    """Wire contract for `evalith.endurance_certification.v1` emitted by `certify_endurance_runs`."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["evalith.endurance_certification.v1"] = (
        "evalith.endurance_certification.v1"
    )
    evalith_version: str = "0.4.0"
    created_at_utc: str = ""
    receipt_kind: Literal["certification"] = "certification"
    status: EvalithVerdictStatus
    certification_eligible: bool
    policy_sha256: str = Field(min_length=16)
    certification_sha256: str = ""
    candidate_fingerprint: EvalithEngineFingerprint | None = None
    incumbent_fingerprint: EvalithEngineFingerprint | None = None
    ab_ba_evidence: list[EvalithEndurancePairedEvidence] = Field(default_factory=list)
    verdict: EvalithEnduranceVerdictPayload
    _raw_json: str | None = PrivateAttr(default=None)

    def canonical_json(self) -> str:
        """Return lossless raw JSON preserving the exact signed certification payload."""
        if self._raw_json is not None:
            return self._raw_json
        return self.model_dump_json(indent=2) + "\n"


def extract_certified_artifact_fields(cert: EvalithEnduranceCertificationV1) -> dict[str, str]:
    """Extract signed candidate artifact identity fields embedded in the certification receipt."""
    fields: dict[str, str] = {}
    cand_art = getattr(cert, "candidate_artifact", None)
    if isinstance(cand_art, dict):
        for key in (
            "engine",
            "upstream_commit",
            "candidate_commit",
            "patch_sha256",
            "source_tree_sha256",
            "build_artifact_sha256",
        ):
            val = cand_art.get(key)
            if isinstance(val, str) and val.strip():
                fields[key] = val.strip()
    if cert.candidate_fingerprint is not None:
        ef = cert.candidate_fingerprint.extra_flags or {}
        for key in (
            "upstream_commit",
            "candidate_commit",
            "patch_sha256",
            "source_tree_sha256",
            "build_artifact_sha256",
        ):
            val = ef.get(key)
            if key not in fields and isinstance(val, str) and val.strip():
                fields[key] = val.strip()
    return fields


def _compute_endurance_policy_sha256(policy: dict[str, Any]) -> str:
    raw = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_endurance_certification_sha256(raw_payload: dict[str, Any]) -> str:
    data = dict(raw_payload)
    data.pop("certification_sha256", None)
    data.pop("created_at_utc", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_endurance_certification_receipt(
    path: Path,
    *,
    enforce_privacy: bool = True,
) -> EvalithEnduranceCertificationV1:
    """Load, privacy-scan, and validate an `evalith.endurance_certification.v1` JSON file."""
    raw = path.read_text(encoding="utf-8")
    if enforce_privacy:
        leaks = scan_privacy_leaks(raw, str(path))
        if leaks:
            raise ValueError(
                "[Evolith-Evalith-Priv-02] Unsanitized Evalith endurance certification rejected | "
                f"violations: {'; '.join(leaks)} | "
                "Fix: scrub certification receipt via `evalith scrub-check` before ingesting."
            )
    parsed_dict = json.loads(raw)
    cert = EvalithEnduranceCertificationV1.model_validate(parsed_dict)
    if cert.certification_sha256:
        recomputed = _compute_endurance_certification_sha256(parsed_dict)
        if cert.certification_sha256 != recomputed:
            raise ValueError(
                "[Evolith-Evalith-Cert-01] Certification receipt integrity digest mismatch | "
                f"stored={cert.certification_sha256} != recomputed={recomputed} | "
                "Fix: re-emit certification via `evalith endurance-compare --cert-out`."
            )
    cert._raw_json = json.dumps(parsed_dict, indent=2) + "\n"
    return cert


class ApprovedIncumbent(BaseModel):
    """Trusted approved incumbent identity required for formal certification promotion."""

    engine: str = Field(min_length=1)
    version: str = Field(min_length=1)
    model: str | None = None
    hardware: str | None = None
    tp_size: int | None = Field(default=None, ge=1)


class TrustedAdmissionPolicy(BaseModel):
    """Independent Evolith-side certification rules (never weakened by receipt policy)."""

    min_ab_ba_pairs: int = Field(default=2, ge=2)
    require_balanced_ab_ba: bool = True
    require_execution_timestamps: bool = True
    require_serial_global_schedule: bool = True
    approved_policy_sha256: str | None = None
    require_approved_policy_sha256: bool = True


def verify_endurance_certification_evidence(
    cert: EvalithEnduranceCertificationV1,
    *,
    admission_policy: TrustedAdmissionPolicy | None = None,
) -> tuple[bool, list[str]]:
    """Independently re-verify AB/BA evidence, digests, and temporal invariants.

    Enforces ``TrustedAdmissionPolicy`` independently of the policy embedded inside ``cert`` so
    a weakened receipt policy (for example ``require_ab_ba_order=False``) can never bypass formal
    AB/BA admission requirements.
    """
    pol = admission_policy or TrustedAdmissionPolicy()
    errors: list[str] = []

    if cert.receipt_kind != "certification":
        errors.append(f"unexpected receipt_kind={cert.receipt_kind!r}")
    if cert.status != cert.verdict.status:
        errors.append(
            f"status mismatch: cert.status={cert.status.value} != "
            f"verdict.status={cert.verdict.status.value}"
        )
    if cert.candidate_fingerprint is None or cert.incumbent_fingerprint is None:
        errors.append("missing candidate or incumbent fingerprint")

    recomputed_policy = _compute_endurance_policy_sha256(cert.verdict.policy)
    if cert.policy_sha256 != recomputed_policy:
        errors.append(
            f"policy_sha256 mismatch ({cert.policy_sha256} != {recomputed_policy})"
        )
    if not cert.certification_sha256:
        errors.append("missing certification_sha256")
    else:
        payload = json.loads(cert.canonical_json())
        if cert.certification_sha256 != _compute_endurance_certification_sha256(payload):
            errors.append("certification digest mismatch at adjudication")
        # Loaded receipts preserve the producer's JSON, including absent optional fields.
        snapshot = EvalithEnduranceCertificationV1.model_validate(payload)
        if snapshot.model_dump(mode="json") != cert.model_dump(mode="json"):
            errors.append("certification changed after loading")

    pol_min_pairs = int(cert.verdict.policy.get("min_ab_ba_pairs", pol.min_ab_ba_pairs) or 0)
    req_pairs = max(pol.min_ab_ba_pairs, pol_min_pairs)
    if len(cert.ab_ba_evidence) < req_pairs:
        errors.append(
            f"insufficient AB/BA evidence pairs ({len(cert.ab_ba_evidence)} < {req_pairs})"
        )

    # Independent AB/BA balance enforcement (never weakened by receipt's require_ab_ba_order).
    if pol.require_balanced_ab_ba or cert.verdict.policy.get("require_ab_ba_order", True):
        orders = [e.order for e in cert.ab_ba_evidence]
        if orders.count("AB") == 0 or orders.count("AB") != orders.count("BA"):
            errors.append(f"unbalanced AB/BA orders: {orders}")

    run_ids: list[str] = []
    digests: list[str] = []
    intervals: list[tuple[float, float, str]] = []
    verify_order = pol.require_execution_timestamps or bool(
        cert.verdict.policy.get("verify_execution_order", True)
    )
    serial_global = pol.require_serial_global_schedule or bool(
        cert.verdict.policy.get("require_serial_global_schedule", True)
    )

    for idx, ev in enumerate(cert.ab_ba_evidence):
        run_ids.extend([ev.candidate_run_id, ev.incumbent_run_id])
        digests.extend([ev.candidate_content_sha256, ev.incumbent_content_sha256])
        if verify_order:
            c_ok = 0.0 < ev.candidate_started_epoch_s < ev.candidate_finished_epoch_s
            i_ok = 0.0 < ev.incumbent_started_epoch_s < ev.incumbent_finished_epoch_s
            if not (c_ok and i_ok):
                errors.append(f"pair[{idx}]: missing or invalid execution timestamps")
            else:
                if ev.order == "AB" and ev.incumbent_finished_epoch_s > ev.candidate_started_epoch_s:
                    errors.append(f"pair[{idx}]: AB temporal order/overlap violation")
                if ev.order == "BA" and ev.candidate_finished_epoch_s > ev.incumbent_started_epoch_s:
                    errors.append(f"pair[{idx}]: BA temporal order/overlap violation")
                intervals.append(
                    (ev.candidate_started_epoch_s, ev.candidate_finished_epoch_s, f"pair[{idx}].cand")
                )
                intervals.append(
                    (ev.incumbent_started_epoch_s, ev.incumbent_finished_epoch_s, f"pair[{idx}].inc")
                )

    if len(set(run_ids)) != len(run_ids):
        errors.append("duplicate run_id detected in AB/BA evidence")
    if len(set(digests)) != len(digests):
        errors.append("duplicate report content_sha256 detected in AB/BA evidence")

    if verify_order and serial_global and intervals:
        ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if curr[0] < prev[1]:
                errors.append(
                    f"interpair execution overlap: {curr[2]} ({curr[0]}) < {prev[2]} ({prev[1]})"
                )

    if not cert.verdict.series_verdicts:
        errors.append("no series_verdicts present")
    for sname, sv in cert.verdict.series_verdicts.items():
        if sv.status != EvalithVerdictStatus.ACCEPTED or sv.series != sname:
            errors.append(f"series {sname} has inconsistent status or identity")
        if sv.pair_count != len(cert.ab_ba_evidence):
            errors.append(f"series {sname} pair count differs from evidence")
        if sv.diagnostic_blocked:
            errors.append(f"series {sname} marked diagnostic_blocked")
        if sv.cold_faster_warm_tail_worse:
            errors.append(f"series {sname} triggered cold_faster_warm_tail_worse")
        if sv.gate_or_resource_failures:
            errors.append(f"series {sname} has gate/resource failures")
        if sv.regression_reasons:
            errors.append(f"series {sname} has regressions")
        if sv.compatibility_issues:
            errors.append(f"series {sname} has compatibility issues")
        if sv.insufficiency_issues:
            errors.append(f"series {sname} has insufficiency issues")

    return len(errors) == 0, errors


def adjudicate_endurance_certification(
    cert: EvalithEnduranceCertificationV1,
    *,
    approved_incumbent: ApprovedIncumbent | None,
    admission_policy: TrustedAdmissionPolicy | None = None,
) -> EvalithVerdictV1:
    """Adjudicate an `evalith.endurance_certification.v1` receipt against trusted Evolith config.

    Decision rules:
    - Missing ``approved_incumbent`` -> ``INCONCLUSIVE`` (never ``ACCEPTED``).
    - Incumbent engine/version/hardware/model/tp mismatch -> ``REJECTED``.
    - Unapproved ``policy_sha256`` (when configured in ``admission_policy``) -> ``REJECTED``.
    - Missing/invalid/unbalanced AB/BA evidence under independent ``TrustedAdmissionPolicy``
      -> ``INCONCLUSIVE``.
    - Underlying certification status ``REJECTED`` -> ``REJECTED``.
    - All checks pass -> ``ACCEPTED``.
    """
    pol = admission_policy or TrustedAdmissionPolicy()
    ev_ok, ev_errors = verify_endurance_certification_evidence(cert, admission_policy=pol)
    reasons = list(ev_errors)

    goodput_deltas = [
        sv.goodput_delta_pct
        for sv in cert.verdict.series_verdicts.values()
        if sv.goodput_delta_pct is not None
    ]
    primary_gain = round(sum(goodput_deltas) / len(goodput_deltas), 2) if goodput_deltas else None

    if cert.status == EvalithVerdictStatus.REJECTED:
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.REJECTED,
            weighted_tps_gain_pct=primary_gain,
            gates_passed=False,
            reasons=reasons or list(cert.verdict.reasons) or ["Endurance certification REJECTED."],
        )

    if approved_incumbent is None:
        reasons.insert(
            0,
            "missing approved_incumbent: formal certification requires a trusted baseline identity.",
        )
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.INCONCLUSIVE,
            weighted_tps_gain_pct=primary_gain,
            gates_passed=False,
            reasons=reasons,
        )

    reject_reasons: list[str] = []
    inc_fp = cert.incumbent_fingerprint
    if inc_fp is None:
        reject_reasons.append("certification receipt missing incumbent_fingerprint")
    else:
        if inc_fp.engine != approved_incumbent.engine:
            reject_reasons.append(
                f"unapproved incumbent engine {inc_fp.engine!r} != {approved_incumbent.engine!r}"
            )
        if inc_fp.version != approved_incumbent.version:
            reject_reasons.append(
                f"unapproved incumbent version {inc_fp.version!r} != {approved_incumbent.version!r}"
            )
        if approved_incumbent.model is not None and inc_fp.model != approved_incumbent.model:
            reject_reasons.append(
                f"incumbent model mismatch {inc_fp.model!r} != {approved_incumbent.model!r}"
            )
        if (
            approved_incumbent.hardware is not None
            and inc_fp.hardware != approved_incumbent.hardware
        ):
            reject_reasons.append(
                f"incumbent hardware mismatch {inc_fp.hardware!r} != {approved_incumbent.hardware!r}"
            )
        if approved_incumbent.tp_size is not None and inc_fp.tp_size != approved_incumbent.tp_size:
            reject_reasons.append(
                f"incumbent tp_size mismatch {inc_fp.tp_size} != {approved_incumbent.tp_size}"
            )

    if (
        pol.approved_policy_sha256 is not None
        and cert.policy_sha256 != pol.approved_policy_sha256
    ):
        reject_reasons.append(
            f"unapproved policy_sha256 {cert.policy_sha256} != {pol.approved_policy_sha256}"
        )

    if reject_reasons:
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.REJECTED,
            weighted_tps_gain_pct=primary_gain,
            gates_passed=False,
            reasons=[*reject_reasons, *reasons],
        )

    if pol.require_approved_policy_sha256 and pol.approved_policy_sha256 is None:
        reasons.insert(
            0,
            "missing approved_policy_sha256 in TrustedAdmissionPolicy: formal certification "
            "requires an Evolith-approved policy digest.",
        )
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.INCONCLUSIVE,
            weighted_tps_gain_pct=primary_gain,
            gates_passed=False,
            reasons=reasons,
        )

    if not ev_ok or not cert.certification_eligible or cert.status != EvalithVerdictStatus.ACCEPTED:
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.INCONCLUSIVE,
            weighted_tps_gain_pct=primary_gain,
            gates_passed=False,
            reasons=reasons or ["Endurance certification evidence incomplete or ineligible."],
        )

    return EvalithVerdictV1(
        status=EvalithVerdictStatus.ACCEPTED,
        weighted_tps_gain_pct=primary_gain,
        gates_passed=True,
        reasons=[
            f"Endurance certification verified against approved incumbent "
            f"{approved_incumbent.engine}@{approved_incumbent.version} across "
            f"{len(cert.ab_ba_evidence)} matched AB/BA pair(s) "
            f"(policy_sha256={cert.policy_sha256[:12]})."
        ],
    )

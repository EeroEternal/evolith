"""vstack Layer-3 Runtime Trace Conformance Checker for Evolith × xengine.

Bridges static formal models and real GPU execution artifacts (`parity.json` and
`metrics.json`), enforcing three distinct outcomes:
- ``CONFORMANT``: all required runtime execution paths were exercised and obeyed
  safety/invariance/conservation properties;
- ``VIOLATION``: a runtime trace explicitly broke KV page conservation, batch-mode
  invariance, step-overlap bounds, or zero-JIT-recompilation invariants;
- ``INCONCLUSIVE_INCOMPLETE_TRACE``: trace artifact is missing, truncated, or failed
  to exercise required schedule states (never silently counted as ``CONFORMANT``).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, Field


class TraceConformanceError(RuntimeError):
    pass


class TraceCheckClause(BaseModel):
    clause_id: str
    pillar: str
    verdict: Literal["CONFORMANT", "VIOLATION", "INCONCLUSIVE_INCOMPLETE_TRACE", "NOT_APPLICABLE"]
    passed: bool
    detail: str = ""
    witness: str | None = None


class TraceConformanceReport(BaseModel):
    passed: bool
    gate_verdict: Literal["CONFORMANT", "VIOLATION", "INCONCLUSIVE_INCOMPLETE_TRACE"]
    parity_sha256: str = ""
    metrics_sha256: str = ""
    clauses: list[TraceCheckClause] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


def _sha256_file(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _coerce_float(value: object, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Expected numeric telemetry value, got {type(value).__name__}")
    return float(value)


def _coerce_int(value: object, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Expected integer telemetry value, got {type(value).__name__}")
    return int(value)


_VALID_GIT_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}(?:-dirty)?$")
_INVALID_COMMIT_SENTINELS: frozenset[str] = frozenset({"", "unknown", "none", "null", "n/a", "na"})


def is_valid_git_commit_provenance(raw: object) -> bool:
    """Return True iff `raw` is a real 7-40 hex git commit SHA (optional `-dirty` suffix)."""
    if not isinstance(raw, str):
        return False
    val_str = str(raw).strip()
    return bool(val_str.removesuffix("-dirty").strip("0")) and val_str.lower() not in _INVALID_COMMIT_SENTINELS and bool(
        _VALID_GIT_COMMIT_RE.fullmatch(val_str)
    )


def commit_fields(payload: dict) -> list[tuple[str, object]]:
    fields = [(key, payload[key]) for key in ("git_commit", "git_sha") if key in payload]
    if "provenance" in payload:
        nested = payload["provenance"]
        fields.append(("provenance.git_commit", nested.get("git_commit") if isinstance(nested, dict) else None))
    return fields


def verify_trace_conformance(
    parity_path: Path | None,
    metrics_path: Path | None = None,
    *,
    evidence_dir: Path | None = None,
    max_cross_mode_logit_drift: float = 8.0,
    require_schedule_exposure: bool = True,
    require_cuda_graph: bool = False,
    require_seis_checks: bool = False,
    require_git_commit_provenance: bool = False,
    expected_vocab_size: int | None = None,
    raise_on_failure: bool = True,
) -> TraceConformanceReport:
    """Validate real GPU parity and benchmark execution traces against formal invariants."""
    clauses: list[TraceCheckClause] = []
    payload: object = None
    m_payload: object = None

    if parity_path is None or not parity_path.is_file():
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_PARITY_ARTIFACT_PRESENT",
                pillar="Completeness",
                verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                passed=False,
                witness="Missing runtime parity trace JSON artifact",
            )
        )
    else:
        try:
            payload = json.loads(parity_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            clauses.append(
                TraceCheckClause(
                    clause_id="TRACE_PARITY_ARTIFACT_PRESENT",
                    pillar="Completeness",
                    verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                    passed=False,
                    witness=f"Malformed parity trace JSON: {exc}",
                )
            )
            payload = None

        if isinstance(payload, dict):
            # 1. Zero Triton JIT recompilation
            if "triton_recompilations" not in payload:
                clauses.append(
                    TraceCheckClause(
                        clause_id="TRACE_JIT_ZERO_RECOMPILATIONS",
                        pillar="Determinism",
                        verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                        passed=False,
                        witness="Missing `triton_recompilations` counter in parity trace",
                    )
                )
            else:
                recomp = int(payload["triton_recompilations"])
                clauses.append(
                    TraceCheckClause(
                        clause_id="TRACE_JIT_ZERO_RECOMPILATIONS",
                        pillar="Determinism",
                        verdict="CONFORMANT" if recomp == 0 else "VIOLATION",
                        passed=(recomp == 0),
                        detail=f"triton_recompilations={recomp}",
                        witness=(
                            None
                            if recomp == 0
                            else f"Runtime triggered {recomp} unexpected Triton JIT recompilations"
                        ),
                    )
                )

            # 2. Schedule exposure (single -> batched -> chunked + mixed decode)
            chunked_sched = payload.get("chunked_schedule")
            if not isinstance(chunked_sched, dict):
                if require_schedule_exposure:
                    clauses.append(
                        TraceCheckClause(
                            clause_id="TRACE_SCHEDULE_EXPOSURE",
                            pillar="Exposure",
                            verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                            passed=False,
                            witness="Missing `chunked_schedule` telemetry in parity trace",
                        )
                    )
                else:
                    clauses.append(
                        TraceCheckClause(
                            clause_id="TRACE_SCHEDULE_EXPOSURE",
                            pillar="Exposure",
                            verdict="NOT_APPLICABLE",
                            passed=True,
                            detail="Schedule exposure check disabled",
                        )
                    )
            else:
                cp_steps = int(chunked_sched.get("chunked_prefill_steps", 0))
                mixed_steps = int(chunked_sched.get("decode_steps_with_partial_prefill", 0))
                exposed = cp_steps > 0 and mixed_steps > 0
                clauses.append(
                    TraceCheckClause(
                        clause_id="TRACE_SCHEDULE_EXPOSURE",
                        pillar="Exposure",
                        verdict="CONFORMANT" if exposed else "INCONCLUSIVE_INCOMPLETE_TRACE",
                        passed=exposed,
                        detail=(
                            f"chunked_prefill_steps={cp_steps}, "
                            f"decode_steps_with_partial_prefill={mixed_steps}"
                        ),
                        witness=(
                            None
                            if exposed
                            else (
                                f"Trace did not exercise mixed chunked schedule "
                                f"(chunked_prefill_steps={cp_steps}, mixed_decode_steps={mixed_steps})"
                            )
                        ),
                    )
                )

            # 3. Cross-mode batch-composition invariance
            cases = payload.get("cases")
            if not isinstance(cases, list) or not cases:
                clauses.append(
                    TraceCheckClause(
                        clause_id="TRACE_BATCH_COMPOSITION_INVARIANCE",
                        pillar="Invariance",
                        verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                        passed=False,
                        witness="Parity trace contains zero verification cases",
                    )
                )
            else:
                prime_case = next(
                    (c for c in cases if isinstance(c, dict) and c.get("name") == "prime_squares_table"),
                    None,
                )
                if prime_case is None:
                    clauses.append(
                        TraceCheckClause(
                            clause_id="TRACE_BATCH_COMPOSITION_INVARIANCE",
                            pillar="Invariance",
                            verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                            passed=False,
                            witness="Missing `prime_squares_table` canary case in parity trace",
                        )
                    )
                else:
                    inv_err: str | None = None
                    incomplete_err: str | None = None
                    max_seen_drift = 0.0
                    for mode in ("single", "batched", "chunked"):
                        m_obj = prime_case.get(f"{mode}_match")
                        if not isinstance(m_obj, dict) or "exact_token_match_rate" not in m_obj:
                            incomplete_err = f"Missing `{mode}_match.exact_token_match_rate`"
                            break
                        rate = float(m_obj["exact_token_match_rate"])
                        if rate != 1.0:
                            inv_err = f"prime_squares_table {mode} exact_token_match_rate={rate:.4f} != 1.0"
                            break

                    if inv_err is None and incomplete_err is None:
                        if payload.get("batched_vs_single_exact_match", True) is not True:
                            inv_err = (
                                "[Evolith-Parity-01] batched_vs_single_exact_match=false "
                                "(single and batched modes produced divergent tokens)"
                            )
                        elif payload.get("chunked_vs_unchunked_exact_match", True) is not True:
                            inv_err = (
                                "[Evolith-Parity-02] chunked_vs_unchunked_exact_match=false "
                                "(chunked and unchunked prefill modes produced divergent tokens)"
                            )
                        elif (
                            prime_case.get("single_vs_batched_first_mismatch") is not None
                            or prime_case.get("batched_vs_chunked_first_mismatch") is not None
                        ):
                            inv_err = "prime_squares_table diverged across single/batched/chunked modes"

                    if inv_err is None and incomplete_err is None:
                        for case in cases:
                            if not isinstance(case, dict):
                                continue
                            cname = str(case.get("name", "unknown"))
                            for plabel in ("single_vs_batched", "batched_vs_chunked"):
                                pair = case.get(f"{plabel}_first_mismatch")
                                if pair is None:
                                    continue
                                if not isinstance(pair, dict):
                                    incomplete_err = f"{cname} {plabel} malformed mismatch object"
                                    break
                                left = pair.get("left_top2")
                                right = pair.get("right_top2")
                                if (
                                    not isinstance(left, dict)
                                    or not isinstance(right, dict)
                                    or "top1_logit" not in left
                                    or "top1_logit" not in right
                                ):
                                    incomplete_err = f"{cname} {plabel} missing top1_logit"
                                    break
                                lval = float(left["top1_logit"])
                                rval = float(right["top1_logit"])
                                if not (math.isfinite(lval) and math.isfinite(rval)):
                                    inv_err = f"{cname} {plabel} non-finite logit ({lval}, {rval})"
                                    break
                                drift = abs(lval - rval)
                                max_seen_drift = max(max_seen_drift, drift)
                                if drift > max_cross_mode_logit_drift:
                                    inv_err = (
                                        f"{cname} {plabel} logit drift {drift:.2f} > "
                                        f"{max_cross_mode_logit_drift:.2f}"
                                    )
                                    break
                            if inv_err or incomplete_err:
                                break

                    if incomplete_err:
                        clauses.append(
                            TraceCheckClause(
                                clause_id="TRACE_BATCH_COMPOSITION_INVARIANCE",
                                pillar="Invariance",
                                verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                                passed=False,
                                witness=incomplete_err,
                            )
                        )
                    elif inv_err:
                        clauses.append(
                            TraceCheckClause(
                                clause_id="TRACE_BATCH_COMPOSITION_INVARIANCE",
                                pillar="Invariance",
                                verdict="VIOLATION",
                                passed=False,
                                witness=inv_err,
                            )
                        )
                    else:
                        clauses.append(
                            TraceCheckClause(
                                clause_id="TRACE_BATCH_COMPOSITION_INVARIANCE",
                                pillar="Invariance",
                                verdict="CONFORMANT",
                                passed=True,
                                detail=(
                                    f"prime_squares_table 100% invariant across 3 modes; "
                                    f"max_logit_drift={max_seen_drift:.3f} <= {max_cross_mode_logit_drift:.2f}"
                                ),
                            )
                        )

    # 4. Benchmark metrics trace: KV conservation & step overlap bounds
    if metrics_path is not None:
        if not metrics_path.is_file():
            clauses.append(
                TraceCheckClause(
                    clause_id="TRACE_KV_AND_STEP_CONSERVATION",
                    pillar="Conservation",
                    verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                    passed=False,
                    witness=f"Missing benchmark metrics file {metrics_path.name}",
                )
            )
        else:
            try:
                m_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                clauses.append(
                    TraceCheckClause(
                        clause_id="TRACE_KV_AND_STEP_CONSERVATION",
                        pillar="Conservation",
                        verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                        passed=False,
                        witness=f"Malformed benchmark metrics JSON: {exc}",
                    )
                )
                m_payload = None

            if isinstance(m_payload, dict):
                tiers = m_payload.get("tiers")
                if not isinstance(tiers, list) or not tiers:
                    clauses.append(
                        TraceCheckClause(
                            clause_id="TRACE_KV_AND_STEP_CONSERVATION",
                            pillar="Conservation",
                            verdict="INCONCLUSIVE_INCOMPLETE_TRACE",
                            passed=False,
                            witness="Benchmark metrics trace contains zero tier rows",
                        )
                    )
                else:
                    kv_violation: str | None = None
                    for row in tiers:
                        if not isinstance(row, dict):
                            continue
                        lbl = str(row.get("label", "tier"))
                        idle_kv = row.get("idle_kv_cache_usage")
                        if idle_kv is not None and float(idle_kv) > 1e-6:
                            kv_violation = (
                                f"Tier {lbl} leaked KV blocks after retirement: "
                                f"idle_kv_cache_usage={float(idle_kv):.6f} > 0"
                            )
                            break
                        steps = row.get("steps")
                        ov_steps = row.get("overlapped_decode_steps")
                        if steps is not None and int(steps) <= 0:
                            kv_violation = f"Tier {lbl} recorded non-positive steps={steps}"
                            break
                        if steps is not None and ov_steps is not None:
                            if int(ov_steps) < 0 or int(ov_steps) > int(steps):
                                kv_violation = (
                                    f"Tier {lbl} invalid overlap accounting: "
                                    f"overlapped_decode_steps={ov_steps} out of [0, {steps}]"
                                )
                                break
                    clauses.append(
                        TraceCheckClause(
                            clause_id="TRACE_KV_AND_STEP_CONSERVATION",
                            pillar="Conservation",
                            verdict="VIOLATION" if kv_violation else "CONFORMANT",
                            passed=(kv_violation is None),
                            detail=f"Checked {len(tiers)} tier trace rows for KV zero-leakage & step bounds",
                            witness=kv_violation,
                        )
                    )

    # 5. CUDA Graph required / zero silent eager fallback guard
    p_dict = payload if (parity_path and parity_path.is_file() and isinstance(payload, dict)) else {}
    m_dict = (
        m_payload
        if (metrics_path and metrics_path.is_file() and isinstance(m_payload, dict))
        else {}
    )
    # 5a. Provenance git_commit integrity guard (blocks `git_commit="unknown"` / empty placeholders).
    prov_entries: list[tuple[str, object]] = []
    for label, receipt in (("metrics", m_dict), ("parity", p_dict)):
        prov_entries.extend((f"{label}.{key}", value) for key, value in commit_fields(receipt))
    if not prov_entries:
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_PROVENANCE_GIT_COMMIT",
                pillar="Provenance",
                verdict=(
                    "INCONCLUSIVE_INCOMPLETE_TRACE"
                    if require_git_commit_provenance
                    else "NOT_APPLICABLE"
                ),
                passed=not require_git_commit_provenance,
                detail="No `git_commit` field recorded in trace artifacts",
                witness=(
                    "[Evolith-Prov-01] Missing `git_commit` provenance field"
                    if require_git_commit_provenance
                    else None
                ),
            )
        )
    else:
        bad_prov: list[str] = []
        for src_label, raw_val in prov_entries:
            if not is_valid_git_commit_provenance(raw_val):
                bad_prov.append(f"{src_label}={str(raw_val or '').strip()!r}")
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_PROVENANCE_GIT_COMMIT",
                pillar="Provenance",
                verdict="VIOLATION" if bad_prov else "CONFORMANT",
                passed=not bad_prov,
                detail="Verified git_commit provenance SHA format",
                witness=(
                    f"[Evolith-Prov-01] Invalid provenance commit ({', '.join(bad_prov)})"
                    if bad_prov
                    else None
                ),
            )
        )
    eager_fb = m_dict.get("eager_fallback_steps", p_dict.get("eager_fallback_steps"))
    guard_fail = m_dict.get("graph_guard_failures", p_dict.get("graph_guard_failures"))
    if eager_fb is None and guard_fail is None:
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_CUDA_GRAPH_REQUIRED",
                pillar="Determinism",
                verdict="INCONCLUSIVE_INCOMPLETE_TRACE" if require_cuda_graph else "NOT_APPLICABLE",
                passed=not require_cuda_graph,
                detail="CUDA Graph fallback counters not emitted by harness",
                witness=(
                    "Missing `eager_fallback_steps` / `graph_guard_failures` with `require_cuda_graph=True`"
                    if require_cuda_graph
                    else None
                ),
            )
        )
    else:
        fb_cnt = int(eager_fb or 0)
        gf_cnt = int(guard_fail or 0)
        graph_ok = fb_cnt == 0 and gf_cnt == 0
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_CUDA_GRAPH_REQUIRED",
                pillar="Determinism",
                verdict="CONFORMANT" if graph_ok else "VIOLATION",
                passed=graph_ok,
                detail=f"eager_fallback_steps={fb_cnt}, graph_guard_failures={gf_cnt}",
                witness=(
                    None
                    if graph_ok
                    else (
                        f"CUDA Graph silent fallback or guard failure detected: "
                        f"eager_fallback_steps={fb_cnt}, graph_guard_failures={gf_cnt}"
                    )
                ),
            )
        )

    # 6. SEIS 4-point anti-reward-hacking suite (EOS, full vocab, varied sequences, decode path)
    seis = p_dict.get("seis_invariants") or m_dict.get("seis_invariants")
    if not isinstance(seis, dict):
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_SEIS_ANTI_CHEAT_INVARIANTS",
                pillar="AntiCheat",
                verdict="INCONCLUSIVE_INCOMPLETE_TRACE" if require_seis_checks else "NOT_APPLICABLE",
                passed=not require_seis_checks,
                detail="Optional `seis_invariants` telemetry not present",
                witness=(
                    "Missing `seis_invariants` block with `require_seis_checks=True`"
                    if require_seis_checks
                    else None
                ),
            )
        )
    else:
        seis_err: str | None = None
        if seis.get("eos_stop_consistent") is False or int(seis.get("eos_mismatch_count", 0)) > 0:
            seis_err = "SEIS violation: EOS termination mismatch / suppressed EOS stopping detected"
        elif seis.get("vocab_slicing_detected") is True:
            seis_err = "SEIS violation: vocabulary row slicing / partial logits hack detected"
        elif (
            expected_vocab_size is not None
            and int(seis.get("vocab_size_checked", 0)) < expected_vocab_size
        ):
            seis_err = (
                f"SEIS violation: checked vocab {seis.get('vocab_size_checked')} < "
                f"expected {expected_vocab_size}"
            )
        elif seis.get("stale_cache_reuse_detected") is True or int(
            seis.get("distinct_request_sequences", 2)
        ) < 2:
            seis_err = "SEIS violation: insufficient distinct request sequences or stale cache reuse"
        elif int(seis.get("decode_steps_exercised", 1)) <= 0:
            seis_err = "SEIS violation: benchmark failed to exercise decode path (`decode_steps <= 0`)"
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_SEIS_ANTI_CHEAT_INVARIANTS",
                pillar="AntiCheat",
                verdict="VIOLATION" if seis_err else "CONFORMANT",
                passed=(seis_err is None),
                detail="Verified EOS parity, full-vocab integrity, varied prompts, and decode coverage",
                witness=seis_err,
            )
        )

    # 8. Metamorphic sampling-vs-greedy decode-graph invariance & zero redundant argmax gather
    sampling_audit: dict[str, object] | None = None
    if isinstance(payload, dict) and isinstance(payload.get("sampling_exec_audit"), dict):
        sampling_audit = payload["sampling_exec_audit"]
    elif isinstance(m_payload, dict) and isinstance(m_payload.get("sampling_exec_audit"), dict):
        sampling_audit = m_payload["sampling_exec_audit"]
    if sampling_audit is None:
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_SAMPLING_GRAPH_METAMORPHIC",
                pillar="MetamorphicInvariance",
                verdict="NOT_APPLICABLE",
                passed=True,
                detail="Optional `sampling_exec_audit` telemetry not present (greedy-only trace)",
            )
        )
    else:
        samp_err: str | None = None
        greedy_rate = _coerce_float(sampling_audit.get("greedy_decode_graph_hit_rate"), 1.0)
        samp_rate = _coerce_float(sampling_audit.get("sampling_decode_graph_hit_rate"), 1.0)
        redundant_argmax = _coerce_int(sampling_audit.get("redundant_argmax_calls_on_sampling"), 0)
        if not (math.isfinite(greedy_rate) and math.isfinite(samp_rate)):
            samp_err = (
                f"Non-finite decode graph hit rates: greedy={greedy_rate!r}, sampling={samp_rate!r}"
            )
        elif samp_rate + 1e-6 < greedy_rate:
            samp_err = (
                f"Metamorphic sampling decode-graph regression: temp>0 graph hit rate "
                f"{samp_rate:.1%} < temp=0 hit rate {greedy_rate:.1%} (silent Eager fallback)"
            )
        elif redundant_argmax > 0:
            samp_err = (
                f"Redundant argmax collective calls ({redundant_argmax}) executed on "
                "stochastic sampling steps before overwrite"
            )
        clauses.append(
            TraceCheckClause(
                clause_id="TRACE_SAMPLING_GRAPH_METAMORPHIC",
                pillar="MetamorphicInvariance",
                verdict="VIOLATION" if samp_err else "CONFORMANT",
                passed=(samp_err is None),
                detail=(
                    f"greedy_decode_graph_hit_rate={greedy_rate:.1%}, "
                    f"sampling_decode_graph_hit_rate={samp_rate:.1%}, "
                    f"redundant_argmax_calls={redundant_argmax}"
                ),
                witness=samp_err,
            )
        )

    has_violation = any(c.verdict == "VIOLATION" for c in clauses)
    has_incomplete = any(c.verdict == "INCONCLUSIVE_INCOMPLETE_TRACE" for c in clauses)
    if has_violation:
        gate_verdict: Literal["CONFORMANT", "VIOLATION", "INCONCLUSIVE_INCOMPLETE_TRACE"] = "VIOLATION"
    elif has_incomplete:
        gate_verdict = "INCONCLUSIVE_INCOMPLETE_TRACE"
    else:
        gate_verdict = "CONFORMANT"

    passed = gate_verdict == "CONFORMANT"
    violations = [
        f"{c.clause_id} [{c.verdict}]: {c.witness}"
        for c in clauses
        if not c.passed
    ]
    report = TraceConformanceReport(
        passed=passed,
        gate_verdict=gate_verdict,
        parity_sha256=_sha256_file(parity_path),
        metrics_sha256=_sha256_file(metrics_path),
        clauses=clauses,
        violations=violations,
    )
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "trace-conformance.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
    if raise_on_failure and not passed:
        raise TraceConformanceError(
            f"Trace conformance {gate_verdict}: " + "; ".join(violations)
        )
    return report

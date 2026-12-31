from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path

from evolith.core.adversarial_parity import CanaryAuditReport
from evolith.core.occam import occams_razor_gate
from evolith.core.register_wall import (
    KernelRegisterAudit,
    evaluate_register_spill_gate,
    parse_ptxas_verbose_log,
)
from evolith.core.topology import PrecisionTrack
from evolith.xengine.execution_evidence import evaluate_policy_execution_evidence
from evolith.xengine.fa4_execution import Probe, check_fa4_execution
from evolith.xengine.forced_replay import (
    evaluate_forced_replay_audit,
    load_forced_replay_audits,
)
from evolith.xengine.gates.contracts import (
    StockNoiseFloorReport,
    _expected_tier_labels,
)
from evolith.xengine.gates.lachesis_audit import (
    DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
    _check_lachesis_contracts_in_payload,
    evaluate_heterogeneous_batch_invariance,
)
from evolith.xengine.gates.local import (
    _check_precision_track_gates,
    _median_metric,
    _safe_geomean_gain,
    _validate_positive_finite,
    load_benchmark,
    load_parity,
)
from evolith.xengine.replay_contract import ReplayReceipt
from evolith.xengine.stall_gate import evaluate_stall_gate, load_preregistered_contract
from evolith.xengine.task import (
    ScreenDecision,
    TierMetric,
    VerificationDecision,
    XEngineRSITask,
)


def _check_parity_guards(
    parity_path: Path,
    reasons: list[str],
    *,
    max_cross_mode_logit_drift: float = 8.0,
    require_lossless_reference: bool = True,
    require_mixed_canary: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> None:
    if not parity_path.is_file():
        reasons.append(f"parity report missing at {parity_path.name}")
        return
    recompilations, rates = load_parity(parity_path)
    if recompilations:
        reasons.append(f"unexpected Triton recompilations: {recompilations}")
    if require_lossless_reference:
        for mode in ("single", "batched", "chunked"):
            if rates.get(mode) != 1.0:
                reasons.append(f"prime_squares_table {mode} exact match is not 100%")

    payload = json.loads(parity_path.read_text(encoding="utf-8"))
    if payload.get("batched_vs_single_exact_match", True) is not True:
        reasons.append(
            "[Evolith-Parity-01] batched_vs_single_exact_match=false | "
            "candidate diverged between single and batched execution modes | "
            "Fix: restore deterministic batch-composition invariance before promotion."
        )
    if payload.get("chunked_vs_unchunked_exact_match", True) is not True:
        reasons.append(
            "[Evolith-Parity-02] chunked_vs_unchunked_exact_match=false | "
            "candidate diverged between chunked and unchunked prefill modes | "
            "Fix: fix chunked prefill schedule/state parity before promotion."
        )
    if require_lossless_reference and payload.get("all_matched", True) is not True:
        reasons.append(
            "[Evolith-Parity-03] all_matched=false under LOSSLESS precision track | "
            "one or more parity cases failed reference or cross-mode matching | "
            "Fix: resolve every failing parity case or declare an explicit CALIBRATED_LOSSY track."
        )
    if "chunked_schedule" in payload or "unchunked_schedule" in payload:
        chunked_sched = payload.get("chunked_schedule")
        if not isinstance(chunked_sched, dict):
            reasons.append("chunked_schedule missing or null in parity report")
        else:
            cp_steps = int(chunked_sched.get("chunked_prefill_steps", 0))
            mixed_steps = int(chunked_sched.get("decode_steps_with_partial_prefill", 0))
            if cp_steps <= 0 or mixed_steps <= 0:
                reasons.append(
                    "chunked_schedule failed exposure gate: "
                    f"chunked_prefill_steps={cp_steps}, decode_steps_with_partial_prefill={mixed_steps}"
                )

    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_name = str(case.get("name", "unknown"))
        svb = case.get("single_vs_batched_first_mismatch")
        bvc = case.get("batched_vs_chunked_first_mismatch")
        if case_name == "prime_squares_table" and (svb is not None or bvc is not None):
            reasons.append(
                "prime_squares_table violated cross-mode invariance (single/batched/chunked diverged)"
            )
        for pair_label, pair in (("single_vs_batched", svb), ("batched_vs_chunked", bvc)):
            if pair is None:
                continue
            if not isinstance(pair, dict):
                reasons.append(f"case {case_name} {pair_label} has malformed mismatch entry")
                continue
            left = pair.get("left_top2")
            right = pair.get("right_top2")
            if (
                not isinstance(left, dict)
                or not isinstance(right, dict)
                or "top1_logit" not in left
                or "top1_logit" not in right
            ):
                reasons.append(
                    f"case {case_name} {pair_label} mismatch missing top1_logit metadata"
                )
                continue
            left_logit = float(left["top1_logit"])
            right_logit = float(right["top1_logit"])
            if not (math.isfinite(left_logit) and math.isfinite(right_logit)):
                reasons.append(
                    f"case {case_name} {pair_label} produced non-finite top1_logit"
                )
            else:
                drift = abs(left_logit - right_logit)
                if drift > max_cross_mode_logit_drift:
                    reasons.append(
                        f"case {case_name} {pair_label} logit drift {drift:.2f} "
                        f"exceeds limit {max_cross_mode_logit_drift:.2f}"
                    )

    mixed_report = evaluate_heterogeneous_batch_invariance(
        payload,
        max_logit_drift=max_cross_mode_logit_drift,
        require_present=require_mixed_canary,
    )
    if not mixed_report.passed:
        reasons.extend(mixed_report.reasons)

    _check_lachesis_contracts_in_payload(
        payload,
        reasons,
        precision_track=(
            PrecisionTrack.LOSSLESS
            if require_lossless_reference
            else PrecisionTrack.CALIBRATED_LOSSY
        ),
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )


def diagnose_parity_report(
    parity_path: Path,
    *,
    max_cross_mode_logit_drift: float = 8.0,
    require_lossless_reference: bool = True,
    require_mixed_canary: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> dict[str, object]:
    """Structured parity & batch-composition invariance debugger (`xengine-debug-parity`, INF-2)."""
    reasons: list[str] = []
    _check_parity_guards(
        parity_path,
        reasons,
        max_cross_mode_logit_drift=max_cross_mode_logit_drift,
        require_lossless_reference=require_lossless_reference,
        require_mixed_canary=require_mixed_canary,
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )
    if not parity_path.is_file():
        return {
            "parity_path": str(parity_path),
            "passed": False,
            "reasons": reasons,
            "cases": [],
            "heterogeneous_mixed_batch": None,
        }

    payload = json.loads(parity_path.read_text(encoding="utf-8"))
    recompilations, rates = load_parity(parity_path)
    mixed = evaluate_heterogeneous_batch_invariance(
        payload,
        max_logit_drift=max_cross_mode_logit_drift,
        require_present=require_mixed_canary,
    )
    case_summaries: list[dict[str, object]] = []
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        mismatches: dict[str, object] = {}
        for key in ("single_vs_batched_first_mismatch", "batched_vs_chunked_first_mismatch"):
            if case.get(key) is not None:
                mismatches[key] = case.get(key)
        case_summaries.append(
            {
                "name": str(case.get("name", "unknown")),
                "mismatches": mismatches,
            }
        )

    return {
        "parity_path": str(parity_path),
        "passed": not reasons,
        "recompilations": recompilations,
        "prime_squares_exact_match_rates": rates,
        "heterogeneous_mixed_batch": {
            "present": mixed.present,
            "passed": mixed.passed,
            "apc_chunked_tokens": mixed.apc_chunked_tokens,
            "decode_requests": mixed.decode_requests,
            "spec_verify_tokens": mixed.spec_verify_tokens,
            "exact_token_match_rate": mixed.exact_token_match_rate,
            "max_logit_drift": mixed.max_logit_drift,
            "reasons": list(mixed.reasons),
        },
        "cases": case_summaries,
        "reasons": reasons,
    }


def evaluate_screen(
    candidate_metrics_path: Path,
    parity_path: Path | None,
    task: XEngineRSITask,
    baseline_metrics_path: Path | None = None,
    *,
    require_parity: bool = False,
) -> ScreenDecision:
    """
    Validates screen-stage correctness, Triton zero-recompilation, and non-regression
    BEFORE committing ~60 minutes of 8xGPU interleaved verification time.
    """
    reasons: list[str] = []
    _check_precision_track_gates(
        task,
        candidate_metrics_path.parent,
        reasons,
        parity_path=parity_path,
    )
    if parity_path is not None and parity_path.is_file():
        _check_parity_guards(
            parity_path,
            reasons,
            max_cross_mode_logit_drift=task.max_cross_mode_logit_drift,
            require_lossless_reference=(task.precision_track == PrecisionTrack.LOSSLESS),
            allowed_output_params=task.allowed_output_params,
            fa4_inputs_sha256=task.fa4_inputs_sha256,
            max_reduction_depth=task.max_reduction_depth,
        )
    elif task.fa4_inputs_sha256 is not None:
        reasons.append("[Evolith-TL-07] Missing screen parity | FA4 samples required | Fix: emit parity with fa4_row_checks.")
    elif require_parity or task.allowed_output_params is not None:
        if task.allowed_output_params is not None:
            reasons.append(
                f"[Evolith-PTX-13] screen parity/PTX report missing while trusted "
                f"`task.allowed_output_params={list(task.allowed_output_params)}` is active "
                "| cannot verify PTX write-set confinement without parity/PTX artifact "
                "| Fix: emit screen parity report with `ptx_source`."
            )
        else:
            reasons.append("screen parity report missing")

    if not candidate_metrics_path.is_file():
        reasons.append("screen benchmark metrics missing")
        return ScreenDecision(passed=False, reasons=reasons)

    candidate = load_benchmark(candidate_metrics_path)
    if not candidate:
        reasons.append("screen benchmark produced no tier metrics")
        return ScreenDecision(passed=False, reasons=reasons)

    for label, rows in sorted(candidate.items()):
        for row in rows:
            for field in (
                "output_throughput_tok_s",
                "median_ttft_ms",
                "mean_tpot_ms",
                "p99_itl_ms",
            ):
                _validate_positive_finite(
                    float(getattr(row, field)), f"screen {label}", field, reasons
                )
            if row.idle_kv_cache_usage is not None and (
                not math.isfinite(row.idle_kv_cache_usage) or row.idle_kv_cache_usage > 0.0
            ):
                reasons.append(
                    f"screen {label} leaked idle KV cache ({row.idle_kv_cache_usage:.4f} > 0.0)"
                )
                break
            if (
                task.max_vram_used_mib is not None
                and row.peak_vram_used_mib is not None
                and (
                    not math.isfinite(row.peak_vram_used_mib)
                    or row.peak_vram_used_mib > task.max_vram_used_mib
                )
            ):
                reasons.append(
                    f"screen {label} peak VRAM {row.peak_vram_used_mib:.1f} MiB exceeds "
                    f"max_vram_used_mib {task.max_vram_used_mib:.1f} MiB"
                )
                break
            if task.max_p99_itl_ms is not None and row.p99_itl_ms > task.max_p99_itl_ms:
                reasons.append(
                    f"screen {label} p99_itl_ms {row.p99_itl_ms:.2f} ms exceeds "
                    f"max_p99_itl_ms {task.max_p99_itl_ms:.2f} ms"
                )
                break
            if task.max_ttft_ms is not None and row.median_ttft_ms > task.max_ttft_ms:
                reasons.append(
                    f"screen {label} median_ttft_ms {row.median_ttft_ms:.2f} ms exceeds "
                    f"max_ttft_ms {task.max_ttft_ms:.2f} ms"
                )
                break

    # Optional screen-stage dispersion early-stop. The verify stage already bounds
    # per-tier throughput CV via ``max_tier_cv``; mirroring a (typically looser)
    # threshold at screen lets high-variance candidates be rejected before the
    # ~60 minute 8xGPU interleaved verify. Disabled by default (``None``).
    if task.screen_cv_threshold is not None:
        # Fail-closed: if a tier was configured for the CV early-stop but the
        # benchmark emitted too few valid samples (e.g. truncated screen-metrics.json),
        # do NOT silently skip the check — reject so the gate cannot be bypassed.
        min_samples = max(2, task.screen_repeats)
        for label, rows in sorted(candidate.items()):
            tp_samples = [
                float(r.output_throughput_tok_s)
                for r in rows
                if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
            ]
            if len(tp_samples) < min_samples:
                reasons.append(
                    f"screen {label} has {len(tp_samples)} valid throughput sample(s) "
                    f"< required {min_samples} for screen_cv_threshold check (fail-closed)"
                )
                continue
            mean_tp = statistics.mean(tp_samples)
            if mean_tp <= 0:
                reasons.append(
                    f"screen {label} non-positive mean throughput {mean_tp} for CV check (fail-closed)"
                )
                continue
            cv = statistics.pstdev(tp_samples) / mean_tp
            if cv > task.screen_cv_threshold:
                reasons.append(
                    f"screen {label} throughput dispersion CV={cv:.2%} exceeds "
                    f"screen_cv_threshold {task.screen_cv_threshold:.2%} (early-stop)"
                )

    gains: list[float] = []
    delta_parts: list[str] = []
    if baseline_metrics_path is not None and baseline_metrics_path.is_file():
        baseline = load_benchmark(baseline_metrics_path)
        for missing_label in sorted(set(baseline) - set(candidate)):
            reasons.append(f"screen candidate missing tier {missing_label}")
        for label in sorted(set(baseline) & set(candidate)):
            base_tp = _median_metric(baseline[label], "output_throughput_tok_s")
            cand_tp = _median_metric(candidate[label], "output_throughput_tok_s")
            if not (
                _validate_positive_finite(base_tp, f"screen baseline {label}", "output_throughput_tok_s", reasons)
                and _validate_positive_finite(cand_tp, f"screen {label}", "output_throughput_tok_s", reasons)
            ):
                continue
            gain = cand_tp / base_tp - 1.0
            gains.append(gain)
            delta_parts.append(f"{label}:{gain:+.2%} ({cand_tp:.1f} tok/s)")
            if gain < -task.max_screen_throughput_regression:
                reasons.append(
                    f"screen {label} throughput regressed {gain:.2%} "
                    f"(limit {-task.max_screen_throughput_regression:.2%})"
                )
            for field in ("median_ttft_ms", "mean_tpot_ms", "p99_itl_ms"):
                base_lat = _median_metric(baseline[label], field)
                cand_lat = _median_metric(candidate[label], field)
                if not (
                    _validate_positive_finite(base_lat, f"screen baseline {label}", field, reasons)
                    and _validate_positive_finite(cand_lat, f"screen {label}", field, reasons)
                ):
                    continue
                reg = cand_lat / base_lat - 1.0
                if reg > task.max_screen_latency_regression:
                    reasons.append(
                        f"screen {label} {field} regressed {reg:.2%} "
                        f"(limit {task.max_screen_latency_regression:.2%})"
                    )
    else:
        for label, rows in sorted(candidate.items()):
            cand_tp = _median_metric(rows, "output_throughput_tok_s")
            if cand_tp <= 0 or not math.isfinite(cand_tp):
                reasons.append(f"screen {label} non-positive throughput {cand_tp}")
            delta_parts.append(f"{label}:{cand_tp:.1f} tok/s")

    geomean_gain = _safe_geomean_gain(gains, empty_default=0.0)
    if (
        baseline_metrics_path is not None
        and baseline_metrics_path.is_file()
        and gains
        and task.min_screen_gain is not None
        and geomean_gain < task.min_screen_gain
    ):
        reasons.append(
            f"screen geomean gain {geomean_gain:+.2%} below required min_screen_gain "
            f"{task.min_screen_gain:+.2%}"
        )
    return ScreenDecision(
        passed=not reasons,
        gain=geomean_gain,
        metric_delta="screen[" + ", ".join(delta_parts) + "]",
        reasons=reasons,
    )


def evaluate_hot_prescreen(
    probe_json_path: Path,
    *,
    min_speedup: float = 1.01,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> ScreenDecision:
    """Validate fast isolated GPU operator/collective hot pre-screen before 475 GiB cold loads."""
    if not probe_json_path.is_file():
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=[f"hot pre-screen output missing at {probe_json_path.name}"],
        )
    try:
        payload = json.loads(probe_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=[f"hot pre-screen output malformed JSON: {exc}"],
        )
    if not isinstance(payload, dict):
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=["hot pre-screen JSON root must be an object"],
        )
    reasons: list[str] = []
    if payload.get("passed") is False:
        err = str(payload.get("error") or payload.get("reason") or "correctness/smoke failed")
        reasons.append(f"hot pre-screen failed check: {err}")

    audits: list[KernelRegisterAudit] = []
    raw_audits = payload.get("register_audits")
    if isinstance(raw_audits, list):
        for idx, item in enumerate(raw_audits):
            if not isinstance(item, dict):
                reasons.append(f"hot pre-screen register_audits[{idx}] must be an object")
                continue
            try:
                audits.append(KernelRegisterAudit.model_validate(item))
            except ValueError as exc:
                reasons.append(f"hot pre-screen malformed register_audits[{idx}]: {exc}")
    raw_ptxas_log = payload.get("ptxas_log")
    if isinstance(raw_ptxas_log, str) and raw_ptxas_log.strip():
        audits.extend(parse_ptxas_verbose_log(raw_ptxas_log))
    if audits:
        max_spill = int(payload.get("max_spill_bytes", 0))
        spill_ok, spill_reasons = evaluate_register_spill_gate(
            audits, max_spill_bytes=max_spill
        )
        if not spill_ok:
            reasons.extend(f"register spill gate failed: {r}" for r in spill_reasons)

    raw_canary = payload.get("canary_audit")
    if isinstance(raw_canary, dict):
        try:
            canary_rep = CanaryAuditReport.model_validate(raw_canary)
            if not canary_rep.passed:
                reasons.extend(
                    canary_rep.reasons
                    or ("canary redzone audit failed with unspecified corruption",)
                )
        except ValueError as exc:
            reasons.append(f"hot pre-screen malformed canary_audit: {exc}")

    _check_lachesis_contracts_in_payload(
        payload,
        reasons,
        precision_track=precision_track,
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )

    raw_speedup = payload.get("geomean_speedup")
    if not isinstance(raw_speedup, (int, float)) or not math.isfinite(float(raw_speedup)) or float(raw_speedup) <= 0.0:
        reasons.append(f"hot pre-screen missing positive geomean_speedup (got {raw_speedup!r})")
        speedup = 0.0
    else:
        speedup = float(raw_speedup)
        if speedup < min_speedup:
            reasons.append(
                f"hot pre-screen geomean_speedup {speedup:.4f}x below min_hot_prescreen_speedup {min_speedup:.4f}x"
            )
    gain = speedup - 1.0 if speedup > 0.0 else -1.0
    summary = str(payload.get("summary") or f"speedup={speedup:.4f}x")
    return ScreenDecision(
        passed=not reasons,
        gain=gain,
        metric_delta=f"hot_prescreen[{summary}]",
        reasons=reasons,
    )


def evaluate_secondary_guard(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
    parity_path: Path | None,
    task: XEngineRSITask,
    *,
    profile_id: str = "secondary",
) -> VerificationDecision:
    """Enforce zero-regression and greedy parity on secondary guard regimes without requiring primary gain."""
    guard_task = task.model_copy(
        update={
            "min_geomean_gain": -task.max_tier_throughput_regression,
            "complexity_penalty_weight": 0.0,
            "min_paired_se_z": 0.0,
        }
    )
    reasons: list[str] = []
    if not baseline:
        reasons.append(f"{profile_id}: baseline benchmark produced no tier metrics")
    if not candidate:
        reasons.append(f"{profile_id}: candidate benchmark produced no tier metrics")
    labels = sorted(set(baseline) & set(candidate))
    for label in sorted(set(baseline) - set(candidate)):
        reasons.append(f"{profile_id}: candidate missing tier {label}")
    gains: list[float] = []
    deltas: list[str] = []
    latency_limits = {
        "median_ttft_ms": guard_task.max_ttft_regression,
        "mean_tpot_ms": guard_task.max_tpot_regression,
        "p99_itl_ms": guard_task.max_p99_itl_regression,
    }
    for label in labels:
        b_tp = _median_metric(baseline[label], "output_throughput_tok_s")
        c_tp = _median_metric(candidate[label], "output_throughput_tok_s")
        if not (
            _validate_positive_finite(b_tp, f"{profile_id} baseline {label}", "output_throughput_tok_s", reasons)
            and _validate_positive_finite(c_tp, f"{profile_id} {label}", "output_throughput_tok_s", reasons)
        ):
            continue
        gain = c_tp / b_tp - 1.0
        gains.append(gain)
        deltas.append(f"{label}:{gain:+.2%}")
        if gain < -guard_task.max_tier_throughput_regression:
            reasons.append(
                f"{profile_id} {label} throughput regressed {gain:.2%} "
                f"(limit {-guard_task.max_tier_throughput_regression:.2%})"
            )
        for field, limit in latency_limits.items():
            b_lat = _median_metric(baseline[label], field)
            c_lat = _median_metric(candidate[label], field)
            if not (math.isfinite(b_lat) and b_lat > 0 and math.isfinite(c_lat) and c_lat > 0):
                continue
            reg = c_lat / b_lat - 1.0
            if reg > limit:
                reasons.append(f"{profile_id} {label} {field} regressed {reg:.2%} (limit {limit:.2%})")
    if parity_path is not None:
        _check_parity_guards(
            parity_path,
            reasons,
            max_cross_mode_logit_drift=guard_task.max_cross_mode_logit_drift,
            require_lossless_reference=(guard_task.precision_track == PrecisionTrack.LOSSLESS),
            allowed_output_params=guard_task.allowed_output_params,
            fa4_inputs_sha256=guard_task.fa4_inputs_sha256,
            max_reduction_depth=guard_task.max_reduction_depth,
        )
    elif guard_task.fa4_inputs_sha256 is not None:
        reasons.append("[Evolith-TL-07] Missing secondary parity | FA4 samples required | Fix: emit parity with fa4_row_checks.")
    elif guard_task.allowed_output_params is not None:
        reasons.append(
            f"[Evolith-PTX-13] {profile_id}: parity/PTX report missing while trusted "
            f"`task.allowed_output_params={list(guard_task.allowed_output_params)}` is active "
            "| cannot verify PTX write-set confinement on secondary guard without parity/PTX artifact "
            "| Fix: emit secondary parity report with `ptx_source`."
        )
    geomean_gain = _safe_geomean_gain(gains, empty_default=0.0)
    return VerificationDecision(
        accepted=not reasons,
        geomean_gain=geomean_gain,
        net_gate_ratio=1.0 + geomean_gain,
        metric_delta=f"{profile_id}_guard={geomean_gain:+.2%} [{', '.join(deltas)}]",
        reasons=reasons,
    )


def compute_paired_round_stats(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
) -> tuple[float, float, float] | None:
    """Compute paired per-round geomean gain ``(mean_gain, se_gain, lcb_2se)`` (Evolving Infra Eq. 6)."""
    labels = sorted(set(baseline) & set(candidate))
    if not labels:
        return None
    common_repeats: set[int] | None = None
    by_role_label_rep: dict[str, dict[str, dict[int, float]]] = {"b": {}, "c": {}}
    for label in labels:
        b_map = {
            r.repeat: float(r.output_throughput_tok_s)
            for r in baseline[label]
            if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
        }
        c_map = {
            r.repeat: float(r.output_throughput_tok_s)
            for r in candidate[label]
            if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
        }
        reps = set(b_map) & set(c_map)
        common_repeats = reps if common_repeats is None else (common_repeats & reps)
        by_role_label_rep["b"][label] = b_map
        by_role_label_rep["c"][label] = c_map
    if not common_repeats or len(common_repeats) < 2:
        return None
    round_gains: list[float] = []
    for rep in sorted(common_repeats):
        tier_gains = [
            by_role_label_rep["c"][lbl][rep] / by_role_label_rep["b"][lbl][rep] - 1.0
            for lbl in labels
        ]
        round_gains.append(_safe_geomean_gain(tier_gains, empty_default=0.0))
    m = len(round_gains)
    mean_g = statistics.mean(round_gains)
    std_g = statistics.stdev(round_gains)
    se_g = std_g / math.sqrt(m)
    return mean_g, se_g, mean_g - 2.0 * se_g


def _check_extended_verification_gates(
    task: XEngineRSITask,
    evidence_dir: Path,
    reasons: list[str],
    source_hash: str = "",
) -> None:
    """Enforce pre-registered streaming stall, cross-rank policy execution, and replay validity gates (`P0-3`)."""
    if task.stall_gate_contract_path is not None:
        if not task.stall_gate_contract_path.is_file():
            reasons.append(
                f"[StallGate] pre-registered stall contract missing at {task.stall_gate_contract_path}"
            )
        else:
            try:
                stall_spec, _, _ = load_preregistered_contract(task.stall_gate_contract_path)
            except Exception as exc:
                reasons.append(f"[StallGate] invalid pre-registered stall contract: {exc}")
                stall_spec = None
            inc_file = evidence_dir / "stall-incumbent.json"
            cand_file = evidence_dir / "stall-candidate.json"
            if stall_spec is not None:
                if not inc_file.is_file() or not cand_file.is_file():
                    reasons.append(
                        "[StallGate] missing `stall-incumbent.json` or `stall-candidate.json` in evidence_dir (fail-closed)"
                    )
                else:
                    try:
                        inc_raw = json.loads(inc_file.read_text(encoding="utf-8"))
                        cand_raw = json.loads(cand_file.read_text(encoding="utf-8"))
                        inc_rounds = inc_raw if isinstance(inc_raw, list) else inc_raw.get("rounds", [])
                        cand_rounds = cand_raw if isinstance(cand_raw, list) else cand_raw.get("rounds", [])
                        stall_dec = evaluate_stall_gate(inc_rounds, cand_rounds, stall_spec)
                        (evidence_dir / "stall-gate-decision.json").write_text(
                            stall_dec.model_dump_json(indent=2) + "\n",
                            encoding="utf-8",
                        )
                        if not stall_dec.promotable:
                            reasons.extend(
                                f"[StallGate:{stall_dec.verdict}] {r}" for r in stall_dec.reasons
                            )
                    except Exception as exc:
                        reasons.append(f"[StallGate] evaluation failed: {exc}")

    if task.require_policy_execution_evidence:
        audit_path = evidence_dir / "exec-audit-merged.json"
        if not audit_path.is_file():
            reasons.append(
                "[ExecEvidence] `exec-audit-merged.json` missing in evidence_dir (fail-closed)"
            )
        else:
            try:
                merged_audit = json.loads(audit_path.read_text(encoding="utf-8"))
                ws = int(task.resolved_hardware_profile().world_size)
                pol_verdict = evaluate_policy_execution_evidence(
                    merged_audit,
                    expected_world_size=ws,
                    target_ops=task.policy_target_ops,
                )
                (evidence_dir / "policy-execution-verdict.json").write_text(
                    pol_verdict.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                if not pol_verdict.promotable:
                    reasons.extend(f"[ExecEvidence] {r}" for r in pol_verdict.reasons)
            except Exception as exc:
                reasons.append(f"[ExecEvidence] evaluation failed: {exc}")

    replay_path = task.agent_replay_receipt_path or (evidence_dir / "agent-replay-receipt.json")
    spec = task.agent_replay_contract
    if spec is not None or task.agent_replay_receipt_path is not None or replay_path.is_file():
        if spec is None:
            reasons.append("[AgentReplay] missing pre-registered replay contract")
        elif not replay_path.is_file():
            reasons.append("[AgentReplay] required replay receipt missing")
        else:
            try:
                receipt = ReplayReceipt.model_validate_json(replay_path.read_bytes())
                errors = receipt.check(spec, evidence_dir.name, source_hash)
                reasons.extend(f"[AgentReplay] {error}" for error in errors)
            except (OSError, ValueError) as exc:
                reasons.append(f"[AgentReplay] malformed replay receipt: {exc}")

    default_fr_jsonl = evidence_dir / "forced-replay-audit.jsonl"
    default_fr_json = evidence_dir / "forced-replay-audit.json"
    fr_path: Path | None = task.forced_replay_audit_path
    if fr_path is None:
        if default_fr_jsonl.is_file():
            fr_path = default_fr_jsonl
        elif default_fr_json.is_file():
            fr_path = default_fr_json
    if (
        task.forced_replay_audit_path is not None
        or task.forced_replay_spec is not None
        or fr_path is not None
    ):
        if fr_path is None or not fr_path.is_file():
            expected_loc = (
                str(task.forced_replay_audit_path)
                if task.forced_replay_audit_path is not None
                else str(default_fr_jsonl)
            )
            reasons.append(
                f"[ForcedReplay] configured forced-replay audit missing at {expected_loc} (fail-closed)"
            )
        else:
            try:
                fr_audits = load_forced_replay_audits(fr_path)
                fr_verdict = evaluate_forced_replay_audit(
                    fr_audits, spec=task.forced_replay_spec
                )
                (evidence_dir / "forced-replay-verdict.json").write_text(
                    fr_verdict.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                if not fr_verdict.promotable:
                    reasons.extend(f"[ForcedReplay] {r}" for r in fr_verdict.reasons)
            except Exception as exc:
                reasons.append(f"[ForcedReplay] malformed forced-replay audit: {exc}")


def evaluate_candidate(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
    parity_path: Path,
    task: XEngineRSITask,
    *,
    changed_lines: int = 0,
    source_hash: str = "",
    fa4_probe: Probe | None = None,
    stock_noise_floor: StockNoiseFloorReport | None = None,
    stock_noise_floor_sha256: str | None = None,
) -> VerificationDecision:
    reasons: list[str] = []
    if not baseline:
        reasons.append("baseline benchmark produced no tier metrics")
    if not candidate:
        reasons.append("candidate benchmark produced no tier metrics")

    expected_labels = _expected_tier_labels(task.verify_tiers)
    if not expected_labels:
        reasons.append("task verify_tiers configured no tier labels")
    expected_label_set = set(expected_labels)
    expected_repeats = set(range(task.repeats))

    for role_name, grouped in (("baseline", baseline), ("candidate", candidate)):
        for label in expected_labels:
            if label not in grouped:
                reasons.append(f"{role_name} missing configured verify tier {label}")
                continue
            rows = grouped[label]
            rep_list = [r.repeat for r in rows]
            rep_set = set(rep_list)
            if len(rep_list) != len(rep_set):
                reasons.append(f"{role_name} {label} has duplicate repeat entries ({rep_list})")
            missing_reps = sorted(expected_repeats - rep_set)
            if missing_reps:
                reasons.append(
                    f"{role_name} {label} missing repeat(s) {missing_reps} "
                    f"(expected {task.repeats} repeats)"
                )
            extra_reps = sorted(rep_set - expected_repeats)
            if extra_reps:
                reasons.append(
                    f"{role_name} {label} has unexpected repeat(s) {extra_reps} "
                    f"(expected 0..{task.repeats - 1})"
                )
        for unexpected_label in sorted(set(grouped) - expected_label_set):
            reasons.append(f"{role_name} reported unconfigured verify tier {unexpected_label}")

    labels = sorted(set(baseline) & set(candidate))
    for label in sorted(set(baseline) - set(candidate)):
        reasons.append(f"candidate missing tier {label}")
    for label in sorted(set(candidate) - set(baseline)):
        reasons.append(f"baseline missing tier {label}")
    for role_name, grouped in (("baseline", baseline), ("candidate", candidate)):
        for label, rows in sorted(grouped.items()):
            for row in rows:
                for field in (
                    "output_throughput_tok_s",
                    "median_ttft_ms",
                    "mean_tpot_ms",
                    "p99_itl_ms",
                ):
                    _validate_positive_finite(
                        float(getattr(row, field)), f"{role_name} {label}", field, reasons
                    )
    for label, rows in sorted(candidate.items()):
        for row in rows:
            if row.idle_kv_cache_usage is not None and (
                not math.isfinite(row.idle_kv_cache_usage) or row.idle_kv_cache_usage > 0.0
            ):
                reasons.append(
                    f"{label} leaked idle KV cache ({row.idle_kv_cache_usage:.4f} > 0.0)"
                )
                break
            if (
                task.max_vram_used_mib is not None
                and row.peak_vram_used_mib is not None
                and (
                    not math.isfinite(row.peak_vram_used_mib)
                    or row.peak_vram_used_mib > task.max_vram_used_mib
                )
            ):
                reasons.append(
                    f"{label} peak VRAM {row.peak_vram_used_mib:.1f} MiB exceeds "
                    f"max_vram_used_mib {task.max_vram_used_mib:.1f} MiB"
                )
                break
            if task.max_p99_itl_ms is not None and row.p99_itl_ms > task.max_p99_itl_ms:
                reasons.append(
                    f"{label} p99_itl_ms {row.p99_itl_ms:.2f} ms exceeds "
                    f"max_p99_itl_ms {task.max_p99_itl_ms:.2f} ms"
                )
                break
            if task.max_ttft_ms is not None and row.median_ttft_ms > task.max_ttft_ms:
                reasons.append(
                    f"{label} median_ttft_ms {row.median_ttft_ms:.2f} ms exceeds "
                    f"max_ttft_ms {task.max_ttft_ms:.2f} ms"
                )
                break

    gains: list[float] = []
    tier_deltas: list[str] = []
    latency_limits = {
        "median_ttft_ms": task.max_ttft_regression,
        "mean_tpot_ms": task.max_tpot_regression,
        "p99_itl_ms": task.max_p99_itl_regression,
    }
    for label in labels:
        base_throughput = _median_metric(baseline[label], "output_throughput_tok_s")
        candidate_throughput = _median_metric(candidate[label], "output_throughput_tok_s")
        if not (
            math.isfinite(base_throughput)
            and base_throughput > 0.0
            and math.isfinite(candidate_throughput)
            and candidate_throughput > 0.0
        ):
            continue
        if len(candidate[label]) >= 2:
            tp_samples = [float(m.output_throughput_tok_s) for m in candidate[label]]
            mean_tp = statistics.mean(tp_samples)
            if mean_tp > 0:
                cv = statistics.pstdev(tp_samples) / mean_tp
                if cv > task.max_tier_cv:
                    reasons.append(
                        f"{label} throughput dispersion CV={cv:.2%} exceeds limit {task.max_tier_cv:.2%}"
                    )
        gain = candidate_throughput / base_throughput - 1.0
        gains.append(gain)
        base_ttft = _median_metric(baseline[label], "median_ttft_ms")
        cand_ttft = _median_metric(candidate[label], "median_ttft_ms")
        base_tpot = _median_metric(baseline[label], "mean_tpot_ms")
        cand_tpot = _median_metric(candidate[label], "mean_tpot_ms")
        tier_deltas.append(
            f"{label}:{gain:+.2%}(TTFT {cand_ttft:.1f} vs {base_ttft:.1f}ms, "
            f"TPOT {cand_tpot:.2f} vs {base_tpot:.2f}ms)"
        )
        if gain < -task.max_tier_throughput_regression:
            reasons.append(f"{label} throughput regressed {gain:.2%}")
        for field, limit in latency_limits.items():
            base_value = _median_metric(baseline[label], field)
            candidate_value = _median_metric(candidate[label], field)
            if not (
                math.isfinite(base_value)
                and base_value > 0.0
                and math.isfinite(candidate_value)
                and candidate_value > 0.0
            ):
                continue
            regression = candidate_value / base_value - 1.0
            if regression > limit:
                reasons.append(f"{label} {field} regressed {regression:.2%}")

    geomean_gain = _safe_geomean_gain(gains, empty_default=-1.0)
    if geomean_gain < task.min_geomean_gain:
        reasons.append(f"geomean throughput gain {geomean_gain:.2%} below required minimum")

    passed_occam, net_gate_ratio = occams_razor_gate(
        candidate_score=max(0.0, 1.0 + geomean_gain),
        baseline_score=1.0,
        candidate_loc=changed_lines,
        target_loc=task.complexity_free_lines,
        loc_penalty_weight=task.complexity_penalty_weight,
        min_margin=task.min_geomean_gain,
    )
    if geomean_gain >= task.min_geomean_gain and not passed_occam:
        reasons.append(
            f"Occam's Razor complexity gate failed: net_ratio={net_gate_ratio:.4f} "
            f"for {changed_lines} changed lines (target<={task.complexity_free_lines})"
        )

    _check_parity_guards(
        parity_path,
        reasons,
        max_cross_mode_logit_drift=task.max_cross_mode_logit_drift,
        require_lossless_reference=(task.precision_track == PrecisionTrack.LOSSLESS),
        allowed_output_params=task.allowed_output_params,
        fa4_inputs_sha256=task.fa4_inputs_sha256,
        max_reduction_depth=task.max_reduction_depth,
    )
    _check_precision_track_gates(
        task,
        parity_path.parent,
        reasons,
        parity_path=parity_path,
    )
    _check_extended_verification_gates(
        task,
        parity_path.parent,
        reasons,
        source_hash,
    )

    paired = compute_paired_round_stats(baseline, candidate)
    paired_lcb_2se = paired[2] if paired is not None else None
    if task.min_paired_se_z > 0.0:
        if paired is None:
            reasons.append(
                f"paired round statistics unavailable for min_paired_se_z={task.min_paired_se_z:.2f} "
                f"(requires >=2 complete paired repeats across all tiers)"
            )
        else:
            mean_g, se_g, _ = paired
            threshold = task.min_paired_se_z * se_g
            if mean_g <= threshold:
                reasons.append(
                    f"paired round mean gain {mean_g:+.2%} <= {task.min_paired_se_z:.1f}*SE ({threshold:.2%})"
                )

    if task.stock_noise_floor_path is not None or stock_noise_floor_sha256 is not None:
        try:
            if task.stock_noise_floor_path is None or not stock_noise_floor_sha256:
                raise ValueError("missing report path or locked digest")
            raw = task.stock_noise_floor_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != stock_noise_floor_sha256:
                raise ValueError("report digest differs from the locked contract")
            stock_noise_floor = StockNoiseFloorReport.model_validate_json(raw)
        except (OSError, ValueError):
            reasons.append(
                "[Evolith-Noise-05] invalid or changed A/A report | calibration must match the "
                "pre-measurement contract | Fix: restore the locked report or restart calibration."
            )
            stock_noise_floor = None
    if stock_noise_floor is not None:
        if not stock_noise_floor.passed:
            if stock_noise_floor.reasons:
                reasons.extend(stock_noise_floor.reasons)
            else:
                reasons.append(
                    "[Evolith-Noise-01] stock-vs-stock noise floor calibration failed "
                    "(passed=False with empty reasons) | unstable host cannot authorize promotion | "
                    "Fix: re-run host A/A noise calibration until passed=True."
                )
        else:
            reasons.extend(stock_noise_floor.admission_errors())
            missing_noise_tiers = sorted(
                set(expected_labels) - set(stock_noise_floor.shared_tiers)
            )
            if missing_noise_tiers:
                reasons.append(
                    f"[Evolith-Noise-04] stock-vs-stock calibration missing verification tier(s): "
                    f"{missing_noise_tiers} | noise floor must cover every verify tier | "
                    "Fix: calibrate A/A noise across all configured verify_tiers."
                )
            elif geomean_gain <= stock_noise_floor.max_abs_drift_ratio:
                reasons.append(
                    f"[Evolith-Noise-03] candidate geomean gain {geomean_gain:+.2%} <= "
                    f"stock-vs-stock noise floor {stock_noise_floor.max_abs_drift_ratio:+.2%} | "
                    "measured improvement is indistinguishable from baseline host noise | "
                    "Fix: achieve gain exceeding the calibrated A/A noise floor or stabilize the host."
                )

    if not reasons and task.fa4_execution is not None:
        reasons.extend(check_fa4_execution(task, source_hash, fa4_probe, parity_path.parent))

    lcb_suffix = f", lcb_2se={paired_lcb_2se:+.2%}" if paired_lcb_2se is not None else ""
    metric_delta = (
        f"geomean={geomean_gain:+.2%} (net_gate={net_gate_ratio:.4f}{lcb_suffix}) "
        f"[{', '.join(tier_deltas)}]"
    )
    return VerificationDecision(
        accepted=not reasons,
        geomean_gain=geomean_gain,
        net_gate_ratio=net_gate_ratio,
        paired_lcb_2se=paired_lcb_2se,
        metric_delta=metric_delta,
        reasons=reasons,
    )


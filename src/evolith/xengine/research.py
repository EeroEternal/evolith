"""Evidence-scoped research hints. No promotion or benchmark authority."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from evolith.xengine.critical_path import (
    CTACriticalPathMap,
    parse_cta_critical_path_payload,
    validate_proposal_against_critical_path,
)
from evolith.xengine.gates import load_benchmark
from evolith.xengine.research_catalog import CARDS, Card, recommend
from evolith.xengine.research_diagnostics import Diagnostics, counter_experiments
from evolith.xengine.task import CandidateStatus, ProposalMetadata, ScreenDecision, XEngineRSITask

if TYPE_CHECKING:
    from evolith.xengine.profiling import StepPhaseMap


def scope_key(task: XEngineRSITask, baseline: str) -> str:
    scope = task.model_dump(
        mode="json",
        include={
            "model_id",
            "model_type",
            "model_dir",
            "image",
            "gpu_devices",
            "remote_host",
            "benchmark_profile",
            "screen_tiers",
            "screen_repeats",
            "precision_track",
            "num_kv_pages",
            "max_pages_per_seq",
            "max_step_tokens",
            "worker_env_overrides",
            "agent_replay_contract",
            "fa4_execution",
        },
    )
    scope.update(
        baseline=baseline, hardware=task.resolved_hardware_profile().model_dump(mode="json")
    )
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()


def phase_cards(task: XEngineRSITask, phases: StepPhaseMap | None) -> list[Card]:
    observed = (
        {s.phase_id: s.duration_ms for s in phases.phases if s.amdahl_eligible} if phases else {}
    )
    return recommend(observed, task.resolved_hardware_profile().gpu_arch.startswith("sm"))


def phase_probe(phases: StepPhaseMap | None, target_gain: float) -> dict:
    """Optimistic serial bound with unchanged tokens per step and all other work fixed."""
    if phases is None or not math.isfinite(phases.total_step_ms) or phases.total_step_ms <= 0:
        return {"next_probe": "collect_public_step_trace"}
    eligible = [
        p for p in phases.phases if p.amdahl_eligible and 0 < p.duration_ms <= phases.total_step_ms
    ]
    if not eligible or not math.isfinite(target_gain) or target_gain <= 0:
        return {"next_probe": "inspect_phase_coverage"}
    phase = max(eligible, key=lambda p: p.duration_ms)
    required_ms = phases.total_step_ms * (target_gain / (1 + target_gain))
    return dict(
        phase=phase.phase_id,
        total_ms=phases.total_step_ms,
        removable_upper_ms=phase.duration_ms,
        required_cut_ms=required_ms,
        target_gain=target_gain,
        next_probe="measure_phase_floor"
        if phase.duration_ms >= required_ms
        else "defer_single_phase",
    )


def public_diagnostics(task: XEngineRSITask, scope: str) -> dict:
    path = task.baseline_cache_dir / f"{scope}-diagnostics.json"
    if not path.is_file():
        return {}
    try:
        data = Diagnostics.model_validate_json(path.read_bytes())
    except (ValueError, OSError):
        return {"gap": "invalid_observations"}
    if data.origin != "public_screen" or data.scope != scope:
        return {"gap": "unmatched_observations"}
    if (
        data.collective
        and data.collective.world_size != task.resolved_hardware_profile().world_size
    ):
        return {"gap": "unmatched_rank_count"}
    return data.analyze()


@dataclass(frozen=True)
class ResearchContext:
    scope: str
    diagnostics: dict
    cta: CTACriticalPathMap | None = None
    trace_sha256: str | None = None

    @classmethod
    def capture(cls, task: XEngineRSITask, scope: str) -> ResearchContext:
        diagnostics = public_diagnostics(task, scope)
        trace = task.baseline_cache_dir / f"{scope}-cta.json"
        if not trace.is_file():
            return cls(scope, diagnostics)
        try:
            raw = trace.read_bytes()
            payload = json.loads(raw)
            if payload.get("scope") != scope or payload.get("origin") != "public_screen":
                raise ValueError("Unmatched CTA scope")
            cta = parse_cta_critical_path_payload(payload)
            if (
                not cta.segments
                or not math.isfinite(cta.total_path_us)
                or any(not math.isfinite(s.duration_us) for s in cta.segments)
            ):
                raise ValueError("invalid trace")
            return cls(scope, diagnostics, cta, hashlib.sha256(raw).hexdigest())
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, OSError):
            return cls(scope, {**diagnostics, "cta_gap": "unusable_trace"})


def forecast(
    meta: ProposalMetadata,
    context: ResearchContext,
    phases: StepPhaseMap | None,
    task: XEngineRSITask,
) -> dict:
    diagnostics = context.diagnostics
    cards = phase_cards(task, phases)
    if meta.expected_screen_gain is not None:
        cards.append(next(c for c in CARDS if c.key == "aa-calibrated-keep-rule"))
    if meta.target_segment:
        cards.append(next(c for c in CARDS if c.key == "predict-confirm-kill-lever-budget"))
    fixed_work_probe = phase_probe(phases, task.min_geomean_gain)
    plan: dict[str, object] = dict(
        target_segment=meta.target_segment[:160],
        expected_cut_us=meta.expected_cut_us,
        theoretical_floor_us=meta.theoretical_floor_us,
        expected_screen_gain=meta.expected_screen_gain,
        phase_source=phases.source if phases else None,
        admission_authority=False,
        fixed_work_probe=fixed_work_probe,
        hypotheses=[card.describe() for card in cards],
        diagnostics=diagnostics,
        critical_path="unmeasured",
    )
    plan["counter_experiments"] = counter_experiments(
        diagnostics, task.min_geomean_gain, expected_gain=meta.expected_screen_gain,
        fixed_work=fixed_work_probe,
    )
    if meta.expected_screen_gain is not None and "aa" in diagnostics:
        plan["forecast_inside_aa_range"] = (
            abs(meta.expected_screen_gain) <= diagnostics["aa"]["max_abs_gain"]
        )
    if context.cta is not None:
        check = validate_proposal_against_critical_path(
            target_segment=meta.target_segment,
            expected_cut_us=meta.expected_cut_us,
            theoretical_floor_us=meta.theoretical_floor_us,
            cta_map=context.cta,
        )
        plan.update(
            critical_path="consistent" if check.valid else "revise",
            trace_sha256=context.trace_sha256,
            check=check.model_dump(),
        )
    elif "cta_gap" in diagnostics:
        plan["critical_path"] = diagnostics["cta_gap"]
    return plan


def failure_lesson(status: CandidateStatus, reason: str) -> dict[str, str]:
    if status == CandidateStatus.FAILED:
        return dict(
            mechanism="execution_failure",
            retry="Resolve the execution failure first. No performance inference.",
        )
    if status == CandidateStatus.FORMAL_INCONCLUSIVE:
        return dict(mechanism="inconclusive", retry="Supply missing proof or verifier capability.")
    text = reason.lower()
    for markers, mechanism, retry in (
        (
            ("mismatch", "parity", "logit drift", "exact_token_match"),
            "correctness",
            "Demonstrate parity on the failing case first.",
        ),
        (("recompil", "graph capture"), "runtime", "Prove stable capture and dispatch."),
        (("vram", "out of memory"), "memory", "Measure a smaller peak live set."),
        (
            ("stall", "tpot", "ttft", "p99"),
            "latency",
            "Identify the changed scheduling or latency mechanism.",
        ),
        (
            ("throughput", "geomean", "speedup"),
            "throughput",
            "Show new cost or workload evidence before retrying.",
        ),
    ):
        if any(m in text for m in markers):
            return dict(mechanism=mechanism, retry=retry)
    return dict(
        mechanism=status.value,
        retry="Identify the changed assumption and reproduce the failed check.",
    )


def screen_result(
    decision: ScreenDecision, baseline: Path | None, candidate: Path, task: XEngineRSITask
) -> dict:
    result: dict[str, object] = dict(screen_gain=None, screen_passed=decision.passed)
    if baseline is None or not baseline.is_file() or not math.isfinite(decision.gain):
        return result
    if not decision.passed and (
        not decision.reasons
        or not all(
            r.startswith("screen ")
            and ("throughput regressed" in r or "below required min_screen_gain" in r)
            for r in decision.reasons
        )
    ):
        return result
    expected = {tier.split(":")[0] for tier in task.screen_tiers.split(";") if tier}
    if not expected:
        return result
    try:
        for path in (baseline, candidate):
            metrics = load_benchmark(path)
            if set(metrics) != expected or any(
                len(rows) != task.screen_repeats or len({r.repeat for r in rows}) != len(rows)
                for rows in metrics.values()
            ):
                return result
    except (OSError, ValueError, KeyError, TypeError):
        return result
    result["screen_gain"] = decision.gain
    return result


def feedback_card(
    history: list[dict], task: XEngineRSITask, phases: StepPhaseMap | None, observed: dict
) -> str:
    lines = []
    bound = phase_probe(phases, task.min_geomean_gain)
    if "phase" in bound:
        lines.append(
            f"Fixed work per step, {bound['phase']} alone: need {bound['required_cut_ms']:.4f} ms "
            f"vs at most {bound['removable_upper_ms']:.4f} ms. Next: {bound['next_probe']}."
        )
    if "aa" in observed:
        lines.append(
            f"Observed public A/A max absolute variation {observed['aa']['max_abs_gain']:.2%}."
        )
    for experiment in counter_experiments(observed, task.min_geomean_gain):
        rank_hint = ""
        if experiment["test"] == "advance_last_rank":
            ranks = experiment["ranks"]
            rank_hint = f" last arrivals {ranks[:8]} of {len(ranks)}, entry cut {experiment['entry_cut_ns']} ns."
        lines.append(
            f"Offline {experiment['test']} {experiment['outcome']}.{rank_hint} "
            f"Next: {experiment['next_probe']}."
        )
    for card in phase_cards(task, phases):
        lines.append(f"External hypothesis only [{card.key}] {card.probe} {card.stop}")
    errors: dict[str, list[float]] = {}
    for item in history:
        if item["status"] in ("failed", "formal_inconclusive", "proposed"):
            continue
        niche = " ".join(item["niche_key"].split())[:120]
        for tier in task.verify_tiers.split(";"):
            label = tier.split(":")[0]
            if label:
                niche = niche.replace(label, "verify_tier")
        if item["plan"].get("critical_path") == "revise" and len(lines) < 6:
            lines.append(f"{niche} revise the claimed CTA target or recoverable time.")
        if item.get("error") is not None and not item.get("inside_aa_range"):
            errors.setdefault(niche, []).append(item["error"])
        if "retry" in item and len(lines) < 6:
            lines.append(f"{niche} [{item['mechanism']}] {item['retry']}")
    for niche, values in list(errors.items())[:4]:
        lines.append(
            f"{niche} public screen actual minus forecast median {median(values):+.2%} (n={len(values)})."
        )
    return "\n".join(lines)

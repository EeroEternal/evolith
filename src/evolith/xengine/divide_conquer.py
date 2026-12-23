"""Divide-and-Conquer Phase-Map Parallel Fanout Orchestrator (AV-5 × TKCC-4).

Implements VibeSys-inspired phase-level parallel optimization while strictly
preserving Evolith's trusted gates, append-only lineage, and whole-step
incumbent verification (`AGENTS.md`):
  1. Lead profiles the step into a measured `StepPhaseMap` (`profiling.py`) and
     partitions the top Amdahl-eligible (`>= 5%`) phases into strictly disjoint
     allowlisted source slices.
  2. Each phase runs in a parallel worker with a fresh context, its own isolated
     proposer sandbox, and narrowed `allowed_roots`.
  3. Recoverable local-gate errors (syntax/type/alignment/dispatch) receive up to
     `fanout_max_fix_attempts` (default 1) fresh-context Fixer repair without
     burning the 2-Strike circuit breaker prematurely.
  4. A fresh-context Boundary Judge audits scope adherence and blast-radius
     invariants (`TargetSurface`) before N-way orthogonal composition
     (`composer.py`).
  5. Composed patches are re-verified through the whole-step local gate stack
     (and subsequently Evolith's remote screen + 3-round interleaved verify);
     if N-way composition conflicts or breaks whole-step gates, the orchestrator
     preserves the failed composition record and falls back to the highest-impact
     passing single-phase patch.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, Field

from evolith.core.surface import (
    TargetSurface,
    analyze_changeset_blast_radius,
    default_xengine_surface,
)
from evolith.xengine.composer import (
    PatchCandidateItem,
    build_four_arm_ablation_plan,
    compose_patch_sequence,
    select_orthogonal_patch_subset,
)
from evolith.xengine.formal_verifier import FormalInconclusiveError
from evolith.xengine.profiling import StepPhaseMap, format_phase_map_card
from evolith.xengine.proposer import parse_proposal_metadata
from evolith.xengine.redteam import PremiseStrikeError
from evolith.xengine.task import PatchStats, ProposalMetadata, XEngineRSITask
from evolith.xengine.workspace import classify_plane

_NON_RECOVERABLE_MARKERS: tuple[str, ...] = (
    "forbidden path",
    "spec-pin",
    "spec_pins",
    "pinned file",
    "produced no source diff",
    "premise 2-strike",
    "monotonic gate",
)


class WorkerAssignment(BaseModel):
    worker_id: str
    phase_id: str
    cost_share: float = Field(ge=0.0, le=1.0)
    niche_key: str
    allowed_roots: tuple[str, ...]
    max_changed_lines: int = Field(ge=1)
    evidence: str = ""


class JudgeVerdict(BaseModel):
    passed: bool
    scope_ok: bool
    blast_radius_rung: int = 0
    touched_resources: tuple[str, ...] = ()
    reasons: list[str] = Field(default_factory=list)


class WorkerOutcome(BaseModel):
    worker_id: str
    phase_id: str
    cost_share: float = Field(ge=0.0, le=1.0)
    niche_key: str
    passed: bool
    fix_attempts_used: int = 0
    changed_lines: int = 0
    changed_files: tuple[str, ...] = ()
    hypothesis: str = ""
    patch_summary: str = ""
    failure_stage: str = ""
    failure_reason: str = ""
    judge: JudgeVerdict | None = None
    evidence_dir: str = ""
    patch_bytes: bytes = Field(default=b"", exclude=True)
    patch_stats: PatchStats | None = Field(default=None, exclude=True)


class DivideConquerPlan(BaseModel):
    phase_map_source: str
    fanout_requested: int
    assignments: tuple[WorkerAssignment, ...]
    skipped_phases: dict[str, str] = Field(default_factory=dict)


class DivideConquerResult(BaseModel):
    plan: DivideConquerPlan
    workers: tuple[WorkerOutcome, ...]
    selected_worker_ids: tuple[str, ...]
    composition_skipped: dict[str, str] = Field(default_factory=dict)
    composed: bool
    origin: str
    combined_metadata: ProposalMetadata
    ablation_plan_path: str | None = None
    combined_patch: bytes = Field(default=b"", exclude=True)
    combined_stats: PatchStats | None = Field(default=None, exclude=True)


LocalGateCallback = Callable[[Path, PatchStats, XEngineRSITask, Path], None]
JudgeCallback = Callable[[Path, WorkerAssignment, PatchStats, Path], JudgeVerdict]
ProposerFactory = Callable[[XEngineRSITask], Any]
EventRecorder = Callable[[str, str, str], None]


def _is_within_roots(rel_path: str, allowed_roots: tuple[str, ...]) -> bool:
    cand = PurePosixPath(rel_path)
    for root in allowed_roots:
        allowed = PurePosixPath(root)
        if cand == allowed or allowed in cand.parents:
            return True
    return False


def _is_fixer_recoverable(error: Exception) -> bool:
    if isinstance(error, (PremiseStrikeError, FormalInconclusiveError)):
        return False
    low = str(error).lower()
    return not any(marker in low for marker in _NON_RECOVERABLE_MARKERS)


def build_divide_conquer_plan(
    phase_map: StepPhaseMap,
    *,
    fanout: int,
    allowed_roots: tuple[str, ...],
    max_changed_lines: int,
    blocked_niches: dict[str, list[str]] | None = None,
    min_cost_share: float = 0.05,
    base_dir: Path | None = None,
) -> DivideConquerPlan:
    """Partition `phase_map` into disjoint per-worker phase assignments."""
    effective_allowed = allowed_roots
    if base_dir is not None and base_dir.is_dir():
        existing_allowed = tuple(r for r in allowed_roots if (base_dir / r).exists())
        if existing_allowed:
            effective_allowed = existing_allowed
    selected = phase_map.select_orthogonal_fanout_phases(
        fanout=fanout,
        allowed_roots=effective_allowed,
        blocked_niches=blocked_niches,
        min_cost_share=min_cost_share,
    )
    if base_dir is not None and base_dir.is_dir():
        pruned_selected = []
        for p in selected:
            existing_roots = tuple(r for r in p.suggested_roots if (base_dir / r).exists())
            if existing_roots:
                pruned_selected.append(p.model_copy(update={"suggested_roots": existing_roots}))
        selected = pruned_selected
    selected_ids = {p.phase_id for p in selected}
    blocked_set = set((blocked_niches or {}).keys())
    skipped: dict[str, str] = {}
    for p in phase_map.phases:
        if p.phase_id in selected_ids:
            continue
        if p.niche_key in blocked_set:
            skipped[p.phase_id] = f"blocked by 2-strike circuit breaker ({p.niche_key})"
        elif p.cost_share < min_cost_share:
            skipped[p.phase_id] = (
                f"below Amdahl threshold ({p.cost_share:.1%} < {min_cost_share:.1%})"
            )
        elif len(selected) >= fanout:
            skipped[p.phase_id] = f"outside top-{fanout} orthogonal fanout slots"
        else:
            skipped[p.phase_id] = "no disjoint allowlisted source roots available"

    per_worker_loc = max(32, max_changed_lines // max(1, len(selected)))
    assignments = tuple(
        WorkerAssignment(
            worker_id=f"w{idx:02d}-{phase.phase_id}",
            phase_id=phase.phase_id,
            cost_share=phase.cost_share,
            niche_key=phase.niche_key,
            allowed_roots=phase.suggested_roots,
            max_changed_lines=min(max_changed_lines, max(per_worker_loc, 80)),
            evidence=phase.evidence,
        )
        for idx, phase in enumerate(selected, start=1)
    )
    return DivideConquerPlan(
        phase_map_source=phase_map.source,
        fanout_requested=fanout,
        assignments=assignments,
        skipped_phases=skipped,
    )


def build_worker_prompt(
    base_prompt: str,
    assignment: WorkerAssignment,
    phase_map: StepPhaseMap,
) -> str:
    """Construct a fresh-context prompt strictly scoped to one phase slice."""
    roots_bullet = "\n".join(f"  - {r}" for r in assignment.allowed_roots)
    phase_card = format_phase_map_card(phase_map)
    return (
        f"[Divide-and-Conquer Phase Worker `{assignment.worker_id}` — Fresh Isolated Context]\n"
        f"- Assigned Step Phase: `{assignment.phase_id}` (measured share: {assignment.cost_share:.1%})\n"
        f"- Evidence: {assignment.evidence or 'profiled step bottleneck'}\n"
        f"- Strictly Edit ONLY These Disjoint Phase Roots (peer workers own other phases):\n"
        f"{roots_bullet}\n"
        f"- Per-Worker LOC Cap: {assignment.max_changed_lines} lines (keep changes minimal so composed patches stay below Occam penalty).\n"
        f"- Whole-Step Discipline: Your patch will be composed with orthogonal peer phases and judged on WHOLE-STEP latency, throughput, P99 ITL, and 100% greedy parity. Do NOT starve physical SMs, inflate peak HBM, or alter shared cross-phase contracts.\n"
        f"- Use niche_key: `{assignment.niche_key}` in `EVOLITH_PROPOSAL_JSON`.\n\n"
        f"{phase_card}\n\n"
        f"{base_prompt}"
    )


def build_fixer_prompt(
    assignment: WorkerAssignment,
    failing_patch: bytes,
    failure_stage: str,
    failure_reason: str,
) -> str:
    """Construct a minimal fresh-context Fixer prompt for 1-shot local error repair (AV-5)."""
    patch_preview = failing_patch.decode("utf-8", errors="replace")[:8000]
    roots_bullet = "\n".join(f"  - {r}" for r in assignment.allowed_roots)
    if failing_patch.strip():
        context_note = (
            f"Your current sandbox already has the candidate patch below applied, which failed the local `{failure_stage}` gate."
        )
        diff_section = f"\nFailing Patch Diff:\n```diff\n{patch_preview}\n```\n"
    else:
        context_note = (
            f"Your previous proposal failed during `{failure_stage}` before producing a valid diff (sandbox is clean baseline)."
        )
        diff_section = (
            "\nEmit an EXACT verbatim `FILE: <path>` + `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` block "
            "copied directly from the Parent Source Snapshot above (do NOT guess line contents or non-existent files).\n"
        )
    return (
        f"[Fresh-Context Lightweight Fixer for `{assignment.worker_id}` ({assignment.phase_id})]\n"
        f"{context_note}\n"
        f"Exact Failure Diagnostic:\n{failure_reason}\n\n"
        f"Strict Repair Rules:\n"
        f"- Edit ONLY these existing assigned phase roots:\n{roots_bullet}\n"
        f"- Fix the root cause cleanly without weakening assertions, guards, or parity checks.\n"
        f"- Stay within {assignment.max_changed_lines} total changed lines vs baseline.\n"
        f"- End with single-line `EVOLITH_PROPOSAL_JSON` preserving niche_key `{assignment.niche_key}`."
        f"{diff_section}"
    )


def run_fresh_boundary_judge(
    worker_dir: Path,
    assignment: WorkerAssignment,
    patch_stats: PatchStats,
    worker_ev: Path,
    *,
    surface: TargetSurface | None = None,
    judge_callback: JudgeCallback | None = None,
) -> JudgeVerdict:
    """Independent fresh-context boundary & blast-radius judge for a worker patch."""
    reasons: list[str] = []
    out_of_scope = [
        f for f in patch_stats.changed_files if not _is_within_roots(f, assignment.allowed_roots)
    ]
    scope_ok = not out_of_scope
    if out_of_scope:
        reasons.append(
            f"Worker modified files outside assigned phase roots: {', '.join(out_of_scope)}"
        )

    active_surface = surface or default_xengine_surface()
    patch_text = patch_stats.patch.decode("utf-8", errors="replace")
    blast = analyze_changeset_blast_radius(
        active_surface,
        changed_files=patch_stats.changed_files,
        patch_text=patch_text,
        source_root=worker_dir,
    )
    if blast.pinned_violations:
        reasons.append(
            f"Blast-radius judge detected pinned file violation: {', '.join(blast.pinned_violations)}"
        )
    if blast.forbidden_root_violations:
        reasons.append(
            f"Blast-radius judge detected forbidden root violation: {', '.join(blast.forbidden_root_violations)}"
        )

    passed = scope_ok and not reasons
    verdict = JudgeVerdict(
        passed=passed,
        scope_ok=scope_ok,
        blast_radius_rung=int(blast.rung),
        touched_resources=blast.touched_resources,
        reasons=reasons,
    )

    if passed and judge_callback is not None:
        ext = judge_callback(worker_dir, assignment, patch_stats, worker_ev)
        verdict = JudgeVerdict(
            passed=verdict.passed and ext.passed,
            scope_ok=verdict.scope_ok and ext.scope_ok,
            blast_radius_rung=max(verdict.blast_radius_rung, ext.blast_radius_rung),
            touched_resources=tuple(
                dict.fromkeys([*verdict.touched_resources, *ext.touched_resources])
            ),
            reasons=[*verdict.reasons, *ext.reasons],
        )

    worker_ev.mkdir(parents=True, exist_ok=True)
    (worker_ev / "judge-report.json").write_text(
        verdict.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return verdict


def _run_single_worker(
    assignment: WorkerAssignment,
    *,
    base_candidate_dir: Path,
    base_prompt: str,
    phase_map: StepPhaseMap,
    active_task: XEngineRSITask,
    workspace: Any,
    proposer_factory: ProposerFactory,
    local_gate_fn: LocalGateCallback,
    workers_root_ev: Path,
    surface: TargetSurface | None = None,
    judge_callback: JudgeCallback | None = None,
    max_fix_attempts: int = 1,
    session_records: list[tuple[Any, Path, str, str, str]] | None = None,
) -> WorkerOutcome:
    worker_ev = workers_root_ev / assignment.worker_id
    worker_ev.mkdir(parents=True, exist_ok=True)
    hw = active_task.resolved_hardware_profile()
    worker_task = active_task.model_copy(
        update={
            "allowed_roots": assignment.allowed_roots,
            "max_changed_lines": assignment.max_changed_lines,
        }
    )
    worker_prompt = build_worker_prompt(base_prompt, assignment, phase_map)
    (worker_ev / "worker-prompt.txt").write_text(worker_prompt, encoding="utf-8")

    def _capture_in_sandbox(sandbox_dir: Path) -> PatchStats:
        if hasattr(workspace, "capture_patch_stats"):
            try:
                return workspace.capture_patch_stats(
                    sandbox_dir,
                    allowed_roots=assignment.allowed_roots,
                    max_changed_lines=assignment.max_changed_lines,
                    kernel_backend_dir=hw.kernel_backend_dir,
                )
            except TypeError:
                return workspace.capture_patch_stats(sandbox_dir)
        raw_patch = workspace.capture_patch(sandbox_dir)
        return PatchStats(
            patch=raw_patch,
            changed_lines=len(raw_patch.splitlines()),
            changed_files=assignment.allowed_roots[:1],
            plane=classify_plane(assignment.allowed_roots[:1], kernel_backend_dir=hw.kernel_backend_dir),
        )

    proposer = proposer_factory(worker_task)
    stage = "propose"
    fix_attempts = 0
    proposer_out = ""
    patch_stats: PatchStats | None = None

    try:
        with workspace.isolated_proposer_sandbox(base_candidate_dir) as sandbox_dir:
            try:
                try:
                    proposer_out = proposer.propose(sandbox_dir, worker_prompt, worker_ev)
                except Exception as prop_err:
                    if session_records is not None:
                        session_records.append((proposer, worker_ev, "worker", "failed", str(prop_err)))
                    raise
                if session_records is not None:
                    session_records.append((proposer, worker_ev, "worker", "succeeded", ""))
                patch_stats = _capture_in_sandbox(sandbox_dir)
                (worker_ev / "worker.patch").write_bytes(patch_stats.patch)
                stage = "local_gate"
                local_gate_fn(sandbox_dir, patch_stats, worker_task, worker_ev)
            except Exception as gate_err:
                if max_fix_attempts <= 0 or not _is_fixer_recoverable(gate_err):
                    raise
                # Run lightweight fresh-context Fixer inside a clean sandbox (seeded with prior
                # patch if propose succeeded, or clean baseline if propose/SEARCH-REPLACE failed).
                last_err: Exception = gate_err
                repaired = False
                for attempt in range(1, max_fix_attempts + 1):
                    fix_attempts = attempt
                    fixer_ev = worker_ev / f"fixer-{attempt:02d}"
                    fixer_ev.mkdir(parents=True, exist_ok=True)
                    prior_patch = patch_stats.patch if patch_stats is not None else b""
                    fixer_prompt = build_fixer_prompt(
                        assignment,
                        prior_patch,
                        stage,
                        str(last_err),
                    )
                    (fixer_ev / "fixer-prompt.txt").write_text(fixer_prompt, encoding="utf-8")
                    fixer_proposer = proposer_factory(worker_task)
                    with workspace.isolated_proposer_sandbox(base_candidate_dir) as fix_sandbox:
                        if prior_patch:
                            workspace.apply_patch(fix_sandbox, prior_patch)
                        try:
                            stage = "propose" if not prior_patch else "local_gate"
                            try:
                                fixer_out = fixer_proposer.propose(fix_sandbox, fixer_prompt, fixer_ev)
                            except Exception as fix_prop_err:
                                if session_records is not None:
                                    session_records.append(
                                        (fixer_proposer, fixer_ev, "fixer", "failed", str(fix_prop_err))
                                    )
                                raise
                            if session_records is not None:
                                session_records.append((fixer_proposer, fixer_ev, "fixer", "succeeded", ""))
                            fixed_stats = _capture_in_sandbox(fix_sandbox)
                            (fixer_ev / "fixed.patch").write_bytes(fixed_stats.patch)
                            stage = "local_gate"
                            local_gate_fn(fix_sandbox, fixed_stats, worker_task, fixer_ev)
                        except Exception as fix_err:
                            last_err = fix_err
                            if not _is_fixer_recoverable(fix_err):
                                raise
                            continue
                        # Repaired patch passed local gates; run fresh boundary judge on fix_sandbox.
                        stage = "judge"
                        verdict = run_fresh_boundary_judge(
                            fix_sandbox,
                            assignment,
                            fixed_stats,
                            worker_ev,
                            surface=surface,
                            judge_callback=judge_callback,
                        )
                        if not verdict.passed:
                            raise RuntimeError("; ".join(verdict.reasons)) from None
                        patch_stats = fixed_stats
                        proposer_out = fixer_out or proposer_out
                        (worker_ev / "worker.patch").write_bytes(patch_stats.patch)
                        repaired = True
                        break
                if not repaired:
                    raise last_err from None
            else:
                stage = "judge"
                verdict = run_fresh_boundary_judge(
                    sandbox_dir,
                    assignment,
                    patch_stats,
                    worker_ev,
                    surface=surface,
                    judge_callback=judge_callback,
                )
                if not verdict.passed:
                    raise RuntimeError("; ".join(verdict.reasons))

        assert patch_stats is not None
        meta = parse_proposal_metadata(
            proposer_out,
            changed_files=patch_stats.changed_files,
            changed_lines=patch_stats.changed_lines,
        )
        outcome = WorkerOutcome(
            worker_id=assignment.worker_id,
            phase_id=assignment.phase_id,
            cost_share=assignment.cost_share,
            niche_key=assignment.niche_key,
            passed=True,
            fix_attempts_used=fix_attempts,
            changed_lines=patch_stats.changed_lines,
            changed_files=patch_stats.changed_files,
            hypothesis=meta.hypothesis,
            patch_summary=meta.patch_summary,
            judge=verdict,
            evidence_dir=str(worker_ev),
            patch_bytes=patch_stats.patch,
            patch_stats=patch_stats,
        )
    except Exception as exc:
        outcome = WorkerOutcome(
            worker_id=assignment.worker_id,
            phase_id=assignment.phase_id,
            cost_share=assignment.cost_share,
            niche_key=assignment.niche_key,
            passed=False,
            fix_attempts_used=fix_attempts,
            changed_lines=patch_stats.changed_lines if patch_stats is not None else 0,
            changed_files=patch_stats.changed_files if patch_stats is not None else (),
            failure_stage=stage,
            failure_reason=str(exc),
            evidence_dir=str(worker_ev),
            patch_bytes=patch_stats.patch if patch_stats is not None else b"",
            patch_stats=patch_stats,
        )

    (worker_ev / "worker-outcome.json").write_text(
        outcome.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return outcome


def run_divide_and_conquer_round(
    *,
    base_candidate_dir: Path,
    base_prompt: str,
    phase_map: StepPhaseMap,
    active_task: XEngineRSITask,
    workspace: Any,
    proposer_factory: ProposerFactory,
    local_gate_fn: LocalGateCallback,
    evidence_dir: Path,
    blocked_niches: dict[str, list[str]] | None = None,
    surface: TargetSurface | None = None,
    judge_callback: JudgeCallback | None = None,
    event_recorder: EventRecorder | None = None,
    session_recorder: Callable[[Any, Path, str, str, str], None] | None = None,
) -> DivideConquerResult:
    """Execute one Phase-Map Divide-and-Conquer pre-tournament and orthogonal composition."""
    plan = build_divide_conquer_plan(
        phase_map,
        fanout=active_task.fanout,
        allowed_roots=active_task.allowed_roots,
        max_changed_lines=active_task.max_changed_lines,
        blocked_niches=blocked_niches,
        min_cost_share=active_task.fanout_min_phase_share,
        base_dir=base_candidate_dir,
    )
    (evidence_dir / "divide-conquer-plan.json").write_text(
        plan.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if not plan.assignments:
        raise RuntimeError(
            "Divide-and-Conquer could not assign any orthogonal Amdahl-eligible phase "
            f"(source={phase_map.source}, skipped={plan.skipped_phases})"
        )

    workers_root_ev = evidence_dir / "workers"
    workers_root_ev.mkdir(parents=True, exist_ok=True)
    active_surface = surface or default_xengine_surface()

    outcomes_by_id: dict[str, WorkerOutcome] = {}
    records_by_id: dict[str, list[tuple[Any, Path, str, str, str]]] = {
        a.worker_id: [] for a in plan.assignments
    }
    if len(plan.assignments) == 1:
        only = plan.assignments[0]
        outcomes_by_id[only.worker_id] = _run_single_worker(
            only,
            base_candidate_dir=base_candidate_dir,
            base_prompt=base_prompt,
            phase_map=phase_map,
            active_task=active_task,
            workspace=workspace,
            proposer_factory=proposer_factory,
            local_gate_fn=local_gate_fn,
            workers_root_ev=workers_root_ev,
            surface=active_surface,
            judge_callback=judge_callback,
            max_fix_attempts=active_task.fanout_max_fix_attempts,
            session_records=records_by_id[only.worker_id],
        )
    else:
        with ThreadPoolExecutor(max_workers=len(plan.assignments)) as pool:
            future_map = {
                pool.submit(
                    _run_single_worker,
                    assignment,
                    base_candidate_dir=base_candidate_dir,
                    base_prompt=base_prompt,
                    phase_map=phase_map,
                    active_task=active_task,
                    workspace=workspace,
                    proposer_factory=proposer_factory,
                    local_gate_fn=local_gate_fn,
                    workers_root_ev=workers_root_ev,
                    surface=active_surface,
                    judge_callback=judge_callback,
                    max_fix_attempts=active_task.fanout_max_fix_attempts,
                    session_records=records_by_id[assignment.worker_id],
                ): assignment
                for assignment in plan.assignments
            }
            for fut in as_completed(future_map):
                assignment = future_map[fut]
                outcomes_by_id[assignment.worker_id] = fut.result()

    if session_recorder is not None:
        for assignment in plan.assignments:
            for prop_obj, ev_dir, role, outcome_lbl, err_txt in records_by_id[assignment.worker_id]:
                session_recorder(prop_obj, ev_dir, role, outcome_lbl, err_txt)

    ordered_outcomes = tuple(outcomes_by_id[a.worker_id] for a in plan.assignments)
    if event_recorder is not None:
        for out in ordered_outcomes:
            ev_kind = (
                "fanout_worker_fixed"
                if out.passed and out.fix_attempts_used > 0
                else ("fanout_worker_passed" if out.passed else "fanout_worker_rejected")
            )
            detail = (
                f"{out.worker_id} ({out.phase_id}, share={out.cost_share:.1%}, loc={out.changed_lines})"
                if out.passed
                else f"{out.worker_id} ({out.failure_stage}): {out.failure_reason[:200]}"
            )
            event_recorder(ev_kind, "passed" if out.passed else "rejected", detail)

    passing = [o for o in ordered_outcomes if o.passed and o.patch_stats is not None]
    if not passing:
        summary = "; ".join(
            f"{o.worker_id}[{o.failure_stage}]: {o.failure_reason}" for o in ordered_outcomes
        )
        fail_payload = {
            "plan": plan.model_dump(mode="json"),
            "workers": [o.model_dump(mode="json") for o in ordered_outcomes],
            "selected_worker_ids": [],
            "composed": False,
            "error": summary,
        }
        (evidence_dir / "divide-conquer-results.json").write_text(
            json.dumps(fail_payload, indent=2),
            encoding="utf-8",
        )
        raise RuntimeError(f"All {len(ordered_outcomes)} divide-and-conquer workers failed: {summary}")

    patch_items = [
        PatchCandidateItem(
            item_id=o.worker_id,
            changed_files=o.changed_files,
            changed_lines=o.changed_lines,
            patch_bytes=o.patch_bytes,
            priority_score=o.cost_share - (o.changed_lines * 1e-6),
        )
        for o in passing
    ]
    selected_items, comp_skipped = select_orthogonal_patch_subset(
        patch_items,
        max_changed_lines=active_task.max_changed_lines,
        surface=active_surface,
        enforce_resource_closure=True,
    )
    if not selected_items:
        # At least one passing worker exists; pick the highest-priority single worker.
        top = max(passing, key=lambda o: o.cost_share)
        selected_items = [
            PatchCandidateItem(
                item_id=top.worker_id,
                changed_files=top.changed_files,
                changed_lines=top.changed_lines,
                patch_bytes=top.patch_bytes,
                priority_score=top.cost_share,
            )
        ]

    by_id = {o.worker_id: o for o in passing}
    hw = active_task.resolved_hardware_profile()
    composed = False
    final_selected_ids = tuple(item.item_id for item in selected_items)
    combined_patch: bytes
    combined_stats: PatchStats

    if len(selected_items) >= 2:
        try:
            combined_patch = compose_patch_sequence(
                base_candidate_dir,
                [(item.item_id, item.patch_bytes) for item in selected_items],
            )
            with tempfile.TemporaryDirectory(prefix="evolith-dc-verify-") as td:
                verify_tree = Path(td) / "xengine"
                shutil.copytree(
                    base_candidate_dir,
                    verify_tree,
                    symlinks=True,
                    ignore=shutil.ignore_patterns(
                        "target", "__pycache__", ".pytest_cache", ".ruff_cache"
                    ),
                )
                workspace.apply_patch(verify_tree, combined_patch)
                if hasattr(workspace, "capture_patch_stats"):
                    try:
                        combined_stats = workspace.capture_patch_stats(
                            verify_tree,
                            allowed_roots=active_task.allowed_roots,
                            max_changed_lines=active_task.max_changed_lines,
                            kernel_backend_dir=hw.kernel_backend_dir,
                        )
                    except TypeError:
                        combined_stats = workspace.capture_patch_stats(verify_tree)
                else:
                    merged_files = tuple(
                        sorted({f for item in selected_items for f in item.changed_files})
                    )
                    combined_stats = PatchStats(
                        patch=combined_patch,
                        changed_lines=sum(item.changed_lines for item in selected_items),
                        changed_files=merged_files,
                        plane=classify_plane(
                            merged_files, kernel_backend_dir=hw.kernel_backend_dir
                        ),
                    )
                comb_ev = evidence_dir / "combiner-validation"
                comb_ev.mkdir(parents=True, exist_ok=True)
                local_gate_fn(verify_tree, combined_stats, active_task, comb_ev)
            composed = True
        except Exception as comp_err:
            comp_skipped["combined_validation"] = (
                f"N-way composition rejected ({comp_err}); falling back to best single phase"
            )
            if event_recorder is not None:
                event_recorder("fanout_compose_fallback", "fallback", str(comp_err)[:240])
            best = by_id[selected_items[0].item_id]
            assert best.patch_stats is not None
            final_selected_ids = (best.worker_id,)
            combined_patch = best.patch_bytes
            combined_stats = best.patch_stats
    else:
        best = by_id[selected_items[0].item_id]
        assert best.patch_stats is not None
        final_selected_ids = (best.worker_id,)
        combined_patch = best.patch_bytes
        combined_stats = best.patch_stats

    chosen_workers = [by_id[wid] for wid in final_selected_ids]
    if composed:
        phases_tag = "+".join(w.phase_id for w in chosen_workers)
        combined_meta = ProposalMetadata(
            hypothesis=" + ".join(
                f"[{w.phase_id}] {w.hypothesis}" for w in chosen_workers
            )[:400],
            niche_key=f"(plane={combined_stats.plane.value},focus=dc_{phases_tag})",
            patch_summary=" + ".join(
                f"{w.phase_id}: {w.patch_summary}" for w in chosen_workers
            )[:320],
        )
        origin = "divide_conquer_composed"
    else:
        w = chosen_workers[0]
        combined_meta = ProposalMetadata(
            hypothesis=w.hypothesis,
            niche_key=w.niche_key,
            patch_summary=w.patch_summary,
        )
        origin = "divide_conquer_single"

    ablation_plan_path: str | None = None
    if composed and len(chosen_workers) >= 2:
        ablation_dir = evidence_dir / "ablation"
        try:
            build_four_arm_ablation_plan(
                base_candidate_dir,
                left_id=chosen_workers[0].worker_id,
                left_patch=chosen_workers[0].patch_bytes,
                left_files=chosen_workers[0].changed_files,
                right_id=chosen_workers[1].worker_id,
                right_patch=chosen_workers[1].patch_bytes,
                right_files=chosen_workers[1].changed_files,
                output_dir=ablation_dir,
                surface=active_surface,
                enforce_resource_closure=True,
            )
            ablation_plan_path = str(ablation_dir / "four-arm-ablation-plan.json")
        except Exception:
            ablation_plan_path = None

    if event_recorder is not None:
        event_recorder(
            "fanout_composed" if composed else "fanout_single_selected",
            "selected",
            f"origin={origin}, workers={','.join(final_selected_ids)}, loc={combined_stats.changed_lines}",
        )

    result = DivideConquerResult(
        plan=plan,
        workers=ordered_outcomes,
        selected_worker_ids=final_selected_ids,
        composition_skipped=comp_skipped,
        composed=composed,
        origin=origin,
        combined_metadata=combined_meta,
        ablation_plan_path=ablation_plan_path,
        combined_patch=combined_patch,
        combined_stats=combined_stats,
    )
    (evidence_dir / "divide-conquer-results.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return result

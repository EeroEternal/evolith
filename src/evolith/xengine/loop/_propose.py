from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from evolith.core.envelope import (
    EnvelopeGap,
    EnvelopeGapCategory,
)
from evolith.core.knowledge import (
    FactLedger,
)
from evolith.core.orchestration import compute_candidate_roi_score
from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger
from evolith.core.source_graph import analyze_dual_version_impact
from evolith.core.stagnation_doctor import StagnationDoctor
from evolith.hardware import resolve_skill_pack
from evolith.model_families import get_model_family
from evolith.models import EvolutionPlane
from evolith.xengine.campaigns import (
    CampaignSpec,
    extract_workload_observations,
    find_campaign_for_niche,
    resolve_campaign,
    select_campaign,
    summarize_archive_outcomes,
)
from evolith.xengine.composer import execute_stage1_scout_probe
from evolith.xengine.divide_conquer import (
    run_divide_and_conquer_round,
)
from evolith.xengine.evalith_bridge import render_evalith_feedback_section
from evolith.xengine.evokernels import backend_from_engine_dir
from evolith.xengine.frozen_run import write_frozen_run
from evolith.xengine.gates import (
    compute_three_factor_ceiling,
)
from evolith.xengine.loop._types import (
    _GenerationTracker,
    _ProposalOutcome,
)
from evolith.xengine.memory_ring import (
    build_xengine_invalidation_fingerprint,
    infer_runtime_tags_from_task,
    load_memory_ring_with_ids,
    load_session_knowledge_delta_with_ids,
)
from evolith.xengine.policy_pipeline import (
    audit_xengine_execution_path,
    rank_multi_regime_workload,
)
from evolith.xengine.production_telemetry import configured_report
from evolith.xengine.profiling import (
    StepPhaseMap,
    build_hardware_reflection_card,
)
from evolith.xengine.proposer import build_proposer, parse_proposal_metadata
from evolith.xengine.research import (
    ResearchContext,
    feedback_card,
    forecast,
)
from evolith.xengine.self_host_traffic import decide_traffic, traffic_scope_key
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
)
from evolith.xengine.task import (
    CandidateStatus,
    PatchStats,
    ProposalMetadata,
    XEngineRSITask,
)
from evolith.xengine.tree_search import (
    TreeBranchKind,
    TreeBranchPlan,
    build_surgical_repair_prompt_section,
    compute_patch_stats_from_diff,
    compute_working_tree_digest,
    select_next_tree_branch,
)

if TYPE_CHECKING:
    from evolith.xengine.loop import XEngineRSILoop


def _loop_pkg() -> Any:
    import sys

    return sys.modules["evolith.xengine.loop"]


def _record_proposer_invocation(
    self,
    proposer_obj: Any,
    evidence_dir: Path,
    *,
    task_ref: XEngineRSITask,
    candidate_id: str,
    generation: int | None,
    role: str,
    outcome: str,
    wall_s: float = 0.0,
    error: str = "",
) -> ProposerSessionAttestation:
    att = getattr(proposer_obj, "last_attestation", None)
    if not isinstance(att, ProposerSessionAttestation):
        tel_file = evidence_dir / "proposer-telemetry.json"
        if tel_file.is_file():
            try:
                att = ProposerSessionAttestation.model_validate_json(
                    tel_file.read_text(encoding="utf-8")
                )
            except ValueError:
                att = None
    if not isinstance(att, ProposerSessionAttestation):
        api_base = getattr(proposer_obj, "api_base", "") or task_ref.proposer_api_base
        att = ProposerSessionAttestation(
            proposer_backend=task_ref.proposer_backend.strip().lower(),
            api_base=str(api_base).strip(),
            endpoint_verified=False,
            propose_wall_s=round(max(0.0, wall_s), 6),
            session_role=role,
            session_outcome=outcome,
        )
    else:
        att = att.model_copy(
            update={
                "candidate_id": candidate_id,
                "generation": generation,
                "session_role": role,
                "session_outcome": outcome,
                "propose_wall_s": (
                    att.propose_wall_s if att.propose_wall_s > 0.0 else round(max(0.0, wall_s), 6)
                ),
            }
        )
    with self._session_lock:
        self.archive.record_proposer_session(
            att,
            candidate_id=candidate_id,
            generation=generation,
            role=role,
            outcome=outcome,
            error=error,
            traffic_scope=(
                traffic_scope_key(
                    task_ref,
                    getattr(proposer_obj, "model", task_ref.proposer_model),
                    att.api_base,
                )
                if role in ("builder", "surgical_repair") and att.is_verified_self_hosted
                else ""
            ),
        )
    return att


def _make_worker_proposer(self: XEngineRSILoop, worker_task: XEngineRSITask) -> Any:
    if (
        self._active_proposer_api_base
        and worker_task.proposer_api_base != self._active_proposer_api_base
    ):
        worker_task = worker_task.model_copy(
            update={"proposer_api_base": self._active_proposer_api_base}
        )
    if self.proposer_factory is not None:
        return self.proposer_factory(worker_task)
    if not self._proposer_explicit:
        return build_proposer(worker_task)
    return self.proposer


def _prompt(
    self,
    parent_id: str | None,
    candidate_dir: Path,
    baseline_hash: str | None = None,
    blocked_niches: dict[str, list[str]] | None = None,
    active_task: XEngineRSITask | None = None,
    active_campaign: CampaignSpec | None = None,
    scout_telemetry: str | None = None,
    allow_scout_probe: bool = False,
    exclude_candidate_id: str | None = None,
    phase_map: StepPhaseMap | None = None,
    surgical_repair_section: str = "",
    advisor_section: str = "",
    upstream_sha: str = "",
    context: ResearchContext | None = None,
) -> str:
    task = active_task or self.task
    hw = task.resolved_hardware_profile()
    topo_desc = (
        f"PP={hw.pp_size}×TP={hw.tp_size}, {hw.gpu_arch.upper()}, {hw.world_size}×{hw.gpu_name}"
        if hw.pp_size > 1
        else f"TP={hw.tp_size}, {hw.gpu_arch.upper()}, {hw.world_size}×{hw.gpu_name}"
    )
    hidden_labels = {item.split(":", 1)[0] for item in task.verify_tiers.split(";") if item}
    compressed_history = (
        self.archive.compressed_lineage_memory(
            for_proposer=True,
            limit=8,
            hidden_tier_labels=hidden_labels,
            exclude_candidate_id=exclude_candidate_id,
        )
        if task.enable_lineage_memory
        else "(Lineage memory disabled for ablation arm)"
    )
    allowed_list = "\n".join(f"  - {root}" for root in task.allowed_roots)
    reflection_card = build_hardware_reflection_card(
        candidate_dir,
        self._find_cached_baseline_screen(baseline_hash),
        blocked_niches=(blocked_niches if task.enable_lineage_memory else None),
        candidate_screen_metrics=(
            self._find_latest_candidate_screen(parent_id) if task.enable_lineage_memory else None
        ),
        hardware_profile=hw,
        model_type=task.model_type,
        precision_track=task.precision_track,
        phase_map=phase_map,
        cta_critical_path=context.cta if context else None,
        baseline_cache_dir=task.baseline_cache_dir,
    )
    campaign_section = f"\n{active_campaign.blueprint}\n" if active_campaign is not None else ""
    active_fp = build_xengine_invalidation_fingerprint(
        candidate_dir,
        gpu_arch=hw.gpu_arch,
        interconnect=hw.interconnect,
        topology_key=hw.canonical_topology_key(),
        watched_files=(hw.overlay_script, f"{hw.kernel_backend_dir}/shm_allreduce.py"),
        runtime_tags=infer_runtime_tags_from_task(task.image, gpu_arch=hw.gpu_arch),
    )
    try:
        mf_prims = get_model_family(task.model_type).primitive_ids
    except KeyError:
        mf_prims = ()
    if task.enable_knowledge_packs:
        memory_ring, injected_ring_ids = load_memory_ring_with_ids(
            task.project_root,
            allowed_roots=task.allowed_roots,
            hardware_arch=hw.gpu_arch,
            knowledge_dir=task.knowledge_dir if task.enable_second_order_distillation else None,
            active_fingerprint=active_fp,
            model_family=task.model_type,
            model=task.model_id,
            primitive_ids=mf_prims,
        )
    else:
        memory_ring, injected_ring_ids = "", ()
    memory_section = f"\n{memory_ring}\n" if memory_ring else ""
    delta_text, injected_delta_ids = (
        load_session_knowledge_delta_with_ids(
            task.knowledge_dir,
            allowed_roots=task.allowed_roots,
            active_fingerprint=active_fp,
            model_family=task.model_type,
            primitive_ids=mf_prims,
        )
        if task.enable_second_order_distillation
        else ("", ())
    )
    all_injected_fact_ids = tuple(dict.fromkeys((*injected_ring_ids, *injected_delta_ids)))
    self._last_injected_fact_ids = all_injected_fact_ids
    if all_injected_fact_ids:
        self.archive.record_fact_injections(all_injected_fact_ids)
    delta_section = f"\n{delta_text}\n" if delta_text else ""
    scout_section = ""
    if scout_telemetry is not None:
        scout_section = (
            "\nMeasured Stage-1 8-GPU Scout Probe Telemetry (use these real measurements to write your final patch):\n"
            f"{scout_telemetry}\n"
        )
    elif allow_scout_probe and task.enable_scout_probe and not task.propose_only:
        scout_section = (
            "\nOptional Stage-1 Scout Probe Protocol:\n"
            "- Before editing source files, you MAY emit a read-only GPU microbenchmark script wrapped in "
            "`EVOLITH_SCOUT_PROBE_BEGIN` ... `EVOLITH_SCOUT_PROBE_END` (accepting `--output <path>` and writing JSON) "
            "with zero file modifications; Evolith will run it on the isolated GPU container (~35s) and return the "
            "measured JSON for Stage-2 patch synthesis.\n"
        )
    niche_example = (
        active_campaign.primary_niche_key
        if active_campaign is not None
        else "(plane=<l1_kernel|l2_scheduler>,focus=<short_tag>)"
    )
    kernel_guidance = ""
    if task.evokernels_repo is not None:
        ek_spec = backend_from_engine_dir(hw.kernel_backend_dir)
        kernel_guidance = (
            f"The {ek_spec.backend.upper()} tree is the EvoKernels projection. "
            "For measured kernel bottlenecks, edit existing operator sources or add "
            f"self-contained operator files under {ek_spec.engine_prefix} "
            "(backend root, primitives/, or csrc/) using engine identifiers. "
            "Keep engine-dependent changes explicit.\n"
        )
    if task.enable_lineage_memory and context is not None:
        history = self.archive.research_history(context.scope)
        research = feedback_card(history, task, phase_map, context.diagnostics)
    else:
        research = ""
    evalith_feedback = (
        render_evalith_feedback_section(
            self.archive, upstream_sha=upstream_sha, parent_id=parent_id
        )
        if task.enable_lineage_memory
        else ""
    )
    scoped_experience = (
        self._scoped_ledger(task).render_prompt_context(self._experience_scope(task), limit=8)
        if task.enable_lineage_memory
        else ""
    )
    evalith_section = f"\n{evalith_feedback}\n" if evalith_feedback else ""
    scoped_section = f"\n{scoped_experience}\n" if scoped_experience else ""
    return f"""Parent: {parent_id or "frozen-xengine-baseline"}
Improve {task.model_id} ({topo_desc}) serving throughput without weakening correctness or latency.

{kernel_guidance}Strict Modification Contract:
- Edit ONLY these allowlisted xengine source paths:
{allowed_list}
- Maximum changed lines (added + deleted): {task.max_changed_lines} LOC.
- Occam's Razor Complexity Gate: patches exceeding {task.complexity_free_lines} LOC incur a net-gain penalty of {task.complexity_penalty_weight:.4f} per extra line; keep mutations surgical and high-leverage.
- Attack the Premise (2-Strike Circuit Breaker): any explicit `niche_key` rejected {task.premise_strike_limit} consecutive times under the same parent is mechanically blocked; choose an unblocked bottleneck/niche.
- Red-Team Boundary Safety: never introduce auxiliary CUDA streams without Event/wait_stream sync, transient pageable tensors with `non_blocking=True`, unguarded `@triton.autotune`, or unchecked Rust indexing.
- Target acceptance bar: >= {task.min_geomean_gain:.1%} geomean output throughput gain, <= {task.max_tier_throughput_regression:.1%} per-tier throughput regression, <= {task.max_tpot_regression:.1%} latency regression, 0 Triton recompilations, 100% prime_squares_table exact greedy parity across single/batched/chunked modes.
- Do not modify benchmark semantics, dependency manifests, model files, or verifier rules.
- Do not access remote hosts, credentials, other workspaces, or hidden verification cases.
- Run relevant local checks. The public screen tiers are {task.screen_tiers}.
{scout_section}{campaign_section}{surgical_repair_section}{advisor_section}
{reflection_card}
{research}
{memory_section}{delta_section}{evalith_section}{scoped_section}
AIDE^2 Compressed Lineage Memory (Previous Candidates — Do NOT Repeat Rejected Hypotheses):
{compressed_history}

Forecast public screen geomean output TPS gain as a fraction (0.03 means +3%).
Use null for unknowns. Only predict local microseconds for a measured CTA segment.
At the end of your final response, include one single-line structured summary:
EVOLITH_PROPOSAL_JSON: {{"hypothesis": "<why this bottleneck & mechanism yields >={task.min_geomean_gain:.1%} gain>", "niche_key": "{niche_example}", "patch_summary": "<concise summary of code change>", "expected_screen_gain": null, "target_segment": "", "expected_cut_us": null, "theoretical_floor_us": null}}
"""


def _experience_scope(self: XEngineRSILoop, eff_task: XEngineRSITask) -> ExperienceScopeKey:
    hw = eff_task.resolved_hardware_profile()
    return ExperienceScopeKey(
        engine="xengine",
        model=eff_task.model_id,
        hardware=hw.gpu_arch,
        tp_size=max(1, int(hw.world_size)),
    )


def _scoped_ledger(self: XEngineRSILoop, eff_task: XEngineRSITask) -> ScopedExperienceLedger:
    return ScopedExperienceLedger(eff_task.state_dir / "scoped_experience_ledger.jsonl")


def _record_scoped_experience(
    self,
    eff_task: XEngineRSITask,
    *,
    candidate_id: str,
    outcome: Literal["accepted", "rejected", "repaired", "inconclusive"],
    summary: str,
    failure_category: str = "",
    changed_files: tuple[str, ...] = (),
    metric_delta_pct: float | None = None,
) -> None:
    if not eff_task.enable_lineage_memory:
        return
    clean_summary = summary.strip() or f"{candidate_id} {outcome}"
    self._scoped_ledger(eff_task).record(
        self._experience_scope(eff_task),
        candidate_id=candidate_id,
        outcome=outcome,
        summary=clean_summary,
        failure_category=failure_category,
        symbols_or_files=changed_files,
        metric_delta_pct=metric_delta_pct,
    )


def _write_failure(self: XEngineRSILoop, evidence_dir: Path, error: Exception) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "failure.json").write_text(
        json.dumps({"type": type(error).__name__, "error": str(error)}, indent=2),
        encoding="utf-8",
    )


def _propose_and_capture(
    self,
    candidate_dir: Path,
    prompt: str,
    evidence_dir: Path,
    active_task: XEngineRSITask | None = None,
    seed_patch: bytes | None = None,
    *,
    candidate_id: str = "",
    generation: int | None = None,
    upstream_sha: str = "",
    role: str | None = None,
) -> tuple[str, PatchStats]:
    task_override = active_task or self.task
    if (
        self._active_proposer_api_base
        and task_override.proposer_api_base != self._active_proposer_api_base
    ):
        task_override = task_override.model_copy(
            update={"proposer_api_base": self._active_proposer_api_base}
        )
    has_prop_task = hasattr(self.proposer, "task")
    prev_prop_task = getattr(self.proposer, "task", None) if has_prop_task else None
    if has_prop_task:
        self.proposer.task = task_override
    if hasattr(self.proposer, "api_base") and self._active_proposer_api_base:
        self.proposer.api_base = self._active_proposer_api_base.rstrip("/")
    self._last_proposer_attestation = None
    eff_role = role or ("surgical_repair" if seed_patch is not None else "builder")
    t0 = time.monotonic()
    propose_err = ""
    propose_called = False
    propose_succeeded = False
    try:
        use_history = (
            generation is not None
            and task_override.enable_lineage_memory
            and eff_role in ("builder", "surgical_repair")
        )
        production = (
            configured_report(task_override.model_id, upstream_sha) if use_history else None
        )
        if production is not None:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            with (evidence_dir / "production-telemetry.json").open("x", encoding="utf-8") as out:
                out.write(production.model_dump_json(indent=2) + "\n")
            prompt = production.guidance() + prompt
        if (
            use_history
            and generation is not None
            and task_override.proposer_backend.strip().lower() in ("xengine", "nebula", "openai")
        ):
            key = traffic_scope_key(
                task_override,
                getattr(self.proposer, "model", task_override.proposer_model),
                getattr(self.proposer, "api_base", None) or task_override.proposer_api_base,
            )
            decision = decide_traffic(self.archive.traffic_history(key, generation), generation)
            evidence_dir.mkdir(parents=True, exist_ok=True)
            with (evidence_dir / "self-host-traffic.json").open("x", encoding="utf-8") as out:
                out.write(decision.model_dump_json(indent=2) + "\n")
            if production is None or production.status != "profile":
                prompt = decision.guidance() + prompt
        if (
            hasattr(self.workspace, "isolated_proposer_sandbox")
            and hasattr(self.workspace, "capture_patch_stats")
            and hasattr(self.workspace, "apply_patch")
        ):
            prev_ws_task = getattr(self.workspace, "task", None)
            if prev_ws_task is not None:
                self.workspace.task = task_override
            try:
                with self.workspace.isolated_proposer_sandbox(candidate_dir) as sandbox_dir:
                    pre_digest = ""
                    if seed_patch is not None:
                        self.workspace.apply_patch(sandbox_dir, seed_patch)
                        pre_digest = compute_working_tree_digest(
                            sandbox_dir, allowed_roots=task_override.allowed_roots
                        )
                    propose_called = True
                    proposer_out = self.proposer.propose(sandbox_dir, prompt, evidence_dir)
                    propose_succeeded = True
                    if seed_patch is not None:
                        post_digest = compute_working_tree_digest(
                            sandbox_dir, allowed_roots=task_override.allowed_roots
                        )
                        if post_digest == pre_digest:
                            raise ValueError(
                                "[Evolith-Tree-01] Surgical repair proposer produced zero changes over pre-seeded repair target "
                                "| Re-evaluating an identical rejected diff wastes GPU hours "
                                "| Fix: modify at least one allowlisted file in the pre-populated sandbox to resolve the failure boundary."
                            )
                    patch_stats = self.workspace.capture_patch_stats(sandbox_dir)
                self.workspace.apply_patch(candidate_dir, patch_stats.patch)
                return proposer_out, patch_stats
            finally:
                if prev_ws_task is not None:
                    self.workspace.task = prev_ws_task

        if seed_patch is not None and hasattr(self.workspace, "apply_patch"):
            self.workspace.apply_patch(candidate_dir, seed_patch)
        propose_called = True
        proposer_out = self.proposer.propose(candidate_dir, prompt, evidence_dir)
        propose_succeeded = True
        raw_patch = self.workspace.capture_patch(candidate_dir)
        return proposer_out, PatchStats(
            patch=raw_patch,
            changed_lines=len(raw_patch.splitlines()),
        )
    except Exception as exc:
        propose_err = str(exc)
        raise
    finally:
        wall_s = max(0.0, time.monotonic() - t0)
        if propose_called:
            self._last_proposer_attestation = self._record_proposer_invocation(
                self.proposer,
                evidence_dir,
                task_ref=task_override,
                candidate_id=candidate_id,
                generation=generation,
                role=eff_role,
                outcome="succeeded" if propose_succeeded else "failed",
                wall_s=wall_s,
                error="" if propose_succeeded else propose_err,
            )
        if has_prop_task:
            self.proposer.task = prev_prop_task


def _observe_workload_signals(
    self,
    *,
    candidate_dir: Path,
    evidence_dir: Path,
    blocked: dict[str, list[str]],
) -> list[Any]:
    cached_screen_files = (
        sorted(
            self.task.baseline_cache_dir.glob("*-screen-metrics.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if self.task.baseline_cache_dir.is_dir()
        else []
    )
    latest_baseline_screen = cached_screen_files[0] if cached_screen_files else None
    workload_obs = extract_workload_observations(
        candidate_dir=candidate_dir,
        baseline_screen_metrics=latest_baseline_screen,
    )
    regime_audit_meta: dict[str, object] = {}
    if self.task.baseline_cache_dir.is_dir():
        audit_files = sorted(
            self.task.baseline_cache_dir.glob("*exec-audit*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if audit_files:
            try:
                raw_audit = json.loads(audit_files[0].read_text(encoding="utf-8"))
                if isinstance(raw_audit, dict):
                    audit_summary, audit_obs = audit_xengine_execution_path(raw_audit)
                    workload_obs = [*audit_obs, *workload_obs]
                    regime_audit_meta["exec_audit"] = audit_summary.model_dump(mode="json")
            except Exception:
                pass
        regime_file = self.task.baseline_cache_dir / "multi-regime-profile.json"
        if regime_file.is_file():
            try:
                from evolith.core.regime import RegimeOperatorShare, WorkloadRegime

                raw_reg = json.loads(regime_file.read_text(encoding="utf-8"))
                if isinstance(raw_reg, dict):
                    regimes = [WorkloadRegime.model_validate(r) for r in raw_reg.get("regimes", ())]
                    entries = [
                        RegimeOperatorShare.model_validate(e) for e in raw_reg.get("entries", ())
                    ]
                    if regimes and entries:
                        mr_summary, mr_obs = rank_multi_regime_workload(
                            regimes,
                            entries,
                            blocked_niches=set(blocked.keys()),
                        )
                        workload_obs = [*mr_obs, *workload_obs]
                        regime_audit_meta["multi_regime"] = mr_summary.model_dump(mode="json")
            except Exception:
                pass
    if regime_audit_meta:
        (evidence_dir / "regime-audit-selection.json").write_text(
            json.dumps(regime_audit_meta, indent=2) + "\n",
            encoding="utf-8",
        )
    return workload_obs


def _select_branch_and_campaign(
    self,
    *,
    candidate_id: str,
    parent_id: str | None,
    upstream_sha: str,
    candidate_dir: Path,
    evidence_dir: Path,
    blocked: dict[str, list[str]],
    workload_obs: list[Any],
) -> tuple[TreeBranchPlan, CampaignSpec | None, Any, CandidateStatus | None, bool]:
    archive_outcomes = summarize_archive_outcomes(self.archive.list_candidates())
    falsified_niches: set[str] = set()
    if self.task.enable_second_order_distillation:
        k_ledger = FactLedger(self.task.knowledge_dir)
        for f_item in (
            *k_ledger.load_frozen_snapshot().facts,
            *k_ledger.load_session_deltas(),
        ):
            if f_item.subject_key.startswith("low_roi_niche."):
                falsified_niches.add(f_item.subject_key[len("low_roi_niche.") :])

    campaign_mode = self.task.campaign.strip().lower()
    explicit_campaign = (
        resolve_campaign(self.task.campaign) if campaign_mode not in ("", "none", "auto") else None
    )
    tree_search_enabled = (
        self.task.enable_tree_search
        and not self.task.propose_only
        and hasattr(self.workspace, "isolated_proposer_sandbox")
        and hasattr(self.workspace, "apply_patch")
        and hasattr(self.workspace, "capture_patch_stats")
    )
    if tree_search_enabled:
        tree_plan = select_next_tree_branch(
            self.archive,
            candidate_dir,
            upstream_sha=upstream_sha,
            parent_id=parent_id,
            blocked_niches=set(blocked.keys()),
            max_changed_lines=(
                explicit_campaign.max_changed_lines
                if explicit_campaign is not None
                else self.task.max_changed_lines
            ),
            max_repairs_per_candidate=self.task.max_repairs_per_candidate,
            compose_max_gain=max(0.0151, self.task.min_geomean_gain - 0.0001),
            allowed_roots_filter=(
                explicit_campaign.allowed_roots
                if explicit_campaign is not None
                else self.task.allowed_roots
            ),
            exclude_candidate_id=candidate_id,
        )
        (evidence_dir / "tree-branch.json").write_text(
            json.dumps(tree_plan.to_evidence_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        if tree_plan.kind == TreeBranchKind.AUTO_COMPOSE:
            assert tree_plan.compose_target is not None
            self.archive.set_tree_lineage(
                candidate_id,
                origin=TreeBranchKind.AUTO_COMPOSE.value,
                composition_key=tree_plan.compose_target.composition_key,
                upstream_sha=upstream_sha,
            )
        elif tree_plan.kind == TreeBranchKind.SURGICAL_REPAIR:
            assert tree_plan.repair_target is not None
            self.archive.set_tree_lineage(
                candidate_id,
                origin=TreeBranchKind.SURGICAL_REPAIR.value,
                repair_of=tree_plan.repair_target.candidate_id,
                upstream_sha=upstream_sha,
            )
    else:
        tree_plan = TreeBranchPlan(
            kind=TreeBranchKind.EXPLORE,
            rationale="tree search inactive",
        )

    campaign_decision = None
    if tree_plan.kind == TreeBranchKind.AUTO_COMPOSE:
        active_campaign = explicit_campaign
    elif tree_plan.kind == TreeBranchKind.SURGICAL_REPAIR:
        assert tree_plan.repair_target is not None
        if explicit_campaign is not None:
            active_campaign = explicit_campaign
        elif campaign_mode == "auto":
            matched_camp = find_campaign_for_niche(tree_plan.repair_target.niche_key)
            if (
                matched_camp is not None
                and tree_plan.repair_target.changed_lines <= matched_camp.max_changed_lines
            ):
                active_campaign = matched_camp
            else:
                active_campaign = None
        else:
            active_campaign = None
    else:
        campaign_decision = select_campaign(
            self.task.campaign,
            blocked,
            observations=workload_obs,
            archive_outcomes=archive_outcomes,
            falsified_niches=falsified_niches,
        )
        active_campaign = campaign_decision.selected
        if campaign_decision.capability_gap is not None:
            gap_dict = campaign_decision.capability_gap
            self.archive.record_envelope_gap(
                EnvelopeGap(
                    candidate_id=candidate_id,
                    target_engine="xengine",
                    plane=EvolutionPlane.L1_KERNEL,
                    category=EnvelopeGapCategory.UNSUPPORTED_BOTTLENECK_OP,
                    blocked_by_boundary=str(gap_dict.get("bottleneck_key") or "unknown"),
                    attempted_optimization=str(
                        gap_dict.get("reason") or campaign_decision.rationale
                    ),
                    observed_bottleneck_share=float(
                        str(gap_dict.get("measured_cost_share") or 0.0)
                    ),
                    required_rung="add_campaign_surface",
                )
            )
        if campaign_mode == "auto" and active_campaign is None:
            if campaign_decision.capability_gap is not None:
                (evidence_dir / "capability-gap.json").write_text(
                    json.dumps(
                        {
                            "rationale": campaign_decision.rationale,
                            "capability_gap": campaign_decision.capability_gap,
                            "ranked_candidates": list(campaign_decision.ranked_candidates),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                self.archive.finish_candidate(
                    candidate_id,
                    CandidateStatus.FAILED,
                    str(evidence_dir),
                    campaign_decision.rationale,
                )
                self._safe_record_loop_trajectory(
                    candidate_id=candidate_id,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    status=CandidateStatus.FAILED,
                    evidence_dir=evidence_dir,
                )
                return tree_plan, None, campaign_decision, CandidateStatus.FAILED, True
            shutil.rmtree(candidate_dir, ignore_errors=True)
            shutil.rmtree(evidence_dir, ignore_errors=True)
            return tree_plan, None, campaign_decision, None, True
    return tree_plan, active_campaign, campaign_decision, None, False


def _prepare_scout_phase_map_and_advisor(
    self,
    *,
    candidate_id: str,
    generation: int | None = None,
    parent_id: str | None,
    upstream_sha: str,
    candidate_dir: Path,
    baseline_archive: Path,
    baseline_hash: str,
    blocked: dict[str, list[str]],
    context: ResearchContext,
    active_task: XEngineRSITask,
    active_campaign: CampaignSpec | None,
    tree_plan: TreeBranchPlan,
    evidence_dir: Path,
) -> tuple[Path, str | None, StepPhaseMap | None, str]:
    hw = active_task.resolved_hardware_profile()
    scout_telemetry: str | None = None
    if (
        active_task.enable_scout_probe
        and not self.task.propose_only
        and tree_plan.kind != TreeBranchKind.AUTO_COMPOSE
        and hasattr(self.remote, "run_probe")
    ):
        scout_prompt = self._prompt(
            parent_id,
            candidate_dir,
            baseline_hash,
            blocked,
            upstream_sha=upstream_sha,
            context=context,
            active_task=active_task,
            active_campaign=active_campaign,
            allow_scout_probe=True,
            exclude_candidate_id=candidate_id,
        )
        if hasattr(self.proposer, "api_base") and self._active_proposer_api_base:
            self.proposer.api_base = self._active_proposer_api_base.rstrip("/")
        scout_t0 = time.monotonic()
        try:
            scout_out = self.proposer.propose(candidate_dir, scout_prompt, evidence_dir)
        except Exception as scout_err:
            self._record_proposer_invocation(
                self.proposer,
                evidence_dir,
                task_ref=active_task,
                candidate_id=candidate_id,
                generation=generation,
                role="scout",
                outcome="failed",
                wall_s=time.monotonic() - scout_t0,
                error=str(scout_err),
            )
            raise
        self._record_proposer_invocation(
            self.proposer,
            evidence_dir,
            task_ref=active_task,
            candidate_id=candidate_id,
            generation=generation,
            role="scout",
            outcome="succeeded",
            wall_s=time.monotonic() - scout_t0,
        )
        scout_outcome = execute_stage1_scout_probe(
            candidate_id=candidate_id,
            proposer_output=scout_out,
            baseline_archive=baseline_archive,
            evidence_dir=evidence_dir,
            run_probe_fn=self.remote.run_probe,
        )
        scout_telemetry = scout_outcome.telemetry
        if (
            active_task.enable_second_order_distillation
            and scout_outcome.status == "ok"
            and (evidence_dir / "scout-probe.json").is_file()
        ):
            self._distill_scout_probe_facts(
                candidate_id=candidate_id,
                scout_json_path=evidence_dir / "scout-probe.json",
                candidate_dir=candidate_dir,
                evidence_dir=evidence_dir,
                active_task=active_task,
            )
        shutil.rmtree(candidate_dir, ignore_errors=True)
        candidate_dir = self.workspace.create_candidate(
            candidate_id, self.archive.accepted_patches(upstream_sha=upstream_sha)
        )

    skill_pack = resolve_skill_pack(hw.gpu_arch, project_root=active_task.project_root)
    step_phase_map = _loop_pkg().build_step_phase_map(
        candidate_dir,
        baseline_cache_dir=self.task.baseline_cache_dir,
        baseline_screen_metrics=self._find_cached_baseline_screen(baseline_hash),
        allowed_roots=active_task.allowed_roots,
        kernel_backend_dir=hw.kernel_backend_dir,
        skill_pack=skill_pack,
        hardware_arch=hw.gpu_arch,
    )
    if step_phase_map is not None:
        (evidence_dir / "step-phase-map.json").write_text(
            step_phase_map.model_dump_json(indent=2),
            encoding="utf-8",
        )
        cm = step_phase_map.ceiling_model
        if cm is not None and cm.step_wall_ms > 0.0 and cm.phase_estimates:
            _comm_tokens = ("collective", "allreduce", "comm", "p2p")
            comp_us = (
                sum(
                    e.compute_floor_ms
                    for e in cm.phase_estimates
                    if not any(tok in e.phase_id.lower() for tok in _comm_tokens)
                )
                * 1000.0
            )
            mem_us = (
                sum(
                    e.memory_floor_ms
                    for e in cm.phase_estimates
                    if not any(tok in e.phase_id.lower() for tok in _comm_tokens)
                )
                * 1000.0
            )
            comm_us = (
                sum(
                    e.floor_ms
                    for e in cm.phase_estimates
                    if any(tok in e.phase_id.lower() for tok in _comm_tokens)
                )
                * 1000.0
            )
            ceiling = compute_three_factor_ceiling(
                observed_step_us=cm.step_wall_ms * 1000.0,
                compute_floor_us=comp_us,
                memory_floor_us=mem_us,
                comm_floor_us=comm_us,
                modeled_kernel_coverage=cm.modeled_kernel_coverage,
            )
            (evidence_dir / "physical-ceiling.json").write_text(
                ceiling.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )

    advisor_section = ""
    recent_rows = (
        self.archive.recent_candidates(limit=8, exclude_candidate_id=candidate_id)
        if active_task.enable_lineage_memory
        else []
    )
    doctor = StagnationDoctor(streak_threshold=active_task.advisor_stall_trigger)
    diag = doctor.diagnose(recent_rows)
    if diag.stagnated:
        (evidence_dir / "stagnation-diagnosis.json").write_text(
            diag.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        recent_fail_lines = [
            f"{r.get('candidate_id', '?')} ({r.get('status', '?')}): {r.get('metric_delta') or r.get('reason') or ''}"
            for r in recent_rows
            if str(r.get("status") or "").lower() not in {"accepted", "proposed"}
        ]
        if self.advisor_proposer is not None and diag.stagnated:
            fail_block = "\n".join(f"- {line}" for line in recent_fail_lines)
            adv_prompt = (
                f"{diag.render_directive_markdown()}\n\n"
                "Recent non-accepted candidates:\n"
                f"{fail_block or '- (none)'}\n\n"
                "Provide a concise calibration prescription for the next generation."
            )
            adv_dir = evidence_dir / "advisor"
            adv_dir.mkdir(parents=True, exist_ok=True)
            adv_task_ref = getattr(self.advisor_proposer, "task", active_task)
            adv_t0 = time.monotonic()
            try:
                adv_text = str(
                    self.advisor_proposer.propose(candidate_dir, adv_prompt, adv_dir) or ""
                ).strip()
            except Exception as adv_err:
                self._record_proposer_invocation(
                    self.advisor_proposer,
                    adv_dir,
                    task_ref=adv_task_ref,
                    candidate_id=candidate_id,
                    generation=generation,
                    role="advisor",
                    outcome="failed",
                    wall_s=time.monotonic() - adv_t0,
                    error=str(adv_err),
                )
                raise
            self._record_proposer_invocation(
                self.advisor_proposer,
                adv_dir,
                task_ref=adv_task_ref,
                candidate_id=candidate_id,
                generation=generation,
                role="advisor",
                outcome="succeeded",
                wall_s=time.monotonic() - adv_t0,
            )
            shutil.rmtree(candidate_dir, ignore_errors=True)
            candidate_dir = self.workspace.create_candidate(
                candidate_id, self.archive.accepted_patches(upstream_sha=upstream_sha)
            )
            if adv_text:
                (evidence_dir / "advisor-prescription.md").write_text(
                    adv_text + "\n",
                    encoding="utf-8",
                )
                advisor_section = (
                    "\nHeterogeneous Calibration Advisor Prescription (`predict_then_calibrate`):\n"
                    f"{adv_text}\n"
                )
        if not advisor_section:
            directive_md = diag.render_directive_markdown()
            if directive_md:
                advisor_section = f"\n{directive_md}\n"
    return candidate_dir, scout_telemetry, step_phase_map, advisor_section


def _synthesize_candidate_proposal(
    self,
    *,
    candidate_id: str,
    generation: int,
    parent_id: str | None,
    upstream_sha: str,
    candidate_dir: Path,
    baseline_archive: Path,
    baseline_hash: str,
    scope: str,
    context: ResearchContext,
    blocked: dict[str, list[str]],
    active_task: XEngineRSITask,
    active_campaign: CampaignSpec | None,
    tree_plan: TreeBranchPlan,
    gate_contract_sha: str,
    spec_pins: dict[str, str],
    had_shm_allreduce: bool,
    scout_telemetry: str | None,
    step_phase_map: StepPhaseMap | None,
    advisor_section: str,
    evidence_dir: Path,
    world_size: int,
    tracker: _GenerationTracker,
) -> _ProposalOutcome:
    hw = active_task.resolved_hardware_profile()
    candidate_origin = "proposer"
    repair_of = ""
    composition_key = ""
    if tree_plan.kind == TreeBranchKind.AUTO_COMPOSE:
        assert tree_plan.compose_target is not None
        ct = tree_plan.compose_target
        self._last_proposer_attestation = None
        self.workspace.apply_patch(candidate_dir, ct.composed_patch)
        patch_stats = compute_patch_stats_from_diff(
            ct.composed_patch,
            allowed_roots=active_task.allowed_roots,
            max_changed_lines=active_task.max_changed_lines,
            kernel_backend_dir=hw.kernel_backend_dir,
        )
        candidate_origin = TreeBranchKind.AUTO_COMPOSE.value
        composition_key = ct.composition_key
        effective_niche_key = f"(plane=composite,pair={ct.composition_key})"
        proposal_meta = ProposalMetadata(
            hypothesis=ct.hypothesis,
            niche_key=effective_niche_key,
            patch_summary=f"Auto-composed {ct.composition_key}",
        )
    elif tree_plan.kind == TreeBranchKind.SURGICAL_REPAIR:
        assert tree_plan.repair_target is not None
        rt = tree_plan.repair_target
        repair_section = build_surgical_repair_prompt_section(rt)
        proposer_out, patch_stats = self._propose_and_capture(
            candidate_dir,
            self._prompt(
                parent_id,
                candidate_dir,
                baseline_hash,
                blocked,
                upstream_sha=upstream_sha,
                context=context,
                active_task=active_task,
                active_campaign=active_campaign,
                scout_telemetry=scout_telemetry,
                exclude_candidate_id=candidate_id,
                phase_map=step_phase_map,
                surgical_repair_section=repair_section,
            ),
            evidence_dir,
            active_task=active_task,
            seed_patch=rt.patch_bytes,
            candidate_id=candidate_id,
            generation=generation,
            upstream_sha=upstream_sha,
            role="surgical_repair",
        )
        proposal_meta = parse_proposal_metadata(
            proposer_out,
            changed_files=patch_stats.changed_files,
            changed_lines=patch_stats.changed_lines,
        )
        candidate_origin = TreeBranchKind.SURGICAL_REPAIR.value
        repair_of = rt.candidate_id
        effective_niche_key = (
            active_campaign.primary_niche_key if active_campaign is not None else rt.niche_key
        )
    elif (
        active_task.divide_and_conquer
        and active_task.fanout > 1
        and step_phase_map is not None
        and hasattr(self.workspace, "isolated_proposer_sandbox")
        and hasattr(self.workspace, "apply_patch")
    ):
        base_prompt = self._prompt(
            parent_id,
            candidate_dir,
            baseline_hash,
            blocked,
            upstream_sha=upstream_sha,
            context=context,
            active_task=active_task,
            active_campaign=active_campaign,
            scout_telemetry=scout_telemetry,
            exclude_candidate_id=candidate_id,
            phase_map=step_phase_map,
        )

        def _dc_local_gate(
            wdir: Path,
            pstats: PatchStats,
            wtask: XEngineRSITask,
            wev: Path,
        ) -> None:
            self._run_local_gate_stack(
                wdir,
                pstats,
                wtask,
                wev,
                spec_pins=spec_pins,
                had_shm_allreduce=had_shm_allreduce,
                active_campaign=active_campaign,
            )

        def _dc_record_event(ev_type: str, st: str, det: str) -> None:
            self.archive.record_event(
                candidate_id,
                ev_type,
                stage="divide_conquer",
                status=st,
                detail=det,
            )

        def _dc_record_session(
            worker_proposer: Any,
            worker_ev: Path,
            role: str,
            outcome: str,
            err_text: str,
        ) -> None:
            att = self._record_proposer_invocation(
                worker_proposer,
                worker_ev,
                task_ref=getattr(worker_proposer, "task", active_task),
                candidate_id=candidate_id,
                generation=generation,
                role=role,
                outcome=outcome,
                error=err_text,
            )
            if outcome == "succeeded":
                self._last_proposer_attestation = att

        dc_result = run_divide_and_conquer_round(
            base_candidate_dir=candidate_dir,
            base_prompt=base_prompt,
            phase_map=step_phase_map,
            active_task=active_task,
            workspace=self.workspace,
            proposer_factory=self._make_worker_proposer,
            local_gate_fn=_dc_local_gate,
            evidence_dir=evidence_dir,
            blocked_niches=blocked,
            judge_callback=self.judge_callback,
            event_recorder=_dc_record_event,
            session_recorder=_dc_record_session,
        )
        assert dc_result.combined_stats is not None
        self.workspace.apply_patch(candidate_dir, dc_result.combined_patch)
        patch_stats = dc_result.combined_stats
        proposal_meta = dc_result.combined_metadata
        candidate_origin = dc_result.origin
        effective_niche_key = proposal_meta.niche_key
    else:
        proposer_out, patch_stats = self._propose_and_capture(
            candidate_dir,
            self._prompt(
                parent_id,
                candidate_dir,
                baseline_hash,
                blocked,
                upstream_sha=upstream_sha,
                context=context,
                active_task=active_task,
                active_campaign=active_campaign,
                scout_telemetry=scout_telemetry,
                exclude_candidate_id=candidate_id,
                phase_map=step_phase_map,
                advisor_section=advisor_section,
            ),
            evidence_dir,
            active_task=active_task,
            candidate_id=candidate_id,
            generation=generation,
            upstream_sha=upstream_sha,
            role="builder",
        )
        proposal_meta = parse_proposal_metadata(
            proposer_out,
            changed_files=patch_stats.changed_files,
            changed_lines=patch_stats.changed_lines,
        )
        effective_niche_key = (
            active_campaign.primary_niche_key
            if active_campaign is not None
            else proposal_meta.niche_key
        )

    tracker.patch_stats = patch_stats
    patch_path = self.task.state_dir / "patches" / f"{candidate_id}.patch"
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_bytes(patch_stats.patch)
    candidate_archive = self.workspace.freeze_source(
        candidate_dir, evidence_dir / "candidate.tar.gz"
    )
    source_hash = hashlib.sha256(candidate_archive.read_bytes()).hexdigest()
    describe = getattr(self.workspace, "archived_wheel", None)
    frozen_sha = write_frozen_run(
        evidence_dir,
        active_task,
        candidate_id=candidate_id,
        parent_id=parent_id,
        upstream_sha=upstream_sha,
        upstream_commit=getattr(self.workspace, "upstream_commit", None),
        baseline_hash=baseline_hash,
        source_hash=source_hash,
        patch=patch_stats.patch,
        gate_sha=gate_contract_sha,
        wheels=(
            {"baseline": describe(baseline_archive), "candidate": describe(candidate_archive)}
            if describe
            else None
        ),
    )
    injected_ids = getattr(self, "_last_injected_fact_ids", ())
    if injected_ids:
        (evidence_dir / "injected-facts.json").write_text(
            json.dumps(list(injected_ids), indent=2) + "\n",
            encoding="utf-8",
        )
    is_auto_compose = candidate_origin == TreeBranchKind.AUTO_COMPOSE.value
    proposer_att = None if is_auto_compose else self._last_proposer_attestation
    if proposer_att is None and not is_auto_compose:
        proposer_att = ProposerSessionAttestation(
            proposer_backend=active_task.proposer_backend.strip().lower(),
            api_base=(self._active_proposer_api_base or active_task.proposer_api_base).strip(),
            endpoint_verified=False,
        )
    self.archive.start_candidate(
        candidate_id,
        generation,
        parent_id,
        patch_stats.patch,
        source_hash,
        plane=patch_stats.plane,
        niche_key=effective_niche_key,
        changed_lines=patch_stats.changed_lines,
        changed_files=patch_stats.changed_files,
        hypothesis=proposal_meta.hypothesis,
        patch_summary=proposal_meta.patch_summary,
        evidence_dir=str(evidence_dir),
        baseline_hash=baseline_hash,
        upstream_sha=upstream_sha,
        origin=candidate_origin,
        frozen_run_sha256=frozen_sha,
        gate_contract_sha256=gate_contract_sha,
        repair_of=repair_of,
        composition_key=composition_key,
        proposer_backend="" if is_auto_compose else active_task.proposer_backend,
        proposer_attestation=proposer_att,
        target_segment=proposal_meta.target_segment,
        expected_cut_us=proposal_meta.expected_cut_us,
        theoretical_floor_us=proposal_meta.theoretical_floor_us,
    )

    impact_plan = analyze_dual_version_impact(
        baseline_archive,
        candidate_archive,
        patch_stats.changed_files,
        cold_verify_sec_estimate=self._estimate_cold_verify_sec(),
    )
    tracker.impact_plan = impact_plan
    (evidence_dir / "change-impact-plan.json").write_text(
        impact_plan.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    raw_exp_gain = proposal_meta.expected_screen_gain
    exp_gain = (
        float(raw_exp_gain) if raw_exp_gain is not None else float(active_task.min_geomean_gain)
    )
    roi_est = compute_candidate_roi_score(
        candidate_id,
        expected_gain=exp_gain,
        success_probability=self._estimate_plane_success_probability(patch_stats.plane.value),
        estimated_gpu_sec=impact_plan.estimated_gpu_sec,
        world_size=world_size,
        reload_action=impact_plan.recommended_action,
    )
    tracker.roi_est = roi_est
    (evidence_dir / "candidate-roi.json").write_text(
        roi_est.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    plan = forecast(proposal_meta, context, step_phase_map, active_task)
    self.archive.record_forecast(candidate_id, scope, plan)
    (evidence_dir / "research-plan.json").write_text(
        json.dumps({"scope": scope, **plan}, indent=2, allow_nan=False), encoding="utf-8"
    )
    return _ProposalOutcome(
        candidate_archive=candidate_archive,
        source_hash=source_hash,
        patch_stats=patch_stats,
        proposal_meta=proposal_meta,
        effective_niche_key=effective_niche_key,
        candidate_origin=candidate_origin,
        repair_of=repair_of,
        composition_key=composition_key,
    )

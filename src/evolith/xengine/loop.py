from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

from evolith.core.envelope import (
    EnvelopeGap,
    EnvelopeGapCategory,
    save_capability_unlock_rfcs,
    synthesize_capability_unlock_rfcs,
)
from evolith.core.guard_dsl import extract_guard_rule_ids
from evolith.core.hot_screen_rpc import HotScreenClientProtocol, HotScreenRpcClient
from evolith.core.knowledge import (
    FactLedger,
    InvalidationFingerprint,
    distill_fact_from_regime_seesaw,
    distill_facts_from_scout_telemetry,
    distill_facts_from_two_strike_niches,
    distill_recipe_from_accepted_candidate,
)
from evolith.core.orchestration import compute_candidate_roi_score
from evolith.core.regime import PrecisionTrack
from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger
from evolith.core.source_graph import analyze_dual_version_impact
from evolith.core.stagnation_doctor import StagnationDoctor
from evolith.core.xengine_hot_reload import (
    DeadSymbolBlacklist,
    XEngineHotReloadClient,
    XEngineHotReloadClientProtocol,
    classify_xengine_patch_from_archive,
    run_resident_hot_reload_screen,
)
from evolith.hardware import resolve_skill_pack
from evolith.model_families import get_model_family
from evolith.models import EvolutionPlane
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.campaigns import (
    CampaignSpec,
    apply_campaign_to_task,
    extract_workload_observations,
    find_campaign_for_niche,
    resolve_campaign,
    select_campaign,
    summarize_archive_outcomes,
)
from evolith.xengine.composer import execute_stage1_scout_probe
from evolith.xengine.dispatch_verifier import run_dispatch_verification
from evolith.xengine.divide_conquer import (
    JudgeCallback,
    ProposerFactory,
    run_divide_and_conquer_round,
)
from evolith.xengine.evalith_bridge import render_evalith_feedback_section
from evolith.xengine.evokernels import backend_from_engine_dir, baseline_identity
from evolith.xengine.formal_verifier import (
    FormalInconclusiveError,
    run_formal_verification,
)
from evolith.xengine.frozen_run import verify_frozen_run, write_frozen_run
from evolith.xengine.gate_promoter import run_evening_gate_promotion
from evolith.xengine.gates import (
    build_gate_contract,
    compute_three_factor_ceiling,
    evaluate_candidate,
    evaluate_hot_prescreen,
    evaluate_screen,
    evaluate_secondary_guard,
    load_benchmark,
    run_local_gates,
    validate_monotonic_gate_contract,
    verification_receipt_errors,
    verify_gate_contract,
    write_gate_contract,
)
from evolith.xengine.memory_ring import (
    build_xengine_invalidation_fingerprint,
    infer_runtime_tags_from_task,
    load_memory_ring_with_ids,
    load_session_knowledge_delta_with_ids,
)
from evolith.xengine.meta_eval import build_rsi_flywheel_summary
from evolith.xengine.policy_pipeline import (
    audit_xengine_execution_path,
    rank_multi_regime_workload,
)
from evolith.xengine.production_telemetry import configured_report
from evolith.xengine.profiling import (
    StepPhaseMap,
    build_hardware_reflection_card,
    build_step_phase_map,
)
from evolith.xengine.promotion import (
    archive_accepted_patch,
    export_patch,
)
from evolith.xengine.proposer import build_proposer, parse_proposal_metadata
from evolith.xengine.redteam import (
    PremiseStrikeError,
    RedTeamRejectedError,
    compute_spec_pins,
    run_redteam_gate,
)
from evolith.xengine.remote import (
    RemoteInfraError,
    RemotePreflightError,
    XEngineRemoteRunner,
)
from evolith.xengine.research import (
    ResearchContext,
    feedback_card,
    forecast,
    scope_key,
    screen_result,
)
from evolith.xengine.self_host_rollout import (
    HttpCanaryCommandDriver,
    SelfHostEngineDriver,
    SelfHostRolloutConfig,
    SelfHostRolloutHaltedError,
    execute_controlled_self_host_rollout,
)
from evolith.xengine.self_host_traffic import decide_traffic, traffic_scope_key
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    evaluate_self_hosting_flywheel,
)
from evolith.xengine.stage_costs import StageCostLedger, summarize_stage_costs
from evolith.xengine.task import (
    CandidateStatus,
    PatchStats,
    ProposalMetadata,
    VerificationDecision,
    XEngineRSITask,
)
from evolith.xengine.tier0_prescreen import (
    HotScreenAgreementEntry,
    HotScreenAgreementLedger,
    Tier0MiniStackSpec,
    evaluate_tier0_eligibility,
    run_workbench_tier0_prescreen,
)
from evolith.xengine.trace_conformance import verify_trace_conformance
from evolith.xengine.tree_search import (
    TreeBranchKind,
    TreeBranchPlan,
    build_surgical_repair_prompt_section,
    compute_patch_stats_from_diff,
    compute_working_tree_digest,
    select_next_tree_branch,
)
from evolith.xengine.workspace import XEngineWorkspace


class ScreenRejectedError(RuntimeError):
    pass


class MonotonicGateViolation(RuntimeError):
    pass


def _parse_changed_files_field(raw_files: object) -> tuple[str, ...]:
    if isinstance(raw_files, str):
        try:
            parsed = json.loads(raw_files)
            return tuple(str(x) for x in parsed) if isinstance(parsed, list) else ()
        except ValueError:
            return ()
    if isinstance(raw_files, (list, tuple)):
        return tuple(str(x) for x in raw_files)
    return ()


@dataclass
class _GenerationTracker:
    """Mutable per-generation stage & evidence handle preserved across fail-stop exceptions."""

    active_task: XEngineRSITask
    stage: str = "propose"
    workload_obs: list[Any] = field(default_factory=list)
    patch_stats: PatchStats | None = None
    impact_plan: Any = None
    roi_est: Any = None


@dataclass(frozen=True)
class _ProposalOutcome:
    """Immutable receipt produced by proposal synthesis for downstream local/remote gates."""

    candidate_archive: Path
    source_hash: str
    patch_stats: PatchStats
    proposal_meta: ProposalMetadata
    effective_niche_key: str
    candidate_origin: str
    repair_of: str
    composition_key: str


class XEngineRSILoop:
    def __init__(
        self,
        task: XEngineRSITask,
        *,
        workspace: Any | None = None,
        archive: XEngineArchive | None = None,
        proposer: Any | None = None,
        remote: Any | None = None,
        proposer_factory: ProposerFactory | None = None,
        judge_callback: JudgeCallback | None = None,
        hot_screen_client: HotScreenClientProtocol | None = None,
        hot_reload_client: XEngineHotReloadClientProtocol | None = None,
        hot_reload_probe_fn: Callable[[], tuple[bool, str]] | None = None,
        hot_reload_bench_fn: Callable[[], tuple[bool, dict[str, Any], str]] | None = None,
        advisor_proposer: Any | None = None,
        self_host_driver: SelfHostEngineDriver | None = None,
    ) -> None:
        self.task = task
        self.workspace = workspace or XEngineWorkspace(task)
        self.archive = archive or XEngineArchive(task.state_dir / "archive.sqlite3")
        self._proposer_explicit = proposer is not None
        self.proposer = proposer or build_proposer(task)
        self.remote = remote or XEngineRemoteRunner(task)
        self.proposer_factory = proposer_factory
        self.judge_callback = judge_callback
        self.hot_screen_client = hot_screen_client
        self.hot_reload_client = hot_reload_client
        self.hot_reload_probe_fn = hot_reload_probe_fn
        self.hot_reload_bench_fn = hot_reload_bench_fn
        self.advisor_proposer = advisor_proposer
        if task.enable_self_host_rollout and self_host_driver is None:
            raise ValueError(
                "[Evolith-Rollout-00] enable_self_host_rollout=True requires a configured self_host_driver "
                "| cannot safely upgrade or roll back a live serving engine without lifecycle hooks "
                "| Fix: pass `self_host_driver` or configure `--self-host-{deploy,switch,rollback}-cmd`."
            )
        self.self_host_driver = self_host_driver
        self._active_proposer_api_base = task.proposer_api_base
        self._last_proposer_attestation: ProposerSessionAttestation | None = None
        self._rollout_halted = False
        self._rollout_halt_reason = ""
        self._session_lock = threading.Lock()
        self._tier0_rejection_count = 0

    def _enforce_rollout_safety_gate(self) -> None:
        """Fail closed before initiating any proposal or resume if `rollback_failed` is unresolved."""
        if self._rollout_halted:
            raise SelfHostRolloutHaltedError(
                f"[Evolith-Rollout-Halt] Evolution halted after rollback_failed: "
                f"{self._rollout_halt_reason or 'serving endpoint state unknown'} | "
                "Fix: verify endpoint restoration via `verify_and_record_rollout_recovery()` and append a `recovered` receipt."
            )
        unresolved = self.archive.latest_unresolved_rollout_failure(
            self._active_proposer_api_base
        )
        if unresolved is None and self.task.enable_self_host_rollout:
            unresolved = self.archive.latest_unresolved_rollout_failure("")
        if unresolved is not None:
            self._rollout_halted = True
            self._active_proposer_api_base = ""
            detail = str(unresolved.get("detail") or "unknown serving state")
            cid = str(unresolved.get("candidate_id") or "")
            self._rollout_halt_reason = detail
            raise SelfHostRolloutHaltedError(
                f"[Evolith-Rollout-Halt] Unresolved `rollback_failed` recorded for `{cid}` "
                f"({detail}) | refusing to initiate proposals against an unverified endpoint | "
                "Fix: verify serving engine recovery via `verify_and_record_rollout_recovery()` and record it in archive."
            )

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

    def _resolve_hot_screen_client(
        self, active_task: XEngineRSITask
    ) -> HotScreenClientProtocol | None:
        if self.hot_screen_client is not None:
            return self.hot_screen_client
        if active_task.workbench_rpc_endpoint.strip():
            return HotScreenRpcClient.from_endpoint(active_task.workbench_rpc_endpoint)
        return None

    def _resolve_hot_reload_client(
        self, active_task: XEngineRSITask
    ) -> XEngineHotReloadClientProtocol | None:
        if self.hot_reload_client is not None:
            return self.hot_reload_client
        if active_task.xengine_hot_reload_admin_url.strip():
            return XEngineHotReloadClient(
                active_task.xengine_hot_reload_admin_url,
                api_key=active_task.xengine_hot_reload_api_key,
            )
        return None

    def _dead_symbol_blacklist(self, active_task: XEngineRSITask) -> DeadSymbolBlacklist:
        hw_id = active_task.resolved_hardware_profile().profile_id
        scenario_key = f"{hw_id}|{active_task.benchmark_profile}"
        return DeadSymbolBlacklist(active_task.dead_symbols_path, scenario_key=scenario_key)

    def _run_resident_hot_reload_gate(
        self,
        candidate_id: str,
        patch_stats: PatchStats,
        baseline_archive: Path,
        candidate_dir: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        if not active_task.enable_xengine_hot_reload and self.hot_reload_client is None:
            return
        plan = classify_xengine_patch_from_archive(
            patch_stats.changed_files, baseline_archive, candidate_dir
        )
        (evidence_dir / "hot-reload-plan.json").write_text(
            json.dumps(
                {
                    "tier": plan.tier.value,
                    "recapture_graphs": plan.recapture_graphs,
                    "modules": [m.module_name for m in plan.modules],
                    "changed_symbol_tags": list(plan.changed_symbol_tags),
                    "cold_reasons": list(plan.cold_reasons),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        blacklist = self._dead_symbol_blacklist(active_task)
        blocked_syms = blacklist.check_plan(plan)
        if blocked_syms:
            self.archive.update_stage(
                candidate_id,
                "screen",
                metric_delta="hot_reload[dead_symbol_blocked]",
            )
            raise ScreenRejectedError(
                f"[Evolith-DeadSym-01] All edited symbols {list(blocked_syms)} are in the "
                "dead-symbol blacklist (0 runtime/graph calls) | "
                "Fix: target an active profiled hotpath symbol."
            )
        client = self._resolve_hot_reload_client(active_task)
        if client is None or not plan.is_hot_eligible:
            return
        result = run_resident_hot_reload_screen(
            candidate_id,
            plan,
            client=client,
            blacklist=blacklist,
            probe_fn=self.hot_reload_probe_fn,
            bench_fn=self.hot_reload_bench_fn,
        )
        (evidence_dir / "hot-reload-screen.json").write_text(
            result.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        if not result.passed and not result.fallback_to_cold:
            tag = (
                "dead_edit"
                if result.dead_edit_detected
                else ("dead_blocked" if result.dead_symbol_blocked else "rejected")
            )
            self.archive.update_stage(
                candidate_id,
                "screen",
                metric_delta=f"hot_reload[{tag}]",
            )
            raise ScreenRejectedError("; ".join(result.reasons))

    def _make_worker_proposer(self, worker_task: XEngineRSITask) -> Any:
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

    def _run_local_gate_stack(
        self,
        target_dir: Path,
        patch_stats: PatchStats,
        active_task: XEngineRSITask,
        evidence_dir: Path,
        *,
        spec_pins: dict[str, str],
        had_shm_allreduce: bool,
        active_campaign: CampaignSpec | None,
    ) -> None:
        hw = active_task.resolved_hardware_profile()
        run_redteam_gate(
            target_dir,
            patch_stats,
            active_task,
            evidence_dir,
            expected_pins=spec_pins,
        )
        run_dispatch_verification(target_dir, evidence_dir)
        has_shm_now = (target_dir / f"{hw.kernel_backend_dir}/shm_allreduce.py").is_file()
        enforce_vs1_ledger = bool(
            active_campaign is not None
            and active_campaign.campaign_id
            in {"xe-ledger-locked", "t2-1-step-overlap", "t2-4-agent-adaptive-kv-sched"}
            and (target_dir / "crates/xe-kv/src/ledger.rs").is_file()
        ) or (active_campaign is not None and active_campaign.campaign_id == "xe-ledger-locked")
        run_formal_verification(
            target_dir,
            evidence_dir,
            require_z3=(had_shm_allreduce or has_shm_now),
            expect_shm_allreduce=had_shm_allreduce,
            enforce_protocol_models=enforce_vs1_ledger,
            max_single_pxb_bytes=hw.max_single_pxb_bytes,
            max_pp1_pxb_bytes=hw.max_pp1_pxb_bytes,
            max_pp2_pxb_bytes=hw.max_pp2_pxb_bytes,
            shm_rel_dir=hw.kernel_backend_dir,
        )
        run_local_gates(target_dir, active_task, evidence_dir)

    def _upstream_sha(self) -> str:
        if hasattr(self.workspace, "upstream_head_sha"):
            return str(self.workspace.upstream_head_sha())
        return ""

    def _maybe_sync_gdrive(
        self,
        candidate_id: str,
        evidence_dir: Path,
        active_task: XEngineRSITask | None = None,
    ) -> None:
        task = active_task or self.task
        folder_id = task.gdrive_folder_id.strip()
        if not folder_id or not evidence_dir.is_dir():
            return
        from evolith.xengine.gdrive_sync import GDriveBenchmarkSync

        hw = task.resolved_hardware_profile()
        campaign_folder = f"{hw.profile_id}_{task.benchmark_profile}"
        patch_path = task.state_dir / "patches" / f"{candidate_id}.patch"
        try:
            syncer = GDriveBenchmarkSync(folder_id)
            report = syncer.sync_candidate_evidence(
                candidate_id,
                evidence_dir,
                campaign_folder_name=campaign_folder,
                patch_path=patch_path if patch_path.is_file() else None,
                archive_rows=self.archive.list_candidates(),
            )
            (evidence_dir / "gdrive-sync.json").write_text(
                json.dumps(report.to_dict(), indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            (evidence_dir / "gdrive-sync.json").write_text(
                json.dumps(
                    {
                        "root_folder_id": folder_id,
                        "synced": False,
                        "error": str(exc),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    def _find_cached_baseline_screen(self, baseline_hash: str | None = None) -> Path | None:
        if baseline_hash:
            exact = self.task.baseline_cache_dir / f"{baseline_hash[:16]}-screen-metrics.json"
            if exact.is_file():
                return exact
        return None

    def _find_latest_candidate_screen(self, parent_id: str | None) -> Path | None:
        for row in reversed(self.archive.list_candidates()):
            if (row.get("parent_id") or None) != parent_id:
                continue
            evidence_raw = str(row.get("evidence_dir") or "").strip()
            cid = str(row.get("candidate_id") or "").strip()
            evidence_dir = (
                Path(evidence_raw)
                if evidence_raw
                else (self.task.state_dir / "evidence" / cid if cid else None)
            )
            if evidence_dir is None:
                continue
            screen_file = evidence_dir / "screen-metrics.json"
            if screen_file.is_file():
                return screen_file
        return None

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
                self._find_latest_candidate_screen(parent_id)
                if task.enable_lineage_memory
                else None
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
        self._last_injected_fact_ids: tuple[str, ...] = all_injected_fact_ids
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
            self._scoped_ledger(task).render_prompt_context(
                self._experience_scope(task), limit=8
            )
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

    def _experience_scope(self, eff_task: XEngineRSITask) -> ExperienceScopeKey:
        hw = eff_task.resolved_hardware_profile()
        return ExperienceScopeKey(
            engine="xengine",
            model=eff_task.model_id,
            hardware=hw.gpu_arch,
            tp_size=max(1, int(hw.world_size)),
        )

    def _scoped_ledger(self, eff_task: XEngineRSITask) -> ScopedExperienceLedger:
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

    def _write_failure(self, evidence_dir: Path, error: Exception) -> None:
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
                with (evidence_dir / "production-telemetry.json").open(
                    "x", encoding="utf-8"
                ) as out:
                    out.write(production.model_dump_json(indent=2) + "\n")
                prompt = production.guidance() + prompt
            if (
                use_history
                and generation is not None
                and task_override.proposer_backend.strip().lower()
                in ("xengine", "nebula", "openai")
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

    def _run_hot_prescreen_and_gate(
        self,
        candidate_id: str,
        candidate_archive: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        if active_task.hot_prescreen_script is None or not hasattr(self.remote, "run_probe"):
            return
        probe_out = evidence_dir / "hot-prescreen.json"
        self.remote.run_probe(
            f"{candidate_id}-hotscreen",
            candidate_archive,
            active_task.hot_prescreen_script,
            probe_out,
        )
        decision = evaluate_hot_prescreen(
            probe_out,
            min_speedup=active_task.min_hot_prescreen_speedup,
            precision_track=active_task.precision_track,
            allowed_output_params=active_task.allowed_output_params,
            fa4_inputs_sha256=active_task.fa4_inputs_sha256,
            max_reduction_depth=active_task.max_reduction_depth,
        )
        (evidence_dir / "hot-prescreen-decision.json").write_text(
            decision.model_dump_json(indent=2),
            encoding="utf-8",
        )
        if not decision.passed:
            self.archive.update_stage(
                candidate_id,
                "screen",
                screen_gain=decision.gain,
                metric_delta=decision.metric_delta,
            )
            raise ScreenRejectedError("; ".join(decision.reasons))

    def _run_secondary_profile_guards(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        baseline_hash: str,
        evidence_dir: Path,
        eff_task: XEngineRSITask,
    ) -> list[str]:
        from evolith.xengine.hardware import resolve_benchmark_profile

        guard_reasons: list[str] = []
        for prof_key in eff_task.secondary_benchmark_profiles:
            preset = resolve_benchmark_profile(prof_key)
            guard_task = eff_task.model_copy(
                update={
                    "benchmark_profile": preset.profile_id,
                    "screen_tiers": preset.screen_tiers,
                    "verify_tiers": preset.verify_tiers,
                    "num_kv_pages": preset.num_kv_pages,
                    "max_pages_per_seq": preset.max_pages_per_seq,
                    "max_step_tokens": preset.max_step_tokens,
                    "worker_env_overrides": dict(preset.env_overrides),
                }
            )
            sec_ev = evidence_dir / f"secondary-{preset.profile_id}"
            sec_ev.mkdir(parents=True, exist_ok=True)
            prev_remote_task = getattr(self.remote, "task", None)
            if prev_remote_task is not None:
                self.remote.task = guard_task
            try:
                base_hash_tag = f"{baseline_hash[:12]}-{preset.profile_id}"
                base_screen = self.remote.screen_baseline(base_hash_tag, baseline_archive)
                cand_screen = self.remote.screen(
                    f"{candidate_id}-{preset.profile_id}", candidate_archive, sec_ev
                )
            finally:
                if prev_remote_task is not None:
                    self.remote.task = prev_remote_task
            parity_file = sec_ev / "screen-parity.json"
            sec_decision = evaluate_secondary_guard(
                load_benchmark(base_screen),
                load_benchmark(cand_screen),
                parity_file if parity_file.is_file() else None,
                guard_task,
                profile_id=preset.profile_id,
            )
            (evidence_dir / f"secondary-{preset.profile_id}-decision.json").write_text(
                sec_decision.model_dump_json(indent=2),
                encoding="utf-8",
            )
            if not sec_decision.accepted:
                guard_reasons.extend(sec_decision.reasons)
        return guard_reasons

    def _run_screen_and_gate(
        self,
        candidate_id: str,
        baseline_screen: Path | None,
        candidate_archive: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask | None = None,
    ) -> None:
        screen_metrics = self.remote.screen(candidate_id, candidate_archive, evidence_dir)
        self._evaluate_public_screen(
            candidate_id, screen_metrics, baseline_screen, evidence_dir, active_task or self.task
        )

    def _evaluate_public_screen(
        self,
        candidate_id: str,
        screen_metrics: Path,
        baseline_screen: Path | None,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        screen_parity = evidence_dir / "screen-parity.json"
        screen_decision = evaluate_screen(
            screen_metrics,
            screen_parity if screen_parity.is_file() else None,
            active_task,
            baseline_screen,
            require_parity=True,
        )
        self.archive.record_event(
            candidate_id,
            "public_screen",
            stage="screen",
            detail=json.dumps(
                screen_result(screen_decision, baseline_screen, screen_metrics, active_task)
            ),
        )
        (evidence_dir / "screen-decision.json").write_text(
            screen_decision.model_dump_json(indent=2),
            encoding="utf-8",
        )
        self.archive.update_stage(
            candidate_id,
            "verify" if screen_decision.passed else "screen",
            screen_gain=screen_decision.gain,
            metric_delta=screen_decision.metric_delta,
        )
        if not screen_decision.passed:
            raise ScreenRejectedError("; ".join(screen_decision.reasons))

    def _finalize_verification(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        source_hash: str,
        changed_lines: int,
        evidence_dir: Path,
        active_task: XEngineRSITask | None = None,
        expected_baseline_hash: str = "",
    ) -> CandidateStatus:
        t0 = time.monotonic()
        candidate_json, baseline_json, parity_json = self.remote.verify(
            candidate_id, baseline_archive, candidate_archive, evidence_dir
        )
        verify_elapsed_sec = max(0.0, time.monotonic() - t0)
        if hashlib.sha256(candidate_archive.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("candidate source hash changed before verification")
        if (
            expected_baseline_hash
            and hashlib.sha256(baseline_archive.read_bytes()).hexdigest() != expected_baseline_hash
        ):
            raise RuntimeError("baseline source hash changed before verification")
        cand_row = self.archive.get_candidate(candidate_id)
        row_upstream = str(cand_row.get("upstream_sha") or "") or self._upstream_sha()
        actual_parent = self.archive.current_parent(upstream_sha=row_upstream)
        if (cand_row.get("parent_id") or None) != actual_parent:
            raise RuntimeError(
                f"lineage parent advanced before accepting {candidate_id} "
                f"(expected {cand_row.get('parent_id')}, got {actual_parent})"
            )
        eff_task = active_task or self.task
        expected_gate_sha = str(cand_row.get("gate_contract_sha256") or "")
        gate_contract, active_sha = build_gate_contract(eff_task)
        if (
            expected_gate_sha
            or (evidence_dir / "gate-contract.json").is_file()
            or eff_task.stock_noise_floor_path is not None
        ):
            verified_sha = verify_gate_contract(eff_task, evidence_dir, expected_sha256=expected_gate_sha)
            if active_sha != verified_sha:
                raise RuntimeError("gate contract changed during verification")
        gate_contract_json = json.dumps(gate_contract, sort_keys=True, separators=(",", ":"))
        aggregates = {
            "baseline": load_benchmark(baseline_json),
            "candidate": load_benchmark(candidate_json),
        }
        receipt_errors: list[str] = []
        if isinstance(self.remote, XEngineRemoteRunner) or (evidence_dir / "verification-method.json").exists():
            receipt_errors = verification_receipt_errors(
                evidence_dir, eff_task.repeats, row_upstream, aggregates=aggregates,
                lossless=eff_task.precision_track == PrecisionTrack.LOSSLESS,
            )
        if receipt_errors:
            decision = VerificationDecision(
                accepted=False, geomean_gain=0.0, reasons=receipt_errors,
            )
        else:
            decision = evaluate_candidate(
                aggregates["baseline"],
                aggregates["candidate"],
                parity_json,
                eff_task,
                changed_lines=changed_lines,
                source_hash=source_hash,
                fa4_probe=(
                    partial(self.remote.run_fa4_probe, candidate_archive)
                    if eff_task.fa4_execution is not None
                    else None
                ),
                stock_noise_floor_sha256=(
                    str(gate_contract["stock_noise_floor_sha256"])
                    if eff_task.stock_noise_floor_path is not None else None
                ),
            )
            if (
                eff_task.fa4_execution is not None
                and hashlib.sha256(candidate_archive.read_bytes()).hexdigest() != source_hash
            ):
                raise RuntimeError("candidate archive changed during FA4 verification")
        if parity_json.is_file():
            raw_parity = parity_json.read_text(encoding="utf-8", errors="replace")
            trace_report = verify_trace_conformance(
                parity_json,
                candidate_json,
                evidence_dir=evidence_dir,
                max_cross_mode_logit_drift=eff_task.max_cross_mode_logit_drift,
                require_schedule_exposure=("chunked_schedule" in raw_parity),
                raise_on_failure=False,
            )
            if trace_report.gate_verdict == "VIOLATION":
                trace_reasons = [
                    f"TraceConformance VIOLATION: {v}" for v in trace_report.violations
                ] or ["TraceConformance VIOLATION: runtime trace broke formal invariant"]
                decision = decision.model_copy(
                    update={
                        "accepted": False,
                        "reasons": [*decision.reasons, *trace_reasons],
                    }
                )
        if decision.accepted and eff_task.secondary_benchmark_profiles:
            primary_win_gain = decision.geomean_gain
            sec_reasons = self._run_secondary_profile_guards(
                candidate_id,
                baseline_archive,
                candidate_archive,
                expected_baseline_hash or hashlib.sha256(baseline_archive.read_bytes()).hexdigest(),
                evidence_dir,
                eff_task,
            )
            if sec_reasons:
                decision = decision.model_copy(
                    update={
                        "accepted": False,
                        "reasons": [*decision.reasons, *sec_reasons],
                    }
                )
                if eff_task.enable_second_order_distillation:
                    self._maybe_distill_regime_seesaw(
                        candidate_id=candidate_id,
                        cand_row=cand_row,
                        primary_gain=primary_win_gain,
                        evidence_dir=evidence_dir,
                        eff_task=eff_task,
                    )
        (evidence_dir / "decision.json").write_text(
            decision.model_dump_json(indent=2),
            encoding="utf-8",
        )
        verify_gpu_hours = (verify_elapsed_sec / 3600.0) * float(
            eff_task.resolved_hardware_profile().world_size
        )
        if decision.accepted:
            self.archive.accept_candidate(
                candidate_id,
                str(evidence_dir),
                decision.geomean_gain,
                net_gate_ratio=decision.net_gate_ratio,
                metric_delta=decision.metric_delta,
                gpu_hours=verify_gpu_hours,
                gate_contract_json=gate_contract_json,
            )
            self.archive.record_fact_accepted_outcomes(getattr(self, "_last_injected_fact_ids", ()))
            accepted_row = self.archive.get_candidate(candidate_id)
            accepted_patch_raw = accepted_row.get("patch")
            if isinstance(accepted_patch_raw, (bytes, bytearray, memoryview)):
                accepted_patch_bytes = bytes(accepted_patch_raw)
            elif isinstance(accepted_patch_raw, str):
                accepted_patch_bytes = accepted_patch_raw.encode("utf-8")
            else:
                accepted_patch_bytes = b""
            if accepted_patch_bytes.strip():
                export_patch(
                    candidate_id=candidate_id,
                    patch=accepted_patch_bytes,
                    evidence_dir=evidence_dir,
                    source_root=candidate_archive,
                )
                if eff_task.auto_sync_accepted_branches:
                    sync_res = archive_accepted_patch(
                        archive=self.archive,
                        candidate_id=candidate_id,
                        patch=accepted_patch_bytes,
                        xengine_repo=eff_task.source_repo,
                        evidence_dir=evidence_dir,
                        branch_prefix=eff_task.auto_sync_branch_prefix,
                    )
                    if (
                        eff_task.enable_self_host_rollout
                        and self.self_host_driver is not None
                        and sync_res.synced
                        and sync_res.xengine_commit_sha
                    ):
                        rollout_cfg = SelfHostRolloutConfig(
                            enabled=True,
                            max_latency_regression_ratio=eff_task.self_host_rollout_max_latency_regression,
                        )
                        driver = self.self_host_driver
                        if isinstance(driver, HttpCanaryCommandDriver):
                            driver = driver.for_candidate_repo(Path(sync_res.xengine_repo))
                        rollout_receipt = execute_controlled_self_host_rollout(
                            candidate_id=candidate_id,
                            candidate_status=CandidateStatus.ACCEPTED,
                            branch_name=sync_res.branch_name,
                            target_commit_sha=sync_res.xengine_commit_sha,
                            driver=driver,
                            config=rollout_cfg,
                            evidence_dir=evidence_dir,
                        )
                        self.archive.record_self_host_rollout(rollout_receipt)
                        if (
                            rollout_receipt.status == "rolled_out"
                            and rollout_receipt.active_api_base
                        ):
                            self._active_proposer_api_base = rollout_receipt.active_api_base
                            if hasattr(self.proposer, "api_base"):
                                self.proposer.api_base = rollout_receipt.active_api_base.rstrip("/")
                        elif rollout_receipt.status == "rollback_failed":
                            # Stop further generations immediately: serving endpoint state is unknown.
                            self._active_proposer_api_base = ""
                            self._rollout_halted = True
                            self._rollout_halt_reason = "; ".join(rollout_receipt.reasons)
            if eff_task.enable_second_order_distillation:
                cand_row = accepted_row
                hw = eff_task.resolved_hardware_profile()
                dec_bytes = (evidence_dir / "decision.json").read_bytes()
                changed_files = list(_parse_changed_files_field(cand_row.get("changed_files")))
                recipe = distill_recipe_from_accepted_candidate(
                    candidate_id=candidate_id,
                    hypothesis=str(
                        cand_row.get("hypothesis") or cand_row.get("patch_summary") or ""
                    ),
                    metric_delta=decision.metric_delta,
                    geomean_gain=decision.geomean_gain,
                    changed_files=changed_files,
                    evidence_sha256=hashlib.sha256(dec_bytes).hexdigest(),
                    fingerprint=InvalidationFingerprint(
                        gpu_arch=hw.gpu_arch,
                        interconnect=hw.interconnect,
                        topology_key=hw.canonical_topology_key(),
                        runtime_tags=infer_runtime_tags_from_task(
                            eff_task.image, gpu_arch=hw.gpu_arch
                        ),
                    ),
                    model_family=eff_task.model_type,
                    primitive_id=str(cand_row.get("primitive_id") or "") or None,
                    niche_key=str(cand_row.get("niche_key") or ""),
                )
                added_recipes = FactLedger(eff_task.knowledge_dir).append_session_facts([recipe])
                if added_recipes:
                    (evidence_dir / "distilled-accepted-recipe.json").write_text(
                        added_recipes[0].model_dump_json(indent=2) + "\n",
                        encoding="utf-8",
                    )
            accepted_files = _parse_changed_files_field(accepted_row.get("changed_files"))
            self._record_scoped_experience(
                eff_task,
                candidate_id=candidate_id,
                outcome="accepted",
                summary=str(
                    accepted_row.get("patch_summary")
                    or accepted_row.get("hypothesis")
                    or f"{candidate_id} accepted"
                ),
                changed_files=accepted_files,
                metric_delta_pct=round(decision.geomean_gain * 100.0, 4),
            )
            return CandidateStatus.ACCEPTED

        reason = "; ".join(decision.reasons)
        self.archive.finish_candidate(
            candidate_id,
            CandidateStatus.VERIFY_REJECTED,
            str(evidence_dir),
            reason,
            geomean_gain=decision.geomean_gain,
            net_gate_ratio=decision.net_gate_ratio,
            metric_delta=decision.metric_delta,
            gpu_hours=verify_gpu_hours,
        )
        rejected_row = self.archive.get_candidate(candidate_id)
        self._record_scoped_experience(
            eff_task,
            candidate_id=candidate_id,
            outcome="rejected",
            summary=reason or str(rejected_row.get("hypothesis") or f"{candidate_id} rejected"),
            failure_category="verify_rejected",
            changed_files=_parse_changed_files_field(rejected_row.get("changed_files")),
            metric_delta_pct=round(decision.geomean_gain * 100.0, 4),
        )
        return CandidateStatus.VERIFY_REJECTED

    def _estimate_cold_verify_sec(self) -> float:
        """Estimate cold verify duration from observed `stage-costs.json` ledgers, falling back to task config."""
        evidence_dirs = self.archive.list_evidence_dirs()
        if not evidence_dirs:
            return self.task.mean_cold_verify_sec_estimate
        observed: list[float] = []
        for d in evidence_dirs:
            p = d / "stage-costs.json"
            if not p.is_file():
                continue
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            val = (payload.get("wall_s_by_stage") or {}).get("cold_verify")
            if isinstance(val, (int, float)) and float(val) > 0.0:
                observed.append(float(val))
        if not observed:
            return self.task.mean_cold_verify_sec_estimate
        return sum(observed) / len(observed)

    def _estimate_plane_success_probability(self, plane_value: str) -> float:
        """Laplace-smoothed historical acceptance probability for `plane_value`."""
        completed = 0
        accepted = 0
        for row in self.archive.list_candidates():
            if str(row.get("plane") or "") != plane_value:
                continue
            st = str(row.get("status") or "")
            if st == CandidateStatus.PROPOSED.value:
                continue
            completed += 1
            if st == CandidateStatus.ACCEPTED.value:
                accepted += 1
        return (accepted + 1.0) / (completed + 2.0)

    def _safe_record_loop_trajectory(
        self,
        *,
        candidate_id: str,
        parent_id: str | None,
        upstream_sha: str,
        status: CandidateStatus,
        evidence_dir: Path,
        reload_action: str = "",
        roi_score: float | None = None,
        error: str = "",
    ) -> None:
        """Append one structured trajectory record without ever disturbing candidate status."""
        try:
            row = self.archive.get_candidate(candidate_id)
            if roi_score is None and (evidence_dir / "candidate-roi.json").is_file():
                saved = json.loads((evidence_dir / "candidate-roi.json").read_bytes())
                if saved.get("candidate_id") == candidate_id:
                    roi_score = saved["expected_gain_per_gpu_hour"]
                    reload_action = saved["reload_action"]
            record = {
                "schema_version": "evolith.loop_trajectory.v1",
                "candidate_id": candidate_id,
                "parent_id": parent_id,
                "upstream_sha": upstream_sha,
                "status": status.value,
                "geomean_gain": float(row.get("geomean_gain") or 0.0),
                "proposer_backend": str(row.get("proposer_backend") or self.task.proposer_backend),
                "target_segment": str(row.get("target_segment") or ""),
                "expected_cut_us": row.get("expected_cut_us"),
                "plane": str(row.get("plane") or ""),
                "niche_key": str(row.get("niche_key") or ""),
                "changed_files": str(row.get("changed_files") or "[]"),
                "failure_reason": str(row.get("failure_reason") or error)[:400],
                "injected_fact_ids": list(getattr(self, "_last_injected_fact_ids", ())),
                "reload_action": reload_action,
                "roi_score": roi_score,
                "evidence_dir": str(evidence_dir),
            }
            traj_path = self.task.state_dir / "trajectories" / "loop_trajectories.jsonl"
            traj_path.parent.mkdir(parents=True, exist_ok=True)
            with traj_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        except Exception:
            pass

    def _safe_run_distillation(self, *, evidence_dir: Path | None = None) -> None:
        """Run second-order distillation without ever clobbering an already-finalized candidate verdict."""
        try:
            self._run_post_campaign_distillation()
        except Exception as exc:
            err_payload = {
                "type": type(exc).__name__,
                "error": str(exc),
            }
            target_dir = evidence_dir if evidence_dir is not None else self.task.state_dir
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "distillation-error.json").write_text(
                    json.dumps(err_payload, indent=2) + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass

    def _check_time_budget_cutoff(self, campaign_started_at: float) -> bool:
        if self.task.time_budget_sec is None:
            return False
        elapsed_s = time.monotonic() - campaign_started_at
        est_verify_s = self._estimate_cold_verify_sec()
        remaining_s = self.task.time_budget_sec - elapsed_s
        cutoff_reached = remaining_s < est_verify_s
        self.task.state_dir.mkdir(parents=True, exist_ok=True)
        (self.task.state_dir / "source-search-cutoff.json").write_text(
            json.dumps(
                {
                    "elapsed_sec": round(elapsed_s, 3),
                    "time_budget_sec": self.task.time_budget_sec,
                    "estimated_cold_verify_sec": round(est_verify_s, 3),
                    "remaining_sec": round(remaining_s, 3),
                    "cutoff_reached": cutoff_reached,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return cutoff_reached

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
                        regimes = [
                            WorkloadRegime.model_validate(r) for r in raw_reg.get("regimes", ())
                        ]
                        entries = [
                            RegimeOperatorShare.model_validate(e)
                            for e in raw_reg.get("entries", ())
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
            resolve_campaign(self.task.campaign)
            if campaign_mode not in ("", "none", "auto")
            else None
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

    def _enforce_monotonic_gate_contract(
        self,
        *,
        active_task: XEngineRSITask,
        active_campaign: CampaignSpec | None,
        campaign_decision: Any,
        tree_plan: TreeBranchPlan,
        upstream_sha: str,
        evidence_dir: Path,
    ) -> str:
        active_gate_contract, gate_contract_sha = build_gate_contract(active_task)
        active_gate_json = json.dumps(active_gate_contract, sort_keys=True, separators=(",", ":"))
        prior_incumbents = [
            inc
            for inc in self.archive.list_incumbents()
            if str(inc.get("event_kind") or "") in ("initial_anchor", "promotion", "rebase")
        ]
        if prior_incumbents:
            all_violations: list[str] = []
            for inc in prior_incumbents:
                try:
                    prev_contract = json.loads(str(inc.get("gate_contract_json") or "{}"))
                except ValueError:
                    prev_contract = {}
                if isinstance(prev_contract, dict) and prev_contract:
                    mono_ok, mono_violations = validate_monotonic_gate_contract(
                        prev_contract, active_gate_contract
                    )
                    if not mono_ok:
                        for v in mono_violations:
                            if v not in all_violations:
                                all_violations.append(v)
            if all_violations:
                raise MonotonicGateViolation(
                    "Monotonic gate contract violation vs historical incumbent envelope: "
                    + "; ".join(all_violations)
                )
        else:
            self.archive.ensure_initial_anchor(
                upstream_sha=upstream_sha,
                gate_contract_sha256=gate_contract_sha,
                gate_contract_json=active_gate_json,
            )
        write_gate_contract(active_task, evidence_dir)
        if active_campaign is not None:
            (evidence_dir / "campaign.json").write_text(
                json.dumps(
                    {
                        "campaign_id": active_campaign.campaign_id,
                        "priority_rank": active_campaign.priority_rank,
                        "title": active_campaign.title,
                        "primary_niche_key": active_campaign.primary_niche_key,
                        "allowed_roots": list(active_campaign.allowed_roots),
                        "complexity_free_lines": active_campaign.complexity_free_lines,
                        "max_changed_lines": active_campaign.max_changed_lines,
                        "selection_rationale": (
                            campaign_decision.rationale
                            if campaign_decision is not None
                            else tree_plan.rationale
                        ),
                        "ranked_candidates": (
                            list(campaign_decision.ranked_candidates)
                            if campaign_decision is not None
                            else []
                        ),
                        "capability_gap": (
                            campaign_decision.capability_gap
                            if campaign_decision is not None
                            else None
                        ),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return gate_contract_sha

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
        step_phase_map = build_step_phase_map(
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
                if describe else None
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
            float(raw_exp_gain)
            if raw_exp_gain is not None
            else float(active_task.min_geomean_gain)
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

    def _run_remote_screen_and_verify(
        self,
        *,
        candidate_id: str,
        candidate_dir: Path,
        baseline_archive: Path,
        baseline_hash: str,
        proposal: _ProposalOutcome,
        active_task: XEngineRSITask,
        evidence_dir: Path,
        costs: StageCostLedger,
        tracker: _GenerationTracker,
    ) -> CandidateStatus:
        patch_stats = proposal.patch_stats
        candidate_archive = proposal.candidate_archive
        if active_task.enable_xengine_hot_reload or self.hot_reload_client is not None:
            tracker.stage = "screen"
            costs.begin("xengine_hot_reload")
            self._run_resident_hot_reload_gate(
                candidate_id,
                patch_stats,
                baseline_archive,
                candidate_dir,
                evidence_dir,
                active_task,
            )
        tracker.stage = "preflight"
        costs.begin("preflight")
        self.remote.preflight()
        if active_task.enable_gpu_smoke and hasattr(self.remote, "gpu_smoke"):
            tracker.stage = "screen"
            costs.begin("gpu_smoke")
            self.remote.gpu_smoke(candidate_id, candidate_archive)
        if active_task.hot_prescreen_script is not None and hasattr(self.remote, "run_probe"):
            tracker.stage = "screen"
            costs.begin("hot_prescreen")
            self._run_hot_prescreen_and_gate(
                candidate_id,
                candidate_archive,
                evidence_dir,
                active_task,
            )
        tier0_client = (
            self._resolve_hot_screen_client(active_task)
            if active_task.enable_tier0_prescreen
            else None
        )
        tier0_passed_hot = False
        tier0_audit_rejected = False
        tier0_hot_parity_ok = True
        if tier0_client is not None:
            agreement_ledger = HotScreenAgreementLedger(active_task.hot_screen_agreement_path)
            ag_status = agreement_ledger.status()
            elig = evaluate_tier0_eligibility(
                patch_stats, baseline_root=baseline_archive, source_root=candidate_archive
            )
            if elig.eligible and not ag_status.circuit_broken:
                capabilities = tier0_client.call("ping")
                if capabilities.get("verified_patch_rollback") is not True or not capabilities.get(
                    "ok"
                ):
                    elig = elig.model_copy(
                        update={
                            "eligible": False,
                            "mode": "cold_container_required",
                            "reason": "Daemon lacks verified patch execution and rollback",
                        }
                    )
            (evidence_dir / "tier0-eligibility.json").write_text(
                json.dumps(
                    {
                        "eligibility": elig.model_dump(mode="json"),
                        "agreement_status": ag_status.model_dump(mode="json"),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if elig.eligible and not ag_status.circuit_broken:
                tracker.stage = "screen"
                costs.begin("tier0_prescreen")
                t0_metrics, t0_decision = run_workbench_tier0_prescreen(
                    candidate_id,
                    patch_stats,
                    rpc_client=tier0_client,
                    spec=Tier0MiniStackSpec(min_speedup_ratio=active_task.tier0_min_speedup),
                    evidence_dir=evidence_dir,
                )
                tier0_hot_parity_ok = t0_metrics.greedy_exact_match_rate >= 1.0
                if not t0_decision.passed_prescreen:
                    self._tier0_rejection_count += 1
                    interval = active_task.tier0_rejection_audit_interval
                    should_audit_rejection = (
                        interval > 0 and (self._tier0_rejection_count % interval == 0)
                    )
                    (evidence_dir / "tier0-rejection.json").write_text(
                        json.dumps(
                            {
                                "candidate_id": candidate_id,
                                "rejection_index": self._tier0_rejection_count,
                                "sampled_for_cold_audit": should_audit_rejection,
                                "speedup_ratio": t0_decision.speedup_ratio,
                                "reasons": list(t0_decision.reasons),
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if not should_audit_rejection:
                        self.archive.update_stage(
                            candidate_id,
                            "screen",
                            screen_gain=t0_decision.speedup_ratio - 1.0,
                            metric_delta=f"tier0[{t0_decision.speedup_ratio:.4f}x]",
                        )
                        raise ScreenRejectedError("; ".join(t0_decision.reasons))
                    tier0_audit_rejected = True
                else:
                    tier0_passed_hot = True

        def _record_tier0_agreement(
            *, cold_winner: bool, extra_error_text: str = ""
        ) -> None:
            cold_parity_ok = True
            text_blobs = [extra_error_text.lower()] if extra_error_text else []
            dec_file = evidence_dir / "decision.json"
            if dec_file.is_file():
                text_blobs.append(dec_file.read_text(encoding="utf-8", errors="replace").lower())
            combined = "\n".join(text_blobs)
            if (
                "exact_token_match_rate" in combined
                or "mismatch" in combined
                or "logit drift" in combined
            ):
                cold_parity_ok = False
            HotScreenAgreementLedger(active_task.hot_screen_agreement_path).record(
                HotScreenAgreementEntry(
                    candidate_id=candidate_id,
                    hot_screen_winner=tier0_passed_hot,
                    cold_validation_winner=cold_winner,
                    correctness_agreed=(tier0_hot_parity_ok == cold_parity_ok),
                )
            )

        slept_daemon = False
        if (tier0_passed_hot or tier0_audit_rejected) and tier0_client is not None:
            try:
                sleep_resp = tier0_client.call("sleep")
                slept_daemon = bool(sleep_resp.get("ok", False))
            except Exception:
                slept_daemon = False
        try:
            baseline_screen: Path | None = None
            if hasattr(self.remote, "screen_baseline"):
                tracker.stage = "baseline_screen"
                costs.begin("baseline_screen")
                baseline_screen = self.remote.screen_baseline(baseline_hash, baseline_archive)
            tracker.stage = "screen"
            costs.begin("screen")
            self.archive.update_stage(candidate_id, "screen")
            try:
                self._run_screen_and_gate(
                    candidate_id,
                    baseline_screen,
                    candidate_archive,
                    evidence_dir,
                    active_task=active_task,
                )
            except ScreenRejectedError as exc:
                if tier0_passed_hot or tier0_audit_rejected:
                    _record_tier0_agreement(cold_winner=False, extra_error_text=str(exc))
                raise
            tracker.stage = "verify"
            costs.begin("cold_verify")
            self.archive.update_stage(candidate_id, "verify")
            final_status = self._finalize_verification(
                candidate_id,
                baseline_archive,
                candidate_archive,
                proposal.source_hash,
                patch_stats.changed_lines,
                evidence_dir,
                active_task=active_task,
                expected_baseline_hash=baseline_hash,
            )
        finally:
            if slept_daemon and tier0_client is not None:
                try:
                    tier0_client.call("wake")
                except Exception:
                    pass

        if tier0_passed_hot or tier0_audit_rejected:
            _record_tier0_agreement(cold_winner=(final_status == CandidateStatus.ACCEPTED))
        if final_status == CandidateStatus.ACCEPTED and (
            active_task.enable_xengine_hot_reload or self.hot_reload_client is not None
        ):
            self._dead_symbol_blacklist(active_task).clear_on_incumbent_advance(candidate_id)
        return final_status

    def _handle_generation_error(
        self,
        *,
        candidate_id: str,
        parent_id: str | None,
        upstream_sha: str,
        evidence_dir: Path,
        costs: StageCostLedger,
        tracker: _GenerationTracker,
        error: Exception,
    ) -> tuple[CandidateStatus, bool]:
        is_fail_stop = isinstance(
            error, (RemotePreflightError, RemoteInfraError, MonotonicGateViolation)
        )
        if isinstance(error, FormalInconclusiveError):
            status = CandidateStatus.FORMAL_INCONCLUSIVE
        elif is_fail_stop:
            status = CandidateStatus.FAILED
        else:
            status = {
                "propose": CandidateStatus.LOCAL_REJECTED,
                "local": CandidateStatus.LOCAL_REJECTED,
                "screen": CandidateStatus.SCREEN_REJECTED,
            }.get(tracker.stage, CandidateStatus.FAILED)
        costs.finish(status.value, error=str(error))
        if isinstance(error, RedTeamRejectedError):
            fired_guards = extract_guard_rule_ids(str(error))
            if fired_guards:
                self.archive.record_guard_blocks(fired_guards)
        if isinstance(error, RedTeamRejectedError) and (
            "Coordinator-pinned spec file" in str(error)
            or "outside allowed_roots" in str(error)
        ):
            top_share = (
                max((o.measured_cost_share for o in tracker.workload_obs), default=0.10)
                if tracker.workload_obs
                else 0.10
            )
            touched = tracker.patch_stats.changed_files if tracker.patch_stats is not None else ()
            self.archive.record_envelope_gap(
                EnvelopeGap(
                    candidate_id=candidate_id,
                    target_engine="xengine",
                    plane=EvolutionPlane.L2_SCHEDULER,
                    category=EnvelopeGapCategory.PINNED_CONTRACT_BOUNDARY,
                    blocked_by_boundary=(touched[0] if touched else "pinned_spec_contract"),
                    attempted_optimization=str(error)[:240],
                    observed_bottleneck_share=min(1.0, max(0.0, top_share)),
                    required_rung="human_contract_extension",
                    files_involved=touched,
                )
            )
        self._write_failure(evidence_dir, error)
        self.archive.finish_candidate(candidate_id, status, str(evidence_dir), str(error))
        self._safe_record_loop_trajectory(
            candidate_id=candidate_id,
            parent_id=parent_id,
            upstream_sha=upstream_sha,
            status=status,
            evidence_dir=evidence_dir,
            reload_action=(
                tracker.impact_plan.recommended_action if tracker.impact_plan is not None else ""
            ),
            roi_score=(
                tracker.roi_est.expected_gain_per_gpu_hour if tracker.roi_est is not None else None
            ),
            error=str(error),
        )
        self._maybe_sync_gdrive(candidate_id, evidence_dir, tracker.active_task)
        should_stop = is_fail_stop or tracker.stage in {"preflight", "baseline_screen"}
        return status, should_stop

    def run(self) -> list[CandidateStatus]:
        self._enforce_rollout_safety_gate()
        statuses: list[CandidateStatus] = []
        campaign_started_at = time.monotonic()
        for _ in range(self.task.max_generations):
            if self._rollout_halted:
                break
            if self._check_time_budget_cutoff(campaign_started_at):
                break
            self._last_proposer_attestation = None
            generation = self.archive.next_generation()
            candidate_id = f"g{generation:04d}-{uuid.uuid4().hex[:8]}"
            upstream_sha = self._upstream_sha()
            if isinstance(self.remote, XEngineRemoteRunner):
                self.remote.pin_upstream(upstream_sha)
            lineage_ok, lineage_msg = self.archive.verify_baseline_lineage(upstream_sha)
            if not lineage_ok:
                raise RuntimeError(lineage_msg)
            parent_id = self.archive.current_parent(upstream_sha=upstream_sha)
            candidate_dir = self.workspace.create_candidate(
                candidate_id, self.archive.accepted_patches(upstream_sha=upstream_sha)
            )
            evidence_dir = self.task.state_dir / "evidence" / candidate_id
            evidence_dir.mkdir(parents=True, exist_ok=False)
            self._last_injected_fact_ids = ()
            self.archive.register_attempt(candidate_id, generation, parent_id, str(evidence_dir))
            try:
                world_size = int(self.task.resolved_hardware_profile().world_size)
            except Exception:
                world_size = 1
            costs = StageCostLedger(evidence_dir, candidate_id, world_size)
            costs.begin("propose")
            tracker = _GenerationTracker(active_task=self.task)
            try:
                if self.task.evokernels_repo is not None:
                    tracker.stage = "preflight"
                    hw = self.task.resolved_hardware_profile()
                    ek_spec = backend_from_engine_dir(hw.kernel_backend_dir)
                    identity = baseline_identity(
                        self.task.evokernels_repo,
                        self.task.upstream_dir,
                        backend=ek_spec.backend,
                    )
                    (evidence_dir / "evokernels-baseline.json").write_text(
                        json.dumps(
                            {
                                **identity,
                                "upstream_sha": upstream_sha,
                                "parent_id": parent_id,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    tracker.stage = "propose"
                blocked = self.archive.blocked_niches(
                    strike_limit=self.task.premise_strike_limit,
                    upstream_sha=upstream_sha,
                    parent_id=parent_id,
                    exclude_candidate_id=candidate_id,
                )
                tracker.workload_obs = self._observe_workload_signals(
                    candidate_dir=candidate_dir,
                    evidence_dir=evidence_dir,
                    blocked=blocked,
                )
                (
                    tree_plan,
                    active_campaign,
                    campaign_decision,
                    early_status,
                    should_break,
                ) = self._select_branch_and_campaign(
                    candidate_id=candidate_id,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    candidate_dir=candidate_dir,
                    evidence_dir=evidence_dir,
                    blocked=blocked,
                    workload_obs=tracker.workload_obs,
                )
                if should_break:
                    if early_status is not None:
                        statuses.append(early_status)
                    break

                active_task = apply_campaign_to_task(self.task, active_campaign)
                tracker.active_task = active_task
                gate_contract_sha = self._enforce_monotonic_gate_contract(
                    active_task=active_task,
                    active_campaign=active_campaign,
                    campaign_decision=campaign_decision,
                    tree_plan=tree_plan,
                    upstream_sha=upstream_sha,
                    evidence_dir=evidence_dir,
                )
                hw = active_task.resolved_hardware_profile()
                had_shm_allreduce = (
                    candidate_dir / f"{hw.kernel_backend_dir}/shm_allreduce.py"
                ).is_file()
                spec_pins = compute_spec_pins(candidate_dir, active_task.pinned_spec_files)
                baseline_archive = self.workspace.freeze_source(
                    candidate_dir, evidence_dir / "baseline.tar.gz"
                )
                baseline_hash = hashlib.sha256(baseline_archive.read_bytes()).hexdigest()
                scope = scope_key(active_task, baseline_hash)
                context = ResearchContext.capture(active_task, scope)
                if hasattr(self.proposer, "task"):
                    self.proposer.task = active_task
                if hasattr(self.remote, "task"):
                    self.remote.task = active_task

                (
                    candidate_dir,
                    scout_telemetry,
                    step_phase_map,
                    advisor_section,
                ) = self._prepare_scout_phase_map_and_advisor(
                    candidate_id=candidate_id,
                    generation=generation,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    candidate_dir=candidate_dir,
                    baseline_archive=baseline_archive,
                    baseline_hash=baseline_hash,
                    blocked=blocked,
                    context=context,
                    active_task=active_task,
                    active_campaign=active_campaign,
                    tree_plan=tree_plan,
                    evidence_dir=evidence_dir,
                )
                proposal = self._synthesize_candidate_proposal(
                    candidate_id=candidate_id,
                    generation=generation,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    candidate_dir=candidate_dir,
                    baseline_archive=baseline_archive,
                    baseline_hash=baseline_hash,
                    scope=scope,
                    context=context,
                    blocked=blocked,
                    active_task=active_task,
                    active_campaign=active_campaign,
                    tree_plan=tree_plan,
                    gate_contract_sha=gate_contract_sha,
                    spec_pins=spec_pins,
                    had_shm_allreduce=had_shm_allreduce,
                    scout_telemetry=scout_telemetry,
                    step_phase_map=step_phase_map,
                    advisor_section=advisor_section,
                    evidence_dir=evidence_dir,
                    world_size=world_size,
                    tracker=tracker,
                )
                tracker.stage = "local"
                costs.begin("build_local_gates")
                if proposal.effective_niche_key in blocked:
                    prior = blocked[proposal.effective_niche_key]
                    raise PremiseStrikeError(
                        f"Premise 2-strike circuit breaker tripped on `{proposal.effective_niche_key}` "
                        f"after {len(prior)} consecutive rejections (last: {prior[-1]})"
                    )
                self._run_local_gate_stack(
                    candidate_dir,
                    proposal.patch_stats,
                    active_task,
                    evidence_dir,
                    spec_pins=spec_pins,
                    had_shm_allreduce=had_shm_allreduce,
                    active_campaign=active_campaign,
                )
                if self.task.propose_only:
                    self.archive.update_stage(candidate_id, "preflight")
                    costs.finish(CandidateStatus.PROPOSED.value)
                    self._safe_record_loop_trajectory(
                        candidate_id=candidate_id,
                        parent_id=parent_id,
                        upstream_sha=upstream_sha,
                        status=CandidateStatus.PROPOSED,
                        evidence_dir=evidence_dir,
                        reload_action=tracker.impact_plan.recommended_action,
                        roi_score=tracker.roi_est.expected_gain_per_gpu_hour,
                    )
                    statuses.append(CandidateStatus.PROPOSED)
                    continue

                final_status = self._run_remote_screen_and_verify(
                    candidate_id=candidate_id,
                    candidate_dir=candidate_dir,
                    baseline_archive=baseline_archive,
                    baseline_hash=baseline_hash,
                    proposal=proposal,
                    active_task=active_task,
                    evidence_dir=evidence_dir,
                    costs=costs,
                    tracker=tracker,
                )
                costs.finish(final_status.value)
                self._safe_record_loop_trajectory(
                    candidate_id=candidate_id,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    status=final_status,
                    evidence_dir=evidence_dir,
                    reload_action=tracker.impact_plan.recommended_action,
                    roi_score=tracker.roi_est.expected_gain_per_gpu_hour,
                )
                self._maybe_sync_gdrive(candidate_id, evidence_dir, active_task)
                statuses.append(final_status)
                if (
                    self.task.enable_second_order_distillation
                    and not self.task.propose_only
                    and (final_status == CandidateStatus.ACCEPTED or len(statuses) % 4 == 0)
                ):
                    self._safe_run_distillation(evidence_dir=evidence_dir)
                if self._rollout_halted:
                    break
            except Exception as error:
                status, should_stop = self._handle_generation_error(
                    candidate_id=candidate_id,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha,
                    evidence_dir=evidence_dir,
                    costs=costs,
                    tracker=tracker,
                    error=error,
                )
                statuses.append(status)
                if should_stop:
                    break
        if self.task.enable_second_order_distillation and not self.task.propose_only:
            self._safe_run_distillation()
        return statuses

    def _distill_scout_probe_facts(
        self,
        *,
        candidate_id: str,
        scout_json_path: Path,
        candidate_dir: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        raw_bytes = scout_json_path.read_bytes()
        ev_sha = hashlib.sha256(raw_bytes).hexdigest()
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        if not isinstance(payload, dict):
            return
        hw = active_task.resolved_hardware_profile()
        fp = build_xengine_invalidation_fingerprint(
            candidate_dir,
            gpu_arch=hw.gpu_arch,
            interconnect=hw.interconnect,
            topology_key=hw.canonical_topology_key(),
            watched_files=(hw.overlay_script, f"{hw.kernel_backend_dir}/shm_allreduce.py"),
            runtime_tags=infer_runtime_tags_from_task(active_task.image, gpu_arch=hw.gpu_arch),
        )
        facts = distill_facts_from_scout_telemetry(
            payload,
            evidence_sha256=ev_sha,
            candidate_id=candidate_id,
            fingerprint=fp,
            scope_roots=active_task.allowed_roots,
        )
        if facts:
            added = FactLedger(active_task.knowledge_dir).append_session_facts(facts)
            (evidence_dir / "distilled-scout-facts.json").write_text(
                json.dumps([f.model_dump(mode="json") for f in added], indent=2) + "\n",
                encoding="utf-8",
            )

    def _maybe_distill_regime_seesaw(
        self,
        *,
        candidate_id: str,
        cand_row: dict[str, object],
        primary_gain: float,
        evidence_dir: Path,
        eff_task: XEngineRSITask,
    ) -> None:
        hw = eff_task.resolved_hardware_profile()
        fp = build_xengine_invalidation_fingerprint(
            eff_task.upstream_dir if eff_task.upstream_dir.is_dir() else None,
            gpu_arch=hw.gpu_arch,
            interconnect=hw.interconnect,
            topology_key=hw.canonical_topology_key(),
            runtime_tags=infer_runtime_tags_from_task(eff_task.image, gpu_arch=hw.gpu_arch),
        )
        niche = str(cand_row.get("niche_key") or "(plane=auto,target=deepseek_v41)")
        distilled = []
        for prof_key in eff_task.secondary_benchmark_profiles:
            sec_file = evidence_dir / f"secondary-{prof_key}-decision.json"
            if not sec_file.is_file():
                continue
            raw_bytes = sec_file.read_bytes()
            sec_data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            if not isinstance(sec_data, dict) or sec_data.get("accepted", True):
                continue
            sec_gain = float(sec_data.get("geomean_gain") or 0.0)
            fact = distill_fact_from_regime_seesaw(
                candidate_id=candidate_id,
                niche_key=niche,
                primary_profile=eff_task.benchmark_profile,
                primary_gain=primary_gain,
                regressed_profile=prof_key,
                regressed_gain=sec_gain,
                evidence_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                fingerprint=fp,
                scope_roots=eff_task.allowed_roots,
            )
            if fact is not None:
                distilled.append(fact)
        if distilled:
            added = FactLedger(eff_task.knowledge_dir).append_session_facts(distilled)
            (evidence_dir / "distilled-regime-facts.json").write_text(
                json.dumps([f.model_dump(mode="json") for f in added], indent=2) + "\n",
                encoding="utf-8",
            )

    def _run_post_campaign_distillation(self) -> None:
        hw = self.task.resolved_hardware_profile()
        fp = build_xengine_invalidation_fingerprint(
            self.task.upstream_dir if self.task.upstream_dir.is_dir() else None,
            gpu_arch=hw.gpu_arch,
            interconnect=hw.interconnect,
            topology_key=hw.canonical_topology_key(),
            runtime_tags=infer_runtime_tags_from_task(self.task.image, gpu_arch=hw.gpu_arch),
        )
        ledger = FactLedger(self.task.knowledge_dir)
        two_strike_facts = distill_facts_from_two_strike_niches(
            self.archive.list_candidates(),
            fingerprint=fp,
            scope_roots=self.task.allowed_roots,
        )
        if two_strike_facts:
            ledger.append_session_facts(two_strike_facts)

        promo_report = run_evening_gate_promotion(
            self.archive,
            registry_path=self.task.distilled_guards_path,
            report_path=self.task.state_dir / "evening-gate-promotion-report.json",
            upstream_dir=self.task.upstream_dir if self.task.upstream_dir.is_dir() else None,
            gpu_arch=hw.gpu_arch,
        )
        roi_summary = self.archive.list_knowledge_roi()
        dead_fact_ids = tuple(str(x) for x in (roi_summary.get("dead_fact_ids") or ()))
        fact_roi_scores: dict[str, float] = {}
        for item in roi_summary.get("facts") or ():
            if isinstance(item, dict) and item.get("item_id"):
                inj = max(1, int(item.get("injected_count") or 0))
                acc = int(item.get("accepted_after_inject_count") or 0)
                fact_roi_scores[str(item["item_id"])] = acc / inj
        compaction = ledger.compact_epoch(
            promoted_guard_ids=promo_report.promoted_rule_ids,
            superseded_subjects=promo_report.superseded_fact_subjects,
            dead_fact_ids=dead_fact_ids,
            fact_roi_scores=fact_roi_scores,
        )
        (self.task.state_dir / "knowledge-compaction-report.json").write_text(
            compaction.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        rfcs = synthesize_capability_unlock_rfcs(self.archive.list_envelope_gaps())
        if rfcs:
            save_capability_unlock_rfcs(
                rfcs,
                self.task.state_dir / "capability-unlock-rfcs.json",
            )
        stage_summary = summarize_stage_costs(self.archive.list_evidence_dirs())
        stage_summary["estimated_cold_verify_sec"] = round(self._estimate_cold_verify_sec(), 3)
        (self.task.state_dir / "stage-costs-summary.json").write_text(
            json.dumps(stage_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        recorded_sessions = self.archive.list_proposer_attestations()
        flywheel = evaluate_self_hosting_flywheel(recorded_sessions)
        (self.task.state_dir / "self-hosting-flywheel.json").write_text(
            json.dumps(
                {
                    "total_sessions": flywheel.total_sessions,
                    "self_hosted_sessions": flywheel.self_hosted_sessions,
                    "unverified_openai_sessions": flywheel.unverified_openai_sessions,
                    "legacy_unknown_sessions": flywheel.legacy_unknown_sessions,
                    "failed_sessions": flywheel.failed_sessions,
                    "self_hosted_ratio": round(flywheel.self_hosted_ratio, 4),
                    "target_ratio": flywheel.target_ratio,
                    "meets_target": flywheel.meets_target,
                    "attested_engine_versions": list(flywheel.attested_engine_versions),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rsi_flywheel_metrics = build_rsi_flywheel_summary(self.archive)
        (self.task.state_dir / "rsi-flywheel-metrics.json").write_text(
            rsi_flywheel_metrics.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    def resume(self, candidate_id: str) -> CandidateStatus:
        """
        Resumes an interrupted remote screen/verify candidate from its frozen
        `baseline.tar.gz` and `candidate.tar.gz` archives and round-level checkpoints.
        """
        self._enforce_rollout_safety_gate()
        row = self.archive.get_candidate(candidate_id)
        if str(row["status"]) not in {
            CandidateStatus.PROPOSED.value,
            CandidateStatus.FAILED.value,
        }:
            return CandidateStatus(str(row["status"]))

        expected_parent = row.get("parent_id") or None
        row_upstream = str(row.get("upstream_sha") or "")
        if isinstance(self.remote, XEngineRemoteRunner):
            self.remote.pin_upstream(row_upstream)
        elif not row_upstream:
            row_upstream = self._upstream_sha()
        current_parent = self.archive.current_parent(upstream_sha=row_upstream)
        if expected_parent != current_parent:
            raise RuntimeError(
                f"Cannot resume {candidate_id}: lineage parent moved from "
                f"{expected_parent} to {current_parent}"
            )

        evidence_raw = str(row["evidence_dir"] or "")
        evidence_dir = (
            Path(evidence_raw) if evidence_raw else self.task.state_dir / "evidence" / candidate_id
        )
        baseline_archive = evidence_dir / "baseline.tar.gz"
        candidate_archive = evidence_dir / "candidate.tar.gz"
        if not baseline_archive.is_file() or not candidate_archive.is_file():
            raise FileNotFoundError(f"Frozen archives missing for {candidate_id} in {evidence_dir}")

        expected_hash = str(row["source_hash"] or "")
        actual_hash = hashlib.sha256(candidate_archive.read_bytes()).hexdigest()
        if not expected_hash or actual_hash != expected_hash:
            raise RuntimeError("candidate source hash mismatch on resume")

        baseline_hash = hashlib.sha256(baseline_archive.read_bytes()).hexdigest()
        expected_baseline_hash = str(row.get("baseline_hash") or "")
        if expected_baseline_hash and baseline_hash != expected_baseline_hash:
            raise RuntimeError("baseline source hash mismatch on resume")

        campaign_selector = self.task.campaign
        campaign_file = evidence_dir / "campaign.json"
        if campaign_file.is_file():
            try:
                saved = json.loads(campaign_file.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and isinstance(saved.get("campaign_id"), str):
                    campaign_selector = saved["campaign_id"]
            except ValueError:
                pass
        active_campaign = resolve_campaign(campaign_selector)
        active_task = apply_campaign_to_task(self.task, active_campaign)
        expected_gate_sha = str(row.get("gate_contract_sha256") or "")
        if (
            expected_gate_sha
            or (evidence_dir / "gate-contract.json").is_file()
            or active_task.stock_noise_floor_path is not None
        ):
            verify_gate_contract(active_task, evidence_dir, expected_sha256=expected_gate_sha)
        verify_frozen_run(evidence_dir, active_task, row)

        changed_lines = int(row.get("changed_lines") or 0)
        self._last_injected_fact_ids = ()
        injected_facts_file = evidence_dir / "injected-facts.json"
        if injected_facts_file.is_file():
            try:
                loaded_ids = json.loads(injected_facts_file.read_text(encoding="utf-8"))
                if isinstance(loaded_ids, list):
                    self._last_injected_fact_ids = tuple(str(x) for x in loaded_ids if x)
            except ValueError:
                self._last_injected_fact_ids = ()
        try:
            _ws = int(active_task.resolved_hardware_profile().world_size)
        except Exception:
            _ws = 1
        costs = StageCostLedger(evidence_dir, candidate_id, _ws)
        stage = "preflight"
        costs.begin("preflight")
        try:
            screen_metrics = evidence_dir / "screen-metrics.json"
            all_verify_cached = (
                screen_metrics.is_file()
                and isinstance(self.remote, XEngineRemoteRunner)
                and self.remote.has_cached_verification(evidence_dir)
            )
            if not all_verify_cached:
                self.remote.preflight()
            if not screen_metrics.is_file():
                if active_task.enable_gpu_smoke and hasattr(self.remote, "gpu_smoke"):
                    stage = "screen"
                    costs.begin("gpu_smoke")
                    self.remote.gpu_smoke(candidate_id, candidate_archive)
                if active_task.hot_prescreen_script is not None and hasattr(
                    self.remote, "run_probe"
                ):
                    stage = "screen"
                    costs.begin("hot_prescreen")
                    self._run_hot_prescreen_and_gate(
                        candidate_id,
                        candidate_archive,
                        evidence_dir,
                        active_task,
                    )
                baseline_screen: Path | None = None
                if hasattr(self.remote, "screen_baseline"):
                    stage = "baseline_screen"
                    costs.begin("baseline_screen")
                    baseline_screen = self.remote.screen_baseline(baseline_hash, baseline_archive)
                stage = "screen"
                costs.begin("screen")
                self._run_screen_and_gate(
                    candidate_id,
                    baseline_screen,
                    candidate_archive,
                    evidence_dir,
                    active_task=active_task,
                )
            else:
                stage = "screen"
                self._evaluate_public_screen(
                    candidate_id,
                    screen_metrics,
                    self._find_cached_baseline_screen(baseline_hash),
                    evidence_dir,
                    active_task,
                )

            stage = "verify"
            costs.begin("cold_verify")
            self.archive.update_stage(candidate_id, "verify")
            resumed_status = self._finalize_verification(
                candidate_id,
                baseline_archive,
                candidate_archive,
                expected_hash,
                changed_lines,
                evidence_dir,
                active_task=active_task,
                expected_baseline_hash=baseline_hash,
            )
            costs.finish(resumed_status.value)
            self._safe_record_loop_trajectory(
                candidate_id=candidate_id,
                parent_id=expected_parent,
                upstream_sha=row_upstream,
                status=resumed_status,
                evidence_dir=evidence_dir,
            )
            if self.task.enable_second_order_distillation and not self.task.propose_only:
                self._safe_run_distillation(evidence_dir=evidence_dir)
            self._maybe_sync_gdrive(candidate_id, evidence_dir, active_task)
            return resumed_status
        except Exception as error:
            status = (
                CandidateStatus.FAILED
                if isinstance(error, (RemotePreflightError, RemoteInfraError))
                else (
                    CandidateStatus.SCREEN_REJECTED if stage == "screen" else CandidateStatus.FAILED
                )
            )
            costs.finish(status.value, error=str(error))
            self._write_failure(evidence_dir, error)
            self.archive.finish_candidate(candidate_id, status, str(evidence_dir), str(error))
            self._safe_record_loop_trajectory(
                candidate_id=candidate_id, parent_id=expected_parent, upstream_sha=row_upstream,
                status=status, evidence_dir=evidence_dir, error=str(error),
            )
            self._maybe_sync_gdrive(candidate_id, evidence_dir, active_task)
            return status

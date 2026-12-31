from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from evolith.core.hot_screen_rpc import HotScreenClientProtocol
from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger
from evolith.core.xengine_hot_reload import DeadSymbolBlacklist, XEngineHotReloadClientProtocol
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.campaigns import CampaignSpec
from evolith.xengine.dispatch_verifier import run_dispatch_verification
from evolith.xengine.divide_conquer import JudgeCallback, ProposerFactory
from evolith.xengine.formal_verifier import run_formal_verification
from evolith.xengine.gates import run_local_gates
from evolith.xengine.loop import _gates, _lifecycle, _propose
from evolith.xengine.loop._types import (
    MonotonicGateViolation,
    ScreenRejectedError,
    _GenerationTracker,
    _parse_changed_files_field,
    _ProposalOutcome,
)
from evolith.xengine.profiling import StepPhaseMap, build_step_phase_map
from evolith.xengine.proposer import build_proposer
from evolith.xengine.redteam import run_redteam_gate
from evolith.xengine.remote import XEngineRemoteRunner
from evolith.xengine.research import ResearchContext
from evolith.xengine.self_host_rollout import SelfHostEngineDriver
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.stage_costs import StageCostLedger
from evolith.xengine.task import CandidateStatus, PatchStats, XEngineRSITask
from evolith.xengine.tree_search import TreeBranchPlan
from evolith.xengine.workspace import XEngineWorkspace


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
        self._last_injected_fact_ids: tuple[str, ...] = ()
        self._session_lock = threading.Lock()
        self._tier0_rejection_count = 0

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
        return _propose._record_proposer_invocation(
            self,
            proposer_obj,
            evidence_dir,
            task_ref=task_ref,
            candidate_id=candidate_id,
            generation=generation,
            role=role,
            outcome=outcome,
            wall_s=wall_s,
            error=error,
        )

    def _make_worker_proposer(self, worker_task: XEngineRSITask) -> Any:
        return _propose._make_worker_proposer(self, worker_task)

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
        return _propose._prompt(
            self,
            parent_id,
            candidate_dir,
            baseline_hash,
            blocked_niches,
            active_task,
            active_campaign,
            scout_telemetry,
            allow_scout_probe,
            exclude_candidate_id,
            phase_map,
            surgical_repair_section,
            advisor_section,
            upstream_sha,
            context,
        )

    def _experience_scope(self, eff_task: XEngineRSITask) -> ExperienceScopeKey:
        return _propose._experience_scope(self, eff_task)

    def _scoped_ledger(self, eff_task: XEngineRSITask) -> ScopedExperienceLedger:
        return _propose._scoped_ledger(self, eff_task)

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
        return _propose._record_scoped_experience(
            self,
            eff_task,
            candidate_id=candidate_id,
            outcome=outcome,
            summary=summary,
            failure_category=failure_category,
            changed_files=changed_files,
            metric_delta_pct=metric_delta_pct,
        )

    def _write_failure(self, evidence_dir: Path, error: Exception) -> None:
        return _propose._write_failure(self, evidence_dir, error)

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
        return _propose._propose_and_capture(
            self,
            candidate_dir,
            prompt,
            evidence_dir,
            active_task,
            seed_patch,
            candidate_id=candidate_id,
            generation=generation,
            upstream_sha=upstream_sha,
            role=role,
        )

    def _observe_workload_signals(
        self, *, candidate_dir: Path, evidence_dir: Path, blocked: dict[str, list[str]]
    ) -> list[Any]:
        return _propose._observe_workload_signals(
            self, candidate_dir=candidate_dir, evidence_dir=evidence_dir, blocked=blocked
        )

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
        return _propose._select_branch_and_campaign(
            self,
            candidate_id=candidate_id,
            parent_id=parent_id,
            upstream_sha=upstream_sha,
            candidate_dir=candidate_dir,
            evidence_dir=evidence_dir,
            blocked=blocked,
            workload_obs=workload_obs,
        )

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
        return _propose._prepare_scout_phase_map_and_advisor(
            self,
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
        return _propose._synthesize_candidate_proposal(
            self,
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

    def _enforce_rollout_safety_gate(self) -> None:
        return _gates._enforce_rollout_safety_gate(self)

    def _resolve_hot_screen_client(
        self, active_task: XEngineRSITask
    ) -> HotScreenClientProtocol | None:
        return _gates._resolve_hot_screen_client(self, active_task)

    def _resolve_hot_reload_client(
        self, active_task: XEngineRSITask
    ) -> XEngineHotReloadClientProtocol | None:
        return _gates._resolve_hot_reload_client(self, active_task)

    def _dead_symbol_blacklist(self, active_task: XEngineRSITask) -> DeadSymbolBlacklist:
        return _gates._dead_symbol_blacklist(self, active_task)

    def _run_resident_hot_reload_gate(
        self,
        candidate_id: str,
        patch_stats: PatchStats,
        baseline_archive: Path,
        candidate_dir: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        return _gates._run_resident_hot_reload_gate(
            self,
            candidate_id,
            patch_stats,
            baseline_archive,
            candidate_dir,
            evidence_dir,
            active_task,
        )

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
        return _gates._run_local_gate_stack(
            self,
            target_dir,
            patch_stats,
            active_task,
            evidence_dir,
            spec_pins=spec_pins,
            had_shm_allreduce=had_shm_allreduce,
            active_campaign=active_campaign,
        )

    def _upstream_sha(self) -> str:
        return _gates._upstream_sha(self)

    def _maybe_sync_gdrive(
        self, candidate_id: str, evidence_dir: Path, active_task: XEngineRSITask | None = None
    ) -> None:
        return _gates._maybe_sync_gdrive(self, candidate_id, evidence_dir, active_task)

    def _find_cached_baseline_screen(self, baseline_hash: str | None = None) -> Path | None:
        return _gates._find_cached_baseline_screen(self, baseline_hash)

    def _find_latest_candidate_screen(self, parent_id: str | None) -> Path | None:
        return _gates._find_latest_candidate_screen(self, parent_id)

    def _run_hot_prescreen_and_gate(
        self,
        candidate_id: str,
        candidate_archive: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        return _gates._run_hot_prescreen_and_gate(
            self, candidate_id, candidate_archive, evidence_dir, active_task
        )

    def _run_secondary_profile_guards(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        baseline_hash: str,
        evidence_dir: Path,
        eff_task: XEngineRSITask,
    ) -> list[str]:
        return _gates._run_secondary_profile_guards(
            self,
            candidate_id,
            baseline_archive,
            candidate_archive,
            baseline_hash,
            evidence_dir,
            eff_task,
        )

    def _run_screen_and_gate(
        self,
        candidate_id: str,
        baseline_screen: Path | None,
        candidate_archive: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask | None = None,
    ) -> None:
        return _gates._run_screen_and_gate(
            self, candidate_id, baseline_screen, candidate_archive, evidence_dir, active_task
        )

    def _evaluate_public_screen(
        self,
        candidate_id: str,
        screen_metrics: Path,
        baseline_screen: Path | None,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        return _gates._evaluate_public_screen(
            self, candidate_id, screen_metrics, baseline_screen, evidence_dir, active_task
        )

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
        return _gates._finalize_verification(
            self,
            candidate_id,
            baseline_archive,
            candidate_archive,
            source_hash,
            changed_lines,
            evidence_dir,
            active_task,
            expected_baseline_hash,
        )

    def _estimate_cold_verify_sec(self) -> float:
        return _gates._estimate_cold_verify_sec(self)

    def _estimate_plane_success_probability(self, plane_value: str) -> float:
        return _gates._estimate_plane_success_probability(self, plane_value)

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
        return _gates._enforce_monotonic_gate_contract(
            self,
            active_task=active_task,
            active_campaign=active_campaign,
            campaign_decision=campaign_decision,
            tree_plan=tree_plan,
            upstream_sha=upstream_sha,
            evidence_dir=evidence_dir,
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
        return _gates._run_remote_screen_and_verify(
            self,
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
        return _lifecycle._safe_record_loop_trajectory(
            self,
            candidate_id=candidate_id,
            parent_id=parent_id,
            upstream_sha=upstream_sha,
            status=status,
            evidence_dir=evidence_dir,
            reload_action=reload_action,
            roi_score=roi_score,
            error=error,
        )

    def _safe_run_distillation(self, *, evidence_dir: Path | None = None) -> None:
        return _lifecycle._safe_run_distillation(self, evidence_dir=evidence_dir)

    def _check_time_budget_cutoff(self, campaign_started_at: float) -> bool:
        return _lifecycle._check_time_budget_cutoff(self, campaign_started_at)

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
        return _lifecycle._handle_generation_error(
            self,
            candidate_id=candidate_id,
            parent_id=parent_id,
            upstream_sha=upstream_sha,
            evidence_dir=evidence_dir,
            costs=costs,
            tracker=tracker,
            error=error,
        )

    def run(self) -> list[CandidateStatus]:
        return _lifecycle.run(self)

    def _distill_scout_probe_facts(
        self,
        *,
        candidate_id: str,
        scout_json_path: Path,
        candidate_dir: Path,
        evidence_dir: Path,
        active_task: XEngineRSITask,
    ) -> None:
        return _lifecycle._distill_scout_probe_facts(
            self,
            candidate_id=candidate_id,
            scout_json_path=scout_json_path,
            candidate_dir=candidate_dir,
            evidence_dir=evidence_dir,
            active_task=active_task,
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
        return _lifecycle._maybe_distill_regime_seesaw(
            self,
            candidate_id=candidate_id,
            cand_row=cand_row,
            primary_gain=primary_gain,
            evidence_dir=evidence_dir,
            eff_task=eff_task,
        )

    def _run_post_campaign_distillation(self) -> None:
        return _lifecycle._run_post_campaign_distillation(self)

    def resume(self, candidate_id: str) -> CandidateStatus:
        return _lifecycle.resume(self, candidate_id)


__all__ = [
    "MonotonicGateViolation",
    "ScreenRejectedError",
    "XEngineRSILoop",
    "_GenerationTracker",
    "_ProposalOutcome",
    "_parse_changed_files_field",
    "build_step_phase_map",
    "run_dispatch_verification",
    "run_formal_verification",
    "run_local_gates",
    "run_redteam_gate",
]

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evolith.core.envelope import (
    EnvelopeGap,
    EnvelopeGapCategory,
    save_capability_unlock_rfcs,
    synthesize_capability_unlock_rfcs,
)
from evolith.core.guard_dsl import extract_guard_rule_ids
from evolith.core.knowledge import (
    FactLedger,
    distill_fact_from_regime_seesaw,
    distill_facts_from_scout_telemetry,
    distill_facts_from_two_strike_niches,
)
from evolith.models import EvolutionPlane
from evolith.xengine.campaigns import (
    apply_campaign_to_task,
    resolve_campaign,
)
from evolith.xengine.evokernels import backend_from_engine_dir, baseline_identity
from evolith.xengine.formal_verifier import (
    FormalInconclusiveError,
)
from evolith.xengine.frozen_run import verify_frozen_run
from evolith.xengine.gate_promoter import run_evening_gate_promotion
from evolith.xengine.gates import (
    verify_gate_contract,
)
from evolith.xengine.loop._types import (
    MonotonicGateViolation,
    _GenerationTracker,
)
from evolith.xengine.memory_ring import (
    build_xengine_invalidation_fingerprint,
    infer_runtime_tags_from_task,
)
from evolith.xengine.meta_eval import build_rsi_flywheel_summary
from evolith.xengine.redteam import (
    PremiseStrikeError,
    RedTeamRejectedError,
    compute_spec_pins,
)
from evolith.xengine.remote import (
    RemoteInfraError,
    RemotePreflightError,
    XEngineRemoteRunner,
)
from evolith.xengine.research import (
    ResearchContext,
    scope_key,
)
from evolith.xengine.shadow_calibration import (
    evaluate_self_hosting_flywheel,
)
from evolith.xengine.stage_costs import StageCostLedger, summarize_stage_costs
from evolith.xengine.task import (
    CandidateStatus,
    XEngineRSITask,
)

if TYPE_CHECKING:
    from evolith.xengine.loop import XEngineRSILoop


def _loop_pkg() -> Any:
    import sys

    return sys.modules["evolith.xengine.loop"]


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


def _safe_run_distillation(self: XEngineRSILoop, *, evidence_dir: Path | None = None) -> None:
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


def _check_time_budget_cutoff(self: XEngineRSILoop, campaign_started_at: float) -> bool:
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
        "Coordinator-pinned spec file" in str(error) or "outside allowed_roots" in str(error)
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


def run(self: XEngineRSILoop) -> list[CandidateStatus]:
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


def _run_post_campaign_distillation(self: XEngineRSILoop) -> None:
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


def resume(self: XEngineRSILoop, candidate_id: str) -> CandidateStatus:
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
            if active_task.hot_prescreen_script is not None and hasattr(self.remote, "run_probe"):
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
            else (CandidateStatus.SCREEN_REJECTED if stage == "screen" else CandidateStatus.FAILED)
        )
        costs.finish(status.value, error=str(error))
        self._write_failure(evidence_dir, error)
        self.archive.finish_candidate(candidate_id, status, str(evidence_dir), str(error))
        self._safe_record_loop_trajectory(
            candidate_id=candidate_id,
            parent_id=expected_parent,
            upstream_sha=row_upstream,
            status=status,
            evidence_dir=evidence_dir,
            error=str(error),
        )
        self._maybe_sync_gdrive(candidate_id, evidence_dir, active_task)
        return status

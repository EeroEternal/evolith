from __future__ import annotations

import hashlib
import json
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evolith.core.hot_screen_rpc import HotScreenClientProtocol, HotScreenRpcClient
from evolith.core.knowledge import (
    FactLedger,
    InvalidationFingerprint,
    distill_recipe_from_accepted_candidate,
)
from evolith.core.regime import PrecisionTrack
from evolith.core.xengine_hot_reload import (
    DeadSymbolBlacklist,
    XEngineHotReloadClient,
    XEngineHotReloadClientProtocol,
    classify_xengine_patch_from_archive,
    run_resident_hot_reload_screen,
)
from evolith.xengine.campaigns import (
    CampaignSpec,
)
from evolith.xengine.gates import (
    build_gate_contract,
    evaluate_candidate,
    evaluate_hot_prescreen,
    evaluate_screen,
    evaluate_secondary_guard,
    load_benchmark,
    validate_monotonic_gate_contract,
    verification_receipt_errors,
    verify_gate_contract,
    write_gate_contract,
)
from evolith.xengine.loop._types import (
    MonotonicGateViolation,
    ScreenRejectedError,
    _GenerationTracker,
    _parse_changed_files_field,
    _ProposalOutcome,
)
from evolith.xengine.memory_ring import (
    infer_runtime_tags_from_task,
)
from evolith.xengine.promotion import (
    archive_accepted_patch,
    export_patch,
)
from evolith.xengine.remote import (
    XEngineRemoteRunner,
)
from evolith.xengine.research import (
    screen_result,
)
from evolith.xengine.self_host_rollout import (
    HttpCanaryCommandDriver,
    SelfHostRolloutConfig,
    SelfHostRolloutHaltedError,
    execute_controlled_self_host_rollout,
)
from evolith.xengine.stage_costs import StageCostLedger
from evolith.xengine.task import (
    CandidateStatus,
    PatchStats,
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
    TreeBranchPlan,
)

if TYPE_CHECKING:
    from evolith.xengine.loop import XEngineRSILoop


def _loop_pkg() -> Any:
    import sys

    return sys.modules["evolith.xengine.loop"]


def _enforce_rollout_safety_gate(self: XEngineRSILoop) -> None:
    """Fail closed before initiating any proposal or resume if `rollback_failed` is unresolved."""
    if self._rollout_halted:
        raise SelfHostRolloutHaltedError(
            f"[Evolith-Rollout-Halt] Evolution halted after rollback_failed: "
            f"{self._rollout_halt_reason or 'serving endpoint state unknown'} | "
            "Fix: verify endpoint restoration via `verify_and_record_rollout_recovery()` and append a `recovered` receipt."
        )
    unresolved = self.archive.latest_unresolved_rollout_failure(self._active_proposer_api_base)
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


def _resolve_hot_screen_client(self, active_task: XEngineRSITask) -> HotScreenClientProtocol | None:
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


def _dead_symbol_blacklist(
    self: XEngineRSILoop, active_task: XEngineRSITask
) -> DeadSymbolBlacklist:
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
    _loop_pkg().run_redteam_gate(
        target_dir,
        patch_stats,
        active_task,
        evidence_dir,
        expected_pins=spec_pins,
    )
    _loop_pkg().run_dispatch_verification(target_dir, evidence_dir)
    has_shm_now = (target_dir / f"{hw.kernel_backend_dir}/shm_allreduce.py").is_file()
    enforce_vs1_ledger = bool(
        active_campaign is not None
        and active_campaign.campaign_id
        in {"xe-ledger-locked", "t2-1-step-overlap", "t2-4-agent-adaptive-kv-sched"}
        and (target_dir / "crates/xe-kv/src/ledger.rs").is_file()
    ) or (active_campaign is not None and active_campaign.campaign_id == "xe-ledger-locked")
    _loop_pkg().run_formal_verification(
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
    _loop_pkg().run_local_gates(target_dir, active_task, evidence_dir)


def _upstream_sha(self: XEngineRSILoop) -> str:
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


def _find_cached_baseline_screen(
    self: XEngineRSILoop, baseline_hash: str | None = None
) -> Path | None:
    if baseline_hash:
        exact = self.task.baseline_cache_dir / f"{baseline_hash[:16]}-screen-metrics.json"
        if exact.is_file():
            return exact
    return None


def _find_latest_candidate_screen(self: XEngineRSILoop, parent_id: str | None) -> Path | None:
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
        verified_sha = verify_gate_contract(
            eff_task, evidence_dir, expected_sha256=expected_gate_sha
        )
        if active_sha != verified_sha:
            raise RuntimeError("gate contract changed during verification")
    gate_contract_json = json.dumps(gate_contract, sort_keys=True, separators=(",", ":"))
    aggregates = {
        "baseline": load_benchmark(baseline_json),
        "candidate": load_benchmark(candidate_json),
    }
    receipt_errors: list[str] = []
    if (
        isinstance(self.remote, XEngineRemoteRunner)
        or (evidence_dir / "verification-method.json").exists()
    ):
        receipt_errors = verification_receipt_errors(
            evidence_dir,
            eff_task.repeats,
            row_upstream,
            aggregates=aggregates,
            lossless=eff_task.precision_track == PrecisionTrack.LOSSLESS,
        )
    if receipt_errors:
        decision = VerificationDecision(
            accepted=False,
            geomean_gain=0.0,
            reasons=receipt_errors,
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
                if eff_task.stock_noise_floor_path is not None
                else None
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
                    if rollout_receipt.status == "rolled_out" and rollout_receipt.active_api_base:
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
                hypothesis=str(cand_row.get("hypothesis") or cand_row.get("patch_summary") or ""),
                metric_delta=decision.metric_delta,
                geomean_gain=decision.geomean_gain,
                changed_files=changed_files,
                evidence_sha256=hashlib.sha256(dec_bytes).hexdigest(),
                fingerprint=InvalidationFingerprint(
                    gpu_arch=hw.gpu_arch,
                    interconnect=hw.interconnect,
                    topology_key=hw.canonical_topology_key(),
                    runtime_tags=infer_runtime_tags_from_task(eff_task.image, gpu_arch=hw.gpu_arch),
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


def _estimate_cold_verify_sec(self: XEngineRSILoop) -> float:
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


def _estimate_plane_success_probability(self: XEngineRSILoop, plane_value: str) -> float:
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
                        campaign_decision.capability_gap if campaign_decision is not None else None
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return gate_contract_sha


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
        self._resolve_hot_screen_client(active_task) if active_task.enable_tier0_prescreen else None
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
                should_audit_rejection = interval > 0 and (
                    self._tier0_rejection_count % interval == 0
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

    def _record_tier0_agreement(*, cold_winner: bool, extra_error_text: str = "") -> None:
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

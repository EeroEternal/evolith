"""Tests for Issue #194 closeout: formal/megaverify convergence, hot/cold knowledge tiering, and harness ROI loop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.knowledge_tiering import (
    COLD_ARCHIVE_MANIFEST_FILENAME,
    ColdArchiveManifest,
    ColdArchiveReceiptEntry,
    audit_knowledge_pack_tiering,
)
from evolith.formal import (
    BufferSpec,
    PermGrant,
    PermMode,
    TaskExecutionContext,
    TaskSpec,
    strip_rust_comments,
    verify_megakernel,
)
from evolith.xengine.archive import XEngineArchive, compute_patch_stack_hash
from evolith.xengine.loop import (
    ScreenRejectedError,
    XEngineRSILoop,
    _GenerationTracker,
    _ProposalOutcome,
)
from evolith.xengine.meta_eval import (
    build_harness_roi_report,
    evaluate_harness_ablation,
    export_archive_as_meta_eval_receipt,
)
from evolith.xengine.stage_costs import StageCostLedger
from evolith.xengine.task import (
    CandidateStatus,
    PatchStats,
    ProposalMetadata,
    XEngineRSITask,
)
from evolith.xengine.tier0_prescreen import HotScreenAgreementEntry, HotScreenAgreementLedger

runner = CliRunner()


def _write_stage_cost(ev_dir: Path, candidate_id: str, gpu_hours: float) -> None:
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "stage-costs.json").write_text(
        json.dumps(
            {
                "schema_version": "evolith.stage_costs.v1",
                "candidate_id": candidate_id,
                "world_size": 8,
                "status": "accepted",
                "stages": [
                    {"stage": "cold_verify", "wall_s": 180.0, "gpu_hours": gpu_hours},
                ],
                "wall_s_by_stage": {"cold_verify": 180.0},
                "total_wall_s": 180.0,
                "total_gpu_hours": gpu_hours,
                "unmeasured_substages": [],
                "valid_verification": True,
            }
        ),
        encoding="utf-8",
    )


def test_formal_megaverify_and_rust_comment_stripper_are_engine_agnostic() -> None:
    def copy_task(ctx: TaskExecutionContext) -> None:
        for i in range(4):
            ctx.write("out", i, ctx.read("inp", i) * 2.0)

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    report = verify_megakernel(
        kernel_name="double_vec",
        buffers=[
            BufferSpec(name="inp", size=4, immutable=True),
            BufferSpec(name="out", size=4, immutable=False),
        ],
        initial_data={"inp": x, "out": np.zeros(4, dtype=np.float64)},
        links=[],
        tasks=[
            TaskSpec(
                task_id="t0",
                fn=copy_task,
                initial_grants=[
                    PermGrant(buffer="out", start=0, end=4, mode=PermMode.WRITE),
                ],
            )
        ],
        output_buffers=["out"],
        reference_fn=lambda data: {"out": data["inp"] * 2.0},
    )
    assert report.verified is True
    assert report.traced_accesses == 8

    rust_src = 'let s = "// keep"; // strip me\n/* outer /* nested */ still comment */\nlet x = 1;\n'
    cleaned = strip_rust_comments(rust_src)
    assert '"// keep"' in cleaned
    assert "strip me" not in cleaned
    assert "nested" not in cleaned
    assert "let x = 1;" in cleaned


def test_knowledge_pack_cold_tiering_manifest_kdg11_boundary_and_content_verify(
    tmp_path: Path,
) -> None:
    pack_dir = tmp_path / "knowledge_packs" / "nvidia_sm120"
    (pack_dir / "receipts").mkdir(parents=True)
    (pack_dir / "experiments").mkdir(parents=True)
    (pack_dir / "facts.jsonl").write_text("", encoding="utf-8")
    (pack_dir / "receipts" / "hot_run.json").write_text('{"ok": true}\n', encoding="utf-8")
    (pack_dir / "experiments" / "runs_registry.json").write_text(
        json.dumps({"runs": [{"run_id": "hot_run"}]}),
        encoding="utf-8",
    )

    cold_blob_bytes = b'{"run_id": "r0001", "archived": true}\n'
    cold_sha = hashlib.sha256(cold_blob_bytes).hexdigest()
    manifest = ColdArchiveManifest(
        pack_name="nvidia_sm120",
        entries=(
            ColdArchiveReceiptEntry(
                run_id="r0001",
                receipt_relpath="receipts/r0001.json",
                sha256=cold_sha,
                byte_size=len(cold_blob_bytes),
                archive_uri="evalith://archive/nvidia_sm120/r0001.json",
            ),
        ),
    )
    manifest_path = pack_dir / COLD_ARCHIVE_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Without cold_archive_root, manifest schema passes but content verification is explicitly False.
    summary, violations = audit_knowledge_pack_tiering(pack_dir, max_hot_bytes=1024 * 1024)
    assert violations == []
    assert summary.hot_raw_receipt_count == 1
    assert summary.cold_archived_count == 1
    assert summary.cold_archived_bytes == len(cold_blob_bytes)
    assert summary.cold_content_verified is False
    assert summary.exceeds_hot_budget is False

    # With a matching read-only cold archive mirror, actual byte+SHA-256 content is verified.
    cold_root = tmp_path / "cold_mirror"
    cold_blob_path = cold_root / "nvidia_sm120" / "receipts" / "r0001.json"
    cold_blob_path.parent.mkdir(parents=True)
    cold_blob_path.write_bytes(cold_blob_bytes)
    summary_v, violations_v = audit_knowledge_pack_tiering(
        pack_dir, max_hot_bytes=1024 * 1024, cold_archive_root=cold_root
    )
    assert violations_v == []
    assert summary_v.cold_content_verified is True

    # Tampered cold blob fails closed under [Evolith-KDG-15].
    cold_blob_path.write_bytes(b'{"run_id": "r0001", "tampered": true}\n')
    summary_tamper, violations_tamper = audit_knowledge_pack_tiering(
        pack_dir, cold_archive_root=cold_root
    )
    assert summary_tamper.cold_content_verified is False
    assert any("[Evolith-KDG-15]" in v and "content mismatch" in v for v in violations_tamper)
    cold_blob_path.write_bytes(cold_blob_bytes)

    # Offloading an active runs_registry.json receipt is forbidden to prevent KDG-11/KDG-15 conflict.
    conflict_manifest = ColdArchiveManifest(
        pack_name="nvidia_sm120",
        entries=(
            ColdArchiveReceiptEntry(
                run_id="hot_run",
                receipt_relpath="receipts/hot_run.json",
                sha256=cold_sha,
                byte_size=len(cold_blob_bytes),
                archive_uri="evalith://archive/nvidia_sm120/hot_run.json",
            ),
        ),
    )
    manifest_path.write_text(conflict_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _, conflict_violations = audit_knowledge_pack_tiering(pack_dir)
    assert any("[Evolith-KDG-11]" in v and "[Evolith-KDG-15]" in v for v in conflict_violations)

    # Restore non-registry cold entry and test dual hot+cold rejection.
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    dup_file = pack_dir / "receipts" / "r0001.json"
    dup_file.write_text('{"dup": true}\n', encoding="utf-8")
    _, dup_violations = audit_knowledge_pack_tiering(pack_dir)
    assert any("[Evolith-KDG-15]" in v for v in dup_violations)
    dup_file.unlink()

    # Privacy leak in manifest must fail closed.
    bad_ip = ".".join(["10", "23", "51", "105"])
    manifest_path.write_text(
        manifest.model_dump_json(indent=2).replace("evalith://archive", f"https://{bad_ip}/archive"),
        encoding="utf-8",
    )
    _, priv_violations = audit_knowledge_pack_tiering(pack_dir)
    assert any("[Evolith-Priv-01]" in v for v in priv_violations)

    # Restore clean manifest and verify CLI `knowledge audit-tiering --cold-archive-root`.
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    res = runner.invoke(
        app,
        [
            "knowledge",
            "audit-tiering",
            "--project-root",
            str(tmp_path),
            "--cold-archive-root",
            str(cold_root),
            "--enforce-budget",
        ],
    )
    assert res.exit_code == 0, res.stdout
    out = json.loads(res.stdout)
    assert out["total_cold_bytes"] == len(cold_blob_bytes)
    assert out["packs"][0]["cold_content_verified"] is True
    assert out["violations"] == []

    # Tight budget triggers exit 1 under --enforce-budget.
    res_over = runner.invoke(
        app,
        [
            "knowledge",
            "audit-tiering",
            "--project-root",
            str(tmp_path),
            "--max-hot-bytes",
            "1",
            "--enforce-budget",
        ],
    )
    assert res_over.exit_code == 1


def test_p1_1_gpu_hours_reconciled_per_candidate_without_underestimation(tmp_path: Path) -> None:
    """Reproduces PR #203 P1-1: candidate A has ledger=1.0/archive=0.5, candidate B has no ledger/archive=0.5."""
    state_dir = tmp_path / "state"
    db_path = state_dir / "archive.sqlite3"
    ev_a = state_dir / "evidence" / "cand-A"
    ev_b = state_dir / "evidence" / "cand-B"
    _write_stage_cost(ev_a, "cand-A", 1.0)
    ev_b.mkdir(parents=True, exist_ok=True)  # Intentionally missing stage-costs.json on cand-B

    with XEngineArchive(db_path) as archive:
        archive.start_candidate(
            "cand-A",
            1,
            None,
            b"diff-a",
            "sha-a",
            upstream_sha="base-sha-1",
            changed_lines=5,
            hypothesis="A",
            evidence_dir=str(ev_a),
        )
        archive.accept_candidate("cand-A", str(ev_a), 0.04, gpu_hours=0.5)

        archive.start_candidate(
            "cand-B",
            2,
            "cand-A",
            b"diff-b",
            "sha-b",
            upstream_sha="base-sha-1",
            changed_lines=6,
            hypothesis="B",
            evidence_dir=str(ev_b),
        )
        archive.finish_candidate(
            "cand-B",
            CandidateStatus.VERIFY_REJECTED,
            str(ev_b),
            "no gain",
            gpu_hours=0.5,
        )

        roi = build_harness_roi_report(archive)
        assert roi.total_gpu_hours == pytest.approx(1.5)
        assert roi.candidates_with_stage_ledger == 1
        assert roi.candidates_missing_stage_ledger == 1
        assert roi.gpu_stage_candidates_missing_cost == 0
        assert roi.cost_evidence_complete is False

        receipt = export_archive_as_meta_eval_receipt(
            archive,
            task_id="t-p1-1",
            arm="D_full_adaptive",
            seed=1,
            base_model="m1",
            source_sha="base-sha-1",
            hardware_profile="sm120_6000d",
            budget_gpu_hours=2.0,
        )
        assert receipt.used_gpu_hours == pytest.approx(1.5)

        # Adding a GPU-stage candidate with 0 cost in both sources must fail closed on export.
        archive.start_candidate(
            "cand-C",
            3,
            "cand-A",
            b"diff-c",
            "sha-c",
            upstream_sha="base-sha-1",
            changed_lines=4,
            hypothesis="C",
        )
        archive.finish_candidate(
            "cand-C",
            CandidateStatus.SCREEN_REJECTED,
            "",
            "slow",
            gpu_hours=0.0,
        )
        roi_missing = build_harness_roi_report(archive)
        assert roi_missing.gpu_stage_candidates_missing_cost == 1
        assert roi_missing.cost_evidence_complete is False
        with pytest.raises(ValueError, match="zero recorded GPU-hours"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-p1-1",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="base-sha-1",
                hardware_profile="sm120_6000d",
                budget_gpu_hours=2.0,
            )


def test_p1_2_compounded_lineage_net_gain_handles_chain_branches_rollbacks_and_rebases(
    tmp_path: Path,
) -> None:
    """Reproduces PR #203 P1-2: two consecutive +5% promotions must compound to +10.25% in BOTH ROI and MetaEval."""
    db_chain = tmp_path / "chain.sqlite3"
    with XEngineArchive(db_chain) as archive:
        archive.start_candidate(
            "g1", 1, None, b"d1", "h1", upstream_sha="sha0", changed_lines=5, hypothesis="h1"
        )
        archive.accept_candidate("g1", "", 0.05, gpu_hours=0.5)
        archive.start_candidate(
            "g2", 2, "g1", b"d2", "h2", upstream_sha="sha0", changed_lines=5, hypothesis="h2"
        )
        archive.accept_candidate("g2", "", 0.05, gpu_hours=0.5)

        roi = build_harness_roi_report(archive)
        assert roi.net_gain_comparable is True
        assert roi.accepted_lineage_ids == ("g1", "g2")
        assert roi.net_accepted_geomean_gain == pytest.approx(0.1025)

        receipt = export_archive_as_meta_eval_receipt(
            archive,
            task_id="t-chain",
            arm="D_full_adaptive",
            seed=1,
            base_model="m1",
            source_sha="sha0",
            hardware_profile="sm120",
            budget_gpu_hours=2.0,
        )
        assert receipt.net_geomean_gain == pytest.approx(0.1025)

        # Sibling branch accepted via `accept_candidate` stacks [g1, g2, g3-branch] in
        # incumbent.patch_stack_hash while `g3-branch` has parent_id=None -> patch stack
        # hash mismatch MUST fail closed rather than falsely exporting 7%.
        archive.start_candidate(
            "g3-branch",
            3,
            None,
            b"d3",
            "h3",
            upstream_sha="sha0",
            changed_lines=5,
            hypothesis="alt branch",
        )
        archive.accept_candidate("g3-branch", "", 0.07, gpu_hours=0.5)
        roi_branch = build_harness_roi_report(archive)
        assert roi_branch.net_gain_comparable is False
        assert roi_branch.net_accepted_geomean_gain is None
        assert "patch_stack_hash" in roi_branch.net_gain_incomparability_reason
        with pytest.raises(ValueError, match="incomparable net gain"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-chain",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="sha0",
                hardware_profile="sm120",
                budget_gpu_hours=2.0,
            )

        # Rollback to earlier incumbent `g1` with matching patch stack hash recovers comparability.
        archive.record_incumbent(
            upstream_sha="sha0",
            patch_stack_hash=compute_patch_stack_hash([b"d1"]),
            candidate_id="g1",
            event_kind="rollback",
            note="rollback to g1",
        )
        roi_rb = build_harness_roi_report(archive)
        assert roi_rb.net_gain_comparable is True
        assert roi_rb.accepted_lineage_ids == ("g1",)
        assert roi_rb.net_accepted_geomean_gain == pytest.approx(0.05)

        # Rollback all the way back to initial anchor with empty patch stack hash resets gain to 0.0.
        archive.record_incumbent(
            upstream_sha="sha0",
            patch_stack_hash=compute_patch_stack_hash([]),
            candidate_id="",
            event_kind="rollback",
            note="rollback to anchor",
        )
        roi_anchor = build_harness_roi_report(archive)
        assert roi_anchor.net_gain_comparable is True
        assert roi_anchor.accepted_lineage_ids == ()
        assert roi_anchor.net_accepted_geomean_gain == pytest.approx(0.0)

        # Rebase / manual baseline override invalidates comparability and fails closed on export.
        archive.record_manual_override(
            previous_sha="sha0",
            new_sha="sha1",
            reason="upstream sync",
            active_gate_config={"min_gain": 0.01},
        )
        roi_incomp = build_harness_roi_report(archive)
        assert roi_incomp.net_gain_comparable is False
        assert roi_incomp.net_accepted_geomean_gain is None
        assert roi_incomp.accepted_speedup_per_gpu_hour is None
        assert "override/rebase" in roi_incomp.net_gain_incomparability_reason
        with pytest.raises(ValueError, match="incomparable net gain"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-chain",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="sha1",
                hardware_profile="sm120",
                budget_gpu_hours=2.0,
            )


def test_p1_2_cross_baseline_cost_mixing_and_source_sha_mismatch_fail_closed(
    tmp_path: Path,
) -> None:
    """Reproduces 2nd-review P1-2: mixed base-A / base-B costs and wrong source_sha must fail closed."""
    db_mixed = tmp_path / "mixed.sqlite3"
    with XEngineArchive(db_mixed) as archive:
        archive.start_candidate(
            "cand-A", 1, None, b"da", "ha", upstream_sha="base-A", changed_lines=5, hypothesis="A"
        )
        archive.accept_candidate("cand-A", "", 0.05, gpu_hours=0.5)
        archive.start_candidate(
            "cand-B",
            2,
            "cand-A",
            b"db",
            "hb",
            upstream_sha="base-B",
            changed_lines=5,
            hypothesis="B",
        )
        archive.finish_candidate(
            "cand-B", CandidateStatus.VERIFY_REJECTED, "", "regressed", gpu_hours=0.5
        )

        roi = build_harness_roi_report(archive)
        assert roi.observed_baseline_shas == ("base-A", "base-B")
        assert roi.net_gain_comparable is False
        assert roi.net_accepted_geomean_gain is None
        assert roi.cost_evidence_complete is False
        with pytest.raises(ValueError, match="incomparable net gain"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-mixed",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="base-C",
                hardware_profile="sm120",
                budget_gpu_hours=2.0,
            )

    # Single clean baseline `base-A` must STILL fail closed when exported with wrong `source_sha="base-C"`.
    db_single = tmp_path / "single.sqlite3"
    with XEngineArchive(db_single) as archive:
        archive.start_candidate(
            "cand-A", 1, None, b"da", "ha", upstream_sha="base-A", changed_lines=5, hypothesis="A"
        )
        archive.accept_candidate("cand-A", "", 0.05, gpu_hours=0.5)
        with pytest.raises(ValueError, match="does not match verified archive baseline"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-single",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="base-C",
                hardware_profile="sm120",
                budget_gpu_hours=2.0,
            )


def test_p2_1_tier0_rejection_audit_sampling_and_miss_rate_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies budget-bounded cold audit sampling of Tier-0 rejections and explicit FN/coverage metrics."""
    state_dir = tmp_path / "state"
    db_path = state_dir / "archive.sqlite3"
    ag_path = state_dir / "hot_screen_agreement.jsonl"
    baseline_dir = tmp_path / "baseline"
    candidate_dir = tmp_path / "candidate"
    (baseline_dir / "worker" / "xengine_worker").mkdir(parents=True)
    (candidate_dir / "worker" / "xengine_worker").mkdir(parents=True)
    (baseline_dir / "worker" / "xengine_worker" / "router.py").write_text(
        "x = 1\n", encoding="utf-8"
    )
    (candidate_dir / "worker" / "xengine_worker" / "router.py").write_text(
        "x = 2\n", encoding="utf-8"
    )
    patch_bytes = b"--- a/worker/xengine_worker/router.py\n+++ b/worker/xengine_worker/router.py\n"
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    class _FakeHotClient:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self._active_patch: str | None = None

        def call(self, method: str, **params: Any) -> dict[str, Any]:
            self.calls.append(method)
            if method == "ping":
                return {"ok": True, "verified_patch_rollback": True}
            if method in {"sleep", "wake"}:
                return {"ok": True}
            if method == "hot_apply":
                self._active_patch = patch_sha
                return {
                    "ok": True,
                    "committed": True,
                    "applied_patch_sha256": patch_sha,
                    "shadow_token_match_rate": 1.0,
                }
            if method == "rollback_last":
                self._active_patch = None
                return {"ok": True, "rolled_back": True}
            if method == "inner_screen":
                if self._active_patch is None:
                    return {"ok": True, "geomean_tok_s": 100.0}
                return {
                    "ok": True,
                    "active_patch_sha256": self._active_patch,
                    "geomean_tok_s": 98.0,
                    "eager_fallback_steps": 0,
                    "graph_guard_failures": 0,
                    "triton_recompilations": 0,
                    "graph_replay_steps": 16,
                }
            return {"ok": True}

    class _FakeRemote:
        def __init__(self) -> None:
            self.cold_calls: list[str] = []

        def preflight(self) -> None:
            return None

        def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
            return tmp_path / "base_screen.json"

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        state_dir_override=state_dir,
        remote_host="dummy-host",
        enable_tier0_prescreen=True,
        tier0_min_speedup=1.01,
        tier0_rejection_audit_interval=2,
    )
    fake_client = _FakeHotClient()
    fake_remote = _FakeRemote()
    archive = XEngineArchive(db_path)
    loop = XEngineRSILoop(
        task,
        workspace=object(),
        archive=archive,
        proposer=object(),
        remote=fake_remote,
        hot_screen_client=fake_client,
    )

    # Stub Cold Court screen+verify on the loop to verify sampling behavior directly.
    cold_verified_ids: list[str] = []

    def _fake_screen_and_gate(
        cid: str,
        baseline_screen: Path | None,
        cand_arch: Path,
        ev_dir: Path,
        *,
        active_task: XEngineRSITask,
    ) -> None:
        fake_remote.cold_calls.append(cid)

    def _fake_finalize(
        cid: str,
        base_arch: Path,
        cand_arch: Path,
        src_hash: str,
        changed_lines: int,
        ev_dir: Path,
        *,
        active_task: XEngineRSITask,
        expected_baseline_hash: str,
    ) -> CandidateStatus:
        cold_verified_ids.append(cid)
        archive.accept_candidate(cid, str(ev_dir), 0.03, gpu_hours=0.25)
        return CandidateStatus.ACCEPTED

    monkeypatch.setattr(loop, "_run_screen_and_gate", _fake_screen_and_gate)
    monkeypatch.setattr(loop, "_finalize_verification", _fake_finalize)

    patch_stats = PatchStats(
        changed_files=["worker/xengine_worker/router.py"],
        changed_lines=1,
        patch=patch_bytes,
    )

    def _make_proposal(cid: str) -> _ProposalOutcome:
        return _ProposalOutcome(
            candidate_archive=candidate_dir,
            source_hash=f"hash-{cid}",
            patch_stats=patch_stats,
            proposal_meta=ProposalMetadata(hypothesis="tweak"),
            effective_niche_key="n1",
            candidate_origin="proposer",
            repair_of="",
            composition_key="",
        )

    # Rejection #1: NOT sampled for cold audit (interval=2) -> short-circuits with ScreenRejectedError.
    ev1 = state_dir / "evidence" / "c1"
    ev1.mkdir(parents=True)
    archive.start_candidate("c1", 1, None, b"d1", "hash-c1", upstream_sha="sha0", evidence_dir=str(ev1))
    with pytest.raises(ScreenRejectedError):
        loop._run_remote_screen_and_verify(
            candidate_id="c1",
            baseline_hash="base0",
            baseline_archive=baseline_dir,
            candidate_dir=candidate_dir,
            proposal=_make_proposal("c1"),
            evidence_dir=ev1,
            active_task=task,
            costs=StageCostLedger("c1", ev1, world_size=1),
            tracker=_GenerationTracker(active_task=task),
        )
    archive.finish_candidate(
        "c1", CandidateStatus.SCREEN_REJECTED, str(ev1), "tier0", gpu_hours=0.05
    )
    assert fake_remote.cold_calls == []
    assert json.loads((ev1 / "tier0-rejection.json").read_text(encoding="utf-8"))["sampled_for_cold_audit"] is False

    # Before any rejection is cold-audited, FN rate must be None and coverage must be 0.0.
    roi_before = build_harness_roi_report(archive, hot_screen_agreement_path=ag_path)
    assert roi_before.tier0_total_rejections_observed == 1
    assert roi_before.tier0_hot_reject_audited == 0
    assert roi_before.tier0_false_negative_rate is None
    assert roi_before.tier0_rejection_audit_coverage == pytest.approx(0.0)

    # Rejection #2: SAMPLED for cold audit (2 % 2 == 0) -> enters Cold Court and detects false negative!
    ev2 = state_dir / "evidence" / "c2"
    ev2.mkdir(parents=True)
    archive.start_candidate("c2", 2, None, b"d2", "hash-c2", upstream_sha="sha0", evidence_dir=str(ev2))
    status2 = loop._run_remote_screen_and_verify(
        candidate_id="c2",
        baseline_hash="base0",
        baseline_archive=baseline_dir,
        candidate_dir=candidate_dir,
        proposal=_make_proposal("c2"),
        evidence_dir=ev2,
        active_task=task,
        costs=StageCostLedger("c2", ev2, world_size=1),
        tracker=_GenerationTracker(active_task=task),
    )
    assert status2 == CandidateStatus.ACCEPTED
    assert fake_remote.cold_calls == ["c2"]
    assert cold_verified_ids == ["c2"]
    assert json.loads((ev2 / "tier0-rejection.json").read_text(encoding="utf-8"))["sampled_for_cold_audit"] is True

    roi_after = build_harness_roi_report(archive, hot_screen_agreement_path=ag_path)
    assert roi_after.tier0_total_rejections_observed == 2
    assert roi_after.tier0_hot_reject_audited == 1
    assert roi_after.tier0_rejection_audit_coverage == pytest.approx(0.5)
    assert roi_after.tier0_rate_scope == "sampled_rejections_only"
    assert roi_after.tier0_false_omission_rate == pytest.approx(1.0)
    # Partial rejection sampling must NOT extrapolate biased raw counts into population FPR/FNR.
    assert roi_after.tier0_false_positive_rate is None
    assert roi_after.tier0_false_negative_rate is None
    archive.close()


def test_p2_tier0_confusion_matrix_standard_fpr_fnr_and_fdr_for_definitions(
    tmp_path: Path,
) -> None:
    """Reproduces 2nd-review P2: 8 TP, 1 FP, 1 FN, 1 TN under full audit yields FPR=50%, FNR=11.11%."""
    db_path = tmp_path / "archive.sqlite3"
    ag_path = tmp_path / "hot_screen_agreement.jsonl"
    ledger = HotScreenAgreementLedger(ag_path)
    for i in range(8):
        ledger.record(
            HotScreenAgreementEntry(
                candidate_id=f"tp-{i}",
                hot_screen_winner=True,
                cold_validation_winner=True,
                correctness_agreed=True,
            )
        )
    ledger.record(
        HotScreenAgreementEntry(
            candidate_id="fp-0",
            hot_screen_winner=True,
            cold_validation_winner=False,
            correctness_agreed=True,
        )
    )
    ledger.record(
        HotScreenAgreementEntry(
            candidate_id="fn-0",
            hot_screen_winner=False,
            cold_validation_winner=True,
            correctness_agreed=True,
        )
    )
    ledger.record(
        HotScreenAgreementEntry(
            candidate_id="tn-0",
            hot_screen_winner=False,
            cold_validation_winner=False,
            correctness_agreed=True,
        )
    )

    with XEngineArchive(db_path) as archive:
        roi = build_harness_roi_report(archive, hot_screen_agreement_path=ag_path)
        assert roi.tier0_tp == 8
        assert roi.tier0_fp == 1
        assert roi.tier0_fn == 1
        assert roi.tier0_tn == 1
        assert roi.tier0_rejection_audit_coverage == pytest.approx(1.0)
        assert roi.tier0_rate_scope == "full_audit"
        assert roi.tier0_false_positive_rate == pytest.approx(0.5)
        assert roi.tier0_false_negative_rate == pytest.approx(1 / 9, abs=1e-4)
        assert roi.tier0_false_discovery_rate == pytest.approx(1 / 9, abs=1e-4)
        assert roi.tier0_false_omission_rate == pytest.approx(0.5)


def test_3rd_review_p2_all_missing_baselines_and_duplicate_tier0_audit_entries(
    tmp_path: Path,
) -> None:
    """Reproduces 3rd-review P2-1 (all-missing baselines) and P2-2 (duplicate audit entries)."""
    # P2-1: when all cost-bearing candidates lack upstream_sha, ROI must NOT claim complete/comparable.
    db_no_sha = tmp_path / "no_sha.sqlite3"
    ev_no_sha = tmp_path / "ev_no_sha"
    _write_stage_cost(ev_no_sha, "c-no-sha", 0.5)
    with XEngineArchive(db_no_sha) as archive:
        archive.start_candidate(
            "c-no-sha", 1, None, b"d1", "h1", changed_lines=5, hypothesis="no sha", evidence_dir=str(ev_no_sha)
        )
        archive.accept_candidate("c-no-sha", str(ev_no_sha), 0.05, gpu_hours=0.5)
        roi_no_sha = build_harness_roi_report(archive)
        assert roi_no_sha.cost_candidates_missing_baseline == 1
        assert roi_no_sha.cost_evidence_complete is False
        assert roi_no_sha.net_gain_comparable is False
        assert roi_no_sha.net_accepted_geomean_gain is None
        with pytest.raises(ValueError, match="incomparable net gain"):
            export_archive_as_meta_eval_receipt(
                archive,
                task_id="t-no-sha",
                arm="D_full_adaptive",
                seed=1,
                base_model="m1",
                source_sha="sha0",
                hardware_profile="sm120",
                budget_gpu_hours=2.0,
            )

    # P2-2: 3 rejected candidates (r1, r2, r3), only 2 audited (r1 duplicated + r2) must NOT upgrade to full_audit.
    db_dup = tmp_path / "dup.sqlite3"
    ag_dup = tmp_path / "dup_agreement.jsonl"
    with XEngineArchive(db_dup) as archive:
        for idx, cid in enumerate(("r1", "r2", "r3"), start=1):
            ev = tmp_path / f"ev_{cid}"
            ev.mkdir(parents=True)
            (ev / "tier0-rejection.json").write_text(
                json.dumps({"candidate_id": cid, "rejection_index": idx, "sampled_for_cold_audit": cid != "r3"}),
                encoding="utf-8",
            )
            archive.start_candidate(cid, idx, None, b"d", f"h-{cid}", upstream_sha="sha0", evidence_dir=str(ev))
            archive.finish_candidate(cid, CandidateStatus.SCREEN_REJECTED, str(ev), "tier0", gpu_hours=0.1)

        ledger = HotScreenAgreementLedger(ag_dup)
        # Duplicate r1 entry alongside r2; r3 was never cold-audited.
        ledger.record(
            HotScreenAgreementEntry(
                candidate_id="r1", hot_screen_winner=False, cold_validation_winner=False, correctness_agreed=True
            )
        )
        ledger.record(
            HotScreenAgreementEntry(
                candidate_id="r1", hot_screen_winner=False, cold_validation_winner=False, correctness_agreed=True
            )
        )
        ledger.record(
            HotScreenAgreementEntry(
                candidate_id="r2", hot_screen_winner=False, cold_validation_winner=True, correctness_agreed=True
            )
        )

        roi_dup = build_harness_roi_report(archive, hot_screen_agreement_path=ag_dup)
        assert roi_dup.tier0_total_rejections_observed == 3
        assert roi_dup.tier0_hot_reject_audited == 2
        assert roi_dup.tier0_rejection_audit_coverage == pytest.approx(2 / 3, abs=1e-4)
        assert roi_dup.tier0_rate_scope == "sampled_rejections_only"
        assert roi_dup.tier0_false_omission_rate == pytest.approx(0.5)
        assert roi_dup.tier0_false_positive_rate is None
        assert roi_dup.tier0_false_negative_rate is None


def test_harness_roi_report_and_meta_eval_export_cli(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    db_path = state_dir / "archive.sqlite3"
    ev_dir = state_dir / "evidence" / "g0001-win"
    ev_dir.mkdir(parents=True)
    (ev_dir / "stage-costs.json").write_text(
        json.dumps(
            {
                "schema_version": "evolith.stage_costs.v1",
                "candidate_id": "g0001-win",
                "world_size": 8,
                "status": "accepted",
                "stages": [
                    {"stage": "tier0_prescreen", "wall_s": 20.0, "gpu_hours": 0.044444},
                    {"stage": "cold_verify", "wall_s": 180.0, "gpu_hours": 0.4},
                ],
                "wall_s_by_stage": {"tier0_prescreen": 20.0, "cold_verify": 180.0},
                "total_wall_s": 200.0,
                "total_gpu_hours": 0.444444,
                "unmeasured_substages": ["load"],
                "valid_verification": True,
            }
        ),
        encoding="utf-8",
    )

    with XEngineArchive(db_path) as archive:
        archive.start_candidate(
            "g0001-win",
            1,
            None,
            b"diff",
            "sha1",
            upstream_sha="abc1234",
            changed_lines=10,
            hypothesis="Fused epilogue",
            evidence_dir=str(ev_dir),
        )
        archive.accept_candidate("g0001-win", str(ev_dir), 0.05, gpu_hours=0.444444)

        ag_path = state_dir / "hot_screen_agreement.jsonl"
        ag_ledger = HotScreenAgreementLedger(ag_path)
        ag_ledger.record(
            HotScreenAgreementEntry(
                candidate_id="g0001-win",
                hot_screen_winner=True,
                cold_validation_winner=True,
                correctness_agreed=False,
            )
        )

        roi = build_harness_roi_report(archive, hot_screen_agreement_path=ag_path)
        assert roi.accepted_count == 1
        assert roi.total_gpu_hours == pytest.approx(0.444444)
        assert roi.net_accepted_geomean_gain == pytest.approx(0.05)
        assert roi.cost_evidence_complete is True
        assert roi.accepted_speedup_per_gpu_hour == pytest.approx(0.05 / 0.444444, rel=1e-4)
        assert roi.tier0_circuit_broken is True
        assert roi.tier0_hot_pass_audited == 1
        assert roi.tier0_rate_scope == "hot_pass_only"
        assert roi.tier0_false_discovery_rate == pytest.approx(0.0)
        assert roi.tier0_false_positive_rate is None
        assert any(h.stage == "tier0_prescreen" for h in roi.prune_candidates)

        receipt_d = export_archive_as_meta_eval_receipt(
            archive,
            task_id="t1",
            arm="D_full_adaptive",
            seed=1,
            base_model="m1",
            source_sha="abc1234",
            hardware_profile="sm120_6000d",
            budget_gpu_hours=2.0,
        )
        assert receipt_d.accepted is True
        assert receipt_d.used_gpu_hours == pytest.approx(0.444444)
        assert receipt_d.net_geomean_gain == pytest.approx(0.05)
        receipt_a = receipt_d.model_copy(
            update={"arm": "A_bare", "net_geomean_gain": 0.01, "accepted": True}
        )
        comp = evaluate_harness_ablation(
            [
                receipt_a,
                receipt_d,
                receipt_a.model_copy(update={"seed": 2, "net_geomean_gain": 0.012}),
                receipt_d.model_copy(update={"seed": 2, "net_geomean_gain": 0.055}),
            ]
        )
        assert comp.verdict == "PROVEN_HARNESS_GAIN"

    res = runner.invoke(app, ["xengine-harness-roi", "--state-dir", str(state_dir)])
    assert res.exit_code == 0, res.stdout
    cli_out = json.loads(res.stdout)
    assert cli_out["accepted_count"] == 1
    assert cli_out["tier0_circuit_broken"] is True

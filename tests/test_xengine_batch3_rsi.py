from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from evolith.core.orchestration import compute_candidate_roi_score, rank_candidates_by_roi
from evolith.core.source_graph import analyze_dual_version_impact
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.evalith_bridge import render_evalith_feedback_section
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, XEngineRSITask


def test_dual_version_impact_detects_deleted_import_consumer_and_classifies_actions(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    cand = tmp_path / "cand"

    # Base: `models/deepseek.py` imports `scheduler/helper.py`; candidate deletes that import.
    for root, include_import in ((base, True), (cand, False)):
        (root / "worker" / "xengine_worker" / "scheduler").mkdir(parents=True)
        (root / "worker" / "xengine_worker" / "models").mkdir(parents=True)
        (root / "worker" / "xengine_worker" / "__init__.py").write_text("", encoding="utf-8")
        (root / "worker" / "xengine_worker" / "scheduler" / "__init__.py").write_text("", encoding="utf-8")
        (root / "worker" / "xengine_worker" / "scheduler" / "helper.py").write_text(
            "def pick_chunk(): return 16\n", encoding="utf-8"
        )
        (root / "worker" / "xengine_worker" / "models" / "__init__.py").write_text("", encoding="utf-8")
        model_src = (
            "from xengine_worker.scheduler.helper import pick_chunk\nVALUE = pick_chunk()\n"
            if include_import
            else "VALUE = 16\n"
        )
        (root / "worker" / "xengine_worker" / "models" / "deepseek.py").write_text(
            model_src, encoding="utf-8"
        )

    # Because `base` had `models/deepseek.py -> scheduler/helper.py`, dual-version closure
    # still flags `models/deepseek.py` as affected and escalates to `cuda_graph_recapture`.
    plan = analyze_dual_version_impact(
        base,
        cand,
        ["worker/xengine_worker/scheduler/helper.py"],
    )
    assert "worker/xengine_worker/models/deepseek.py" in plan.affected_modules
    assert plan.recommended_action == "cuda_graph_recapture"
    assert plan.hot_reload_eligible is True

    # Rust crate change must escalate to full_cold_restart.
    rust_plan = analyze_dual_version_impact(base, cand, ["crates/xe-scheduler/src/serving.rs"])
    assert rust_plan.recommended_action == "full_cold_restart"
    assert rust_plan.hot_reload_eligible is False

    assert not analyze_dual_version_impact(base, cand, ["worker/third_party/op.whl"]).hot_reload_eligible

    # Pure JSON config change stays at config_update.
    cfg_plan = analyze_dual_version_impact(base, cand, ["profiles/sm120.json"])
    assert cfg_plan.recommended_action == "config_update"
    assert cfg_plan.hot_reload_eligible is True


def test_candidate_roi_scoring_and_ranking_prioritizes_fast_high_yield_candidates() -> None:
    sched_est = compute_candidate_roi_score(
        "cand-sched",
        expected_gain=0.03,
        success_probability=0.40,
        estimated_gpu_sec=20.0,
        world_size=8,
        reload_action="module_reload",
    )
    kernel_est = compute_candidate_roi_score(
        "cand-kernel",
        expected_gain=0.05,
        success_probability=0.30,
        estimated_gpu_sec=600.0,
        world_size=8,
        reload_action="full_cold_restart",
    )
    ranked = rank_candidates_by_roi([kernel_est, sched_est])
    assert [r.candidate_id for r in ranked] == ["cand-sched", "cand-kernel"]
    assert sched_est.expected_gain_per_gpu_hour > kernel_est.expected_gain_per_gpu_hour * 20.0


def test_evalith_feedback_section_and_loop_trajectory_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    rel_path = "worker/xengine_worker/scheduler/policy.py"
    (repo / rel_path).parent.mkdir(parents=True, exist_ok=True)
    (repo / "worker" / "xengine_worker" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "worker" / "xengine_worker" / "scheduler" / "__init__.py").write_text("", encoding="utf-8")
    (repo / rel_path).write_text("THRESHOLD = 16\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        baseline_sha=sha,
        allowed_roots=(rel_path,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=2,
        propose_only=True,
        enable_tree_search=False,
    )

    seen_prompts: list[str] = []

    class _Proposer:
        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            if seen_prompts:
                raise ValueError("stop before impact analysis")
            seen_prompts.append(prompt)
            (candidate_dir / rel_path).write_text("THRESHOLD = 24\n", encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Tune threshold", '
                '"niche_key": "(plane=l2_scheduler,focus=thresh)", '
                '"patch_summary": "THRESHOLD 16->24", '
                '"expected_screen_gain": 0.04}\n'
            )

    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        for generation in (1, 2):
            cid = f"evalith-run-{generation:02}"
            archive.start_candidate(
                cid, generation, None, b"diff --git a/x b/x\n", f"evsha{generation}",
                origin="evalith", upstream_sha=sha, changed_files=(rel_path,),
                niche_key="independent-niche",
            )
            archive.finish_candidate(
                cid, CandidateStatus.VERIFY_REJECTED, str(tmp_path / "ev-evalith"),
                "p99 ITL regressed +12% under c128 PRIVATE_MARKER",
                metric_delta="tps +1.2%, p99_itl +12.0%",
            )
        assert archive.blocked_niches(upstream_sha=sha) == {
            "independent-niche": ["latency", "latency"]
        }
        assert not archive.blocked_niches(upstream_sha="another")
        assert not archive.blocked_niches(upstream_sha=sha, parent_id="another")
        assert "PRIVATE_MARKER" in archive.get_candidate(cid)["failure_reason"]

        feedback = render_evalith_feedback_section(archive, upstream_sha=sha, parent_id=None)
        assert "evalith-run-01" in feedback
        assert "latency" in feedback
        assert "c128" not in feedback and "p99 ITL regressed" not in feedback
        assert not render_evalith_feedback_section(archive, upstream_sha="another", parent_id=None)
        assert not render_evalith_feedback_section(archive, upstream_sha=sha, parent_id="new")

        loop = XEngineRSILoop(task, archive=archive, proposer=_Proposer())
        statuses = loop.run()
        assert statuses == [CandidateStatus.PROPOSED, CandidateStatus.LOCAL_REJECTED]

        # Prompt must have received Evalith rejection feedback.
        assert seen_prompts and "evalith-run-01" in seen_prompts[0]

        assert "p99 ITL regressed" not in seen_prompts[0]
        assert "PRIVATE_MARKER" not in seen_prompts[0]
        assert "BLOCKED `independent-niche`" in seen_prompts[0]

        # Impact plan and ROI artifacts must be written into evidence_dir.
        cands = [r for r in archive.list_candidates() if r["origin"] != "evalith"]
        assert len(cands) == 2
        ev_dir = Path(str(cands[0]["evidence_dir"]))
        impact = json.loads((ev_dir / "change-impact-plan.json").read_text(encoding="utf-8"))
        assert impact["recommended_action"] == "module_reload"
        roi = json.loads((ev_dir / "candidate-roi.json").read_text(encoding="utf-8"))
        assert roi["reload_action"] == "module_reload"
        assert roi["expected_gain_per_gpu_hour"] > 0.0

        traj_file = task.state_dir / "trajectories" / "loop_trajectories.jsonl"
        assert traj_file.is_file()
        lines = [json.loads(line) for line in traj_file.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines) == 2
        assert lines[1]["roi_score"] is None and not lines[1]["reload_action"]
        assert lines[0]["status"] == "proposed"
        assert lines[0]["schema_version"] == "evolith.loop_trajectory.v1"
        assert lines[0]["reload_action"] == "module_reload"
        assert lines[0]["roi_score"] == roi["expected_gain_per_gpu_hour"]

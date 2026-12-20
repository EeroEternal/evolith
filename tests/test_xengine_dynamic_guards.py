from __future__ import annotations

from pathlib import Path

import pytest

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    load_distilled_guards,
    verify_guard_mutant_suite,
    verify_guard_pack_mutants,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gate_promoter import (
    HistoricalPatchSample,
    evaluate_declarative_guard_promotion,
    run_evening_gate_promotion,
)
from evolith.xengine.redteam import RedTeamRejectedError, run_redteam_gate
from evolith.xengine.task import CandidateStatus, PatchStats, XEngineRSITask


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_all_tracked_knowledge_pack_guards_kill_mutants() -> None:
    """Issue #150 Phase A ratchet: every tracked guard in `knowledge_packs/*/guards.json`
    must kill contextual injected bug mutants with 0 comment-spoof or benign false positives.
    """
    results = verify_guard_pack_mutants(_project_root())
    assert results, "Expected at least one tracked guard in knowledge_packs/*/guards.json"
    failures = [f"{r.rule_id}: {r.detail}" for r in results if not r.passed]
    assert not failures, "Guard mutant verification failed:\n" + "\n".join(failures)
    assert all(r.mutants_killed >= 1 for r in results)


def test_dynamic_guard_synthesis_promotes_novel_failure_cluster_and_blocks_redteam(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "archive.sqlite3"
    registry_path = tmp_path / "distilled_guards.json"
    report_path = tmp_path / "evening-report.json"
    target_file = "worker/xengine_worker/models/deepseek_v41_sm120.py"

    accepted_patch = (
        f"diff --git a/{target_file} b/{target_file}\n"
        f"--- a/{target_file}\n"
        f"+++ b/{target_file}\n"
        "@@ -1,2 +1,3 @@\n"
        " def step():\n"
        "+    return safe_kv_release()\n"
    ).encode("utf-8")

    def _leak_patch(extra_var: str) -> bytes:
        return (
            f"diff --git a/{target_file} b/{target_file}\n"
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            "@@ -1,2 +1,4 @@\n"
            " def step():\n"
            f"+    {extra_var} = 1\n"
            "+    bypass_kv_lease_free(slot_id)\n"
        ).encode("utf-8")

    with XEngineArchive(db_path) as archive:
        archive.start_candidate(
            "g0001-acc",
            1,
            None,
            accepted_patch,
            "sha-acc",
            changed_files=(target_file,),
        )
        archive.accept_candidate("g0001-acc", str(tmp_path / "ev1"), 0.05)

        for idx, var in ((2, "x_a"), (3, "x_b")):
            cid = f"g000{idx}-leak"
            archive.start_candidate(
                cid,
                idx,
                "g0001-acc",
                _leak_patch(var),
                f"sha-leak-{idx}",
                changed_files=(target_file,),
            )
            archive.finish_candidate(
                cid,
                CandidateStatus.VERIFY_REJECTED,
                str(tmp_path / f"ev{idx}"),
                "TraceConformance VIOLATION: idle_kv_cache_usage=0.200000 > 0",
                gpu_hours=1.5,
            )

        report = run_evening_gate_promotion(
            archive,
            registry_path=registry_path,
            report_path=report_path,
            gpu_arch="sm120",
        )

    assert len(report.promoted_rule_ids) == 1
    rule_id = report.promoted_rule_ids[0]
    assert rule_id.startswith("DG-DYN-KV_LEAK-")
    assert report.total_saved_gpu_hours == pytest.approx(3.0)
    assert report_path.is_file()

    registry = load_distilled_guards(registry_path)
    assert len(registry.guards) == 1
    assert verify_guard_mutant_suite(registry.guards[0]).passed

    # Verify the newly promoted dynamic guard immediately blocks future candidates in RedTeamGate.
    cand_dir = tmp_path / "cand"
    (cand_dir / target_file).parent.mkdir(parents=True, exist_ok=True)
    (cand_dir / target_file).write_text(
        "def step():\n    bypass_kv_lease_free(slot_id)\n", encoding="utf-8"
    )
    rt_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=cand_dir,
        allowed_roots=(target_file,),
    )
    rt_task.distilled_guards_path.parent.mkdir(parents=True, exist_ok=True)
    rt_task.distilled_guards_path.write_text(
        registry_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    new_patch = _leak_patch("x_c")
    stats = PatchStats(
        patch=new_patch,
        changed_files=(target_file,),
        changed_lines=2,
    )
    with pytest.raises(RedTeamRejectedError, match=rule_id):
        run_redteam_gate(
            cand_dir,
            stats,
            rt_task,
            tmp_path / "rt-evidence",
        )


def test_dynamic_synthesizer_callback_still_enforces_5_gate_zero_fp_and_mutant_kill(
    tmp_path: Path,
) -> None:
    target_file = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    good_spec = DeclarativeGuardSpec(
        rule_id="DG-DYN-CUSTOM-01",
        category="async_lifetime",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\bunsafe_async_copy\s*\(",
        violated_invariant="Unsafe async copy without stream synchronization",
        why_it_fails="Triggers race condition under CUDA graph replay",
        canonical_fix="Use synchronized copy helper",
        positive_bad_file=target_file,
        positive_bad_snippet="unsafe_async_copy(dst, src)",
        negative_good_snippet="safe_sync_copy(dst, src)",
    )
    # Overly broad spec that also matches an accepted incumbent must be rejected.
    bad_fp_spec = DeclarativeGuardSpec(
        rule_id="DG-DYN-BROAD-FP-01",
        category="async_lifetime",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\b(?:unsafe_async_copy|safe_sync_copy)\s*\(",
        violated_invariant="Overly broad copy ban",
        why_it_fails="False-positives on accepted incumbent",
        canonical_fix="Narrow pattern",
        positive_bad_file=target_file,
        positive_bad_snippet="unsafe_async_copy(dst, src)",
        negative_good_snippet="noop_step()",
    )

    samples = [
        HistoricalPatchSample(
            candidate_id="g0001-acc",
            status="accepted",
            failure_reason="",
            patch_text="+safe_sync_copy(dst, src)",
            changed_files=(target_file,),
        ),
        HistoricalPatchSample(
            candidate_id="g0002-fail",
            status="verify_failed",
            failure_reason="parity_drift: exact_token_match_rate=0.5",
            patch_text="+unsafe_async_copy(dst, src)",
            gpu_hours=2.0,
            changed_files=(target_file,),
        ),
    ]

    v_good = evaluate_declarative_guard_promotion(good_spec, samples)
    assert v_good.promoted is True
    assert v_good.mutant_check_passed is True

    v_bad = evaluate_declarative_guard_promotion(bad_fp_spec, samples)
    assert v_bad.promoted is False
    assert v_bad.accepted_false_positives == ("g0001-acc",)

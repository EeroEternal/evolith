from __future__ import annotations

from pathlib import Path

import pytest

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    evaluate_guard_on_patch,
    extract_guard_rule_ids,
    load_distilled_guards,
    verify_guard_mutant_suite,
    verify_guard_pack_mutants,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gate_promoter import (
    HistoricalPatchSample,
    cluster_remote_failures,
    evaluate_declarative_guard_promotion,
    run_evening_gate_promotion,
    synthesize_dynamic_candidate_guards,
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
    assert rule_id.startswith("DG-DYN-KV-LEAK-")
    assert "_" not in rule_id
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


def test_inline_comment_cannot_bypass_min_cluster_size_threshold() -> None:
    target_file = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    samples = [
        HistoricalPatchSample(
            candidate_id="g0001-real",
            status="verify_failed",
            failure_reason="idle_kv_cache_usage=0.1 > 0",
            patch_text=(
                f"diff --git a/{target_file} b/{target_file}\n"
                f"--- a/{target_file}\n"
                f"+++ b/{target_file}\n"
                "@@ -1,1 +1,2 @@\n"
                "+shared_helper(x)\n"
            ),
            changed_files=(target_file,),
        ),
        HistoricalPatchSample(
            candidate_id="g0002-comment-only",
            status="verify_failed",
            failure_reason="idle_kv_cache_usage=0.1 > 0",
            patch_text=(
                f"diff --git a/{target_file} b/{target_file}\n"
                f"--- a/{target_file}\n"
                f"+++ b/{target_file}\n"
                "@@ -1,1 +1,2 @@\n"
                "+x = 1  # shared_helper(x)\n"
            ),
            changed_files=(target_file,),
        ),
    ]
    clusters = cluster_remote_failures(samples)
    synthesized = synthesize_dynamic_candidate_guards(clusters, samples, min_cluster_size=2)
    assert synthesized == []

    # Even if a guard is constructed externally, min_failures_caught=2 must reject a single real hit.
    spec = DeclarativeGuardSpec(
        rule_id="DG-DYN-KV-LEAK-TEST01",
        category="async_lifetime",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\bshared_helper\s*\(",
        violated_invariant="shared_helper call leaks KV",
        why_it_fails="causes idle KV cache leak",
        canonical_fix="remove shared_helper call",
        positive_bad_file=target_file,
        positive_bad_snippet="shared_helper(x)",
        negative_good_snippet="safe_helper(x)",
    )
    verdict = evaluate_declarative_guard_promotion(spec, samples, min_failures_caught=2)
    assert verdict.promoted is False
    assert verdict.failures_caught == ("g0001-real",)


def test_whitespace_and_sample_order_preserve_exact_call_regex_and_rule_id() -> None:
    target_file = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    s_tight = HistoricalPatchSample(
        candidate_id="g0001-tight",
        status="verify_failed",
        failure_reason="idle_kv_cache_usage=0.1 > 0",
        patch_text=(
            f"diff --git a/{target_file} b/{target_file}\n"
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            "@@ -1,1 +1,2 @@\n"
            "+shared_helper(x)\n"
        ),
        changed_files=(target_file,),
    )
    s_spaced = HistoricalPatchSample(
        candidate_id="g0002-spaced",
        status="verify_failed",
        failure_reason="idle_kv_cache_usage=0.1 > 0",
        patch_text=(
            f"diff --git a/{target_file} b/{target_file}\n"
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            "@@ -1,1 +1,2 @@\n"
            "+shared_helper (x)\n"
        ),
        changed_files=(target_file,),
    )

    fwd = synthesize_dynamic_candidate_guards(
        cluster_remote_failures([s_tight, s_spaced]),
        [s_tight, s_spaced],
        min_cluster_size=2,
    )
    rev = synthesize_dynamic_candidate_guards(
        cluster_remote_failures([s_spaced, s_tight]),
        [s_spaced, s_tight],
        min_cluster_size=2,
    )
    assert len(fwd) == 1 and len(rev) == 1
    assert fwd[0].rule_id == rev[0].rule_id
    assert fwd[0].forbidden_pattern == rev[0].forbidden_pattern == r"\bshared_helper\s*\("
    assert fwd[0].positive_bad_snippet == rev[0].positive_bad_snippet

    # Must NOT false-positive on non-call assignment `shared_helper = None`.
    assign_diff = (
        f"diff --git a/{target_file} b/{target_file}\n"
        f"--- a/{target_file}\n"
        f"+++ b/{target_file}\n"
        "@@ -1,1 +1,2 @@\n"
        "+shared_helper = None\n"
    )
    assert evaluate_guard_on_patch(fwd[0], assign_diff) == []
    # Must still catch both spaced and unspaced calls.
    assert len(evaluate_guard_on_patch(fwd[0], s_spaced.patch_text)) == 1
    assert len(evaluate_guard_on_patch(fwd[0], s_tight.patch_text)) == 1


def test_dynamic_guard_rule_id_matches_loop_roi_extraction_regex() -> None:
    msg = (
        "[DG-DYN-KV-LEAK-ADECAB] and [DG-DYN-KV_LEAK-ADECAB] and "
        "[DG-EDGE-CASE_] blocked; ignore too-long "
        f"[DG-{'A' * 50}] and duplicate [DG-DYN-KV-LEAK-ADECAB]"
    )
    assert extract_guard_rule_ids(msg) == [
        "DG-DYN-KV-LEAK-ADECAB",
        "DG-DYN-KV_LEAK-ADECAB",
        "DG-EDGE-CASE_",
    ]


def test_cross_cluster_hits_cannot_satisfy_dynamic_guard_min_cluster_size() -> None:
    target_file = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    patch_shared = (
        f"diff --git a/{target_file} b/{target_file}\n"
        f"--- a/{target_file}\n"
        f"+++ b/{target_file}\n"
        "@@ -1,1 +1,2 @@\n"
        "+shared_helper(x)\n"
    )
    samples = [
        # Cluster A (`kv_leak`): only 1 sample actually calls `shared_helper(x)`.
        HistoricalPatchSample(
            candidate_id="g0001-kv",
            status="verify_failed",
            failure_reason="idle_kv_cache_usage=0.1 > 0",
            patch_text=patch_shared,
            changed_files=(target_file,),
        ),
        # Cluster B (`cuda_oom`): unrelated cluster happens to also call `shared_helper(x)`.
        HistoricalPatchSample(
            candidate_id="g0002-oom",
            status="screen_failed",
            failure_reason="CUDA out of memory",
            patch_text=patch_shared,
            changed_files=(target_file,),
        ),
    ]
    spec = DeclarativeGuardSpec(
        rule_id="DG-DYN-KV-LEAK-CROSS1",
        category="async_lifetime",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\bshared_helper\s*\(",
        violated_invariant="shared_helper call leaks KV",
        why_it_fails="causes idle KV cache leak",
        canonical_fix="remove shared_helper call",
        positive_bad_file=target_file,
        positive_bad_snippet="shared_helper(x)",
        negative_good_snippet="safe_helper(x)",
        source_failure_ids=("g0001-kv",),
    )
    verdict = evaluate_declarative_guard_promotion(
        spec,
        samples,
        min_failures_caught=2,
        required_source_failure_ids=spec.source_failure_ids,
    )
    assert verdict.promoted is False
    assert verdict.failures_caught == ("g0001-kv", "g0002-oom")
    assert "within its source cluster" in verdict.reason
    duplicate = evaluate_declarative_guard_promotion(
        spec,
        [samples[0], samples[0]],
        min_failures_caught=2,
        required_source_failure_ids=spec.source_failure_ids,
    )
    assert not duplicate.promoted
    with pytest.raises(ValueError, match="GuardDSL-04"):
        DeclarativeGuardSpec.model_validate({**spec.model_dump(), "rule_id": "DG-OK\n"})


@pytest.mark.parametrize("claimed", [(), ("kv-a", "oom")])
def test_callback_cannot_pool_unrelated_hits(tmp_path: Path, claimed: tuple[str, ...]) -> None:
    target = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    spec = DeclarativeGuardSpec(
        rule_id="DG-CUSTOM-CLUSTER",
        category="async_lifetime",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\bshared_helper\s*\(",
        violated_invariant="shared_helper leaks KV",
        why_it_fails="causes an idle KV cache leak",
        canonical_fix="call safe_helper",
        positive_bad_file=target,
        positive_bad_snippet="shared_helper(x)",
        negative_good_snippet="safe_helper(x)",
        source_failure_ids=claimed,
    )
    registry = tmp_path / "guards.json"
    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        for i, (cid, reason) in enumerate(
            [("kv-a", "KV leak"), ("oom", "CUDA out of memory"), ("kv-b", "KV leak")], 1
        ):
            patch = f"--- a/{target}\n+++ b/{target}\n@@ -0,0 +1 @@\n+shared_helper({i})\n"
            archive.start_candidate(cid, i, None, patch.encode(), f"sha-{i}", changed_files=(target,))
            archive.finish_candidate(cid, CandidateStatus.VERIFY_REJECTED, str(tmp_path / cid), reason)
            if i < 2:
                continue
            report = run_evening_gate_promotion(
                archive,
                registry_path=registry,
                dynamic_synthesizer=lambda cluster, _: [spec] if cluster.signature == "kv_leak" else [],
            )
            if i == 2:
                assert spec.rule_id in report.rejected_rule_ids
            else:
                assert spec.rule_id in report.promoted_rule_ids
    saved = next(g for g in load_distilled_guards(registry).guards if g.rule_id == spec.rule_id)
    assert set(saved.source_failure_ids) == {"kv-a", "kv-b"}


def test_roi_only_extracts_complete_rule_tokens() -> None:
    longest = "DG-" + "A" * 45
    assert extract_guard_rule_ids(
        f"[DG-] prefixDG-BAD DG-BADsuffix DG-A_foo {longest}Z [DG-OK-] [{longest}]"
    ) == ["DG-OK-", longest]
    assert extract_guard_rule_ids("DG-A; RT-FOO; RT-FOO", prefix="RT-") == ["RT-FOO"]

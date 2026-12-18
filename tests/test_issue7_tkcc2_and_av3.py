"""Unit tests for Issue #7 TKCC-2 (Tier-0 Mini-Stack Pre-Screen) and AV-3 (Auto Stepping-Stone Composition)."""

from __future__ import annotations

from pathlib import Path

from evolith.models import EvolutionPlane
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.composer import select_and_compose_best_stepping_stone_pair
from evolith.xengine.task import CandidateStatus, PatchStats
from evolith.xengine.tier0_prescreen import (
    Tier0MiniStackMetrics,
    Tier0MiniStackSpec,
    evaluate_tier0_eligibility,
    evaluate_tier0_ministack_decision,
)


def test_tkcc2_tier0_eligibility_and_fail_closed_prescreen(tmp_path: Path) -> None:
    py_only = PatchStats(
        patch=b"diff --git a/worker/xengine_worker/models/deepseek_v41_sm120.py b/worker/xengine_worker/models/deepseek_v41_sm120.py\n",
        changed_lines=12,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    assert not evaluate_tier0_eligibility(py_only).eligible
    for root in ("base", "candidate"):
        path = tmp_path / root / py_only.changed_files[0]
        path.parent.mkdir(parents=True)
        path.write_text(f"revision = {root!r}")
    elig_py = evaluate_tier0_eligibility(
        py_only, baseline_root=tmp_path / "base", source_root=tmp_path / "candidate"
    )
    assert elig_py.eligible is True
    assert elig_py.mode == "persistent_worker_python_only"

    rust_patch = PatchStats(
        patch=b"diff --git a/crates/xe-scheduler/src/serving.rs b/crates/xe-scheduler/src/serving.rs\n",
        changed_lines=10,
        changed_files=("crates/xe-scheduler/src/serving.rs",),
    )
    elig_rs = evaluate_tier0_eligibility(rust_patch)
    assert elig_rs.eligible is False
    assert elig_rs.mode == "cold_container_required"

    # Passing Tier-0 ALWAYS preserves cold_verify_required=True (never promotes directly).
    spec = Tier0MiniStackSpec(min_speedup_ratio=1.01)
    good = evaluate_tier0_ministack_decision(
        Tier0MiniStackMetrics(
            cuda_graph_captured=True,
            triton_recompilations=0,
            greedy_exact_match_rate=1.0,
            baseline_step_ms=10.0,
            candidate_step_ms=9.5,
        ),
        spec=spec,
    )
    assert good.passed_prescreen is True
    assert good.proceed_to_cold_verify is True
    assert good.cold_verify_required is True
    assert good.speedup_ratio > 1.05

    # Negative controls: CUDAGraph failure, Triton recomp, parity drift, or flat speedup all fail closed.
    bad = evaluate_tier0_ministack_decision(
        Tier0MiniStackMetrics(
            cuda_graph_captured=False,
            triton_recompilations=2,
            greedy_exact_match_rate=0.95,
            baseline_step_ms=10.0,
            candidate_step_ms=10.2,
        ),
        spec=spec,
    )
    assert bad.passed_prescreen is False
    assert bad.proceed_to_cold_verify is False
    assert any("[TKCC-2-01]" in r for r in bad.reasons)
    assert any("[TKCC-2-02]" in r for r in bad.reasons)
    assert any("[TKCC-2-03]" in r for r in bad.reasons)
    assert any("[TKCC-2-04]" in r for r in bad.reasons)


def test_av3_select_and_compose_best_stepping_stone_pair(tmp_path: Path) -> None:
    base_dir = tmp_path / "repo"
    (base_dir / "worker/xengine_worker/kernels_sm120").mkdir(parents=True)
    (base_dir / "worker/xengine_worker/models").mkdir(parents=True)
    (base_dir / "worker/xengine_worker/kernels_sm120/shm_allreduce.py").write_text(
        "A = 1\n", encoding="utf-8"
    )
    (base_dir / "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py").write_text(
        "B = 1\n", encoding="utf-8"
    )

    patch_a = (
        "diff --git a/worker/xengine_worker/kernels_sm120/shm_allreduce.py b/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        "--- a/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        "+++ b/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
        "@@ -1 +1 @@\n"
        "-A = 1\n"
        "+A = 2\n"
    ).encode("utf-8")
    patch_b = (
        "diff --git a/worker/xengine_worker/models/deepseek_v41_sm120_dspark.py b/worker/xengine_worker/models/deepseek_v41_sm120_dspark.py\n"
        "--- a/worker/xengine_worker/models/deepseek_v41_sm120_dspark.py\n"
        "+++ b/worker/xengine_worker/models/deepseek_v41_sm120_dspark.py\n"
        "@@ -1 +1 @@\n"
        "-B = 1\n"
        "+B = 2\n"
    ).encode("utf-8")

    archive = XEngineArchive(tmp_path / "archive.sqlite3")
    archive.start_candidate(
        candidate_id="g0021",
        generation=21,
        parent_id="g0018",
        patch=patch_a,
        source_hash="aaa",
        plane=EvolutionPlane.L1_KERNEL,
        changed_lines=10,
        changed_files=("worker/xengine_worker/kernels_sm120/shm_allreduce.py",),
        hypothesis="comm overlap",
        patch_summary="shm_allreduce overlap",
        upstream_sha="deadbeef",
    )
    archive.finish_candidate(
        candidate_id="g0021",
        status=CandidateStatus.VERIFY_REJECTED,
        evidence_dir=str(tmp_path / "ev21"),
        failure_reason="geomean gain +2.88% < +3.00%",
        geomean_gain=0.0288,
        net_gate_ratio=1.0288,
    )
    archive.start_candidate(
        candidate_id="g0025",
        generation=25,
        parent_id="g0018",
        patch=patch_b,
        source_hash="bbb",
        plane=EvolutionPlane.L2_SCHEDULER,
        changed_lines=12,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",),
        hypothesis="dspark graph capture",
        patch_summary="dspark graph",
        upstream_sha="deadbeef",
    )
    archive.finish_candidate(
        candidate_id="g0025",
        status=CandidateStatus.VERIFY_REJECTED,
        evidence_dir=str(tmp_path / "ev25"),
        failure_reason="geomean gain +2.60% < +3.00%",
        geomean_gain=0.0260,
        net_gate_ratio=1.0260,
    )

    composed = select_and_compose_best_stepping_stone_pair(
        archive,
        base_dir,
        upstream_sha="deadbeef",
        parent_id="g0018",
    )
    assert composed is not None
    assert composed.composition_key == "g0021+g0025"
    assert b"+A = 2" in composed.composed_patch
    assert b"+B = 2" in composed.composed_patch
    assert composed.pair.additive_gain_estimate > 0.05

    # Already-attempted pair is skipped cleanly.
    skipped = select_and_compose_best_stepping_stone_pair(
        archive,
        base_dir,
        upstream_sha="deadbeef",
        parent_id="g0018",
        attempted_keys={"g0021+g0025"},
    )
    assert skipped is None

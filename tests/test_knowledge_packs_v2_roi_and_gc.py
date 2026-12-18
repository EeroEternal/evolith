"""Tests for Knowledge Packs v2: P0 common pack/freshness/subtractive GC,
P1 model/primitive scoping & deterministic priority ranking, and
P2 accepted-candidate recipe distillation & Knowledge ROI telemetry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from evolith.core.guard_dsl import DeclarativeGuardSpec
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    FactKind,
    InvalidationFingerprint,
    distill_recipe_from_accepted_candidate,
)
from evolith.core.knowledge_packs import (
    export_facts_to_knowledge_pack,
    export_guards_to_knowledge_pack,
    load_knowledge_pack_facts,
    load_knowledge_pack_guards,
    render_knowledge_packs_with_ids,
    verify_repository_knowledge_packs,
)
from evolith.xengine.archive import XEngineArchive


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def test_p0_common_guards_runtime_tags_and_subtractive_gc(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    violations = verify_repository_knowledge_packs(repo_root)
    assert not violations, violations

    # 1. Common PyTorch guards load on non-SM120 backends (`sail_ppu`, `ascend_910c`)
    sail_guard_ids = {
        g.rule_id for g in load_knowledge_pack_guards(repo_root, hardware_arch="sail_ppu")
    }
    assert "DG-PYTORCH-INT64-IDX-01" in sail_guard_ids
    assert "DG-PYTORCH-WHERE-OUT-01" in sail_guard_ids
    assert "DG-SM120-GREEN-COOP-01" not in sail_guard_ids

    # 2. All tracked SM120 & SAIL capsules carry non-empty `runtime_tags` freshness fingerprints
    for arch in ("sm120", "sail_ppu"):
        facts = load_knowledge_pack_facts(repo_root, hardware_arch=arch)
        assert len(facts) >= 3
        assert all(bool(f.fingerprint.runtime_tags) for f in facts)

    # 3. `[Evolith-GuardDSL-13]` rejects arch-agnostic guard (`gpu_arch=None`) trapped in arch pack
    trapped_guard = DeclarativeGuardSpec(
        rule_id="DG-TRAPPED-01",
        category="value_ranges",
        gpu_arch=None,
        file_globs=("worker/**/*.py",),
        forbidden_pattern=r"\btorch\.where\s*\([^;\n]*,\s*0\s*,\s*out\s*=",
        violated_invariant="scalar in torch.where out=",
        why_it_fails="raises TypeError",
        canonical_fix="use tensor",
        positive_bad_file="worker/a.py",
        positive_bad_snippet="torch.where(m, x, 0, out=b)",
        negative_good_snippet="torch.where(m, x, z, out=b)",
        supersedes_fact_subjects=("superseded.subject.demo",),
    )
    export_guards_to_knowledge_pack([trapped_guard], tmp_path / "knowledge_packs" / "nvidia_sm120")
    errs = verify_repository_knowledge_packs(tmp_path)
    assert any("[Evolith-GuardDSL-13]" in e for e in errs), errs

    # 4. Subtractive GC prunes superseded facts on export & `[Evolith-KDG-10]` catches redundant ones
    superseded_fact = DistilledFact(
        kind=FactKind.FALSIFIED_MECHANISM,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="superseded.subject.demo",
        scope_roots=("worker",),
        summary="Legacy falsified mechanism already covered by Ring-1 guard",
        actionable_rule="Do not emit scalar out= in torch.where",
        evidence_sha256=_sha("superseded"),
        source_candidate_ids=("scout-1",),
        fingerprint=InvalidationFingerprint(gpu_arch="sm120", runtime_tags={"triton": "3.7.1"}),
    )
    kept_fact = DistilledFact(
        kind=FactKind.RESOURCE_CEILING,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="kept.hbm.ceiling",
        scope_roots=("worker",),
        summary="Keep 150 MiB HBM headroom",
        actionable_rule="Reserve >= 150 MiB free HBM",
        evidence_sha256=_sha("kept"),
        source_candidate_ids=("scout-2",),
        fingerprint=InvalidationFingerprint(gpu_arch="sm120", runtime_tags={"triton": "3.7.1"}),
    )
    pack_dir = tmp_path / "gc_test" / "knowledge_packs" / "nvidia_sm120"
    common_dir = tmp_path / "gc_test" / "knowledge_packs" / "common"
    export_guards_to_knowledge_pack([trapped_guard], common_dir)
    # Write without active_guards -> CI catches `[Evolith-KDG-10]`
    export_facts_to_knowledge_pack([superseded_fact, kept_fact], pack_dir)
    gc_errs = verify_repository_knowledge_packs(tmp_path / "gc_test")
    assert any("[Evolith-KDG-10]" in e for e in gc_errs), gc_errs
    # Re-export with active_guards -> subtractive GC removes `superseded_fact` cleanly
    export_facts_to_knowledge_pack(
        [superseded_fact, kept_fact],
        pack_dir,
        active_guards=[trapped_guard],
        replace_existing=True,
    )
    assert not verify_repository_knowledge_packs(tmp_path / "gc_test")
    remaining = load_knowledge_pack_facts(tmp_path / "gc_test", hardware_arch="sm120")
    assert [f.subject_key for f in remaining] == ["kept.hbm.ceiling"]


def test_p1_model_primitive_scoping_and_deterministic_priority_ranking(tmp_path: Path) -> None:
    fp = InvalidationFingerprint(gpu_arch="sm120", runtime_tags={"triton": "3.7.1"})
    dsv_only = DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="dsv41.engram_only",
        scope_roots=("worker/xengine_worker/kernels_sm120",),
        model_families=("deepseek_v41",),
        summary="DeepSeek-V4.1 Engram-only recipe",
        actionable_rule="Keep Engram async prefetch on DeepSeek-V4.1.",
        evidence_sha256=_sha("dsv"),
        fingerprint=fp,
    )
    qwen_recipe = DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="qwen4.rmsnorm_warps4",
        scope_roots=("worker/xengine_worker/kernels_sm120",),
        model_families=("qwen4_moe",),
        primitive_ids=("norm.rmsnorm_gemma_unit_offset",),
        summary="Qwen4 grouped Gemma RMSNorm warps=4 win",
        actionable_rule="Use num_warps=4 for BLOCK_G<=2048.",
        evidence_sha256=_sha("qwen"),
        fingerprint=fp,
    )
    hbm_ceiling = DistilledFact(
        kind=FactKind.RESOURCE_CEILING,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="sm120.hbm_ceiling",
        scope_roots=("worker/xengine_worker/kernels_sm120",),
        summary="SM120 HBM ceiling 83 GiB",
        actionable_rule="Reserve >= 150 MiB free HBM.",
        evidence_sha256=_sha("hbm"),
        fingerprint=fp,
    )
    low_prio_falsified = DistilledFact(
        kind=FactKind.FALSIFIED_MECHANISM,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="sm120.aaa_low_prio_falsified",
        scope_roots=("worker/xengine_worker/kernels_sm120",),
        summary="Low-priority falsified micro tweak " + ("x" * 160),
        actionable_rule="Skip micro tweak.",
        evidence_sha256=_sha("falsified"),
        fingerprint=fp,
    )
    pack_dir = tmp_path / "knowledge_packs" / "nvidia_sm120"
    export_facts_to_knowledge_pack(
        [dsv_only, qwen_recipe, hbm_ceiling, low_prio_falsified], pack_dir
    )

    # Tight char budget: `hbm_ceiling` (Tier 0) and `qwen_recipe` (Tier 1) MUST beat `low_prio_falsified` (Tier 3),
    # while `dsv_only` is filtered out for `qwen4_moe`.
    text1, ids1 = render_knowledge_packs_with_ids(
        tmp_path,
        allowed_roots=("worker/xengine_worker/kernels_sm120",),
        hardware_arch="sm120",
        model_family="qwen4_moe",
        primitive_ids=("norm.rmsnorm_gemma_unit_offset",),
        max_chars=260,
    )
    text2, ids2 = render_knowledge_packs_with_ids(
        tmp_path,
        allowed_roots=("worker/xengine_worker/kernels_sm120",),
        hardware_arch="sm120",
        model_family="qwen4_moe",
        primitive_ids=("norm.rmsnorm_gemma_unit_offset",),
        max_chars=260,
    )
    assert text1 == text2 and ids1 == ids2  # 100% APC byte-deterministic
    assert "DeepSeek-V4.1 Engram-only" not in text1
    assert "SM120 HBM ceiling 83 GiB" in text1
    assert "Qwen4 grouped Gemma RMSNorm warps=4 win" in text1
    assert "Low-priority falsified micro tweak" not in text1
    assert ids1 == (hbm_ceiling.fact_id, qwen_recipe.fact_id)


def test_p2_accepted_recipe_distiller_and_knowledge_roi_telemetry(tmp_path: Path) -> None:
    fp = InvalidationFingerprint(
        gpu_arch="sm120",
        interconnect="pcie_pxb_dual_numa",
        topology_key="pp1_tp8",
        runtime_tags={"triton": "3.7.1"},
    )
    recipe = distill_recipe_from_accepted_candidate(
        candidate_id="g0042-win",
        hypothesis="Use 4 warps on grouped Gemma RMSNorm (no leak from /fast2/tmp/run.py)",
        metric_delta="in512_c32:+3.10%, in2048_c8:+5.97%",
        geomean_gain=0.045,
        changed_files=["worker/xengine_worker/kernels_sm120/primitives/rmsnorm.py"],
        evidence_sha256=_sha("g0042"),
        fingerprint=fp,
        model_family="qwen4_moe",
        primitive_id="norm.rmsnorm_gemma_unit_offset",
        niche_key="rmsnorm_warps",
    )
    assert recipe.kind == FactKind.CONSTRUCTIVE_RECIPE
    assert recipe.evidence_kind == CausalEvidenceKind.PAIRED_REPEAT_WINNER
    assert recipe.model_families == ("qwen4_moe",)
    assert recipe.primitive_ids == ("norm.rmsnorm_gemma_unit_offset",)
    assert "/fast2/" not in recipe.summary

    exported_pack_root = tmp_path / "exported_pack_repo"
    export_facts_to_knowledge_pack(
        [recipe],
        exported_pack_root / "knowledge_packs" / "nvidia_sm120",
    )
    assert verify_repository_knowledge_packs(exported_pack_root) == []

    abba_recipe = distill_recipe_from_accepted_candidate(
        candidate_id="g0043-abba",
        hypothesis="4-leg interleaved AB/BA RMSNorm warp schedule",
        metric_delta="in512_c32:+4.20%",
        geomean_gain=0.042,
        changed_files=["worker/xengine_worker/kernels_sm120/primitives/rmsnorm.py"],
        evidence_sha256=_sha("g0043"),
        fingerprint=fp,
        abba_run_ids=("run_a1", "run_b1", "run_b2", "run_a2"),
    )
    assert abba_recipe.evidence_kind == CausalEvidenceKind.VERIFIED_ABBA_WINNER
    assert abba_recipe.minimized_witness is not None
    assert abba_recipe.minimized_witness["abba_run_ids"] == [
        "run_a1",
        "run_b1",
        "run_b2",
        "run_a2",
    ]

    with pytest.raises(ValueError, match="Evolith-KDG-14"):
        distill_recipe_from_accepted_candidate(
            candidate_id="g0044-bad-abba",
            hypothesis="Missing 4-leg AB/BA run IDs",
            metric_delta="in512_c32:+1.00%",
            geomean_gain=0.01,
            changed_files=["worker/xengine_worker/kernels_sm120/primitives/rmsnorm.py"],
            evidence_sha256=_sha("g0044"),
            fingerprint=fp,
            evidence_kind=CausalEvidenceKind.VERIFIED_ABBA_WINNER,
        )

    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        archive.record_fact_injections(["fact-live", "fact-dead"])
        archive.record_fact_injections(["fact-dead"])
        archive.record_fact_accepted_outcomes(["fact-live"])
        archive.record_guard_blocks(["DG-SM120-GREEN-COOP-01", "DG-SM120-GREEN-COOP-01"])
        roi = archive.list_knowledge_roi(min_injections_for_dead=2)

    assert roi["dead_fact_ids"] == ["fact-dead"]
    facts_by_id = {r["item_id"]: r for r in roi["facts"]}
    assert facts_by_id["fact-live"]["injected_count"] == 1
    assert facts_by_id["fact-live"]["accepted_after_inject_count"] == 1
    assert facts_by_id["fact-dead"]["injected_count"] == 2
    assert facts_by_id["fact-dead"]["accepted_after_inject_count"] == 0
    guards_by_id = {r["item_id"]: r for r in roi["guards"]}
    assert guards_by_id["DG-SM120-GREEN-COOP-01"]["guard_block_count"] == 1


def test_glob_subtractive_gc_prunes_green_split_and_runtime_tags_infer_staleness() -> None:
    from evolith.core.knowledge import FactFreshness, evaluate_fact_freshness
    from evolith.xengine.memory_ring import (
        build_xengine_invalidation_fingerprint,
        infer_runtime_tags_from_task,
    )

    repo_root = Path(__file__).resolve().parents[1]
    sm120_facts = load_knowledge_pack_facts(repo_root, hardware_arch="sm120")
    assert not any("green_split_" in f.subject_key for f in sm120_facts)

    tags = infer_runtime_tags_from_task("vllm/vllm-openai:v0.32.0", gpu_arch="sm120")
    assert tags == {"vllm": "0.32.0"}
    active_fp = build_xengine_invalidation_fingerprint(None, gpu_arch="sm120", runtime_tags=tags)
    sample_fact = sm120_facts[0]
    freshness, why = evaluate_fact_freshness(sample_fact, active_fp)
    assert freshness == FactFreshness.STALE_NEEDS_REPROBE
    assert "vllm" in why

"""Tests for Tencent-Hunyuan/Hy4-flash SM120 onboarding, Z3 dual-pool/DFly2 proofs & TensorLean specs (#83)."""

from __future__ import annotations

import json
from pathlib import Path

from evolith.core.dsl_templates import BUILTIN_KERNEL_DSL_TEMPLATES
from evolith.core.graph_coverage import scan_source_graph_breaks
from evolith.core.knowledge import scan_privacy_leaks
from evolith.core.knowledge_packs import (
    load_knowledge_pack_facts,
    verify_repository_knowledge_packs,
)
from evolith.core.topology import PrecisionTrack
from evolith.formal import (
    HY4_DEFAULT_DFLY_TARGET_LAYERS,
    HY4_DEFAULT_SWA_PATTERN,
    HY4_FLASH_RING0_SPECS,
    TensorLeanFiveTupleSpec,
    classify_precision_track_from_spec_tol,
    compute_min_safe_swa_ring_pages,
    emit_tensorlean_spec_module,
    verify_ring0_spec_immutability,
    verify_z3_hy4_dfly2_kv_index_share,
    verify_z3_hy4_dual_pool_swa_conservation,
    verify_z3_hy4_spec_indexer_rollback_freedom,
)
from evolith.model_families import get_model_family
from evolith.targets.registry import get_target
from evolith.targets.xengine.sm120 import SM120_HY4_FLASH_TARGET, Sm120Policy


def test_hy4_flash_model_family_and_sm120_target_registered() -> None:
    spec = get_model_family("hy4_flash")
    assert spec.name == "hy4_flash"
    assert spec.page_block_tokens == 128
    assert spec.default_speculative_method == "dfly2"
    assert spec.default_num_spec_tokens == 5
    assert spec.attention_geometry is not None
    assert spec.attention_geometry.attention_kind == "mla_sparse_swa"
    assert spec.attention_geometry.qk_nope_head_dim == 192
    assert spec.attention_geometry.qk_rope_head_dim == 64
    assert spec.attention_geometry.v_head_dim == 256
    assert spec.attention_geometry.has_compressed_kv_latent is True
    assert "latent_moe_experts" in spec.operator_families
    assert "engram_ngram_memory" in spec.operator_families
    assert "ihc_mixes" in spec.operator_families

    target = get_target("xengine", "nvidia_sm120", "hy4_flash")
    assert target == SM120_HY4_FLASH_TARGET
    assert "latent_moe_experts" in target.supported_operator_families
    assert "swa_mla_attn" in target.supported_operator_families

    policy = Sm120Policy()
    env_dict = policy.to_worker_env_dict()
    assert env_dict["XENGINE_HY4_ENABLE_FUSED_IHC"] == "1"
    assert env_dict["XENGINE_HY4_ENGRAM_HOST_OFFLOAD"] == "1"
    assert env_dict["XENGINE_HY4_CLAMPED_LATENT_MOE"] == "1"
    worker_dict = policy.to_worker_policy_dict()
    assert worker_dict["hy4_enable_fused_ihc"] == 1
    assert worker_dict["hy4_enable_engram_host_offload"] == 1
    assert worker_dict["hy4_enable_clamped_latent_moe"] == 1


def test_hy4_dsl_templates_are_graph_safe_and_emit_tensorlean_specs() -> None:
    for tmpl_id in ("sm120_hy4_ihc_collapse_triton", "sm120_hy4_clamped_swiglu_triton"):
        assert tmpl_id in BUILTIN_KERNEL_DSL_TEMPLATES
        tmpl = BUILTIN_KERNEL_DSL_TEMPLATES[tmpl_id]
        assert tmpl.arch_tag == "sm_120a"
        assert "@triton.autotune" not in tmpl.skeleton_code
        assert "tl.int64" in tmpl.skeleton_code
        breaks = scan_source_graph_breaks(tmpl.skeleton_code, file_path=f"{tmpl_id}.py")
        assert len(breaks) == 0

        base_spec = TensorLeanFiveTupleSpec(
            spec_id=tmpl.template_id,
            namespace="Evolith.Hy4Flash",
            in_type_decl="Tensor ℝ [M, N]",
            out_type_decl="Tensor ℝ [M, K]",
        )
        lean_mod = emit_tensorlean_spec_module(base_spec, dsl_template=tmpl)
        assert f"def layout_{tmpl_id} : LayoutDescriptor" in lean_mod
        assert f"def spec_{tmpl_id} : KernelSpec" in lean_mod


def test_hy4_ring0_specs_immutability_and_precision_track() -> None:
    assert set(HY4_FLASH_RING0_SPECS) == {
        "hy4_ihc_stream_collapse",
        "hy4_clamped_swiglu_latent_moe",
        "hy4_gated_sink_mla",
    }
    for spec_id, spec in HY4_FLASH_RING0_SPECS.items():
        track, _ = classify_precision_track_from_spec_tol(spec.spec_tol)
        assert track == PrecisionTrack.LOSSLESS, f"{spec_id} should classify as LOSSLESS"

        layout_variant = spec.model_copy(
            update={"spec_layout_lean": "def custom_layout : Nat := 128"}
        )
        ok, err = verify_ring0_spec_immutability(spec, layout_variant)
        assert ok is True and err is None

        tampered = spec.model_copy(update={"spec_math_lean": "fun _ _ => 0"})
        ok_bad, err_bad = verify_ring0_spec_immutability(spec, tampered)
        assert ok_bad is False
        assert err_bad is not None and "[Evolith-TL-01]" in err_bad


def test_z3_hy4_dual_pool_swa_conservation_catches_5page_race_and_proves_6pages() -> None:
    min_pages = compute_min_safe_swa_ring_pages(
        sliding_window=512,
        page_block_tokens=128,
        spec_block_tokens=6,
    )
    assert min_pages == 6

    res_unsafe = verify_z3_hy4_dual_pool_swa_conservation(
        swa_ring_pages=5,
        sliding_window=512,
        page_block_tokens=128,
        spec_block_tokens=6,
    )
    assert res_unsafe.passed is False
    assert res_unsafe.verdict == "VIOLATION"
    assert res_unsafe.counterexample is not None
    assert "[Evolith-HY4-Z3-01]" in res_unsafe.counterexample

    res_safe = verify_z3_hy4_dual_pool_swa_conservation(
        swa_ring_pages=6,
        sliding_window=512,
        page_block_tokens=128,
        spec_block_tokens=6,
    )
    assert res_safe.passed is True
    assert res_safe.verdict in {"PROVED", "PASS"}


def test_z3_hy4_dfly2_kv_index_share_proves_default_and_rejects_swa_or_mismatch() -> None:
    assert len(HY4_DEFAULT_SWA_PATTERN) == 42
    assert sum(1 for x in HY4_DEFAULT_SWA_PATTERN if x == 0) == 12
    assert sum(1 for x in HY4_DEFAULT_SWA_PATTERN if x == 1) == 30
    assert HY4_DEFAULT_DFLY_TARGET_LAYERS == (25, 29, 33, 37, 41)

    res_ok = verify_z3_hy4_dfly2_kv_index_share()
    assert res_ok.passed is True
    assert res_ok.verdict in {"PROVED", "PASS"}

    bad_swa_cfg = {
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [24, 29, 33, 37, 41],  # layer 24 has swa_pattern[24] == 1!
        "dfly_target_index_layer": [24, 29, 33, 37, 41],
        "text_config": {"swa_pattern": list(HY4_DEFAULT_SWA_PATTERN)},
    }
    res_bad_swa = verify_z3_hy4_dfly2_kv_index_share(bad_swa_cfg)
    assert res_bad_swa.passed is False
    assert res_bad_swa.counterexample is not None
    assert "[Evolith-HY4-Z3-02]" in res_bad_swa.counterexample

    bad_mismatch_cfg = {
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [29, 29, 33, 37, 41],
        "text_config": {"swa_pattern": list(HY4_DEFAULT_SWA_PATTERN)},
    }
    res_bad_mm = verify_z3_hy4_dfly2_kv_index_share(bad_mismatch_cfg)
    assert res_bad_mm.passed is False
    assert res_bad_mm.counterexample is not None
    assert "[Evolith-HY4-Z3-02]" in res_bad_mm.counterexample


def test_z3_hy4_spec_indexer_rollback_freedom_proves_strict_and_catches_non_strict() -> None:
    res_ok = verify_z3_hy4_spec_indexer_rollback_freedom(
        compress_ratio=4,
        spec_block_tokens=6,
        strict_lt_qgrp=True,
    )
    assert res_ok.passed is True
    assert res_ok.verdict in {"PROVED", "PASS"}

    res_bug = verify_z3_hy4_spec_indexer_rollback_freedom(
        compress_ratio=4,
        spec_block_tokens=6,
        strict_lt_qgrp=False,
    )
    assert res_bug.passed is False
    assert res_bug.verdict == "VIOLATION"
    assert res_bug.counterexample is not None
    assert "[Evolith-HY4-Z3-03]" in res_bug.counterexample


def test_hy4_phase2_knowledge_capsules_and_profile_verified() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    violations = verify_repository_knowledge_packs(repo_root)
    assert violations == [], violations

    facts = load_knowledge_pack_facts(repo_root, hardware_arch="sm120")
    subjects = {f.subject_key: f for f in facts}
    expected_subjects = {
        "hy4_flash.ep_latent_moe_cpp_align_fp8_tc_sm120",
        "hy4_flash.splitkv_mla_and_group_key_cache_no_2048_cliff",
        "hy4_flash.dfly2_zero_kv_cudagraph_concurrency_crossover",
    }
    assert expected_subjects.issubset(subjects.keys())
    expected_rel = (
        "docs/benchmarks/sm120_6000d_hy4_flash_20261206/hy4_flash_phase2_abba_dfly2_verify.json"
    )
    for subj in expected_subjects:
        cap = subjects[subj]
        assert cap.minimized_witness is not None
        assert cap.minimized_witness.get("tracked_evidence_relpath") == expected_rel

    ev_data = json.loads((repo_root / expected_rel).read_text(encoding="utf-8"))
    assert ev_data["model_family"] == "hy4_flash"
    assert ev_data["adaptive_dfly2_crossover_policy"]["triton_recompilations_zero_verified"] is True

    profile_path = repo_root / "profiles" / "sm120_6000d_hy4_flash_xengine.json"
    profile_raw = profile_path.read_text(encoding="utf-8")
    assert scan_privacy_leaks(profile_raw, "profiles/sm120_6000d_hy4_flash_xengine.json") == []
    profile_obj = json.loads(profile_raw)
    assert profile_obj["model_family"] == "hy4_flash"
    assert profile_obj["nebula"]["speculative_method"] == "dfly2"

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.register_wall import (
    KernelRegisterAudit,
    format_register_wall_guidance,
    recommend_attention_register_strategy,
)
from evolith.core.topology import PrecisionTrack
from evolith.hardware import get_accelerator, list_accelerators, resolve_accelerator_by_arch
from evolith.model_families import (
    AttentionGeometrySpec,
    ModelFamilySpec,
    get_model_family,
    list_model_families,
)
from evolith.models import EvolutionPlane
from evolith.targets import Sm120Policy, get_target, list_targets, load_profile
from evolith.targets.export_nebula import export_profile_for_nebula
from evolith.xengine.hardware import BUILTIN_HARDWARE_PROFILES
from evolith.xengine.workspace import classify_plane

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hardware_model_and_target_registries() -> None:
    hw_names = {h.name for h in list_accelerators()}
    assert {"nvidia_sm120", "thead_ppu_zw810e"}.issubset(hw_names)
    assert get_accelerator("thead_ppu_zw810e").docker_backend == "sail"
    assert get_accelerator("nvidia_sm120").docker_backend == "sm120"

    mf_names = {m.name for m in list_model_families()}
    assert {"deepseek_v41", "qwen35_moe", "qwen4_moe"}.issubset(mf_names)
    assert get_model_family("deepseek_v41").page_block_tokens == 128
    qwen4 = get_model_family("qwen4_moe")
    assert qwen4.page_block_tokens == 16
    assert qwen4.default_speculative_method == "mtp"
    assert qwen4.default_num_spec_tokens == 3
    assert qwen4.attention_geometry.total_qk_head_dim == 256
    assert qwen4.attention_geometry.qk_rope_head_dim == 64

    sm120_qwen4 = get_target("xengine", "nvidia_sm120", "qwen4_moe")
    assert sm120_qwen4.capability_gaps(qwen4.operator_families) == []

    sail_target = get_target("xengine", "thead_ppu_zw810e", "deepseek_v41")
    assert sail_target.capability_gaps(get_model_family("deepseek_v41").operator_families) == []
    assert sail_target.capability_gaps(["moe_experts", "unmodeled_custom_op"]) == [
        "unmodeled_custom_op"
    ]
    assert len(list_targets()) >= 3


def test_all_declarative_profiles_load_and_resolve() -> None:
    profiles_dir = REPO_ROOT / "profiles"
    profile_paths = sorted(profiles_dir.glob("*.json"))
    assert len(profile_paths) >= 3

    for path in profile_paths:
        profile = load_profile(path)
        assert profile.engine == "xengine"
        assert profile.docker_dockerfile.startswith("deploy/docker/Dockerfile.")
        if profile.approved_policy_path:
            assert (REPO_ROOT / profile.approved_policy_path).is_file()


def test_export_profile_for_nebula_sail_gen3(tmp_path: Path) -> None:
    profile_path = REPO_ROOT / "profiles" / "ppu_zw810e_dsv41_xengine.json"
    out_dir = tmp_path / "nebula_bundle"
    result = export_profile_for_nebula(
        profile_path,
        image="xengine:sail-zw810e-gen3",
        model_uid="deepseek-v4.1-flash",
        model_dir="/model/DeepSeek-V4.1-Flash",
        output_dir=out_dir,
        repo_root=REPO_ROOT,
    )
    assert result["status"] == "exported"

    manifest = json.loads((out_dir / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert manifest["engine_type"] == "xengine"
    assert manifest["docker_image"] == "xengine:sail-zw810e-gen3"
    approved = json.loads(
        (REPO_ROOT / "docs/benchmarks/ppu_zw810e_sail_20261128/approved_sail_policy.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["env"]["XENGINE_BACKEND"] == "sail"
    assert (
        manifest["env"]["XENGINE_SAIL_MOE_PREFILL_BACKEND"] == approved["moe_prefill_backend"]
    )
    assert (
        manifest["env"]["XENGINE_SAIL_ENGRAM_INDEXER_BACKEND"]
        == approved["engram_indexer_backend"]
    )
    assert "--speculative-method" in manifest["extra_args"]
    assert "dspark" in manifest["extra_args"]

    env_text = (out_dir / "policy.env").read_text(encoding="utf-8")
    assert "XENGINE_SAIL_LM_HEAD_DTYPE=bf16" in env_text


def test_cli_profiles_and_export_nebula(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["profiles", "--profiles-dir", str(REPO_ROOT / "profiles")])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert len(data["profiles"]) >= 3

    out_dir = tmp_path / "cli_bundle"
    res2 = runner.invoke(
        app,
        [
            "export-nebula",
            "--profile",
            str(REPO_ROOT / "profiles" / "ppu_zw810e_dsv41_xengine.json"),
            "--image",
            "xengine:sail-zw810e-gen3",
            "--model-uid",
            "deepseek-v4.1-flash",
            "--model-dir",
            "/model/DeepSeek-V4.1-Flash",
            "--output",
            str(out_dir),
        ],
    )
    assert res2.exit_code == 0, res2.output
    out_json = json.loads(res2.output)
    assert out_json["status"] == "exported"
    assert Path(out_json["nebula_deployment"]).is_file()


def test_unknown_hardware_raises_clear_error() -> None:
    with pytest.raises(KeyError, match="Unknown hardware profile"):
        get_accelerator("nonexistent_gpu")


def test_orthogonal_microarch_attention_geometry_and_register_strategy() -> None:
    sm120 = resolve_accelerator_by_arch("sm_120a")
    sm100 = resolve_accelerator_by_arch("sm100")
    sail = resolve_accelerator_by_arch("sail")
    assert sm120.name == "nvidia_sm120"
    assert sm120.microarch.has_tensor_memory is False
    assert sm100.microarch.has_tensor_memory is True
    assert sail.microarch.mma_execution_model == "sail_matrix_ozaki"

    # Every xengine hardware preset bridges cleanly to canonical evolith.hardware
    for preset in BUILTIN_HARDWARE_PROFILES.values():
        assert preset.canonical_accelerator_spec().arch

    dsv41 = get_model_family("deepseek_v41")
    qwen35 = get_model_family("qwen35_moe")
    assert dsv41.attention_geometry.has_compressed_kv_latent is True
    assert qwen35.attention_geometry.v_head_dim == 256

    dsv41_priors = recommend_attention_register_strategy(sm120, dsv41)
    assert "mla_kv_rope_register_prefetch" in dsv41_priors
    assert "within_gemm1_rz_zero_c" in dsv41_priors
    assert "subtile_score_slot_recycling" not in dsv41_priors

    qwen35_priors = recommend_attention_register_strategy(sm120, qwen35)
    assert "within_gemm1_rz_zero_c" in qwen35_priors
    assert "subtile_score_slot_recycling" not in qwen35_priors

    narrow_gqa = ModelFamilySpec(
        name="synthetic_d128",
        architecture="GQA D=128",
        operator_families=("attn_qkv_o_proj",),
        default_speculative_method="none",
        default_num_spec_tokens=0,
        page_block_tokens=16,
        attention_geometry=AttentionGeometrySpec(v_head_dim=128),
    )
    nvfp4_priors = recommend_attention_register_strategy(
        sm120,
        narrow_gqa,
        precision_track=PrecisionTrack.CALIBRATED_LOSSY,
        operand_bits=4,
    )
    assert "subtile_score_slot_recycling" in nvfp4_priors

    # TMEM architectures (sm_100) do not trigger register-recycling alarms
    sm100_audit = KernelRegisterAudit(
        kernel_name="fmha_tcgen05",
        arch_tag="sm_100a",
        regs_per_thread=168,
        threads_per_cta=384,
        has_sequential_dual_mma=True,
    )
    assert sm100_audit.needs_register_recycling() is False
    assert format_register_wall_guidance([sm100_audit]) == ()

    assert classify_plane(["worker/xengine_worker/kernels_sail/dsv41_sail_ops.py"]) == EvolutionPlane.L1_KERNEL
    assert classify_plane(["worker/xengine_worker/kernels_sm120/dsv41_native_ops.py"]) == EvolutionPlane.L1_KERNEL
    assert classify_plane(["worker/xengine_worker/runtime_loop.py"]) == EvolutionPlane.L2_SCHEDULER


def test_sm120_policy_validation_and_nebula_precision_boundary(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="calibrated_lossy"):
        Sm120Policy(precision_track="lossless", sm120_nvfp4_attention_enabled=True)

    lossless_policy_file = tmp_path / "sm120_policy.json"
    lossless_policy_file.write_text(
        Sm120Policy(
            mega_gate_min_tokens=4,
            shm_pxb_bfp_mode=2,
            sm120_fp8_fmha_zero_c_qk=True,
            sm120_fp8_fmha_score_recycling=False,
        ).model_dump_json(),
        encoding="utf-8",
    )
    profile_path = REPO_ROOT / "profiles" / "sm120_6000d_dsv41_xengine.json"
    out_dir = tmp_path / "sm120_nebula"
    result = export_profile_for_nebula(
        profile_path,
        image="xengine:sm120-6000d",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_dir,
        policy_override_path=lossless_policy_file,
        repo_root=REPO_ROOT,
    )
    assert result["status"] == "exported"
    manifest = json.loads((out_dir / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert manifest["env"]["XENGINE_BACKEND"] == "cuda"
    assert manifest["env"]["XENGINE_MEGA_GATE_MIN_TOKENS"] == "4"
    assert manifest["env"]["XENGINE_SHM_ENABLE_PXB_BFP"] == "2"
    assert manifest["env"]["XENGINE_SM120_FP8_FMHA_ZERO_C_QK"] == "1"
    assert manifest["env"]["PRIMS_FMHA_ENABLE_CROSS_TILE_SCORE_RECYCLING"] == "0"

    lossy_policy_file = tmp_path / "sm120_lossy_policy.json"
    lossy_policy_file.write_text(
        Sm120Policy(
            precision_track="calibrated_lossy",
            sm120_nvfp4_attention_enabled=True,
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lossy Sm120Policy"):
        export_profile_for_nebula(
            profile_path,
            image="xengine:sm120-6000d",
            model_uid="deepseek-v4.1-flash",
            model_dir="/models/DeepSeek-V4.1-Flash",
            output_dir=tmp_path / "rejected_lossy",
            policy_override_path=lossy_policy_file,
            repo_root=REPO_ROOT,
        )

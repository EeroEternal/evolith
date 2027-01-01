"""Regression tests ensuring Evolith campaign and skill-pack roots cover both legacy and subpackage XEngine ops."""

from __future__ import annotations

from evolith.hardware import resolve_skill_pack
from evolith.xengine.campaigns import resolve_campaign
from evolith.xengine.tree_search import _path_is_allowed


def test_qwen4_sail_campaign_allows_legacy_file_and_subpackage_modules() -> None:
    campaign = resolve_campaign("t2-5-qwen4-sail-longctx-prefill")
    assert campaign is not None
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_sail/qwen4_exp_ops.py",
        campaign.allowed_roots,
    )
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_sail/qwen4_exp_ops/__init__.py",
        campaign.allowed_roots,
    )
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_sail/qwen4_exp_ops/moe.py",
        campaign.allowed_roots,
    )
    assert not _path_is_allowed(
        "crates/xe-server/src/serve.rs",
        campaign.allowed_roots,
    )


def test_skill_pack_phase_roots_allow_legacy_and_subpackage_ops() -> None:
    ppu = resolve_skill_pack("ppu_zw810e")
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_sail/dsv41_sail_ops.py",
        ppu.phase_roots_override["moe_gemm"],
    )
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_sail/dsv41_sail_ops/ops_moe_attn.py",
        ppu.phase_roots_override["moe_gemm"],
    )

    ascend_910c = resolve_skill_pack("ascend_910c")
    for phase in ("moe_gemm", "mla_swa_attn", "epilogue_norm"):
        roots = ascend_910c.phase_roots_override[phase]
        assert _path_is_allowed("worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py", roots)
        assert _path_is_allowed(
            "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops/sparse_mla.py", roots
        )
    assert _path_is_allowed(
        "worker/xengine_worker/models/_deepseek_v41_ascend/backbone_attn.py",
        ascend_910c.phase_roots_override["mla_swa_attn"],
    )

    ascend_950 = resolve_skill_pack("ascend_950pr")
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops/engram_and_moe.py",
        ascend_950.phase_roots_override["moe_gemm"],
    )
    assert _path_is_allowed(
        "worker/xengine_worker/models/_deepseek_v41_ascend/backbone_attn.py",
        ascend_950.phase_roots_override["mla_swa_attn"],
    )
    assert _path_is_allowed(
        "worker/xengine_worker/kernels_ascend/qwen4_ascend_ops/moe.py",
        ascend_950.phase_roots_override["epilogue_norm"],
    )

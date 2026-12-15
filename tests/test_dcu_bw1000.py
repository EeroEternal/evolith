"""Unit tests for Hygon DCU BW1000 (`gfx936`) hardware spec, skill pack, profiles & knowledge pack."""

from __future__ import annotations

import json
from pathlib import Path

from evolith.core.knowledge_packs import (
    discover_knowledge_pack_dirs,
    load_knowledge_pack_facts,
    load_knowledge_pack_guards,
    resolve_pack_dir_name,
)
from evolith.hardware import get_accelerator, resolve_accelerator_by_arch
from evolith.hardware.skill_packs import resolve_skill_pack
from evolith.targets import load_profile
from evolith.zstep.hardware import (
    BUILTIN_BENCHMARK_PROFILES,
    BUILTIN_HARDWARE_PROFILES,
    infer_dcu_hardware_profile_from_probe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bw1000_accelerator_registry_and_skill_pack() -> None:
    spec = get_accelerator("hygon_dcu_bw1000")
    assert spec.vendor == "hygon"
    assert spec.arch == "gfx936"
    assert spec.docker_backend == "dcu"
    assert spec.interconnect == "hsw_all2all"
    assert spec.default_world_size == 8
    assert spec.microarch.peak_dense_bf16_tflops == 301.6
    assert spec.microarch.peak_hbm_bw_gb_s == 1843.2

    for alias in ("bw1000", "bw1000_h", "dcu", "hygon", "gfx936"):
        assert resolve_accelerator_by_arch(alias).name == "hygon_dcu_bw1000"

    skill = resolve_skill_pack("gfx936")
    assert skill is not None
    assert skill.pack_id == "hygon_bw1000"
    assert skill.kernel_backend_dir == "worker/zstep_worker/kernels_dcu"
    assert any("hipblasLt" in gap for gap in skill.explicit_capability_gaps)


def test_bw1000_knowledge_pack_loads_and_validates() -> None:
    assert resolve_pack_dir_name("gfx936") == "hygon_bw1000"
    assert resolve_pack_dir_name("bw1000_h") == "hygon_bw1000"
    dirs = discover_knowledge_pack_dirs(REPO_ROOT, hardware_arch="gfx936")
    assert any(d.name == "hygon_bw1000" for d in dirs)

    facts = load_knowledge_pack_facts(REPO_ROOT, hardware_arch="gfx936")
    bw_facts = [f for f in facts if f.fingerprint.gpu_arch == "gfx936"]
    assert len(bw_facts) >= 7

    guards = load_knowledge_pack_guards(REPO_ROOT, hardware_arch="gfx936")
    rule_ids = {g.rule_id for g in guards}
    assert "DG-BW1000-NO-NATIVE-FP8-HIPBLASLT-01" in rule_ids
    assert "DG-BW1000-HIP-BFLOAT16-HEADER-01" in rule_ids
    assert "DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01" in rule_ids
    assert "DG-BW1000-HIPBLAS-BATCHED-VS-STRIDED-01" in rule_ids


def test_bw1000_profiles_and_hy_smi_probe_parser() -> None:
    assert "bw1000-qwen4-mtp" in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-dsv41-k5" in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-8xhcu-tp8" in BUILTIN_HARDWARE_PROFILES

    for fname, expected_family in (
        ("dcu_bw1000_qwen4_zstep.json", "qwen4_moe"),
        ("dcu_bw1000_dsv41_zstep.json", "deepseek_v41"),
    ):
        payload = json.loads((REPO_ROOT / "profiles" / fname).read_text(encoding="utf-8"))
        assert payload["hardware"] == "hygon_dcu_bw1000"
        assert payload["model_family"] == expected_family
        assert payload["docker"]["backend"] == "dcu"
        loaded = load_profile(REPO_ROOT / "profiles" / fname)
        assert loaded.target.hardware == "hygon_dcu_bw1000"
        assert loaded.target.model_family == expected_family

    sample_hy_smi = "\n".join(
        [
            "HCU     Temp     AvgPwr     Perf     PwrCap     VRAM%      HCU%      Dec%      Enc%      Mode",
            *[
                f"{i}       37.0C    90.0W      auto     800.0W     0%         0.0%      0.0%      0.0%      Normal"
                for i in range(8)
            ],
        ]
    )
    sample_mem = "\n".join(
        f"HCU[{i}] : vram Total Memory (MiB): 65520" for i in range(8)
    )
    sample_topo = "HCU[0]    None      HSW       HSW       HSW"
    prof = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=sample_topo,
    )
    assert prof.profile_id == "bw1000-8xhcu-tp8"
    assert prof.gpu_arch == "gfx936"
    assert prof.world_size == 8
    assert prof.vram_per_gpu_mib == 65520
    assert prof.interconnect == "hsw_all2all"
    from evolith.targets.zstep.dcu import DcuBW1000Policy

    policy_env = DcuBW1000Policy().to_env()
    assert policy_env["ZSTEP_BACKEND"] == "dcu"
    assert policy_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"

    assert prof.kernel_backend_dir == "worker/zstep_worker/kernels_dcu"

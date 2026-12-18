"""Tests for SM120 RTX 5090 single-card (TP=1) and multi-card (TP=2/4/8, PP2xTP4, DP2xTP4) Qwen4 adaptation."""

from __future__ import annotations

import json
from pathlib import Path

from evolith.xengine.campaigns import resolve_campaign
from evolith.xengine.hardware import (
    BUILTIN_BENCHMARK_PROFILES,
    BUILTIN_HARDWARE_PROFILES,
    infer_hardware_profile_from_probe,
    resolve_benchmark_profile,
    resolve_hardware_profile,
)
from evolith.xengine.remote import XEngineRemoteRunner
from evolith.xengine.task import XEngineRSITask

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rtx_5090_single_and_multi_gpu_hardware_profiles() -> None:
    expected = (
        ("sm120-1x5090-tp1", 1, 1, 1, 1, "pcie_pxb_single_numa"),
        ("sm120-2x5090-tp2", 2, 1, 2, 1, "pcie_pxb_single_numa"),
        ("sm120-4x5090-tp4", 4, 1, 4, 1, "pcie_pxb_single_numa"),
        ("sm120-8x5090-tp8", 8, 1, 8, 1, "pcie_pxb_dual_numa"),
        ("sm120-8x5090-pp2tp4", 8, 1, 4, 2, "pcie_pxb_dual_numa"),
        ("sm120-8x5090-dp2tp4", 8, 2, 4, 1, "pcie_pxb_single_numa"),
    )
    for pid, ws, dp, tp, pp, inter in expected:
        assert pid in BUILTIN_HARDWARE_PROFILES
        prof = resolve_hardware_profile(pid)
        assert prof.gpu_arch == "sm120"
        assert prof.compute_capability == "12.0"
        assert prof.vram_per_gpu_mib == 32607
        assert prof.world_size == ws
        assert prof.dp_size == dp
        assert prof.tp_size == tp
        assert prof.pp_size == pp
        assert prof.interconnect == inter
        assert prof.max_single_pxb_bytes == 128 * 1024 * 1024
        assert prof.max_pp1_pxb_bytes == 160 * 1024 * 1024
        assert prof.max_pp2_pxb_bytes == 256 * 1024 * 1024


def test_rtx_5090_qwen4_benchmark_profiles_and_campaign_alias() -> None:
    for pid in ("qwen4-5090-tp1", "qwen4-5090-multi"):
        assert pid in BUILTIN_BENCHMARK_PROFILES
    tp1 = resolve_benchmark_profile("qwen4-5090-tp1")
    assert tp1.env_overrides["XENGINE_SPEC_METHOD"] == "mtp"
    assert tp1.env_overrides["XENGINE_NUM_SPEC_TOKENS"] == "3"
    assert tp1.env_overrides["XENGINE_QWEN4_PLE_OFFLOAD"] == "on"
    assert tp1.num_kv_pages == 512

    multi = resolve_benchmark_profile("qwen4-5090-multi")
    assert multi.env_overrides["XENGINE_SPEC_METHOD"] == "mtp"
    assert multi.env_overrides["XENGINE_NUM_SPEC_TOKENS"] == "3"
    assert multi.num_kv_pages == 1536

    campaign = resolve_campaign("qwen4-5090")
    assert campaign.campaign_id == "t2-6-qwen4-sm120-mtp-qsa"
    assert campaign.model_type == "qwen4_moe"

    profile_path = REPO_ROOT / "profiles" / "sm120_5090_qwen4_xengine.json"
    assert profile_path.is_file()
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    assert data["name"] == "sm120_5090_qwen4_xengine"
    assert data["hardware"] == "nvidia_sm120"
    assert data["model_family"] == "qwen4_moe"
    assert data["nebula"]["speculative_method"] == "mtp"
    assert data["nebula"]["num_speculative_tokens"] == 3


def test_infer_hardware_profile_from_probe_rtx_5090_single_and_8gpu() -> None:
    smi_1 = "0, NVIDIA GeForce RTX 5090, 32607 MiB, 12.0\n"
    topo_1 = "GPU0\t X \n"
    p1 = infer_hardware_profile_from_probe(smi_1, topo_1, prefer_pp2_on_dual_socket_pcie=True)
    assert p1.profile_id == "sm120-1x5090-tp1"
    assert p1.world_size == 1
    assert p1.tp_size == 1
    assert p1.pp_size == 1
    assert p1.numa_nodes == 1
    assert p1.interconnect == "pcie_pxb_single_numa"

    smi_8 = "\n".join(f"{i}, NVIDIA GeForce RTX 5090, 32607 MiB, 12.0" for i in range(8))
    topo_8 = (
        "GPU0\t X \tPXB\tNODE\tNODE\tSYS\tSYS\tSYS\tSYS\n"
        "GPU4\tSYS\tSYS\tSYS\tSYS\t X \tPXB\tNODE\tNODE\n"
    )
    p8 = infer_hardware_profile_from_probe(smi_8, topo_8, prefer_pp2_on_dual_socket_pcie=True)
    assert p8.profile_id == "sm120-8x5090-tp8"
    assert p8.world_size == 8
    assert p8.tp_size == 8
    assert p8.pp_size == 1
    assert p8.decode_pipeline_1f1b is False
    assert p8.max_single_pxb_bytes == 128 * 1024 * 1024


def test_remote_runner_gpu_slicing_for_5090_single_and_multi_gpu(tmp_path: Path) -> None:
    tp1_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "xengine",
        remote_host="192.0.2.50",
        remote_user="bench-user",
        hardware_profile="sm120-1x5090-tp1",
        benchmark_profile="qwen4-5090-tp1",
    )
    tp1_runner = XEngineRemoteRunner(tp1_task)
    assert tp1_runner._expected_gpu_ids() == ["0"]
    assert tp1_runner._docker_gpus_spec() == "'\"device=0\"'"
    tp1_script = tp1_runner.benchmark_script("/tmp/src", "/tmp/out.json", tp1_task.screen_tiers, 1, None)
    assert "--world-size 1 " in tp1_script
    assert "--heartbeat-timeout-ms 120000" in tp1_script
    assert "XENGINE_QWEN4_PLE_OFFLOAD=on" in tp1_script

    explicit_gpu_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "xengine",
        remote_host="192.0.2.50",
        remote_user="bench-user",
        hardware_profile="sm120-1x5090-tp1",
        benchmark_profile="qwen4-5090-tp1",
        gpu_devices="5",
    )
    explicit_runner = XEngineRemoteRunner(explicit_gpu_task)
    assert explicit_runner._expected_gpu_ids() == ["5"]
    assert explicit_runner._docker_gpus_spec() == "'\"device=5\"'"

    tp4_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "xengine",
        remote_host="192.0.2.50",
        remote_user="bench-user",
        hardware_profile="sm120-4x5090-tp4",
        benchmark_profile="qwen4-5090-multi",
    )
    tp4_runner = XEngineRemoteRunner(tp4_task)
    assert tp4_runner._expected_gpu_ids() == ["0", "1", "2", "3"]
    assert tp4_runner._docker_gpus_spec() == "'\"device=0,1,2,3\"'"
    tp4_script = tp4_runner.benchmark_script("/tmp/src", "/tmp/out.json", tp4_task.screen_tiers, 1, None)
    assert "--world-size 4 " in tp4_script

    dp2tp4_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "xengine",
        remote_host="192.0.2.50",
        remote_user="bench-user",
        hardware_profile="sm120-8x5090-dp2tp4",
        benchmark_profile="qwen4-5090-multi",
    )
    dp2tp4_runner = XEngineRemoteRunner(dp2tp4_task)
    assert dp2tp4_runner._expected_gpu_ids() == ["0", "1", "2", "3", "4", "5", "6", "7"]
    dp2tp4_script = dp2tp4_runner.benchmark_script(
        "/tmp/src", "/tmp/out.json", dp2tp4_task.screen_tiers, 1, None
    )
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3" in dp2tp4_script
    assert "CUDA_VISIBLE_DEVICES=4,5,6,7" in dp2tp4_script
    assert "--world-size 4 " in dp2tp4_script


def test_xengine_task_image_honors_env_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EVOLITH_XENGINE_IMAGE", "vllm/vllm-openai:v0.33.0")
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "xengine")
    assert task.image == "vllm/vllm-openai:v0.33.0"

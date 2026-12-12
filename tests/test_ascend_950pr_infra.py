from __future__ import annotations

from pathlib import Path

from evolith.hardware import resolve_accelerator_by_arch, resolve_skill_pack
from evolith.zstep.hardware import (
    infer_ascend_hardware_profile_from_probe,
    resolve_benchmark_profile,
    resolve_hardware_profile,
)
from evolith.zstep.remote import ZStepRemoteRunner
from evolith.zstep.task import ZStepRSITask


def _sample_npu_smi_950pr(num_npus: int = 8) -> str:
    lines = [
        "+------------------------------------------------------------------------------------------------------------------+",
        "| npu-smi 25.7.0                                   Version: 25.7.0                                                 |",
        "+--------+------------------+---------------+----------------------------------------------------------------------+",
        "| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |",
        "|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |",
        "+========+==================+===============+======================================================================+",
    ]
    for i in range(num_npus):
        lines.append(
            f"| {i:<6d} | Ascend950PR      | OK            | 220.0                 64                       0     / 0             |"
        )
        lines.append(
            f"|        |                  | 0000:7{i}:00.0  | 0                     0     / 0                4580  / 86016         |"
        )
    return "\n".join(lines)


def test_ascend_950pr_registry_and_skill_pack() -> None:
    acc = resolve_accelerator_by_arch("ascend_950pr")
    assert acc.name == "huawei_ascend_950pr"
    assert acc.vendor == "huawei"
    assert acc.default_world_size == 8
    assert resolve_accelerator_by_arch("Ascend950PR_957c").name == "huawei_ascend_950pr"

    pack = resolve_skill_pack("ascend_950pr")
    assert pack is not None
    assert pack.pack_id == "huawei_ascend_950pr"
    assert pack.kernel_backend_dir == "worker/zstep_worker/kernels_ascend"


def test_ascend_950pr_builtin_profiles_and_probe_parser() -> None:
    p8 = resolve_hardware_profile("ascend-8x950pr-tp8")
    assert p8.gpu_arch == "ascend_950pr"
    assert p8.vram_per_gpu_mib == 86016
    assert p8.world_size == 8
    assert p8.canonical_accelerator_spec().name == "huawei_ascend_950pr"

    p4 = resolve_hardware_profile("ascend-4x950pr-tp4")
    assert p4.world_size == 4
    assert p4.tp_size == 4

    b_qwen = resolve_benchmark_profile("ascend-950pr-qwen4-mtp3")
    assert b_qwen.env_overrides["ZSTEP_BACKEND"] == "ascend"

    probed_8 = infer_ascend_hardware_profile_from_probe(_sample_npu_smi_950pr(8), dp_size=1)
    assert probed_8.profile_id == "ascend-8x950pr-tp8"
    assert probed_8.gpu_arch == "ascend_950pr"
    assert probed_8.vram_per_gpu_mib == 86016
    assert probed_8.interconnect == "hccs_8npu"

    probed_4 = infer_ascend_hardware_profile_from_probe(_sample_npu_smi_950pr(4), dp_size=1)
    assert probed_4.profile_id == "ascend-4x950pr-tp4"
    assert probed_4.numa_nodes == 1


def test_ascend_950pr_docker_device_args_omit_devmm_svm(tmp_path: Path) -> None:
    task = ZStepRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        remote_host="ascend-host.example",
        remote_user="root",
        hardware_profile="ascend-8x950pr-tp8",
        benchmark_profile="ascend-950pr-qwen4-mtp3",
        gpu_ids="0,1,2,3,4,5,6,7",
    )
    runner = ZStepRemoteRunner(task)
    args = runner._docker_device_args()
    assert "--device=/dev/davinci0" in args
    assert "--device=/dev/davinci_manager" in args
    assert "--device=/dev/hisi_hdc" in args
    assert "/dev/devmm_svm" not in args

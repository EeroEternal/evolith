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


def test_parse_npu_smi_info_supports_ascend_950pr_idle_and_busy() -> None:
    sample = (
        _sample_npu_smi_950pr(4)
        + "\n| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |\n"
        + "| No running processes found in NPU 0 |\n"
        + "| No running processes found in NPU 1 |\n"
        + "| 2 | 12345 | VLLMWorker_TP | 71200 | 99 |\n"
        + "| 3 | 12346 | VLLMWorker_TP | 71200 | 100 |\n"
    )
    total_by_die, proc_mem_by_die = ZStepRemoteRunner._parse_npu_smi_info(sample)
    assert total_by_die == {"0": 86016, "1": 86016, "2": 86016, "3": 86016}
    assert proc_mem_by_die == {"0": 0, "1": 0, "2": 71200, "3": 71200}


def test_ascend_950pr_native_policy_and_nebula_export(tmp_path: Path) -> None:
    import json
    import pytest

    from evolith.targets import (
        ASCEND_910C_DSV41_TARGET,
        ASCEND_950PR_DSV41_TARGET,
        ASCEND_950PR_QWEN4_TARGET,
        Ascend910CPolicy,
        Ascend950PRPolicy,
    )
    from evolith.targets.export_nebula import export_profile_for_nebula

    repo_root = Path(__file__).resolve().parents[1]
    assert ASCEND_910C_DSV41_TARGET.policy_schema == "Ascend910CPolicy"
    assert ASCEND_950PR_DSV41_TARGET.policy_schema == "Ascend950PRPolicy"
    assert ASCEND_950PR_QWEN4_TARGET.policy_schema == "Ascend950PRPolicy"

    # 910C safeguard remains intact
    with pytest.raises(ValueError, match="enable_megamoe_shared_fusion"):
        Ascend910CPolicy(enable_megamoe_shared_fusion=True)

    # 950PR permits shared-expert fusion, up to 48 AIV aux cap (56 - 8), CCU_SCHED, MXFP8
    p950 = Ascend950PRPolicy(
        soc_variant="ascend950pr_957c",
        dp_size=2,
        ep_size=8,
        enable_megamoe_shared_fusion=True,
        enable_native_mxfp8_dense=True,
        enable_ccu_ep8_sp_moe=True,
        hccl_op_expansion_mode="CCU_SCHED",
        aux_stream_aiv_cap=48,
        max_prefill_chunk=2048,
    )
    env950 = p950.to_worker_env_dict()
    assert env950["ZSTEP_ASCEND_MEGAMOE_SHARED_FUSION"] == "1"
    assert env950["ZSTEP_ASCEND_MXFP8_DENSE"] == "1"
    assert env950["ZSTEP_ASCEND_CCU_EP8_SP_MOE"] == "1"
    assert env950["ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
    assert env950["ZSTEP_ASCEND_AUX_AIV_CAP"] == "48"
    assert env950["ZSTEP_MAX_PREFILL_CHUNK"] == "2048"
    assert env950["HCCL_BUFFSIZE"] == "256"

    with pytest.raises(ValueError):
        Ascend950PRPolicy(aux_stream_aiv_cap=52)
    with pytest.raises(ValueError, match="calibrated_lossy"):
        Ascend950PRPolicy(precision_track="lossless", enable_kv_c8_quant=True)

    profile_path = repo_root / "profiles" / "ascend_950pr_dsv41_zstep.json"
    policy_file = tmp_path / "ascend950_policy.json"
    policy_file.write_text(p950.model_dump_json(), encoding="utf-8")
    out_dir = tmp_path / "nebula_950pr"
    exported = export_profile_for_nebula(
        profile_path,
        image="zstep:ascend-950pr-cann92",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_dir,
        policy_override_path=policy_file,
        repo_root=repo_root,
    )
    assert exported["status"] == "exported"
    manifest = json.loads((out_dir / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert manifest["env"]["ZSTEP_ASCEND_MEGAMOE_SHARED_FUSION"] == "1"
    assert manifest["env"]["ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"

    lossy_file = tmp_path / "ascend950_lossy.json"
    lossy_file.write_text(
        Ascend950PRPolicy(
            precision_track="calibrated_lossy",
            enable_kv_c8_quant=True,
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lossy Ascend950PRPolicy"):
        export_profile_for_nebula(
            profile_path,
            image="zstep:ascend-950pr-cann92",
            model_uid="deepseek-v4.1-flash",
            model_dir="/models/DeepSeek-V4.1-Flash",
            output_dir=tmp_path / "rejected_lossy_950pr",
            policy_override_path=lossy_file,
            repo_root=repo_root,
        )


def test_ascend_950pr_knowledge_pack_and_multistep_csv_profiling(tmp_path: Path) -> None:
    import json

    from evolith.core.knowledge import _canonical_arch_family
    from evolith.core.knowledge_packs import (
        load_knowledge_pack_facts,
        load_knowledge_pack_guards,
        resolve_pack_dir_name,
    )
    from evolith.zstep.profiling import build_step_phase_map, parse_ascend_msprof_kernel_csv

    repo_root = Path(__file__).resolve().parents[1]
    assert _canonical_arch_family("huawei_ascend_950pr") == "ascend_950pr"
    assert _canonical_arch_family("Ascend950PR_957c") == "ascend_950pr"
    assert _canonical_arch_family("huawei_ascend_910c") == "ascend_910c"
    assert resolve_pack_dir_name("ascend_950pr") == "ascend_950pr"

    facts_950 = load_knowledge_pack_facts(repo_root, hardware_arch="ascend_950pr")
    assert len(facts_950) >= 5
    assert all(f.fingerprint.gpu_arch == "ascend_950pr" for f in facts_950)

    guards_950 = load_knowledge_pack_guards(repo_root, hardware_arch="ascend_950pr")
    rule_ids = {g.rule_id for g in guards_950}
    assert "DG-ASCEND950PR-LIGHTNING-INDEXER-COMPILE-01" in rule_ids
    assert "DG-ASCEND950PR-UNPERMUTE-NEGATIVE-IDX-NAN-01" in rule_ids
    assert "DG-ASCEND910C-MEGAMOE-SHARED-01" not in rule_ids

    # 1. Step ID column auto-inference in parse_ascend_msprof_kernel_csv
    csv_with_steps = (
        "Step ID,Name,Duration(us),Start Time(us)\n"
        "1,GroupedMatmul,4000.0,1000.0\n"
        "1,HcclAllReduce,1000.0,5000.0\n"
        "2,GroupedMatmul,4000.0,7000.0\n"
        "2,HcclAllReduce,1000.0,11000.0\n"
    )
    pm_inline = parse_ascend_msprof_kernel_csv(csv_with_steps)
    assert pm_inline is not None
    by_phase = {s.phase_id: s.duration_ms for s in pm_inline.phases}
    assert abs(by_phase["moe_gemm"] - 4.0) < 1e-3
    assert abs(by_phase["collectives"] - 1.0) < 1e-3

    # 2. Automatic step-count wiring in build_step_phase_map from companion zstep_obs.json
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "kernel_details.csv").write_text(
        "Name,Duration(us)\nGroupedMatmul,50000.0\nHcclReduceScatter,10000.0\n",
        encoding="utf-8",
    )
    (cache_dir / "zstep_obs.json").write_text(
        json.dumps({"steps": 10, "counts": {"graph:verify:t512:b32": 10}}),
        encoding="utf-8",
    )
    pm_auto = build_step_phase_map(
        tmp_path,
        baseline_cache_dir=cache_dir,
        skill_pack=resolve_skill_pack("ascend_950pr"),
    )
    assert pm_auto is not None
    auto_by_phase = {s.phase_id: s.duration_ms for s in pm_auto.phases}
    assert abs(auto_by_phase["moe_gemm"] - 5.0) < 1e-3
    assert abs(auto_by_phase["collectives"] - 1.0) < 1e-3

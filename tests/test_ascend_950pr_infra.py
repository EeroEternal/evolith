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
        hccl_op_expansion_mode="CCU_SCHED",
        aux_stream_aiv_cap=48,
        max_prefill_chunk=4096,
        max_spec_batch_size=16,
        num_speculative_tokens=3,
    )
    env950 = p950.to_worker_env_dict()
    assert env950["ZSTEP_ASCEND_MEGA_MOE"] == "1"
    assert env950["ZSTEP_ASCEND_MEGA_W4A8"] == "1"
    assert env950["ZSTEP_ASCEND_MEGA_SHARED_FUSION"] == "1"
    assert env950["ZSTEP_ASCEND_USE_NZ_WEIGHTS"] == "1"
    assert env950["ZSTEP_ASCEND_MXFP8_DENSE"] == "1"
    assert env950["ZSTEP_ASCEND_MXFP4_GMM"] == "1"
    assert env950["ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
    assert env950["ZSTEP_ASCEND_AUX_AIV_CAP"] == "48"
    assert env950["ZSTEP_MAX_PREFILL_CHUNK"] == "4096"
    assert env950["ZSTEP_MAX_SPEC_BATCH_SIZE"] == "16"
    assert env950["ZSTEP_NUM_SPEC_TOKENS"] == "3"
    assert env950["HCCL_BUFFSIZE"] == "128"
    assert env950["ZSTEP_ASCEND_EP8_SP_MOE"] == "1"
    assert env950["ZSTEP_ASCEND_EP8_SP_MOE_MIN_ROWS"] == "32"

    # Negative-toggle round-trip contract matching zstep AscendRuntimeConfig.from_env()
    p950_off = Ascend950PRPolicy(
        enable_megamoe=False,
        enable_megamoe_w4a8=False,
        enable_megamoe_shared_fusion=False,
        enable_native_mxfp8_dense=False,
        enable_native_mxfp4_gmm=False,
        enable_ep8_sp_moe=False,
        ep8_sp_moe_min_rows=80,
        enable_weight_nz=False,
        enable_engram_cpu_offload=True,
        num_speculative_tokens=0,
    )
    env950_off = p950_off.to_worker_env_dict()
    assert env950_off["ZSTEP_ASCEND_MEGA_MOE"] == "0"
    assert env950_off["ZSTEP_ASCEND_MEGA_W4A8"] == "0"
    assert env950_off["ZSTEP_ASCEND_MEGA_SHARED_FUSION"] == "0"
    assert env950_off["ZSTEP_ASCEND_MXFP8_DENSE"] == "0"
    assert env950_off["ZSTEP_ASCEND_MXFP4_GMM"] == "0"
    assert env950_off["ZSTEP_ASCEND_EP8_SP_MOE"] == "0"
    assert env950_off["ZSTEP_ASCEND_EP8_SP_MOE_MIN_ROWS"] == "80"
    assert env950_off["ZSTEP_ASCEND_USE_NZ_WEIGHTS"] == "0"
    assert env950_off["ZSTEP_ASCEND_ENGRAM_CPU_OFFLOAD"] == "1"
    assert env950_off["ZSTEP_ASCEND_KV_C8_QUANT"] == "0"
    assert env950_off["ZSTEP_ASCEND_KV_FP8"] == "0"
    assert env950_off["ZSTEP_SPEC_METHOD"] == "none"

    with pytest.raises(ValueError):
        Ascend950PRPolicy.model_validate({"enable_ccu_ep8_sp_moe": True})
    with pytest.raises(ValueError):
        Ascend950PRPolicy(ep8_sp_moe_min_rows=8)
    with pytest.raises(ValueError):
        Ascend950PRPolicy(aux_stream_aiv_cap=52)
    with pytest.raises(ValueError, match="calibrated_lossy"):
        Ascend950PRPolicy(precision_track="lossless", enable_kv_c8_quant=True)
    with pytest.raises(ValueError, match="must both be > 0"):
        Ascend950PRPolicy(spec_high_batch_threshold=40)
    with pytest.raises(ValueError, match="must be <= num_speculative_tokens"):
        Ascend950PRPolicy(
            num_speculative_tokens=4,
            spec_high_batch_threshold=40,
            spec_high_batch_tokens=5,
        )

    p950_dyn = Ascend950PRPolicy(
        num_speculative_tokens=4,
        spec_high_batch_threshold=40,
        spec_high_batch_tokens=2,
        graph_tiers=(256, 384, 512, 2048, 8192, 65536),
    )
    env_dyn = p950_dyn.to_worker_env_dict()
    assert env_dyn["ZSTEP_NUM_SPEC_TOKENS"] == "4"
    assert env_dyn["ZSTEP_SPEC_HIGH_BATCH_THRESHOLD"] == "40"
    assert env_dyn["ZSTEP_SPEC_HIGH_BATCH_TOKENS"] == "2"
    assert env_dyn["ZSTEP_ASCEND_GRAPH_TIERS"] == "256,384,512,2048,8192,65536"
    with pytest.raises(ValueError, match="strictly ascending"):
        Ascend950PRPolicy(graph_tiers=(512, 384, 2048))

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
    assert manifest["env"]["ZSTEP_ASCEND_MEGA_SHARED_FUSION"] == "1"
    assert manifest["env"]["ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
    assert manifest["extra_args"] == [
        "--world-size",
        "8",
        "--page-block-tokens",
        "128",
        "--enable-prefix-caching",
        "--max-prefill-chunk",
        "4096",
        "--speculative-method",
        "dspark",
        "--num-speculative-tokens",
        "3",
        "--max-spec-batch-size",
        "16",
    ]

    nospec_file = tmp_path / "ascend950_nospec.json"
    nospec_file.write_text(p950_off.model_dump_json(), encoding="utf-8")
    out_nospec = tmp_path / "nebula_950pr_nospec"
    export_profile_for_nebula(
        profile_path,
        image="zstep:ascend-950pr-cann92",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_nospec,
        policy_override_path=nospec_file,
        repo_root=repo_root,
    )
    nospec_manifest = json.loads(
        (out_nospec / "nebula-deployment.json").read_text(encoding="utf-8")
    )
    assert "--speculative-method" not in nospec_manifest["extra_args"]
    assert "--num-speculative-tokens" not in nospec_manifest["extra_args"]
    assert "--max-spec-batch-size" not in nospec_manifest["extra_args"]
    assert nospec_manifest["env"]["ZSTEP_SPEC_METHOD"] == "none"

    dyn_file = tmp_path / "ascend950_dynspec.json"
    dyn_file.write_text(p950_dyn.model_dump_json(), encoding="utf-8")
    out_dyn = tmp_path / "nebula_950pr_dynspec"
    export_profile_for_nebula(
        profile_path,
        image="zstep:ascend-950pr-cann92",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_dyn,
        policy_override_path=dyn_file,
        repo_root=repo_root,
    )
    dyn_manifest = json.loads((out_dyn / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert dyn_manifest["extra_args"] == [
        "--world-size",
        "8",
        "--page-block-tokens",
        "128",
        "--enable-prefix-caching",
        "--max-prefill-chunk",
        "2048",
        "--speculative-method",
        "dspark",
        "--num-speculative-tokens",
        "4",
        "--spec-high-batch-threshold",
        "40",
        "--spec-high-batch-tokens",
        "2",
    ]

    lossy_policy = Ascend950PRPolicy(
        precision_track="calibrated_lossy",
        enable_kv_c8_quant=True,
    )
    lossy_env = lossy_policy.to_worker_env_dict()
    assert lossy_env["ZSTEP_ASCEND_KV_C8_QUANT"] == "1"
    assert lossy_env["ZSTEP_ASCEND_KV_FP8"] == "1"
    lossy_file = tmp_path / "ascend950_lossy.json"
    lossy_file.write_text(
        lossy_policy.model_dump_json(),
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

    # Raw-env bypass attempts on lossless profile must also fail [Evolith-Precision-01]
    # including worker-truthy values like "y", "2", "enabled" (`not in ('', '0', 'false', 'no', 'off')`)
    for bad_env in (
        {"ZSTEP_ASCEND_KV_FP8": "1"},
        {"ZSTEP_ASCEND_KV_FP8": "y"},
        {"ZSTEP_ASCEND_KV_FP8": "2"},
        {"ZSTEP_ASCEND_KV_C8_QUANT": "true"},
        {"ZSTEP_ASCEND_KV_C8_QUANT": "enabled"},
        {"ZSTEP_ASCEND_KV_TURBOQUANT_4BIT": "1"},
        {"ZSTEP_KV_CACHE_DTYPE": "fp8"},
        {"ZSTEP_KV_DRAM_CODEC": "fp8_e4m3"},
    ):
        raw_lossy_file = tmp_path / "raw_lossy_override.json"
        raw_lossy_file.write_text(json.dumps(bad_env), encoding="utf-8")
        with pytest.raises(ValueError, match="Evolith-Precision-01"):
            export_profile_for_nebula(
                profile_path,
                image="zstep:ascend-950pr-cann92",
                model_uid="deepseek-v4.1-flash",
                model_dir="/models/DeepSeek-V4.1-Flash",
                output_dir=tmp_path / "rejected_raw_lossy_950pr",
                policy_override_path=raw_lossy_file,
                repo_root=repo_root,
            )


def test_ascend_950pr_knowledge_pack_and_multistep_csv_profiling(tmp_path: Path) -> None:
    import json
    import pytest

    from evolith.core.knowledge import (
        FactFreshness,
        _canonical_arch_family,
        evaluate_fact_freshness,
    )
    from evolith.core.knowledge_packs import (
        HardwareBenchmarkPriors,
        export_facts_to_knowledge_pack,
        load_knowledge_pack_benchmark_priors,
        load_knowledge_pack_facts,
        load_knowledge_pack_guards,
        resolve_pack_dir_name,
        verify_benchmark_priors_promotion,
        verify_repository_knowledge_packs,
    )
    from evolith.zstep.memory_ring import (
        build_zstep_invalidation_fingerprint,
        infer_runtime_tags_from_task,
        load_memory_ring_with_ids,
    )
    from evolith.zstep.profiling import build_step_phase_map, parse_ascend_msprof_kernel_csv

    repo_root = Path(__file__).resolve().parents[1]
    assert _canonical_arch_family("huawei_ascend_950pr") == "ascend_950pr"
    assert _canonical_arch_family("Ascend950PR_957c") == "ascend_950pr"
    assert _canonical_arch_family("huawei_ascend_910c") == "ascend_910c"
    assert _canonical_arch_family("gfx950") == "rocm"
    assert resolve_pack_dir_name("gfx950") == "amd_rocm"
    assert resolve_pack_dir_name("ascend_950pr") == "ascend_950pr"

    assert verify_repository_knowledge_packs(repo_root) == []

    facts_950 = load_knowledge_pack_facts(repo_root, hardware_arch="ascend_950pr")
    assert len(facts_950) == 16
    assert all(f.fingerprint.gpu_arch == "ascend_950pr" for f in facts_950)
    assert all(f.evidence_kind.value != "verified_abba_winner" for f in facts_950)
    abba_witness_facts = {
        f.subject_key: f
        for f in facts_950
        if f.minimized_witness and "abba_run_ids" in f.minimized_witness
    }
    assert len(abba_witness_facts) == 2
    assert (
        abba_witness_facts[
            "ascend_950pr.dp2_stochastic_ccu_replay_drain_pb8_prefill_and_bucketed_fp8_sfa"
        ].evidence_kind.value
        == "multi_regime_seesaw"
    )
    assert abba_witness_facts[
        "ascend_950pr.dp2_stochastic_ccu_replay_drain_pb8_prefill_and_bucketed_fp8_sfa"
    ].minimized_witness == {
        "abba_run_ids": ["3c20a0d4af", "5f0e247484", "d82a6e2735", "2bc3929a46"]
    }
    assert (
        abba_witness_facts[
            "ascend_950pr.ccu_graph_to_eager_drain_lcp_interned_mask_65k_and_fp8_chunk0"
        ].evidence_kind.value
        == "multi_regime_seesaw"
    )
    assert abba_witness_facts[
        "ascend_950pr.ccu_graph_to_eager_drain_lcp_interned_mask_65k_and_fp8_chunk0"
    ].minimized_witness == {
        "abba_run_ids": ["8051a6cd9e", "d37cbfe3a2", "866c349b30", "82d9035fa0"]
    }

    # Verify runtime fingerprint on ascend-8x950pr-dp2tp4-ep8 keeps 16/16 facts ACTIVE
    hw_dp2 = resolve_hardware_profile("ascend-8x950pr-dp2tp4-ep8")
    assert hw_dp2.canonical_topology_key() == "dp2_tp4_ep8"
    active_fp = build_zstep_invalidation_fingerprint(
        None,
        gpu_arch=hw_dp2.gpu_arch,
        interconnect=hw_dp2.interconnect,
        topology_key=hw_dp2.canonical_topology_key(),
        runtime_tags=infer_runtime_tags_from_task(
            "vllm-ascend:v0.30.0-a5-at625x2", gpu_arch=hw_dp2.gpu_arch
        ),
    )
    freshness_list = [evaluate_fact_freshness(f, active_fp)[0] for f in facts_950]
    assert freshness_list == [FactFreshness.ACTIVE] * 16

    # Verify single-run benchmark_priors.json schema, preserved failed lineage, and Memory Ring wiring
    priors_tuple = load_knowledge_pack_benchmark_priors(
        repo_root, hardware_arch="ascend_950pr", model_family="deepseek_v41"
    )
    assert len(priors_tuple) == 1
    assert len(priors_tuple[0].runs) == 45
    runs_by_id = {r.run_id: r for r in priors_tuple[0].runs}
    assert runs_by_id["32182f3fb4"].gates_passed == "6/7"
    assert runs_by_id["8b9c61bbda"].metrics["l32k_oom_rejected"] == 1
    assert runs_by_id["5c51deb4dc"].metrics["l32k_phase647_stalled"] == 1
    assert runs_by_id["cb8c641ade"].metrics["l32k_phase_stalled"] == 1
    assert runs_by_id["f9f6db5a61"].metrics["l32k_phase_stalled"] == 1
    assert runs_by_id["d37cbfe3a2"].metrics["c10_tps"] == 855.8
    assert runs_by_id["d37cbfe3a2"].metrics["needle_32k_cold_s"] == 4.82
    assert runs_by_id["866c349b30"].metrics["c32_tps"] == 1778.1
    assert runs_by_id["f8d6797094"].metrics["c64_tps"] == 2755.5
    assert runs_by_id["3e5b67304e"].metrics["needle_4k_cold_s"] == 1.381
    assert runs_by_id["3e5b67304e"].metrics["needle_32k_cold_s"] == 7.731
    assert runs_by_id["95f7d60d7d"].metrics["c64_tps"] == 2551.7
    assert runs_by_id["105e05f11a"].metrics["c10_tps"] == 818.4
    assert runs_by_id["2a197b09ea"].metrics["kv_fp8_calibrated_lossy"] == 1
    assert runs_by_id["2a197b09ea"].metrics["c64_tps"] == 2632.5
    assert runs_by_id["33b4082f10"].metrics["l32k_apc90_tps"] == 184.9
    assert runs_by_id["b7a6da2071"].metrics["c64_tps"] == 2697.5
    assert runs_by_id["b7a6da2071"].metrics["b1_tps"] == 145.3
    assert runs_by_id["35eadd5cb2"].metrics["kv_fp8_calibrated_lossy"] == 1
    assert runs_by_id["35eadd5cb2"].metrics["needle_4k_cold_s"] == 1.39
    assert runs_by_id["dc4e538490"].metrics["b1_tps"] == 148.4
    assert runs_by_id["5f0e247484"].metrics["l32k_apc90_tps"] == 195.7
    assert runs_by_id["d82a6e2735"].metrics["c64_tps"] == 2768.8
    assert runs_by_id["c05cf8099b"].metrics["kv_fp8_calibrated_lossy"] == 1
    assert runs_by_id["c05cf8099b"].metrics["c64_tps"] == 2665.5
    assert runs_by_id["d83c366207"].gates_passed == "4/4"

    incumbent = priors_tuple[0].incumbent_run()
    assert incumbent is not None
    assert incumbent.run_key == "zstep_wave24a_async_admit_persistent_rep1"
    assert incumbent.previous_incumbent_run_key is not None

    bad_raw = priors_tuple[0].model_dump(mode="json")
    bad_raw["runs"][0]["is_incumbent"] = True
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        HardwareBenchmarkPriors.model_validate(bad_raw)

    # [Evolith-KDG-12]: Promoting Wave 25B over Wave 24A must be deterministically rejected by adjudicate_evalith_receipt()
    rejected_25b_raw = priors_tuple[0].model_dump(mode="json")
    for row in rejected_25b_raw["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave25b_t384_pfgraph168_rep1"
        if row["is_incumbent"]:
            row["previous_incumbent_run_key"] = "zstep_wave24a_async_admit_persistent_rep1"
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(rejected_25b_raw)

    # [Evolith-KDG-12]: TPS-only incumbent row (missing *_ttft_ms / *_tpot_ms) must NOT skip adjudication
    tps_only_raw = priors_tuple[0].model_dump(mode="json")
    for row in tps_only_raw["runs"]:
        row["is_incumbent"] = False
    tps_only_raw["runs"].append(
        {
            "run_key": "zstep_tps_only_bypass_attempt",
            "engine": "zstep",
            "run_id": "deadbeef99",
            "receipt_sha256": "f" * 64,
            "gates_passed": "7/7",
            "is_incumbent": True,
            "previous_incumbent_run_key": "zstep_wave24a_async_admit_persistent_rep1",
            "metrics": {
                "b1_tps": 200.0,
                "c10_tps": 900.0,
                "c32_tps": 1900.0,
                "c64_tps": 2900.0,
                "l4k_tps": 300.0,
                "l32k_apc90_tps": 210.0,
            },
        }
    )
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(tps_only_raw)

    # [Evolith-KDG-12]: Pointing Wave 25B or Wave 26B back at weak early baseline Wave 16 (`f6450c7a30`)
    # must fail BOTH with Wave 24A lineage intact AND even if Wave 24A lineage keys are erased.
    weak_base_bypass = priors_tuple[0].model_dump(mode="json")
    for row in weak_base_bypass["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave25b_t384_pfgraph168_rep1"
        if row["is_incumbent"]:
            row["previous_incumbent_run_key"] = "zstep_wave16_dprs_tpar"
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(weak_base_bypass)

    erased_lineage_bypass = priors_tuple[0].model_dump(mode="json")
    for row in erased_lineage_bypass["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave25b_t384_pfgraph168_rep1"
        row["previous_incumbent_run_key"] = (
            "zstep_wave16_dprs_tpar" if row["is_incumbent"] else None
        )
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(erased_lineage_bypass)

    # Stateful append-only promotion check rejects deleted historical runs
    truncated_raw = priors_tuple[0].model_dump(mode="json")
    truncated_raw["runs"] = [
        r
        for r in truncated_raw["runs"]
        if r["run_key"] != "zstep_wave27b_predrain_candidate_stalled"
    ]
    truncated_priors = HardwareBenchmarkPriors.model_validate(truncated_raw)
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        verify_benchmark_priors_promotion(priors_tuple[0], truncated_priors)

    # [Evolith-KDG-14]: Mislabeling a non-ACCEPTED 4-leg AB/BA run as verified_abba_winner must fail pack verification
    fake_pack_repo = tmp_path / "mislabeled_abba_repo"
    fake_pack_dir = fake_pack_repo / "knowledge_packs" / "ascend_950pr"
    fake_pack_dir.mkdir(parents=True)
    (fake_pack_dir / "benchmark_priors.json").write_text(
        (repo_root / "knowledge_packs" / "ascend_950pr" / "benchmark_priors.json").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    w26_fact = abba_witness_facts[
        "ascend_950pr.dp2_stochastic_ccu_replay_drain_pb8_prefill_and_bucketed_fp8_sfa"
    ]
    mislabeled_w26 = w26_fact.model_copy(
        update={"evidence_kind": w26_fact.evidence_kind.__class__("verified_abba_winner")}
    )
    export_facts_to_knowledge_pack([mislabeled_w26], fake_pack_dir, replace_existing=True)
    pack_violations = verify_repository_knowledge_packs(fake_pack_repo)
    assert any("[Evolith-KDG-14]" in v for v in pack_violations)

    for budget in (16000, 14000, 8000):
        ring_text, injected_ids = load_memory_ring_with_ids(
            repo_root,
            hardware_arch=hw_dp2.gpu_arch,
            active_fingerprint=active_fp,
            model_family="deepseek_v41",
            knowledge_dir=tmp_path / "empty_prod_knowledge_dir",
            max_chars=budget,
        )
        assert len(ring_text) <= budget
        assert "...[truncated]" not in ring_text
        assert "Agent 仅在受保护账本外围演化调度启发式与数据面算子。" in ring_text
        if budget >= 16000:
            assert len(injected_ids) == len(facts_950)
        if budget >= 14000:
            assert len(injected_ids) >= 14
            assert "[Verified Single-Run Hardware Benchmark Priors" in ring_text
            assert f"run_id={incumbent.run_id}" in ring_text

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

    # 1b. Regression: 2-step CSV with Step ID MUST NOT be divided by unrelated 100-step obs files
    contaminated_dir = tmp_path / "contaminated_cache"
    contaminated_dir.mkdir()
    (contaminated_dir / "kernel_details.csv").write_text(csv_with_steps, encoding="utf-8")
    (contaminated_dir / "other_experiment_obs.json").write_text(
        json.dumps({"steps": 100}),
        encoding="utf-8",
    )
    (contaminated_dir / "zstep_obs.json").write_text(
        json.dumps({"steps": 100}),
        encoding="utf-8",
    )
    pm_unpolluted = build_step_phase_map(
        tmp_path,
        baseline_cache_dir=contaminated_dir,
        skill_pack=resolve_skill_pack("ascend_950pr"),
    )
    assert pm_unpolluted is not None
    unpolluted_by_phase = {s.phase_id: s.duration_ms for s in pm_unpolluted.phases}
    assert abs(unpolluted_by_phase["moe_gemm"] - 4.0) < 1e-3
    assert abs(unpolluted_by_phase["collectives"] - 1.0) < 1e-3

    # 2. Automatic step-count wiring in build_step_phase_map from co-sampled zstep_obs.json
    #    while ignoring unrelated *obs*.json files when CSV lacks Step ID
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "sampleA_kernel_details.csv").write_text(
        "Name,Duration(us)\nGroupedMatmul,50000.0\nHcclReduceScatter,10000.0\n",
        encoding="utf-8",
    )
    (cache_dir / "unrelated_obs.json").write_text(
        json.dumps({"steps": 100}),
        encoding="utf-8",
    )
    pm_no_sidecar = build_step_phase_map(
        tmp_path,
        baseline_cache_dir=cache_dir,
        skill_pack=resolve_skill_pack("ascend_950pr"),
    )
    assert pm_no_sidecar is not None
    no_sidecar_by_phase = {s.phase_id: s.duration_ms for s in pm_no_sidecar.phases}
    assert abs(no_sidecar_by_phase["moe_gemm"] - 50.0) < 1e-3

    (cache_dir / "sampleA_kernel_details_obs.json").write_text(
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

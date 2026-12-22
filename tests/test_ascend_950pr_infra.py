from __future__ import annotations

from pathlib import Path

from evolith.hardware import resolve_accelerator_by_arch, resolve_skill_pack
from evolith.xengine.hardware import (
    infer_ascend_hardware_profile_from_probe,
    resolve_benchmark_profile,
    resolve_hardware_profile,
)
from evolith.xengine.remote import XEngineRemoteRunner
from evolith.xengine.task import XEngineRSITask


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
    assert pack.kernel_backend_dir == "worker/xengine_worker/kernels_ascend"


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
    assert b_qwen.env_overrides["XENGINE_BACKEND"] == "ascend"

    probed_8 = infer_ascend_hardware_profile_from_probe(_sample_npu_smi_950pr(8), dp_size=1)
    assert probed_8.profile_id == "ascend-8x950pr-tp8"
    assert probed_8.gpu_arch == "ascend_950pr"
    assert probed_8.vram_per_gpu_mib == 86016
    assert probed_8.interconnect == "hccs_8npu"

    probed_4 = infer_ascend_hardware_profile_from_probe(_sample_npu_smi_950pr(4), dp_size=1)
    assert probed_4.profile_id == "ascend-4x950pr-tp4"
    assert probed_4.numa_nodes == 1


def test_ascend_950pr_docker_device_args_omit_devmm_svm(tmp_path: Path) -> None:
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        remote_host="ascend-host.example",
        remote_user="root",
        hardware_profile="ascend-8x950pr-tp8",
        benchmark_profile="ascend-950pr-qwen4-mtp3",
        gpu_ids="0,1,2,3,4,5,6,7",
    )
    runner = XEngineRemoteRunner(task)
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
    total_by_die, proc_mem_by_die = XEngineRemoteRunner._parse_npu_smi_info(sample)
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
    assert env950["XENGINE_ASCEND_MEGA_MOE"] == "1"
    assert env950["XENGINE_ASCEND_MEGA_W4A8"] == "1"
    assert env950["XENGINE_ASCEND_MEGA_SHARED_FUSION"] == "1"
    assert env950["XENGINE_ASCEND_USE_NZ_WEIGHTS"] == "1"
    assert env950["XENGINE_ASCEND_MXFP8_DENSE"] == "1"
    assert env950["XENGINE_ASCEND_MXFP4_GMM"] == "1"
    assert env950["XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
    assert env950["XENGINE_ASCEND_AUX_AIV_CAP"] == "48"
    assert env950["XENGINE_MAX_PREFILL_CHUNK"] == "4096"
    assert env950["XENGINE_MAX_SPEC_BATCH_SIZE"] == "16"
    assert env950["XENGINE_NUM_SPEC_TOKENS"] == "3"
    assert env950["HCCL_BUFFSIZE"] == "128"
    assert env950["XENGINE_ASCEND_EP8_SP_MOE"] == "1"
    assert env950["XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS"] == "32"

    # Negative-toggle round-trip contract matching xengine AscendRuntimeConfig.from_env()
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
    assert env950_off["XENGINE_ASCEND_MEGA_MOE"] == "0"
    assert env950_off["XENGINE_ASCEND_MEGA_W4A8"] == "0"
    assert env950_off["XENGINE_ASCEND_MEGA_SHARED_FUSION"] == "0"
    assert env950_off["XENGINE_ASCEND_MXFP8_DENSE"] == "0"
    assert env950_off["XENGINE_ASCEND_MXFP4_GMM"] == "0"
    assert env950_off["XENGINE_ASCEND_EP8_SP_MOE"] == "0"
    assert env950_off["XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS"] == "80"
    assert env950_off["XENGINE_ASCEND_USE_NZ_WEIGHTS"] == "0"
    assert env950_off["XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD"] == "1"
    assert env950_off["XENGINE_ASCEND_KV_C8_QUANT"] == "0"
    assert env950_off["XENGINE_ASCEND_KV_FP8"] == "0"
    assert env950_off["XENGINE_SPEC_METHOD"] == "none"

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
    assert env_dyn["XENGINE_NUM_SPEC_TOKENS"] == "4"
    assert env_dyn["XENGINE_SPEC_HIGH_BATCH_THRESHOLD"] == "40"
    assert env_dyn["XENGINE_SPEC_HIGH_BATCH_TOKENS"] == "2"
    assert env_dyn["XENGINE_ASCEND_GRAPH_TIERS"] == "256,384,512,2048,8192,65536"
    with pytest.raises(ValueError, match="strictly ascending"):
        Ascend950PRPolicy(graph_tiers=(512, 384, 2048))

    profile_path = repo_root / "profiles" / "ascend_950pr_dsv41_xengine.json"
    policy_file = tmp_path / "ascend950_policy.json"
    policy_file.write_text(p950.model_dump_json(), encoding="utf-8")
    out_dir = tmp_path / "nebula_950pr"
    exported = export_profile_for_nebula(
        profile_path,
        image="xengine:ascend-950pr-cann92",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_dir,
        policy_override_path=policy_file,
        repo_root=repo_root,
    )
    assert exported["status"] == "exported"
    manifest = json.loads((out_dir / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert manifest["env"]["XENGINE_ASCEND_MEGA_SHARED_FUSION"] == "1"
    assert manifest["env"]["XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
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
        image="xengine:ascend-950pr-cann92",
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
    assert nospec_manifest["env"]["XENGINE_SPEC_METHOD"] == "none"

    dyn_file = tmp_path / "ascend950_dynspec.json"
    dyn_file.write_text(p950_dyn.model_dump_json(), encoding="utf-8")
    out_dyn = tmp_path / "nebula_950pr_dynspec"
    export_profile_for_nebula(
        profile_path,
        image="xengine:ascend-950pr-cann92",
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
    assert lossy_env["XENGINE_ASCEND_KV_C8_QUANT"] == "1"
    assert lossy_env["XENGINE_ASCEND_KV_FP8"] == "1"
    lossy_file = tmp_path / "ascend950_lossy.json"
    lossy_file.write_text(
        lossy_policy.model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lossy Ascend950PRPolicy"):
        export_profile_for_nebula(
            profile_path,
            image="xengine:ascend-950pr-cann92",
            model_uid="deepseek-v4.1-flash",
            model_dir="/models/DeepSeek-V4.1-Flash",
            output_dir=tmp_path / "rejected_lossy_950pr",
            policy_override_path=lossy_file,
            repo_root=repo_root,
        )

    # Raw-env bypass attempts on lossless profile must also fail [Evolith-Precision-01]
    # including worker-truthy values like "y", "2", "enabled" (`not in ('', '0', 'false', 'no', 'off')`)
    for bad_env in (
        {"XENGINE_ASCEND_KV_FP8": "1"},
        {"XENGINE_ASCEND_KV_FP8": "y"},
        {"XENGINE_ASCEND_KV_FP8": "2"},
        {"XENGINE_ASCEND_KV_C8_QUANT": "true"},
        {"XENGINE_ASCEND_KV_C8_QUANT": "enabled"},
        {"XENGINE_ASCEND_KV_TURBOQUANT_4BIT": "1"},
        {"XENGINE_KV_CACHE_DTYPE": "fp8"},
        {"XENGINE_KV_DRAM_CODEC": "fp8_e4m3"},
    ):
        raw_lossy_file = tmp_path / "raw_lossy_override.json"
        raw_lossy_file.write_text(json.dumps(bad_env), encoding="utf-8")
        with pytest.raises(ValueError, match="Evolith-Precision-01"):
            export_profile_for_nebula(
                profile_path,
                image="xengine:ascend-950pr-cann92",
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
        BenchmarkPriorRun,
        HardwareBenchmarkPriors,
        compute_priors_history_seal,
        export_facts_to_knowledge_pack,
        load_knowledge_pack_benchmark_priors,
        load_knowledge_pack_facts,
        load_knowledge_pack_guards,
        resolve_pack_dir_name,
        verify_benchmark_priors_promotion,
        verify_repository_knowledge_packs,
    )
    from evolith.xengine.memory_ring import (
        build_xengine_invalidation_fingerprint,
        infer_runtime_tags_from_task,
        load_memory_ring_with_ids,
    )
    from evolith.xengine.profiling import build_step_phase_map, parse_ascend_msprof_kernel_csv

    repo_root = Path(__file__).resolve().parents[1]
    assert _canonical_arch_family("huawei_ascend_950pr") == "ascend_950pr"
    assert _canonical_arch_family("Ascend950PR_957c") == "ascend_950pr"
    assert _canonical_arch_family("huawei_ascend_910c") == "ascend_910c"
    assert _canonical_arch_family("gfx950") == "rocm"
    assert resolve_pack_dir_name("gfx950") == "amd_rocm"
    assert resolve_pack_dir_name("ascend_950pr") == "ascend_950pr"

    assert verify_repository_knowledge_packs(repo_root) == []

    facts_950 = load_knowledge_pack_facts(repo_root, hardware_arch="ascend_950pr")
    assert len(facts_950) == 18
    assert all(f.fingerprint.gpu_arch == "ascend_950pr" for f in facts_950)
    assert all(f.evidence_kind.value != "verified_abba_winner" for f in facts_950)
    abba_witness_facts = {
        f.subject_key: f
        for f in facts_950
        if f.minimized_witness and "abba_run_ids" in f.minimized_witness
    }
    assert len(abba_witness_facts) == 3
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

    assert (
        abba_witness_facts[
            "ascend_950pr.dsv41_1214_per_row_kv_gather_startup_warmup_and_dsml_parity"
        ].evidence_kind.value
        == "multi_regime_seesaw"
    )
    assert abba_witness_facts[
        "ascend_950pr.dsv41_1214_per_row_kv_gather_startup_warmup_and_dsml_parity"
    ].minimized_witness == {
        "abba_run_ids": ["05bbc1cf5b", "53b292c67c", "e48c064bde", "fd9c6c06b3"]
    }

    w27_rule = abba_witness_facts[
        "ascend_950pr.ccu_graph_to_eager_drain_lcp_interned_mask_65k_and_fp8_chunk0"
    ].actionable_rule
    assert "1088->1280" in w27_rule and "768->1280" in w27_rule

    # Verify runtime fingerprint on ascend-8x950pr-dp2tp4-ep8 keeps all 18/18 facts ACTIVE
    hw_dp2 = resolve_hardware_profile("ascend-8x950pr-dp2tp4-ep8")
    assert hw_dp2.canonical_topology_key() == "dp2_tp4_ep8"
    active_fp = build_xengine_invalidation_fingerprint(
        None,
        gpu_arch=hw_dp2.gpu_arch,
        interconnect=hw_dp2.interconnect,
        topology_key=hw_dp2.canonical_topology_key(),
        runtime_tags=infer_runtime_tags_from_task(
            "vllm-ascend:v0.30.0-a5-at625x2", gpu_arch=hw_dp2.gpu_arch
        ),
    )
    freshness_list = [evaluate_fact_freshness(f, active_fp)[0] for f in facts_950]
    assert freshness_list == [FactFreshness.ACTIVE] * 18

    # Verify single-run benchmark_priors.json schema, preserved failed lineage, and Memory Ring wiring
    priors_tuple = load_knowledge_pack_benchmark_priors(
        repo_root,
        hardware_arch="ascend_950pr",
        model_family="deepseek_v41",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
    )
    assert len(priors_tuple) == 1
    assert len(priors_tuple[0].runs) == 47
    runs_by_id = {r.run_id: r for r in priors_tuple[0].runs}
    assert runs_by_id["7210d4ed9f"].metrics["l4k_tps"] == 299.2
    assert runs_by_id["7210d4ed9f"].metrics["l32k_apc90_tps"] == 201.6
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

    from evolith.core.promotion_ledger import CandidateApprovalState

    incumbent = priors_tuple[0].incumbent_run()
    assert incumbent is not None
    assert incumbent.run_key == "zstep_wave26b_abba_b1_candidate"
    assert incumbent.run_id == "5f0e247484"
    assert incumbent.previous_incumbent_run_key == "zstep_wave25c_t384_pfgraph168_rep2"
    assert incumbent.approval_state == CandidateApprovalState.SINGLE_RUN_ACCEPTED
    assert incumbent.is_verified_abba_winner is False
    assert incumbent.is_deployment_approved is False
    assert priors_tuple[0].is_incumbent("5f0e247484") is True
    assert priors_tuple[0].is_verified_winner("5f0e247484") is False
    assert priors_tuple[0].min_archived_runs == 47
    assert runs_by_id["3c20a0d4af"].abba_group_id == "ascend_950pr_wave26_abba"
    assert runs_by_id["3c20a0d4af"].abba_role == "A1"
    assert runs_by_id["5f0e247484"].abba_role == "B1"
    assert runs_by_id["d82a6e2735"].abba_role == "B2"
    assert runs_by_id["2bc3929a46"].abba_role == "A2"
    assert runs_by_id["8051a6cd9e"].abba_group_id == "ascend_950pr_wave27_abba"
    assert runs_by_id["8051a6cd9e"].abba_role == "A1"
    assert runs_by_id["d37cbfe3a2"].abba_role == "B1"
    assert runs_by_id["866c349b30"].abba_role == "B2"
    assert runs_by_id["82d9035fa0"].abba_role == "A2"

    bad_raw = priors_tuple[0].model_dump(mode="json")
    bad_raw["runs"][0]["is_incumbent"] = True
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        HardwareBenchmarkPriors.model_validate(bad_raw)

    # [Evolith-KDG-12]: Promoting a non-promotable REJECTED/MULTI_REGIME_TRADEOFF run fails schema guard
    rejected_27f_raw = priors_tuple[0].model_dump(mode="json")
    for row in rejected_27f_raw["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave27f_abba_b1_candidate"
        if row["is_incumbent"]:
            row["previous_incumbent_run_key"] = "zstep_wave26b_abba_b1_candidate"
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(rejected_27f_raw)

    def _reseal_priors_doc(doc: dict) -> dict:
        run_objs = [BenchmarkPriorRun.model_validate(r) for r in doc["runs"]]
        doc["history_seal_sha256"] = compute_priors_history_seal(
            gpu_arch=doc["gpu_arch"],
            evalith_suite=doc["evalith_suite"],
            ledger_head_sha256=doc["generated_from_ledger_head_sha256"],
            runs=run_objs,
        )
        return doc

    # [Evolith-KDG-12]: TPS-only incumbent row (missing *_ttft_ms / *_tpot_ms) must NOT pass schema guard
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
            "approval_state": "SINGLE_RUN_ACCEPTED",
            "previous_incumbent_run_key": "zstep_wave26b_abba_b1_candidate",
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
    _reseal_priors_doc(tps_only_raw)
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(tps_only_raw)

    # [Evolith-KDG-12]: Forking around existing recorded lineage nodes fails [Evolith-KDG-12]
    weak_base_bypass = priors_tuple[0].model_dump(mode="json")
    for row in weak_base_bypass["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave25b_t384_pfgraph168_rep1"
        if row["is_incumbent"]:
            row["approval_state"] = "SINGLE_RUN_ACCEPTED"
            row["previous_incumbent_run_key"] = "zstep_wave16_dprs_tpar"
    _reseal_priors_doc(weak_base_bypass)
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(weak_base_bypass)

    # [P1-2 Tamper Attack (a)]: Deleting a historical failed trial fails BOTH min_archived_runs AND verify_benchmark_priors_promotion
    truncated_raw = priors_tuple[0].model_dump(mode="json")
    truncated_raw["runs"] = [
        r
        for r in truncated_raw["runs"]
        if r["run_key"] != "zstep_wave27b_predrain_candidate_stalled"
    ]
    _reseal_priors_doc(truncated_raw)
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        HardwareBenchmarkPriors.model_validate(truncated_raw)
    truncated_raw["min_archived_runs"] = len(truncated_raw["runs"])
    truncated_priors = HardwareBenchmarkPriors.model_validate(truncated_raw)
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        verify_benchmark_priors_promotion(priors_tuple[0], truncated_priors)

    # [P1-2 Tamper Attack (b)]: Clearing all is_incumbent=False flags must fail [Evolith-KDG-12]
    no_inc_raw = priors_tuple[0].model_dump(mode="json")
    for row in no_inc_raw["runs"]:
        row["is_incumbent"] = False
    _reseal_priors_doc(no_inc_raw)
    with pytest.raises(ValueError, match="Evolith-KDG-12"):
        HardwareBenchmarkPriors.model_validate(no_inc_raw)

    # [P1-2 Tamper Attack (c) & (d)]: Keeping receipt_sha256 while editing historical metrics
    # (and softening incumbent metrics to falsely promote a rejected candidate) MUST fail
    # metrics_seal_sha256, raw receipt verification, AND git-base immutability!
    import shutil
    import subprocess

    from evolith.core.knowledge_packs import compute_prior_run_metrics_seal

    tamper_repo = tmp_path / "tamper_git_repo"
    tamper_pack = tamper_repo / "knowledge_packs" / "ascend_950pr"
    shutil.copytree(repo_root / "knowledge_packs" / "ascend_950pr", tamper_pack)
    subprocess.run(["git", "init", "-q"], cwd=tamper_repo, check=True)
    subprocess.run(["git", "config", "user.email", "evolith-ci-bot"], cwd=tamper_repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tamper_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=tamper_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=tamper_repo, check=True)
    assert verify_repository_knowledge_packs(tamper_repo) == []

    # (a2) Git-wired deletion of historical failed trial even when min_archived_runs is lowered
    (tamper_pack / "benchmark_priors.json").write_text(
        json.dumps(truncated_raw, indent=2) + "\n", encoding="utf-8"
    )
    del_violations = verify_repository_knowledge_packs(tamper_repo)
    assert any("[Evolith-KDG-11]" in v and "min_archived_runs" in v for v in del_violations), (
        del_violations
    )

    # (a3) Replacing a deleted failed trial with a new run (keeping count==45) STILL fails via git HEAD!
    swapped_raw = priors_tuple[0].model_dump(mode="json")
    swapped_raw["runs"] = [
        r for r in swapped_raw["runs"] if r["run_key"] != "zstep_wave27b_predrain_candidate_stalled"
    ] + [
        {
            "run_key": "zstep_wave28_filler_run",
            "engine": "zstep",
            "run_id": "cc00000099",
            "receipt_sha256": "e" * 64,
            "gates_passed": "6/7",
            "is_incumbent": False,
            "metrics": {"greedy_math_s": 0.05},
        }
    ]
    _reseal_priors_doc(swapped_raw)
    (tamper_pack / "benchmark_priors.json").write_text(
        json.dumps(swapped_raw, indent=2) + "\n", encoding="utf-8"
    )
    swap_violations = verify_repository_knowledge_packs(tamper_repo)
    assert any("[Evolith-KDG-11]" in v and "was deleted" in v for v in swap_violations), (
        swap_violations
    )

    # (c) Edit historical TPS while keeping receipt_sha256 (first without re-sealing, then even WITH re-sealing!)
    metric_tamper = priors_tuple[0].model_dump(mode="json")
    for row in metric_tamper["runs"]:
        if row["run_key"] == "zstep_wave24a_async_admit_persistent_rep1":
            row["metrics"]["l4k_tps"] = 250.0
    with pytest.raises(ValueError, match="Evolith-KDG-11"):
        HardwareBenchmarkPriors.model_validate(metric_tamper)
    # Even if attacker recomputes metrics_seal_sha256 and history_seal_sha256, raw receipt + read-only rebuild + git HEAD all reject it!
    for row in metric_tamper["runs"]:
        if row["run_key"] == "zstep_wave24a_async_admit_persistent_rep1":
            row["metrics_seal_sha256"] = compute_prior_run_metrics_seal(
                run_key=row["run_key"],
                engine=row["engine"],
                run_id=row["run_id"],
                receipt_sha256=row["receipt_sha256"],
                gates_passed=row["gates_passed"],
                metrics=row["metrics"],
            )
    _reseal_priors_doc(metric_tamper)
    (tamper_pack / "benchmark_priors.json").write_text(
        json.dumps(metric_tamper, indent=2) + "\n", encoding="utf-8"
    )
    edit_violations = verify_repository_knowledge_packs(tamper_repo)
    assert any("l4k_tps" in v and "raw receipt" in v for v in edit_violations), edit_violations
    assert any("mutated historical `metrics`" in v for v in edit_violations), edit_violations

    # (d) Tamper metrics (keeping receipt_sha256 and re-sealing metrics_seal_sha256) to falsely promote Wave 27F B2
    inflate_cand = priors_tuple[0].model_dump(mode="json")
    for row in inflate_cand["runs"]:
        if row["run_key"] == "zstep_wave26b_abba_b1_candidate":
            row["is_incumbent"] = False
        elif row["run_key"] == "zstep_wave27f_abba_b2_candidate":
            row["is_incumbent"] = True
            row["approval_state"] = "SINGLE_RUN_ACCEPTED"
            row["previous_incumbent_run_key"] = "zstep_wave26b_abba_b1_candidate"
            row["metrics"]["b1_tps"] = 148.0
            row["metrics"]["b1_tpot_ms"] = 6.7
            row["metrics"]["l32k_apc90_tps"] = 200.0
            row["metrics"]["l32k_apc90_tpot_ms"] = 7.1
            row["metrics_seal_sha256"] = compute_prior_run_metrics_seal(
                run_key=row["run_key"],
                engine=row["engine"],
                run_id=row["run_id"],
                receipt_sha256=row["receipt_sha256"],
                gates_passed=row["gates_passed"],
                metrics=row["metrics"],
            )
    _reseal_priors_doc(inflate_cand)
    (tamper_pack / "benchmark_priors.json").write_text(
        json.dumps(inflate_cand, indent=2) + "\n", encoding="utf-8"
    )
    inflate_violations = verify_repository_knowledge_packs(tamper_repo)
    assert any("raw receipt" in v and "b1_tps" in v for v in inflate_violations), inflate_violations
    assert any("mutated historical `metrics`" in v for v in inflate_violations), inflate_violations

    # (d2) Soften Wave 24A incumbent L4K metrics in a 2-run archive (with pinned raw receipts)
    soften_repo = tmp_path / "soften_w24a_repo"
    soften_pack = soften_repo / "knowledge_packs" / "ascend_950pr"
    (soften_pack / "receipts").mkdir(parents=True)
    for rid in ("95f7d60d7d", "5f0e247484"):
        shutil.copy2(
            repo_root / "knowledge_packs" / "ascend_950pr" / "receipts" / f"{rid}.json",
            soften_pack / "receipts" / f"{rid}.json",
        )
    w24a_row = next(
        r for r in priors_tuple[0].model_dump(mode="json")["runs"] if r["run_id"] == "95f7d60d7d"
    )
    w26b1_row = next(
        r for r in priors_tuple[0].model_dump(mode="json")["runs"] if r["run_id"] == "5f0e247484"
    )
    w24a_row["is_incumbent"] = False
    w24a_row["previous_incumbent_run_key"] = None
    w24a_row["metrics"]["l4k_tps"] = 250.0
    w24a_row["metrics"]["l4k_tpot_ms"] = 9.5
    w24a_row["metrics_seal_sha256"] = compute_prior_run_metrics_seal(
        run_key=w24a_row["run_key"],
        engine=w24a_row["engine"],
        run_id=w24a_row["run_id"],
        receipt_sha256=w24a_row["receipt_sha256"],
        gates_passed=w24a_row["gates_passed"],
        metrics=w24a_row["metrics"],
    )
    w26b1_row["is_incumbent"] = True
    w26b1_row["approval_state"] = "SINGLE_RUN_ACCEPTED"
    w26b1_row["previous_incumbent_run_key"] = w24a_row["run_key"]
    soften_doc = _reseal_priors_doc(
        {
            **{
                k: v
                for k, v in priors_tuple[0].model_dump(mode="json").items()
                if k not in ("runs", "min_archived_runs", "history_seal_sha256")
            },
            "min_archived_runs": 2,
            "runs": [w24a_row, w26b1_row],
        }
    )
    HardwareBenchmarkPriors.model_validate(soften_doc)
    (soften_pack / "benchmark_priors.json").write_text(
        json.dumps(soften_doc, indent=2) + "\n", encoding="utf-8"
    )
    soften_violations = verify_repository_knowledge_packs(soften_repo)
    assert any(
        "[Evolith-KDG-11]" in v and "l4k_tps" in v and "raw receipt" in v for v in soften_violations
    ), soften_violations

    # [Evolith-KDG-14 / P1-3]: Mislabeling & all 4 fake AB/BA combinations + missing priors + padded list
    fake_pack_repo = tmp_path / "mislabeled_abba_repo"
    fake_pack_dir = fake_pack_repo / "knowledge_packs" / "ascend_950pr"
    fake_pack_dir.mkdir(parents=True)
    w26_fact = abba_witness_facts[
        "ascend_950pr.dp2_stochastic_ccu_replay_drain_pb8_prefill_and_bucketed_fp8_sfa"
    ]
    mislabeled_w26 = w26_fact.model_copy(
        update={"evidence_kind": w26_fact.evidence_kind.__class__("verified_abba_winner")}
    )

    # P1-3 case 0: missing benchmark_priors.json must NEVER pass!
    export_facts_to_knowledge_pack([mislabeled_w26], fake_pack_dir, replace_existing=True)
    missing_priors_violations = verify_repository_knowledge_packs(fake_pack_repo)
    assert any("[Evolith-KDG-14]" in v and "missing" in v for v in missing_priors_violations)

    # Copy valid benchmark_priors.json for subsequent AB/BA forgery checks
    (fake_pack_dir / "benchmark_priors.json").write_text(
        (repo_root / "knowledge_packs" / "ascend_950pr" / "benchmark_priors.json").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    pack_violations = verify_repository_knowledge_packs(fake_pack_repo)
    assert any("[Evolith-KDG-14]" in v for v in pack_violations)

    # P1-3 case 1: 5-element padded list containing duplicate among first 4
    padded_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": [
                    "3c20a0d4af",
                    "5f0e247484",
                    "5f0e247484",
                    "2bc3929a46",
                    "866c349b30",
                ]
            }
        }
    )
    export_facts_to_knowledge_pack([padded_fact], fake_pack_dir, replace_existing=True)
    assert any("[Evolith-KDG-14]" in v for v in verify_repository_knowledge_packs(fake_pack_repo))

    # P1-3 case 2: unrelated historical runs stitched together (no matching abba_group_id / abba_role)
    stitched_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": ["f6450c7a30", "e1e7a5c9b2", "b7a6da2071", "921ec3203d"]
            }
        }
    )
    export_facts_to_knowledge_pack([stitched_fact], fake_pack_dir, replace_existing=True)
    assert any(
        "[Evolith-KDG-14]" in v and "chronological" in v
        for v in verify_repository_knowledge_packs(fake_pack_repo)
    )
    stitched_chrono_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": ["f6450c7a30", "921ec3203d", "e1e7a5c9b2", "b7a6da2071"]
            }
        }
    )
    export_facts_to_knowledge_pack([stitched_chrono_fact], fake_pack_dir, replace_existing=True)
    assert any(
        "[Evolith-KDG-14]" in v and "abba_group_id" in v
        for v in verify_repository_knowledge_packs(fake_pack_repo)
    )

    # P1-3 case 3: mixing precision tracks (lossy vs lossless) or engines (vllm_ascend vs zstep)
    mixed_engine_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": ["3c20a0d4af", "5f0e247484", "3e5b67304e", "d83c366207"]
            }
        }
    )
    export_facts_to_knowledge_pack([mixed_engine_fact], fake_pack_dir, replace_existing=True)
    assert any(
        "[Evolith-KDG-14]" in v and ("engines" in v or "precision" in v)
        for v in verify_repository_knowledge_packs(fake_pack_repo)
    )

    # P1-3 case 4: valid raw-receipt AB/BA quartet that beats weak A1/A2 legs but FAILS against the active incumbent
    # AND positive case: valid raw-receipt AB/BA quartet where B1 & B2 beat both A1/A2 AND the active incumbent!
    import hashlib

    from evolith.core.evalith_receipt import EvalithReceiptV1
    from evolith.core.knowledge_packs import rebuild_benchmark_priors
    from evolith.core.promotion_ledger import (
        compute_abba_registration_sha256,
        compute_canonical_receipt_config_fingerprint,
    )

    synth_repo = tmp_path / "synth_abba_repo"
    synth_pack = synth_repo / "knowledge_packs" / "ascend_950pr"
    shutil.copytree(repo_root / "knowledge_packs" / "ascend_950pr", synth_pack)

    def _clone_receipt_with_scale(
        src_rid: str,
        dst_rid: str,
        created_at: str,
        version_str: str,
        tps_scale: float = 1.0,
        lat_scale: float = 1.0,
    ) -> tuple[str, EvalithReceiptV1]:
        raw = json.loads((synth_pack / "receipts" / f"{src_rid}.json").read_text(encoding="utf-8"))
        raw["run_id"] = dst_rid
        raw["created_at_utc"] = created_at
        raw["fingerprint"]["version"] = version_str
        for sc in raw["scenarios"]:
            sc["output_tps"] = round(float(sc["output_tps"]) * tps_scale, 2)
            sc["ttft_mean_ms"] = round(float(sc["ttft_mean_ms"]) * lat_scale, 2)
            sc["ttft_p50_ms"] = round(float(sc["ttft_p50_ms"]) * lat_scale, 2)
            sc["ttft_p90_ms"] = round(float(sc["ttft_p90_ms"]) * lat_scale, 2)
            sc["ttft_p99_ms"] = round(float(sc["ttft_p99_ms"]) * lat_scale, 2)
            sc["tpot_mean_ms"] = round(float(sc["tpot_mean_ms"]) * lat_scale, 2)
            sc["tpot_p90_ms"] = round(float(sc["tpot_p90_ms"]) * lat_scale, 2)
            sc["tpot_p99_ms"] = round(float(sc["tpot_p99_ms"]) * lat_scale, 2)
            sc["itl_p99_ms"] = round(float(sc["itl_p99_ms"]) * lat_scale, 2)
        out_path = synth_pack / "receipts" / f"{dst_rid}.json"
        out_bytes = (json.dumps(raw, indent=2) + "\n").encode("utf-8")
        out_path.write_bytes(out_bytes)
        return hashlib.sha256(out_bytes).hexdigest(), EvalithReceiptV1.model_validate_json(
            out_bytes
        )

    def _write_manifest(
        *,
        fname: str,
        exp_id: str,
        group_id: str,
        legs: dict[str, str],
        base_rec: EvalithReceiptV1,
        cand_rec: EvalithReceiptV1,
        prereg_utc: str,
        ref_inc_id: str,
    ) -> None:
        base_fp = compute_canonical_receipt_config_fingerprint(base_rec)
        cand_fp = compute_canonical_receipt_config_fingerprint(cand_rec)
        reg_sha = compute_abba_registration_sha256(
            experiment_id=exp_id,
            abba_group_id=group_id,
            protocol="ABBA",
            precision_track="lossless",
            execution_order=("A1", "B1", "B2", "A2"),
            baseline_config_fingerprint=base_fp,
            candidate_config_fingerprint=cand_fp,
            hardware_target="huawei-ascend-950pr-8x",
            model_id="deepseek-ai/DeepSeek-V4.1-Flash",
            suite_id="dsv41_ascend_950pr_h2h",
            preregistered_at_utc=prereg_utc,
        )
        m_doc = {
            "schema_version": "evolith.abba_manifest.v1",
            "experiment_id": exp_id,
            "abba_group_id": group_id,
            "protocol": "ABBA",
            "precision_track": "lossless",
            "execution_order": ["A1", "B1", "B2", "A2"],
            "legs": legs,
            "baseline_config_fingerprint": base_fp,
            "candidate_config_fingerprint": cand_fp,
            "hardware_target": "huawei-ascend-950pr-8x",
            "model_id": "deepseek-ai/DeepSeek-V4.1-Flash",
            "suite_id": "dsv41_ascend_950pr_h2h",
            "preregistered_at_utc": prereg_utc,
            "registration_sha256": reg_sha,
            "reference_incumbent_run_id": ref_inc_id,
            "candidate_tradeoff_note": "",
        }
        (synth_pack / "experiments" / fname).write_text(
            json.dumps(m_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    reg_path = synth_pack / "experiments" / "runs_registry.json"
    reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    weak_recs: dict[str, EvalithReceiptV1] = {}
    for rk, rid, src_id, role, ts, ver in (
        (
            "synth_a1",
            "aa00000001",
            "921ec3203d",
            "A1",
            "2026-12-15T01:00:00+00:00",
            "wave29_weak_a1",
        ),
        (
            "synth_b1",
            "aa00000002",
            "e1e7a5c9b2",
            "B1",
            "2026-12-15T01:05:00+00:00",
            "wave29_weak_b1",
        ),
        (
            "synth_b2",
            "aa00000003",
            "e1e7a5c9b2",
            "B2",
            "2026-12-15T01:10:00+00:00",
            "wave29_weak_b2",
        ),
        (
            "synth_a2",
            "aa00000004",
            "921ec3203d",
            "A2",
            "2026-12-15T01:15:00+00:00",
            "wave29_weak_a2",
        ),
    ):
        sha, rec_obj = _clone_receipt_with_scale(src_id, rid, ts, ver)
        weak_recs[role] = rec_obj
        reg_doc["runs"].append(
            {
                "run_key": rk,
                "run_id": rid,
                "wave": "wave29",
                "engine": "zstep",
                "precision_track": "lossless",
                "topology": "dp2_tp4_ep8",
                "receipt_relpath": f"receipts/{rid}.json",
                "receipt_sha256": sha,
                "abba_group_id": "synth_weak_abba",
                "abba_role": role,
                "config_summary": "Synthetic weak AB/BA leg",
                "auxiliary_metrics": {},
            }
        )
    reg_doc["min_archived_runs"] = len(reg_doc["runs"])
    reg_path.write_text(json.dumps(reg_doc, indent=2) + "\n", encoding="utf-8")
    _write_manifest(
        fname="wave29_weak_abba.json",
        exp_id="wave29-weak-abba",
        group_id="synth_weak_abba",
        legs={"A1": "aa00000001", "B1": "aa00000002", "B2": "aa00000003", "A2": "aa00000004"},
        base_rec=weak_recs["A1"],
        cand_rec=weak_recs["B1"],
        prereg_utc="2026-12-15T00:55:00+00:00",
        ref_inc_id="5f0e247484",
    )
    _, r_errs = rebuild_benchmark_priors(synth_pack, check=False, rebuild_ledger=True)
    assert r_errs == [], r_errs

    weak_abba_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": ["aa00000001", "aa00000002", "aa00000003", "aa00000004"]
            }
        }
    )
    export_facts_to_knowledge_pack([weak_abba_fact], synth_pack, replace_existing=True)
    weak_vs_inc_violations = verify_repository_knowledge_packs(synth_repo)
    assert any(
        "[Evolith-KDG-14]" in v and "wave29-weak-abba" in v for v in weak_vs_inc_violations
    ), weak_vs_inc_violations

    # Positive AB/BA test: B1 and B2 beat both A1/A2 AND the active incumbent -> passes cleanly!
    good_recs: dict[str, EvalithReceiptV1] = {}
    for rk, rid, role, ts, ver, tps_s, lat_s in (
        (
            "synth_good_a1",
            "bb00000001",
            "A1",
            "2026-12-15T02:00:00+00:00",
            "wave29_good_a1",
            1.0,
            1.0,
        ),
        (
            "synth_good_b1",
            "bb00000002",
            "B1",
            "2026-12-15T02:05:00+00:00",
            "wave29_good_b1",
            1.08,
            0.95,
        ),
        (
            "synth_good_b2",
            "bb00000003",
            "B2",
            "2026-12-15T02:10:00+00:00",
            "wave29_good_b2",
            1.08,
            0.95,
        ),
        (
            "synth_good_a2",
            "bb00000004",
            "A2",
            "2026-12-15T02:15:00+00:00",
            "wave29_good_a2",
            1.0,
            1.0,
        ),
    ):
        sha, rec_obj = _clone_receipt_with_scale(
            "5f0e247484", rid, ts, ver, tps_scale=tps_s, lat_scale=lat_s
        )
        good_recs[role] = rec_obj
        reg_doc["runs"].append(
            {
                "run_key": rk,
                "run_id": rid,
                "wave": "wave29",
                "engine": "zstep",
                "precision_track": "lossless",
                "topology": "dp2_tp4_ep8",
                "receipt_relpath": f"receipts/{rid}.json",
                "receipt_sha256": sha,
                "abba_group_id": "synth_good_abba",
                "abba_role": role,
                "config_summary": "Synthetic winning AB/BA leg",
                "auxiliary_metrics": {},
            }
        )
    reg_doc["min_archived_runs"] = len(reg_doc["runs"])
    reg_path.write_text(json.dumps(reg_doc, indent=2) + "\n", encoding="utf-8")
    _write_manifest(
        fname="wave29_good_abba.json",
        exp_id="wave29-good-abba",
        group_id="synth_good_abba",
        legs={"A1": "bb00000001", "B1": "bb00000002", "B2": "bb00000003", "A2": "bb00000004"},
        base_rec=good_recs["A1"],
        cand_rec=good_recs["B1"],
        prereg_utc="2026-12-15T01:55:00+00:00",
        ref_inc_id="5f0e247484",
    )
    _, r_errs2 = rebuild_benchmark_priors(synth_pack, check=False, rebuild_ledger=True)
    assert r_errs2 == [], r_errs2

    good_abba_fact = mislabeled_w26.model_copy(
        update={
            "minimized_witness": {
                "abba_run_ids": ["bb00000001", "bb00000002", "bb00000003", "bb00000004"]
            }
        }
    )
    export_facts_to_knowledge_pack([good_abba_fact], synth_pack, replace_existing=True)
    assert verify_repository_knowledge_packs(synth_repo) == []

    for budget in (18000, 16000, 14000, 8000):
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
        if budget >= 18000:
            assert len(injected_ids) == len(facts_950)
        if budget >= 16000:
            assert len(injected_ids) >= 17
        if budget >= 14000:
            assert len(injected_ids) >= 13
            assert "[Verified Single-Run Hardware Benchmark Priors" in ring_text
            assert f"run_id={incumbent.run_id}" in ring_text
            assert "run_id=d83c366207" in ring_text

    priors_1214 = load_knowledge_pack_benchmark_priors(
        repo_root,
        hardware_arch="ascend_950pr",
        model_family="deepseek_v41",
        model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    )
    assert len(priors_1214) == 1
    assert priors_1214[0].model == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    incumbent_1214 = priors_1214[0].incumbent_run()
    assert incumbent_1214 is not None
    assert incumbent_1214.run_id == "668f14836b"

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
    (contaminated_dir / "xengine_obs.json").write_text(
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

    # 2. Automatic step-count wiring in build_step_phase_map from co-sampled xengine_obs.json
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

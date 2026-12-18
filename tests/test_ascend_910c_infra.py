"""End-to-end unit tests for Ascend 910C (Atlas A3) self-evolution & observability infra."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from evolith.core.guard_dsl import evaluate_guard_on_patch
from evolith.core.knowledge_packs import (
    load_knowledge_pack_facts,
    load_knowledge_pack_guards,
    verify_repository_knowledge_packs,
)
from evolith.hardware import (
    resolve_accelerator_by_arch,
    resolve_ascend_910c_variant,
    resolve_skill_pack,
)
from evolith.model_families import get_model_family
from evolith.models import EvolutionPlane
from evolith.targets import (
    ASCEND_910C_DSV41_TARGET,
    Ascend910CPolicy,
    build_ascend_a3_cpu_binding_plan,
    get_target,
    load_profile,
)
from evolith.targets.export_nebula import export_profile_for_nebula
from evolith.xengine.hardware import (
    infer_ascend_hardware_profile_from_probe,
    resolve_benchmark_profile,
    resolve_hardware_profile,
)
from evolith.xengine.memory_ring import load_memory_ring
from evolith.xengine.perf_model import (
    TopologySpec,
    default_ascend_910c_topology_params,
    default_ascend_910c_topology_seeds,
    effective_dual_die_collective_bw_gbps,
    rank_parallel_topology_seeds,
)
from evolith.xengine.profiling import (
    build_step_phase_map,
    parse_ascend_msprof_kernel_csv,
    parse_ascend_observe_summary,
)
from evolith.xengine.remote import RemotePreflightError, XEngineRemoteRunner
from evolith.xengine.task import XEngineRSITask
from evolith.xengine.workspace import classify_plane

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_npu_smi_info(*, soc_name: str = "Ascend910_9392", busy_die0: bool = False) -> str:
    lines = [
        "+------------------------------------------------------------------------------------------------+",
        "| npu-smi 25.0.rc1                 Version: 25.0.rc1                                             |",
        "+---------------------------+---------------+----------------------------------------------------+",
        "| NPU   Name                | Health        | Power(W)             Temp(C)                 Huge  |",
        "| Chip                      | Bus-Id        | AICore(%)            Memory-Usage(MB)  HBM-Usage |",
        "+===========================+===============+====================================================+",
    ]
    for card in range(8):
        lines.append(
            f"| {card:<5} {soc_name:<19} | OK            | 92.1                 40                0 / 0 |"
        )
        for chip in (0, 1):
            bus = f"0000:{0x80 + card * 2 + chip:02X}:00.0"
            lines.append(
                f"| {card:<5} {chip:<19} | {bus}  | 0                    0 / 0         3210 / 62740 |"
            )
    lines.extend(
        [
            "+===========================+===============+====================================================+",
            "| NPU     Chip              | Process id    | Process name       | Process memory(MB)    | Pid   |",
            "+===========================+===============+====================================================+",
        ]
    )
    if busy_die0:
        lines.append(
            "| 0       0                 | 12345         | python3            | 44800                 | 12345 |"
        )
    else:
        for card in range(8):
            lines.append(f"| No running processes found in NPU {card}                                              |")
    return "\n".join(lines) + "\n"


def test_ascend_910c_variants_presets_and_probe_parser() -> None:
    for alias in ("ascend_910c", "910c", "ascend910_9392", "ascend910_9362", "atlas_a3"):
        spec = resolve_accelerator_by_arch(alias)
        assert spec.name == "huawei_ascend_910c"
        assert spec.docker_backend == "ascend"
        assert spec.runtime.startswith("cann-9.3")

    v9362 = resolve_ascend_910c_variant("Ascend910_9362")
    v9392 = resolve_ascend_910c_variant("Ascend910_9392")
    assert v9362.aiv_cores == 40
    assert v9362.aux_stream_aiv_cap == 32
    assert v9362.default_w8a8_attn is True
    assert v9362.bmm_max_rows == 20
    assert v9392.aiv_cores == 48
    assert v9392.aux_stream_aiv_cap == 40
    assert v9392.default_w8a8_attn is False
    assert v9392.bmm_max_rows == 80
    assert v9392.supports_fp8_native is False
    assert resolve_ascend_910c_variant(48).soc_name == "Ascend910_9392"
    assert resolve_ascend_910c_variant(40).soc_name == "Ascend910_9362"

    with pytest.raises(ValueError, match="Invalid Ascend 910C AIV core count"):
        resolve_ascend_910c_variant(0)
    with pytest.raises(KeyError, match="Unknown Ascend 910C variant"):
        resolve_ascend_910c_variant("ascend_unknown_sku")

    dp2 = resolve_hardware_profile("ascend-16x910c-dp2tp8-ep16")
    dp4 = resolve_hardware_profile("ascend-16x910c-dp4tp4-ep16")
    assert (dp2.world_size, dp2.dp_size, dp2.tp_size, dp2.ep_size) == (16, 2, 8, 16)
    assert (dp4.world_size, dp4.dp_size, dp4.tp_size, dp4.ep_size) == (16, 4, 4, 16)
    assert dp4.canonical_accelerator_spec().docker_backend == "ascend"

    bench = resolve_benchmark_profile("ascend-dsv41-k4")
    assert bench.env_overrides["XENGINE_BACKEND"] == "ascend"
    assert bench.env_overrides["XENGINE_NUM_SPEC_TOKENS"] == "4"

    probed = infer_ascend_hardware_profile_from_probe(_sample_npu_smi_info(), dp_size=4)
    assert probed.profile_id == "ascend-16x910c-dp4tp4-ep16"
    assert probed.compute_capability == "ascend910_9392"
    assert probed.world_size == 16
    assert probed.vram_per_gpu_mib == 62740

    probed_9362 = infer_ascend_hardware_profile_from_probe(
        _sample_npu_smi_info(soc_name="Ascend910_9362"), dp_size=2
    )
    assert probed_9362.compute_capability == "ascend910_9362"
    assert probed_9362.dp_size == 2
    assert probed_9362.tp_size == 8

    with pytest.raises(ValueError, match="npu-smi info"):
        infer_ascend_hardware_profile_from_probe("empty")

    assert (
        classify_plane(["worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py"])
        == EvolutionPlane.L1_KERNEL
    )


def test_ascend_910c_policy_cpu_binding_profile_and_nebula_export(tmp_path: Path) -> None:
    profile_path = REPO_ROOT / "profiles" / "ascend_910c_dsv41_xengine.json"
    profile = load_profile(profile_path)
    assert profile.name == "ascend_910c_dsv41_xengine"
    assert profile.docker_backend == "ascend"
    assert profile.target == ASCEND_910C_DSV41_TARGET
    assert get_target("xengine", "huawei_ascend_910c", "deepseek_v41") == ASCEND_910C_DSV41_TARGET
    assert profile.target.capability_gaps(
        get_model_family("deepseek_v41").operator_families
    ) == ["icn_allreduce"]
    assert (
        profile.target.capability_gaps(
            [
                "moe_experts",
                "sparse_attn",
                "mhc_mixes",
                "hccs_p2p_collectives",
                "attn_qkv_o_proj",
                "engram_compressor_indexer",
                "lm_head",
            ]
        )
        == []
    )

    # Policy invariants & negative controls
    with pytest.raises(ValueError, match="enable_megamoe_shared_fusion"):
        Ascend910CPolicy(enable_megamoe_shared_fusion=True)
    with pytest.raises(ValueError, match="calibrated_lossy"):
        Ascend910CPolicy(precision_track="lossless", enable_kv_c8_quant=True)
    with pytest.raises(ValueError, match="calibrated_lossy"):
        Ascend910CPolicy(precision_track="lossless", enable_kv_turboquant_4bit=True)
    with pytest.raises(ValueError, match="aux_stream_aiv_cap=40 exceeds safe limit 32"):
        Ascend910CPolicy(soc_variant="ascend910_9362", aux_stream_aiv_cap=40)
    with pytest.raises(ValueError, match="strictly ascending"):
        Ascend910CPolicy(graph_tiers=(512, 256, 2048))
    with pytest.raises(ValueError, match="positive integers <= 65536"):
        Ascend910CPolicy(graph_tiers=(256, 131072))

    p9362 = Ascend910CPolicy(soc_variant="ascend910_9362", dp_size=2, aux_stream_aiv_cap=32)
    p9392 = Ascend910CPolicy(soc_variant="ascend910_9392", dp_size=4, aux_stream_aiv_cap=40)
    assert p9362.resolved_w8a8_attn() == "on"
    assert p9392.resolved_w8a8_attn() == "off"
    env9392 = p9392.to_worker_env_dict()
    assert env9392["XENGINE_BACKEND"] == "ascend"
    assert env9392["XENGINE_ASCEND_DP_SIZE"] == "4"
    assert env9392["XENGINE_ASCEND_W8A8_ATTN"] == "off"
    assert env9392["XENGINE_ASCEND_MEGAMOE_SHARED_FUSION"] == "0"
    assert env9392["XENGINE_ASCEND_KV_C8_QUANT"] == "0"
    assert env9392["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"
    lossy_910c_env = Ascend910CPolicy(
        precision_track="calibrated_lossy",
        enable_kv_c8_quant=True,
        graph_tiers=(256, 512, 4096),
    ).to_worker_env_dict()
    assert lossy_910c_env["XENGINE_ASCEND_KV_C8_QUANT"] == "1"
    assert lossy_910c_env["XENGINE_ASCEND_GRAPH_TIERS"] == "256,512,4096"

    # Deterministic A3 GLOBAL_SLICE dual-die CPU binding plan
    plan = build_ascend_a3_cpu_binding_plan(num_dies=16, total_cpus=192, numa_nodes=2)
    assert len(plan) == 16
    assert (plan[0].card_id, plan[0].chip_id, plan[0].numa_node) == (0, 0, 0)
    assert (plan[1].card_id, plan[1].chip_id, plan[1].numa_node) == (0, 1, 0)
    assert (plan[15].card_id, plan[15].chip_id, plan[15].numa_node) == (7, 1, 1)
    all_cpus: list[int] = []
    for entry in plan:
        slice_cpus = [
            *entry.irq_cpus,
            *entry.worker_cpus,
            entry.acl_thread_cpu,
            entry.release_thread_cpu,
        ]
        assert len(slice_cpus) == 12
        assert len(set(slice_cpus)) == 12
        all_cpus.extend(slice_cpus)
    assert len(all_cpus) == len(set(all_cpus)) == 192

    with pytest.raises(ValueError, match="Insufficient host CPUs"):
        build_ascend_a3_cpu_binding_plan(num_dies=16, total_cpus=64)

    # Nebula export + lossless precision boundary enforcement
    policy_file = tmp_path / "ascend_policy.json"
    policy_file.write_text(p9392.model_dump_json(), encoding="utf-8")
    out_dir = tmp_path / "ascend_nebula"
    exported = export_profile_for_nebula(
        profile_path,
        image="xengine:ascend-910c-cann93",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=out_dir,
        policy_override_path=policy_file,
        repo_root=REPO_ROOT,
    )
    assert exported["status"] == "exported"
    manifest = json.loads((out_dir / "nebula-deployment.json").read_text(encoding="utf-8"))
    assert manifest["env"]["XENGINE_BACKEND"] == "ascend"
    assert manifest["env"]["XENGINE_ASCEND_DP_SIZE"] == "4"
    assert manifest["env"]["TASK_QUEUE_ENABLE"] == "1"
    assert manifest["extra_args"][:2] == ["--world-size", "16"]

    lossy_file = tmp_path / "ascend_lossy.json"
    lossy_file.write_text(
        Ascend910CPolicy(
            precision_track="calibrated_lossy",
            enable_kv_c8_quant=True,
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lossy Ascend910CPolicy"):
        export_profile_for_nebula(
            profile_path,
            image="xengine:ascend-910c-cann93",
            model_uid="deepseek-v4.1-flash",
            model_dir="/models/DeepSeek-V4.1-Flash",
            output_dir=tmp_path / "rejected_lossy",
            policy_override_path=lossy_file,
            repo_root=REPO_ROOT,
        )

    raw_shared_910c = tmp_path / "raw_shared_910c.json"
    raw_shared_910c.write_text(
        json.dumps({"XENGINE_ASCEND_MEGA_SHARED_FUSION": "1"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Evolith-Policy-910C-01"):
        export_profile_for_nebula(
            profile_path,
            image="xengine:ascend-910c-cann93",
            model_uid="deepseek-v4.1-flash",
            model_dir="/models/DeepSeek-V4.1-Flash",
            output_dir=tmp_path / "rejected_raw_shared_910c",
            policy_override_path=raw_shared_910c,
            repo_root=REPO_ROOT,
        )


def test_remote_runner_ascend_backend_preflight_probe_and_scripts(tmp_path: Path) -> None:
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        remote_host="ascend-test-host",
        hardware_profile="ascend-16x910c-dp4tp4-ep16",
    )

    calls: list[list[str]] = []

    def idle_exec(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        joined = " ".join(args)
        if "npu-smi info" in joined:
            return subprocess.CompletedProcess(args, 0, _sample_npu_smi_info(), "")
        if "config.json" in joined:
            return subprocess.CompletedProcess(args, 0, "deepseek_v41\n", "")
        return subprocess.CompletedProcess(args, 0, "27.0.0\n", "")

    runner = XEngineRemoteRunner(task, executor=idle_exec)
    runner.preflight()
    assert any("npu-smi info" in " ".join(c) for c in calls)
    assert not any("nvidia-smi" in " ".join(c) for c in calls)

    probed = runner.probe_hardware()
    assert probed.profile_id == "ascend-16x910c-dp4tp4-ep16"
    assert (tmp_path / ".evolith/xengine-rsi/hardware-profile.json").is_file()

    def busy_exec(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 0, _sample_npu_smi_info(busy_die0=True), "")

    busy_runner = XEngineRemoteRunner(task, executor=busy_exec)
    with pytest.raises(RemotePreflightError, match="NPU die 0 is occupied"):
        busy_runner.preflight()

    script = runner.benchmark_script(
        "evolith-rsi/runs/g0001/screen/src",
        "evolith-rsi/runs/g0001/screen/metrics.json",
        "b1:1:4:128:100;c32:32:64:128:100",
        1,
        "evolith-rsi/runs/g0001/screen/parity.json",
    )
    assert "--device=/dev/davinci0" in script
    assert "--device=/dev/davinci15" in script
    assert "--device=/dev/davinci_manager" in script
    assert "--device=/dev/devmm_svm" in script
    assert "--device=/dev/hisi_hdc" in script
    assert "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro" in script
    assert "-e XENGINE_BACKEND=ascend" in script
    assert "-e XENGINE_ASCEND_DP_SIZE=4" in script
    assert "-e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" in script
    assert "-e TASK_QUEUE_ENABLE=1" in script
    assert "--world-size 16" in script
    assert "--shm-size=64g" in script
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3" not in script
    assert "pynvml" not in script

    smoke = runner.gpu_smoke_script(
        "evolith-rsi/runs/g0001/smoke/src",
        ("worker/tests/test_ascend_dsv41_ops.py",),
    )
    assert "--device=/dev/davinci15" in smoke
    assert "-e XENGINE_BACKEND=ascend" in smoke


def test_ascend_msprof_csv_and_observe_telemetry_parsers(tmp_path: Path) -> None:
    sample_csv = "\n".join(
        [
            "Name,Type,Accelerator Core,Start Time(us),Duration(us)",
            "MegaMoe,AI_MIX,MIX_AIC,100.0,64873.8",
            "aclnnMatmulWeightNz_MatMulCommon_MatMulV2,AI_CUBE,AI_CUBE,65000.0,20990.2",
            "dsv41_mhc_gemv_part_22,AI_VECTOR_CORE,AI_VECTOR_CORE,86000.0,16579.7",
            "dsv41_engram_lookup_dequant_42,AI_VECTOR_CORE,AI_VECTOR_CORE,102600.0,420.0",
            "dsv41_comp_cr2_pool_norm_rope_scatter_12,AI_VECTOR_CORE,AI_VECTOR_CORE,103100.0,185.3",
            "dsv41_swa_mla_kv_gather_39,AI_VECTOR_CORE,AI_VECTOR_CORE,103300.0,4575.1",
            "dsv41_hccs_p2p_reducescatter_bf16_mc_18,AI_VECTOR_CORE,AI_VECTOR_CORE,108000.0,3591.0",
        ]
    )
    pack = resolve_skill_pack("ascend_910c")
    assert pack is not None
    pm = parse_ascend_msprof_kernel_csv(sample_csv, skill_pack=pack, num_steps=6)
    assert pm is not None
    assert pm.source == "msprof_kernel_csv"
    by_id = {s.phase_id: s for s in pm.phases}
    assert set(by_id) >= {"moe_gemm", "mla_swa_attn", "epilogue_norm", "collectives"}
    assert by_id["moe_gemm"].cost_share > 0.70
    assert any("kernels_ascend" in r for r in by_id["collectives"].suggested_roots)
    assert any("deepseek_v41_ascend.py" in r for r in by_id["mla_swa_attn"].suggested_roots)

    # Auto-discovery via build_step_phase_map
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "c32_kernel_details.csv").write_text(sample_csv, encoding="utf-8")
    discovered = build_step_phase_map(
        tmp_path,
        baseline_cache_dir=cache_dir,
        skill_pack=pack,
    )
    assert discovered is not None
    assert discovered.source == "msprof:c32_kernel_details.csv"

    # XENGINE_ASCEND_OBSERVE_PATH summary JSON + JSONL parsing
    obs_json = {
        "steps": 691,
        "num_spec_tokens": 4,
        "counts": {
            "eager:prefill": 8,
            "graph:verify:t256:b1": 277,
            "graph:verify:t256:b16": 38,
        },
        "mean_us": {
            "eager:prefill": 2214601.1,
            "graph:verify:t256:b1": 20469.6,
            "graph:verify:t256:b16": 33664.1,
        },
        "spec_verify_steps": 684,
        "spec_draft_tokens": 29804,
        "spec_accepted_tokens": 9832,
        "spec_alpha": 0.3299,
    }
    obs = parse_ascend_observe_summary(obs_json)
    assert obs is not None
    assert obs.steps == 691
    assert obs.eager_steps == 8
    assert obs.graph_steps == 315
    assert obs.spec_alpha == pytest.approx(0.3299)
    assert obs.bucket_mean_ms["graph:verify:t256:b16"] == pytest.approx(33.6641)

    obs_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "bucket": "graph:verify:t256:b1",
                    "duration_us": 18190.0,
                    "num_spec_tokens": 4,
                    "spec_draft_tokens": 4,
                    "spec_accepted_tokens": 2,
                }
            ),
            json.dumps(
                {
                    "bucket": "graph:verify:t256:b1",
                    "duration_us": 18210.0,
                    "num_spec_tokens": 4,
                    "spec_draft_tokens": 4,
                    "spec_accepted_tokens": 1,
                }
            ),
        ]
    )
    obs2 = parse_ascend_observe_summary(obs_jsonl)
    assert obs2 is not None
    assert obs2.steps == 2
    assert obs2.spec_alpha == pytest.approx(0.375)
    assert obs2.bucket_mean_ms["graph:verify:t256:b1"] == pytest.approx(18.2)


def test_ascend_910c_knowledge_pack_guards_and_memory_ring_isolation() -> None:
    assert verify_repository_knowledge_packs(REPO_ROOT) == []

    ascend_facts = load_knowledge_pack_facts(REPO_ROOT, hardware_arch="ascend_910c")
    ascend_guards = load_knowledge_pack_guards(REPO_ROOT, hardware_arch="ascend_910c")
    sm120_guards = load_knowledge_pack_guards(REPO_ROOT, hardware_arch="sm120")

    assert len(ascend_facts) >= 18
    assert all(bool(f.fingerprint.runtime_tags) for f in ascend_facts)
    ascend_fact_subjects = {f.subject_key for f in ascend_facts}
    assert {
        "ascend_910c.aux_stream_concurrent_megamoe_hdc_fault",
        "ascend_910c.cann_f32_large_scalar_compare_aicpu_fallback",
        "ascend_910c.pure_aiv_indexer_topk512_and_relu_wsum_recipe",
        "ascend_910c.mix_sparse_prefill_vs_ulysses_alltoall_crossover",
        "ascend_910c.megamoe_large_mchunk_workspace_fault_dp4",
    }.issubset(ascend_fact_subjects)
    ascend_guard_ids = {g.rule_id for g in ascend_guards}
    sm120_guard_ids = {g.rule_id for g in sm120_guards}
    expected_ascend_ids = {
        "DG-ASCEND910C-AIV-TASK-TYPE-01",
        "DG-ASCEND910C-AUX-AIV-CAP-01",
        "DG-ASCEND910C-F32-LARGE-SCALAR-CMP-01",
        "DG-ASCEND910C-HARDCODED-AIC-BLOCKS-01",
        "DG-ASCEND910C-MEGAMOE-SHARED-01",
        "DG-ASCEND910C-MTE2V-DRAIN-01",
        "DG-ASCEND910C-UINT64-CEILDIV-01",
        "DG-ASCEND910C-UNPERMUTE-ABS-01",
        "DG-ASCEND910C-UVA-HOST-REG-01",
    }
    assert expected_ascend_ids.issubset(ascend_guard_ids)
    assert "DG-PYTORCH-INT64-IDX-01" in ascend_guard_ids
    assert expected_ascend_ids.isdisjoint(sm120_guard_ids)

    # Synthetic negative controls: uint64 CeilDiv, hardcoded 24 AIC blocks,
    # missing KERNEL_TASK_TYPE_DEFAULT, and MTE2_V without V_MTE2 drain
    bad_patch = (
        "--- a/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "+++ b/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "@@ -10,0 +11,1 @@\n"
        "+auto tiles = CeilDiv<uint64_t>(static_cast<uint64_t>(rows), 64);\n"
    )
    ceildiv_guard = next(g for g in ascend_guards if g.rule_id == "DG-ASCEND910C-UINT64-CEILDIV-01")
    hits = evaluate_guard_on_patch(ceildiv_guard, bad_patch)
    assert len(hits) == 1
    assert "DG-ASCEND910C-UINT64-CEILDIV-01" in hits[0].message

    bad_blocks_patch = (
        "--- a/worker/xengine_worker/kernels_ascend/csrc/torch_bridge.cpp\n"
        "+++ b/worker/xengine_worker/kernels_ascend/csrc/torch_bridge.cpp\n"
        "@@ -20,0 +21,1 @@\n"
        "+const uint32_t blocks = 24;\n"
    )
    blocks_guard = next(
        g for g in ascend_guards if g.rule_id == "DG-ASCEND910C-HARDCODED-AIC-BLOCKS-01"
    )
    block_hits = evaluate_guard_on_patch(blocks_guard, bad_blocks_patch)
    assert len(block_hits) == 1
    assert "DG-ASCEND910C-HARDCODED-AIC-BLOCKS-01" in block_hits[0].message

    bad_task_type_patch = (
        "--- a/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "+++ b/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "@@ -50,0 +51,3 @@\n"
        '+extern "C" __global__ __aicore__ void bad_kernel(GM_ADDR x) {\n'
        "+    int32_t bid = AscendC::GetBlockIdx();\n"
        "+}\n"
    )
    task_type_guard = next(
        g for g in ascend_guards if g.rule_id == "DG-ASCEND910C-AIV-TASK-TYPE-01"
    )
    assert len(evaluate_guard_on_patch(task_type_guard, bad_task_type_patch)) == 1

    bad_drain_patch = (
        "--- a/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "+++ b/worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp\n"
        "@@ -80,0 +81,5 @@\n"
        "+for (int32_t r = bid; r < n; r += nb) {\n"
        "+    AscendC::DataCopy(buf, srcG[r], 64);\n"
        "+    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);\n"
        "+    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);\n"
        "+}\n"
    )
    drain_guard = next(g for g in ascend_guards if g.rule_id == "DG-ASCEND910C-MTE2V-DRAIN-01")
    assert len(evaluate_guard_on_patch(drain_guard, bad_drain_patch)) == 1

    bad_scalar_cmp_patch = (
        "--- a/worker/xengine_worker/models/deepseek_v41_ascend.py\n"
        "+++ b/worker/xengine_worker/models/deepseek_v41_ascend.py\n"
        "@@ -3835,0 +3836,1 @@\n"
        "+valid_pick = (top_c_i32 < comp_lens[:, None]) & (top_vals_sorted > -1.0e19)\n"
    )
    good_scalar_cmp_patch = (
        "--- a/worker/xengine_worker/models/deepseek_v41_ascend.py\n"
        "+++ b/worker/xengine_worker/models/deepseek_v41_ascend.py\n"
        "@@ -3835,0 +3836,2 @@\n"
        "+eps = 1e-20\n"
        "+ext_idx.indexer_topk_slots_f32(scores_red, None, comp_lens, seq_ids, mla_bt, out)\n"
    )
    scalar_cmp_guard = next(
        g for g in ascend_guards if g.rule_id == "DG-ASCEND910C-F32-LARGE-SCALAR-CMP-01"
    )
    assert len(evaluate_guard_on_patch(scalar_cmp_guard, bad_scalar_cmp_patch)) == 1
    assert evaluate_guard_on_patch(scalar_cmp_guard, good_scalar_cmp_patch) == []

    ring = load_memory_ring(REPO_ROOT, hardware_arch="ascend_910c")
    assert "Ascend910_9362" in ring
    assert "Ascend910_9392" in ring
    assert "Engram" in ring
    assert "SM120" not in ring or "Never substitute SM120" in ring


def test_ascend_910c_16die_sio_hccs_topology_perf_model() -> None:
    seeds = default_ascend_910c_topology_seeds(16)
    assert [s.name for s in seeds] == [
        "ascend_dp2_tp8_ep16",
        "ascend_dp4_tp4_ep16",
        "ascend_tp16_ep16",
    ]

    # Dual-die SIO/HCCS hierarchy: intra-package TP=2 > TP=4 > TP=8 > TP=16
    bw_tp2 = effective_dual_die_collective_bw_gbps(
        2, dies_per_package=2, sio_bw_gbps=200.0, hccs_bw_gbps=56.0
    )
    bw_tp4 = effective_dual_die_collective_bw_gbps(
        4, dies_per_package=2, sio_bw_gbps=200.0, hccs_bw_gbps=56.0
    )
    bw_tp8 = effective_dual_die_collective_bw_gbps(
        8, dies_per_package=2, sio_bw_gbps=200.0, hccs_bw_gbps=56.0
    )
    bw_tp16 = effective_dual_die_collective_bw_gbps(
        16, dies_per_package=2, sio_bw_gbps=200.0, hccs_bw_gbps=56.0
    )
    assert bw_tp2 == pytest.approx(200.0)
    assert bw_tp2 > bw_tp4 > bw_tp8 > bw_tp16

    hw = default_ascend_910c_topology_params()
    low_batch = rank_parallel_topology_seeds(
        phase="decode",
        batch_tokens=16,
        microbatches=1,
        hw=hw,
        candidates=seeds,
    )
    assert low_batch[0].topology.name == "ascend_dp2_tp8_ep16"

    high_batch = rank_parallel_topology_seeds(
        phase="decode",
        batch_tokens=320,
        microbatches=1,
        hw=hw,
        candidates=seeds,
    )
    assert high_batch[0].topology.name == "ascend_dp4_tp4_ep16"

    with pytest.raises(ValueError, match="dp\\*tp\\*pp must equal world_size"):
        TopologySpec(
            name="bad_dp_product",
            world_size=16,
            dp_size=3,
            tp_size=4,
            pp_size=1,
            ep_size=16,
            moe_ep_overlaps_tp=True,
        )

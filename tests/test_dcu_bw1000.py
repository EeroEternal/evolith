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
from evolith.targets.export_nebula import export_profile_for_nebula
from evolith.targets.zstep.dcu import (
    BW1000_PHASE3_STRATEGY_SPACE,
    BW1000HardwareView,
    BW1000LatencySLO,
    BW1000WorkloadProfile,
    DcuBW1000Policy,
    select_bw1000_serving_policy,
)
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
    assert len(bw_facts) >= 9

    guards = load_knowledge_pack_guards(REPO_ROOT, hardware_arch="gfx936")
    rule_ids = {g.rule_id for g in guards}
    assert "DG-BW1000-NO-NATIVE-FP8-HIPBLASLT-01" in rule_ids
    assert "DG-BW1000-HIP-BFLOAT16-HEADER-01" in rule_ids
    assert "DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01" in rule_ids
    assert "DG-BW1000-HIPBLAS-BATCHED-VS-STRIDED-01" in rule_ids
    assert "DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01" in rule_ids
    assert "DG-BW1000-NO-HOST-GFX-MACRO-01" in rule_ids


def test_bw1000_profiles_nebula_export_and_hy_smi_probe_parser(tmp_path: Path) -> None:
    assert "bw1000-qwen4" in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-qwen4-mtp" not in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-dsv41-k5" not in BUILTIN_BENCHMARK_PROFILES
    assert BUILTIN_BENCHMARK_PROFILES["bw1000-qwen4"].env_overrides["ZSTEP_SPEC_METHOD"] == "none"
    assert "bw1000-8xhcu-tp8" in BUILTIN_HARDWARE_PROFILES

    for fname, expected_family in (
        ("dcu_bw1000_qwen4_zstep.json", "qwen4_moe"),
        ("dcu_bw1000_qwen35_zstep.json", "qwen35_dense"),
    ):
        prof_path = REPO_ROOT / "profiles" / fname
        payload = json.loads(prof_path.read_text(encoding="utf-8"))
        assert payload["hardware"] == "hygon_dcu_bw1000"
        assert payload["model_family"] == expected_family
        assert payload["docker"]["backend"] == "dcu"
        assert payload["nebula"]["speculative_method"] == "none"
        assert payload["nebula"]["num_speculative_tokens"] == 0
        loaded = load_profile(prof_path)
        assert loaded.target.hardware == "hygon_dcu_bw1000"
        assert loaded.target.model_family == expected_family

        out_dir = tmp_path / expected_family
        res = export_profile_for_nebula(
            prof_path,
            image="zstep-dcu-bw1000:dtk2610-py3.12",
            model_uid=f"test-{expected_family}",
            model_dir="/model",
            output_dir=out_dir,
            repo_root=REPO_ROOT,
        )
        manifest = json.loads(Path(res["nebula_deployment"]).read_text(encoding="utf-8"))
        assert manifest["env"]["ZSTEP_BACKEND"] == "dcu"
        assert manifest["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"
        assert "--no-enable-prefix-caching" in manifest["extra_args"]
        assert "--enable-prefix-caching" not in manifest["extra_args"]
        assert "--speculative-method" not in manifest["extra_args"]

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
    full_hsw_topo = "\n".join(
        [
            "          " + "  ".join(f"HCU[{j}]" for j in range(8)),
            *[
                f"HCU[{i}]    "
                + "  ".join("None" if i == j else "HSW" for j in range(8))
                for i in range(8)
            ],
        ]
    )
    prof = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=full_hsw_topo,
    )
    assert prof.profile_id == "bw1000-8xhcu-tp8"
    assert prof.gpu_arch == "gfx936"
    assert prof.world_size == 8
    assert prof.vram_per_gpu_mib == 65520
    assert prof.interconnect == "hsw_all2all"

    # Fail-stop: empty topology output must never silently assume HSW full-mesh interconnect.
    prof_unknown = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output="",
    )
    assert prof_unknown.interconnect == "unknown"

    # Fail-stop: single-row / truncated topology matrix for an 8-HCU host must be unknown.
    prof_truncated = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output="HCU[0]    None  HSW  HSW  HSW  HSW  HSW  HSW  HSW",
    )
    assert prof_truncated.interconnect == "unknown"

    # Fail-stop: mixed HSW + SYS topology (two 4-HCU HSW islands over SYS) is NOT hsw_all2all.
    mixed_hsw_sys_topo = "\n".join(
        f"HCU[{i}]    "
        + "  ".join(
            "None" if i == j else ("HSW" if (i // 4) == (j // 4) else "SYS")
            for j in range(8)
        )
        for i in range(8)
    )
    prof_mixed = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=mixed_hsw_sys_topo,
    )
    assert prof_mixed.interconnect == "pcie_sys"

    full_sys_topo = "\n".join(
        f"HCU[{i}]    " + "  ".join("None" if i == j else "SYS" for j in range(8))
        for i in range(8)
    )
    prof_pcie = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=full_sys_topo,
    )
    assert prof_pcie.interconnect == "pcie_sys"

    policy_env = DcuBW1000Policy().to_env()
    assert policy_env["ZSTEP_BACKEND"] == "dcu"
    assert policy_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"

    assert prof.kernel_backend_dir == "worker/zstep_worker/kernels_dcu"


def test_bw1000_phase2_guards_block_mixed_patches_without_false_positives() -> None:
    """Ratchet: ensure neither Phase-2 guard is bypassed by unrelated legal lines in the same file."""
    from evolith.core.guard_dsl import evaluate_guard_on_patch

    guards_by_id = {
        g.rule_id: g for g in load_knowledge_pack_guards(REPO_ROOT, hardware_arch="gfx936")
    }
    hsw_guard = guards_by_id["DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01"]
    macro_guard = guards_by_id["DG-BW1000-NO-HOST-GFX-MACRO-01"]

    # Mixed HSW patch: adds unrelated `blk_start` alongside forbidden `const int start = rank * chunk;`
    mixed_bad_hsw = (
        "--- a/worker/zstep_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "+++ b/worker/zstep_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "@@ -100,0 +101,4 @@\n"
        "+void hsw_allreduce_2shot_mixed(int rank, int chunk) {\n"
        "+  const int blk_start = 0;\n"
        "+  const int start = rank * chunk;\n"
        "+}\n"
    )
    assert evaluate_guard_on_patch(hsw_guard, mixed_bad_hsw), (
        "HSW guard must catch `const int start = rank * chunk;` even when `blk_start` is present"
    )

    good_hsw = (
        "--- a/worker/zstep_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "+++ b/worker/zstep_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "@@ -100,0 +101,4 @@\n"
        "+void hsw_allreduce_2shot_good(int rank, int blk_start, int r_chunk) {\n"
        "+  const int r_start = blk_start + rank * r_chunk;\n"
        "+}\n"
    )
    assert not evaluate_guard_on_patch(hsw_guard, good_hsw)

    # Mixed host-macro patch: adds a valid `__device__` helper using __HIP_DEVICE_COMPILE__ + __gfx936__
    # AND a bad host launcher using bare __gfx936__ in the same patch
    mixed_bad_macro = (
        "--- a/worker/zstep_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/zstep_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -10,0 +11,10 @@\n"
        "+__device__ void helper_ok() {\n"
        "+#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)\n"
        "+  __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);\n"
        "+#endif\n"
        "+}\n"
        "+hipError_t zstep_dcu_bad_launch() {\n"
        "+#if defined(__gfx936__)\n"
        "+  hipLaunchKernelGGL(fast_k, dim3(1), dim3(64), 0, 0);\n"
        "+#endif\n"
        "+}\n"
    )
    assert evaluate_guard_on_patch(macro_guard, mixed_bad_macro), (
        "Host-macro guard must catch bare #if defined(__gfx936__) around hipLaunchKernelGGL even "
        "when a valid __device__ helper is added in the same patch"
    )

    mixed_good_macro = (
        "--- a/worker/zstep_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/zstep_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -10,0 +11,10 @@\n"
        "+__device__ void helper_ok() {\n"
        "+#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)\n"
        "+  __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);\n"
        "+#endif\n"
        "+}\n"
        "+hipError_t zstep_dcu_good_launch() {\n"
        "+#if defined(ZSTEP_DCU_HAS_MMAC) && ZSTEP_DCU_HAS_MMAC\n"
        "+  hipLaunchKernelGGL(fast_k, dim3(1), dim3(64), 0, 0);\n"
        "+#endif\n"
        "+}\n"
    )
    assert not evaluate_guard_on_patch(macro_guard, mixed_good_macro)


def test_bw1000_policy_validation_and_serve_args() -> None:
    import pytest

    base = DcuBW1000Policy()
    assert "--no-enable-prefix-caching" in base.to_serve_args()
    assert "--speculative-method" in base.to_serve_args()
    assert "none" in base.to_serve_args()

    mtp_apc = DcuBW1000Policy(
        topology="tp8",
        enable_prefix_caching=True,
        num_recurrent_checkpoints=128,
        spec_method="mtp",
        num_spec_tokens=3,
        max_spec_batch_size=8,
    )
    args = mtp_apc.to_serve_args()
    assert "--enable-prefix-caching" in args
    assert "--num-speculative-tokens" in args and "3" in args
    assert "--max-spec-batch-size" in args and "8" in args
    assert BW1000_PHASE3_STRATEGY_SPACE["max_spec_batch_size"] == (0, 1, 2, 4, 8)
    assert BW1000_PHASE3_STRATEGY_SPACE["num_spec_tokens"] == (0, 1, 2, 3)

    with pytest.raises(ValueError, match="BW1000-Policy-03"):
        DcuBW1000Policy(spec_method="none", num_spec_tokens=3)
    with pytest.raises(ValueError, match="BW1000-Policy-04"):
        DcuBW1000Policy(spec_method="mtp", num_spec_tokens=0)
    with pytest.raises(ValueError, match="BW1000-Policy-04"):
        DcuBW1000Policy(spec_method="mtp", num_spec_tokens=5)
    with pytest.raises(ValueError, match="BW1000-Policy-06"):
        DcuBW1000Policy(enable_prefix_caching=True, num_recurrent_checkpoints=256)
    with pytest.raises(ValueError, match="BW1000-Policy-07"):
        DcuBW1000Policy(enable_prefix_caching=False, num_recurrent_checkpoints=64)
    assert DcuBW1000Policy(enable_prefix_caching=True, num_recurrent_checkpoints=255).num_recurrent_checkpoints == 255
    assert DcuBW1000Policy(topology="tp4").world_size == 4
    assert DcuBW1000Policy(topology="tp4").replicas == 1
    assert DcuBW1000Policy(topology="tp4x2").world_size == 4
    assert DcuBW1000Policy(topology="tp4x2").replicas == 2


def test_bw1000_slo_driven_tp8_vs_tp4x2_and_adaptive_mtp_selector(tmp_path: Path) -> None:
    import pytest

    # P1-3 regression: per-cap curves MUST stay strictly separate (zero cap4/cap8/bypass mixing)
    d_c4 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=4, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=25.0, objective="max_throughput"),
    )
    by_cap_c4 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size): c
        for c in d_c4.candidates
    }
    assert by_cap_c4[("tp8", "mtp", 4)].predicted_p99_itl_ms == 21.71
    assert by_cap_c4[("tp8", "mtp", 4)].slo_satisfied is True
    assert by_cap_c4[("tp8", "mtp", 8)].predicted_p99_itl_ms == 28.82
    assert by_cap_c4[("tp8", "mtp", 8)].slo_satisfied is False
    assert d_c4.selected.policy.spec_method == "mtp"
    assert d_c4.selected.policy.max_spec_batch_size == 4

    # P1-3 regression: c=1 cap=4 uses exact 14.25 ms (not cap=8's 15.36 ms)
    d_c1 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=15.0, objective="max_throughput"),
    )
    by_cap_c1 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size): c
        for c in d_c1.candidates
    }
    assert by_cap_c1[("tp8", "mtp", 4)].predicted_p99_itl_ms == 14.25
    assert by_cap_c1[("tp8", "mtp", 4)].slo_satisfied is True
    assert by_cap_c1[("tp8", "mtp", 8)].predicted_p99_itl_ms == 15.36
    assert by_cap_c1[("tp8", "mtp", 8)].slo_satisfied is False
    assert d_c1.selected.policy.max_spec_batch_size == 4

    # P1-3 regression: c=64 cap=4 and cap=8 use their own actual bypass P99 ITL (282.74 / 27.98 ms)
    d_c64_check = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=25.0, objective="max_throughput"),
    )
    by_cap_c64 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size): c
        for c in d_c64_check.candidates
    }
    assert by_cap_c64[("tp8", "mtp", 4)].predicted_p99_itl_ms == 282.74
    assert by_cap_c64[("tp8", "mtp", 4)].slo_satisfied is False
    assert by_cap_c64[("tp8", "mtp", 8)].predicted_p99_itl_ms == 27.98
    assert by_cap_c64[("tp8", "mtp", 8)].slo_satisfied is False
    # High-concurrency topology cohort keeps med_itl_ms strictly separate from tpot_ms
    assert by_cap_c64[("tp4x2", "none", 0)].predicted_tpot_ms is None
    assert by_cap_c64[("tp4x2", "none", 0)].predicted_med_itl_ms == 21.42

    # P1-4 regression: c=32 with P99 <= 18ms MUST NOT admit unmeasured TP4x2!
    d_c32_unmeas = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=32, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=18.0, objective="max_throughput"),
    )
    tp4x2_c32 = [c for c in d_c32_unmeas.candidates if c.policy.topology == "tp4x2"][0]
    assert tp4x2_c32.evidence_status == "UNMEASURED"
    assert tp4x2_c32.slo_satisfied is False
    assert tp4x2_c32.predicted_p99_itl_ms is None
    assert tp4x2_c32 in d_c32_unmeas.exploration_queue
    assert d_c32_unmeas.selected.slo_satisfied is False
    assert d_c32_unmeas.selected.policy.topology == "tp8"

    # 1. Low concurrency c=8 with relaxed P99 ITL -> selects TP8 + Adaptive MTP-3 (cap=8)
    d_c8 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=8, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=35.0, objective="max_throughput"),
    )
    assert d_c8.selected.slo_satisfied is True
    assert d_c8.selected.evidence_status == "MEASURED"
    assert d_c8.selected.policy.topology == "tp8"
    assert d_c8.selected.policy.spec_method == "mtp"
    assert d_c8.selected.policy.max_spec_batch_size == 8

    # 2. Strict P99 ITL <= 10 ms at c=1 -> rejects MTP-3 burst stall, picks TP8 BASE
    d_strict = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=10.0, objective="min_latency"),
    )
    assert d_strict.selected.slo_satisfied is True
    assert d_strict.selected.policy.topology == "tp8"
    assert d_strict.selected.policy.spec_method == "none"

    # 3. Long shared-prefix workload (in=2560, reuse=0.8, tight TTFT SLO) -> enables Hybrid APC + MTP-3
    d_apc = select_bw1000_serving_policy(
        BW1000WorkloadProfile(
            target_concurrency=1,
            mean_input_tokens=2560,
            mean_output_tokens=128,
            prefix_reuse_ratio=0.8,
        ),
        BW1000LatencySLO(max_ttft_ms=350.0, max_p99_itl_ms=25.0, objective="min_latency"),
    )
    assert d_apc.selected.slo_satisfied is True
    assert d_apc.selected.policy.enable_prefix_caching is True
    assert d_apc.selected.policy.spec_method == "mtp"

    # 4. c=64 strict P99 ITL <= 21 ms -> chooses TP8 (20.12 ms vs TP4x2 22.30 ms)
    d_c64_slo = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=21.0, objective="max_throughput"),
    )
    assert d_c64_slo.selected.slo_satisfied is True
    assert d_c64_slo.selected.policy.topology == "tp8"

    # 5. c=64 max throughput with P99 ITL <= 30 ms -> chooses TP4x2 (+11.4% throughput)
    d_c64_tps = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=30.0, objective="max_throughput"),
    )
    assert d_c64_tps.selected.slo_satisfied is True
    assert d_c64_tps.selected.policy.topology == "tp4x2"
    assert d_c64_tps.selected.instance_count == 2

    # 6. c=128 strict P99 ITL <= 50 ms -> chooses TP4x2 (34.47 ms vs TP8 832.95 ms)
    d_c128 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=128, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=50.0, objective="max_throughput"),
    )
    assert d_c128.selected.slo_satisfied is True
    assert d_c128.selected.policy.topology == "tp4x2"
    assert d_c128.selected.predicted_p99_itl_ms is not None
    assert d_c128.selected.predicted_p99_itl_ms < 50.0

    # 7. c=256: no-queueing picks TP4x2 (256 slots), while P99<=900ms picks TP8
    d_c256_tps = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=256, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(objective="max_throughput", require_no_queueing=True),
    )
    assert d_c256_tps.selected.slo_satisfied is True
    assert d_c256_tps.selected.policy.topology == "tp4x2"

    d_c256_p99 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=256, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=900.0, objective="max_throughput"),
    )
    assert d_c256_p99.selected.slo_satisfied is True
    assert d_c256_p99.selected.policy.topology == "tp8"

    # P2-1 regression: 4-device host emits distinct topology="tp4" (never "tp4x2")
    d_4gpu = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(objective="max_throughput"),
        hardware=BW1000HardwareView(num_devices=4, numa_nodes=1, interconnect="hsw_all2all"),
    )
    assert d_4gpu.selected.policy.topology == "tp4"
    assert d_4gpu.selected.instance_count == 1
    assert d_4gpu.selected.evidence_status == "MEASURED"

    # P2-1 regression: unknown interconnect MUST report capability gap (UNMEASURED, never HSW predictions!)
    d_unknown = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=128, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(objective="max_throughput"),
        hardware=BW1000HardwareView(num_devices=8, numa_nodes=2, interconnect="unknown"),
    )
    assert d_unknown.selected.evidence_status == "UNMEASURED"
    assert d_unknown.selected.slo_satisfied is False
    assert d_unknown.selected.predicted_output_tps is None
    assert d_unknown.selected.policy.ar_algo == "rccl"
    assert any("capability_gap" in v for v in d_unknown.selected.slo_violations)

    # P1-5 regression: full round-trip select_bw1000_serving_policy -> export_profile_for_nebula
    q4_profile = REPO_ROOT / "profiles" / "dcu_bw1000_qwen4_zstep.json"
    # Case A: TP4x2 + APC
    tp4x2_pol = DcuBW1000Policy(
        topology="tp4x2",
        enable_prefix_caching=True,
        num_recurrent_checkpoints=128,
        max_prefill_chunk=16384,
    )
    p_a = tmp_path / "tp4x2_policy.json"
    p_a.write_text(json.dumps(tp4x2_pol.to_dict()), encoding="utf-8")
    res_a = export_profile_for_nebula(
        q4_profile,
        image="zstep-dcu-bw1000:dtk2610-py3.12",
        model_uid="test-q4-tp4x2",
        model_dir="/model",
        output_dir=tmp_path / "out_tp4x2",
        policy_override_path=p_a,
        repo_root=REPO_ROOT,
    )
    m_a = json.loads(Path(res_a["nebula_deployment"]).read_text(encoding="utf-8"))
    assert m_a["topology"] == "tp4x2"
    assert m_a["world_size"] == 4
    assert m_a["replicas"] == 2
    assert "--world-size" in m_a["extra_args"]
    assert m_a["extra_args"][m_a["extra_args"].index("--world-size") + 1] == "4"
    assert "--enable-prefix-caching" in m_a["extra_args"]
    assert "--max-prefill-chunk" in m_a["extra_args"]
    assert m_a["extra_args"][m_a["extra_args"].index("--max-prefill-chunk") + 1] == "16384"

    # Case B: TP8 + MTP-3 cap=4
    p_b = tmp_path / "mtp4_policy.json"
    p_b.write_text(json.dumps(d_c4.selected.policy.to_dict()), encoding="utf-8")
    res_b = export_profile_for_nebula(
        q4_profile,
        image="zstep-dcu-bw1000:dtk2610-py3.12",
        model_uid="test-q4-mtp4",
        model_dir="/model",
        output_dir=tmp_path / "out_mtp4",
        policy_override_path=p_b,
        repo_root=REPO_ROOT,
    )
    m_b = json.loads(Path(res_b["nebula_deployment"]).read_text(encoding="utf-8"))
    assert m_b["topology"] == "tp8"
    assert m_b["world_size"] == 8
    assert m_b["replicas"] == 1
    assert "--speculative-method" in m_b["extra_args"]
    assert m_b["extra_args"][m_b["extra_args"].index("--speculative-method") + 1] == "mtp"
    assert "--num-speculative-tokens" in m_b["extra_args"]
    assert m_b["extra_args"][m_b["extra_args"].index("--num-speculative-tokens") + 1] == "3"
    assert "--max-spec-batch-size" in m_b["extra_args"]
    assert m_b["extra_args"][m_b["extra_args"].index("--max-spec-batch-size") + 1] == "4"

    # Fail-stop: Qwen3.5 DCU profile MUST reject APC/MTP policies
    q35_profile = REPO_ROOT / "profiles" / "dcu_bw1000_qwen35_zstep.json"
    with pytest.raises(ValueError, match="unsupported for model_family='qwen35_dense'"):
        export_profile_for_nebula(
            q35_profile,
            image="zstep-dcu-bw1000:dtk2610-py3.12",
            model_uid="test-q35-bad",
            model_dir="/model",
            output_dir=tmp_path / "out_q35_bad",
            policy_override_path=p_b,
            repo_root=REPO_ROOT,
        )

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
from evolith.targets.xengine.dcu import (
    BW1000_PHASE3_STRATEGY_SPACE,
    BW1000HardwareView,
    BW1000LatencySLO,
    BW1000WorkloadProfile,
    DcuBW1000Policy,
    select_bw1000_serving_policy,
)
from evolith.xengine.hardware import (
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
    assert skill.kernel_backend_dir == "worker/xengine_worker/kernels_dcu"
    assert any("hipblasLt" in gap for gap in skill.explicit_capability_gaps)


def test_bw1000_knowledge_pack_loads_and_validates() -> None:
    assert resolve_pack_dir_name("gfx936") == "hygon_bw1000"
    assert resolve_pack_dir_name("bw1000_h") == "hygon_bw1000"
    dirs = discover_knowledge_pack_dirs(REPO_ROOT, hardware_arch="gfx936")
    assert any(d.name == "hygon_bw1000" for d in dirs)

    facts = load_knowledge_pack_facts(REPO_ROOT, hardware_arch="gfx936")
    bw_facts = [f for f in facts if f.fingerprint.gpu_arch == "gfx936"]
    assert len(bw_facts) >= 15

    guards = load_knowledge_pack_guards(REPO_ROOT, hardware_arch="gfx936")
    rule_ids = {g.rule_id for g in guards}
    assert "DG-BW1000-NO-NATIVE-FP8-HIPBLASLT-01" in rule_ids
    assert "DG-BW1000-HIP-BFLOAT16-HEADER-01" in rule_ids
    assert "DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01" in rule_ids
    assert "DG-BW1000-HIPBLAS-BATCHED-VS-STRIDED-01" in rule_ids
    assert "DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01" in rule_ids
    assert "DG-BW1000-MMAC-KPHASE-NO-TILE-ID-01" in rule_ids
    assert "DG-BW1000-NO-HOST-GFX-MACRO-01" in rule_ids


def test_bw1000_profiles_nebula_export_and_hy_smi_probe_parser(tmp_path: Path) -> None:
    assert "bw1000-qwen4" in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-qwen4-mtp" not in BUILTIN_BENCHMARK_PROFILES
    assert "bw1000-dsv41-k5" not in BUILTIN_BENCHMARK_PROFILES
    assert BUILTIN_BENCHMARK_PROFILES["bw1000-qwen4"].env_overrides["XENGINE_SPEC_METHOD"] == "none"
    assert "bw1000-8xhcu-tp8" in BUILTIN_HARDWARE_PROFILES

    for fname, expected_family in (
        ("dcu_bw1000_qwen4_xengine.json", "qwen4_moe"),
        ("dcu_bw1000_qwen35_xengine.json", "qwen35_dense"),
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
            image="xengine-dcu-bw1000:dtk2610-py3.12",
            model_uid=f"test-{expected_family}",
            model_dir="/model",
            output_dir=out_dir,
            repo_root=REPO_ROOT,
        )
        manifest = json.loads(Path(res["nebula_deployment"]).read_text(encoding="utf-8"))
        assert manifest["env"]["XENGINE_BACKEND"] == "dcu"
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

    # Fail-stop: conflicting duplicate device rows must return unknown regardless of row order.
    conflict_row_0 = "HCU[0]    " + "  ".join("None" if j == 0 else "SYS" for j in range(8))
    prof_conflict_first = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=f"{conflict_row_0}\n{full_hsw_topo}",
    )
    assert prof_conflict_first.interconnect == "unknown"

    prof_conflict_last = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=f"{full_hsw_topo}\n{conflict_row_0}",
    )
    assert prof_conflict_last.interconnect == "unknown"

    # Identical duplicate device rows remain unambiguous.
    identical_row_0 = "HCU[0]    " + "  ".join("None" if j == 0 else "HSW" for j in range(8))
    prof_identical_dup = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=f"{full_hsw_topo}\n{identical_row_0}",
    )
    assert prof_identical_dup.interconnect == "hsw_all2all"

    # Fail-stop: missing a single expected device row must return unknown.
    missing_row_topo = "\n".join(full_hsw_topo.splitlines()[:-1])
    prof_missing_row = infer_dcu_hardware_profile_from_probe(
        sample_hy_smi,
        hy_smi_mem_output=sample_mem,
        hy_smi_topo_output=missing_row_topo,
    )
    assert prof_missing_row.interconnect == "unknown"

    policy_env = DcuBW1000Policy().to_env()
    assert policy_env["XENGINE_BACKEND"] == "dcu"
    assert policy_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"

    assert prof.kernel_backend_dir == "worker/xengine_worker/kernels_dcu"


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
        "--- a/worker/xengine_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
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
        "--- a/worker/xengine_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/hsw_allreduce_kernels.hip\n"
        "@@ -100,0 +101,4 @@\n"
        "+void hsw_allreduce_2shot_good(int rank, int blk_start, int r_chunk) {\n"
        "+  const int r_start = blk_start + rank * r_chunk;\n"
        "+}\n"
    )
    assert not evaluate_guard_on_patch(hsw_guard, good_hsw)

    # Mixed host-macro patch: adds a valid `__device__` helper using __HIP_DEVICE_COMPILE__ + __gfx936__
    # AND a bad host launcher using bare __gfx936__ in the same patch
    mixed_bad_macro = (
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -10,0 +11,10 @@\n"
        "+__device__ void helper_ok() {\n"
        "+#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)\n"
        "+  __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);\n"
        "+#endif\n"
        "+}\n"
        "+hipError_t xengine_dcu_bad_launch() {\n"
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
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -10,0 +11,10 @@\n"
        "+__device__ void helper_ok() {\n"
        "+#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)\n"
        "+  __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);\n"
        "+#endif\n"
        "+}\n"
        "+hipError_t xengine_dcu_good_launch() {\n"
        "+#if defined(XENGINE_DCU_HAS_MMAC) && XENGINE_DCU_HAS_MMAC\n"
        "+  hipLaunchKernelGGL(fast_k, dim3(1), dim3(64), 0, 0);\n"
        "+#endif\n"
        "+}\n"
    )
    assert not evaluate_guard_on_patch(macro_guard, mixed_good_macro)

    # Phase-5 ratchet: MMAC tile_id guard catches k_phase/h_group/n_blk seeded from tile_id
    # even when legal pure-eid swizzle lines exist in the same patch.
    mmac_guard = guards_by_id["DG-BW1000-MMAC-KPHASE-NO-TILE-ID-01"]
    mixed_bad_mmac = (
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -2100,0 +2101,6 @@\n"
        "+void dcu_qwen4_moe_fc2_mmac_mixed(int eid, int tile_id, int k_steps) {\n"
        "+  const int n_blk_idx = (blockIdx.y + eid) % 4;\n"
        "+  const int k_phase = (eid + tile_id) % k_steps;\n"
        "+}\n"
    )
    assert evaluate_guard_on_patch(mmac_guard, mixed_bad_mmac), (
        "MMAC tile_id guard must catch k_phase seeded from atomicAdd tile_id even alongside valid eid swizzle"
    )

    multiline_bad_kphase = (
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -2100,0 +2101,5 @@\n"
        "+void dcu_qwen4_moe_fc2_mmac_ml(int eid, int tile_id, int k_steps) {\n"
        "+  const int k_phase = (eid +\n"
        "+      tile_id) % k_steps;\n"
        "+}\n"
    )
    assert evaluate_guard_on_patch(mmac_guard, multiline_bad_kphase), (
        "MMAC tile_id guard must catch multi-line k_phase assignment referencing tile_id"
    )

    multiline_bad_nblk = (
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -2100,0 +2101,7 @@\n"
        "+void dcu_qwen4_moe_fc1_mmac_ml(int eid, int tile_id, int n_blocks) {\n"
        "+  const int n_blk_idx =\n"
        "+      (n_blocks > 1)\n"
        "+          ? ((static_cast<int>(blockIdx.y) + tile_id) % n_blocks)\n"
        "+          : 0;\n"
        "+}\n"
    )
    assert evaluate_guard_on_patch(mmac_guard, multiline_bad_nblk), (
        "MMAC tile_id guard must catch multi-line ternary n_blk_idx assignment referencing tile_id"
    )

    good_mmac = (
        "--- a/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "+++ b/worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip\n"
        "@@ -2100,0 +2101,10 @@\n"
        "+void dcu_qwen4_moe_fc2_mmac_good(int eid, int tile_id, int n_blocks) {\n"
        "+  const int n_blk_idx =\n"
        "+      (n_blocks > 1)\n"
        "+          ? ((static_cast<int>(blockIdx.y) + eid) % n_blocks)\n"
        "+          : 0;\n"
        "+  const int base_idx = tile_id * 16;\n"
        "+  const int h_group = (blockIdx.y + eid * 3) & 7;\n"
        "+}\n"
    )
    assert not evaluate_guard_on_patch(mmac_guard, good_mmac)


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

    # P1-3 regression: per-(cap, apc) curves MUST stay strictly separate (zero cap4/cap8/APC mixing)
    d_c4 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=4, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=34.0, objective="max_throughput"),
    )
    by_cap_c4 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_c4.candidates
    }
    assert by_cap_c4[("tp8", "mtp", 4, False)].predicted_p99_itl_ms == 32.03
    assert by_cap_c4[("tp8", "mtp", 4, False)].slo_satisfied is True
    assert by_cap_c4[("tp8", "mtp", 8, True)].predicted_p99_itl_ms == 36.61
    assert by_cap_c4[("tp8", "mtp", 8, True)].slo_satisfied is False
    # P1-2 regression: cap=8 with APC=False has no receipt and MUST be UNMEASURED (never reuses cap8_apc!)
    assert by_cap_c4[("tp8", "mtp", 8, False)].evidence_status == "UNMEASURED"
    assert by_cap_c4[("tp8", "mtp", 8, False)].slo_satisfied is False
    assert by_cap_c4[("tp8", "mtp", 8, False)] in d_c4.exploration_queue
    assert d_c4.selected.policy.spec_method == "mtp"
    assert d_c4.selected.policy.max_spec_batch_size == 4

    # P1-1 regression: in128_c1_o128 MUST use exact avg_in=128/out=128 receipt (P99=30.67ms rejects cap8 under <=20ms!)
    d_in128 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=128, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=20.0, objective="max_throughput"),
    )
    by_in128 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_in128.candidates
    }
    assert by_in128[("tp8", "mtp", 8, True)].predicted_output_tps == 196.38
    assert by_in128[("tp8", "mtp", 8, True)].predicted_ttft_ms == 62.86
    assert by_in128[("tp8", "mtp", 8, True)].predicted_p99_itl_ms == 30.67
    assert by_in128[("tp8", "mtp", 8, True)].slo_satisfied is False
    assert by_in128[("tp8", "none", 0, False)].predicted_output_tps == 157.74
    assert by_in128[("tp8", "none", 0, False)].predicted_p99_itl_ms == 7.25
    assert by_in128[("tp8", "none", 0, False)].slo_satisfied is True
    assert d_in128.selected.policy.spec_method == "none"

    # P1-1 regression: in2560_c1_o64 preserves exact avg_in=2560 Phase-5 BASE (P99=7.75ms rejects BASE under <=7ms!)
    # AND keeps unmeasured 2560-token APC strictly UNMEASURED (Phase-3 APC avg_in is 2409, not 2560!).
    d_in2560 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=2560, mean_output_tokens=64),
        BW1000LatencySLO(max_p99_itl_ms=7.0, objective="max_throughput"),
    )
    by_in2560 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_in2560.candidates
    }
    assert by_in2560[("tp8", "none", 0, False)].evidence_status == "MEASURED"
    assert by_in2560[("tp8", "none", 0, False)].predicted_output_tps == 83.55
    assert by_in2560[("tp8", "none", 0, False)].predicted_ttft_ms == 353.75
    assert by_in2560[("tp8", "none", 0, False)].predicted_p99_itl_ms == 7.75
    assert by_in2560[("tp8", "none", 0, False)].slo_satisfied is False
    assert by_in2560[("tp8", "mtp", 8, True)].evidence_status == "UNMEASURED"
    assert by_in2560[("tp8", "mtp", 8, True)].slo_satisfied is False
    assert d_in2560.selected.slo_satisfied is False

    # Reverse regression: unmeasured 2560-token APC MUST stay UNMEASURED even at reuse=0.9 or 1.0!
    for unmeas_reuse in (0.0, 0.9, 1.0):
        d_2560_apc = select_bw1000_serving_policy(
            BW1000WorkloadProfile(
                target_concurrency=1,
                mean_input_tokens=2560,
                mean_output_tokens=64,
                prefix_reuse_ratio=unmeas_reuse,
            ),
            BW1000LatencySLO(max_ttft_ms=70.0, objective="max_throughput"),
        )
        apc_2560_cand = [
            c
            for c in d_2560_apc.candidates
            if c.policy.topology == "tp8"
            and c.policy.spec_method == "mtp"
            and c.policy.max_spec_batch_size == 8
            and c.policy.enable_prefix_caching is True
        ][0]
        assert apc_2560_cand.evidence_status == "UNMEASURED"
        assert apc_2560_cand.slo_satisfied is False
        assert apc_2560_cand in d_2560_apc.exploration_queue

    # Exact avg_in=2409 APC anchor: reuse=0.0 -> MEASURED cold (807.52ms), reuse=0.9 -> ESTIMATED,
    # reuse=1.0 -> MEASURED warm (68.37ms <= 70ms SLO)!
    d_2409_cold = select_bw1000_serving_policy(
        BW1000WorkloadProfile(
            target_concurrency=1, mean_input_tokens=2409, mean_output_tokens=64, prefix_reuse_ratio=0.0
        ),
        BW1000LatencySLO(max_ttft_ms=70.0, objective="max_throughput"),
    )
    apc_2409_cold = [
        c for c in d_2409_cold.candidates if c.policy.enable_prefix_caching is True and c.policy.max_spec_batch_size == 8
    ][0]
    assert apc_2409_cold.evidence_status == "MEASURED"
    assert apc_2409_cold.predicted_ttft_ms == 807.52
    assert apc_2409_cold.slo_satisfied is False

    # P1-2 regression: in=2409, out=64, reuse=0.9 MUST be ESTIMATED (never MEASURED!), refused strict admission,
    # and queued into exploration_queue with zero heuristic 1+0.35*reuse multiplier!
    d_reuse90 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(
            target_concurrency=1,
            mean_input_tokens=2409,
            mean_output_tokens=64,
            prefix_reuse_ratio=0.9,
        ),
        BW1000LatencySLO(max_ttft_ms=200.0, max_p99_itl_ms=25.0, objective="max_throughput"),
    )
    by_r90 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_reuse90.candidates
    }
    apc_r90 = by_r90[("tp8", "mtp", 8, True)]
    assert apc_r90.evidence_status == "ESTIMATED"
    assert apc_r90.slo_satisfied is False
    assert any("estimated_only" in v for v in apc_r90.slo_violations)
    assert apc_r90 in d_reuse90.exploration_queue

    # P1-3 regression: c=1 cap=4 uses exact 18.30 ms vs cap=8+apc's 29.17 ms (strictly per-cap)
    d_c1 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=22.0, objective="max_throughput"),
    )
    by_cap_c1 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_c1.candidates
    }
    assert by_cap_c1[("tp8", "mtp", 4, False)].predicted_p99_itl_ms == 18.30
    assert by_cap_c1[("tp8", "mtp", 4, False)].slo_satisfied is True
    assert by_cap_c1[("tp8", "mtp", 8, True)].predicted_p99_itl_ms == 29.17
    assert by_cap_c1[("tp8", "mtp", 8, True)].slo_satisfied is False
    assert d_c1.selected.policy.max_spec_batch_size == 4

    # P1-3 regression: c=64 cap=4 and cap=8+apc use their own actual bypass P99 ITL (31.95 / 34.03 ms)
    d_c64_check = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=33.0, objective="max_throughput"),
    )
    by_cap_c64 = {
        (c.policy.topology, c.policy.spec_method, c.policy.max_spec_batch_size, c.policy.enable_prefix_caching): c
        for c in d_c64_check.candidates
    }
    assert by_cap_c64[("tp8", "mtp", 4, False)].predicted_p99_itl_ms == 31.95
    assert by_cap_c64[("tp8", "mtp", 4, False)].slo_satisfied is True
    assert by_cap_c64[("tp8", "mtp", 8, True)].predicted_p99_itl_ms == 34.03
    assert by_cap_c64[("tp8", "mtp", 8, True)].slo_satisfied is False
    # Phase-5 unified receipt records BOTH med_tpot_ms and med_itl_ms separately without aliasing
    assert by_cap_c64[("tp4x2", "none", 0, False)].predicted_tpot_ms == 18.59
    assert by_cap_c64[("tp4x2", "none", 0, False)].predicted_med_itl_ms == 15.69

    # P1-4 regression: c=8 with P99 <= 14ms MUST NOT admit unmeasured TP4x2!
    d_c8_unmeas = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=8, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=14.0, objective="max_throughput"),
    )
    tp4x2_c8 = [c for c in d_c8_unmeas.candidates if c.policy.topology == "tp4x2"][0]
    assert tp4x2_c8.evidence_status == "UNMEASURED"
    assert tp4x2_c8.slo_satisfied is False
    assert tp4x2_c8.predicted_p99_itl_ms is None
    assert tp4x2_c8 in d_c8_unmeas.exploration_queue

    # Phase-5 new measured anchor: c=16 TP4x2 is now genuinely MEASURED (1058.30 tok/s, P99=14.01ms)
    d_c16_meas = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=16, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=15.0, objective="max_throughput"),
    )
    tp4x2_c16 = [c for c in d_c16_meas.candidates if c.policy.topology == "tp4x2"][0]
    assert tp4x2_c16.evidence_status == "MEASURED"
    assert tp4x2_c16.predicted_output_tps == 1058.30
    assert tp4x2_c16.predicted_p99_itl_ms == 14.01
    assert tp4x2_c16.slo_satisfied is True
    assert d_c16_meas.selected.policy.topology == "tp4x2"

    # Phase-5 c=32 TP4x2 anchor: 1592.38 tok/s, P99=18.83ms
    d_c32_meas = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=32, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=19.0, objective="max_throughput"),
    )
    tp4x2_c32 = [c for c in d_c32_meas.candidates if c.policy.topology == "tp4x2"][0]
    assert tp4x2_c32.evidence_status == "MEASURED"
    assert tp4x2_c32.predicted_output_tps == 1592.38
    assert tp4x2_c32.predicted_p99_itl_ms == 18.83
    assert tp4x2_c32.slo_satisfied is True

    # 1. Low concurrency c=8 with relaxed P99 ITL -> selects TP8 + Adaptive MTP-3 (cap=8)
    d_c8 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=8, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=50.0, objective="max_throughput"),
    )
    assert d_c8.selected.slo_satisfied is True
    assert d_c8.selected.evidence_status == "MEASURED"
    assert d_c8.selected.policy.topology == "tp8"
    assert d_c8.selected.policy.spec_method == "mtp"
    assert d_c8.selected.policy.max_spec_batch_size == 8

    # 2. Strict P99 ITL <= 14 ms at c=1 -> rejects MTP-3 burst stall (18.30 / 29.17 ms), picks TP8 BASE (12.18 ms)
    d_strict = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=14.0, objective="min_latency"),
    )
    assert d_strict.selected.slo_satisfied is True
    assert d_strict.selected.policy.topology == "tp8"
    assert d_strict.selected.policy.spec_method == "none"

    # 3. Exact measured warm-APC workload (avg_in=2409, out=64, reuse=1.0) -> admits Hybrid APC + MTP-3 cap=8
    d_apc = select_bw1000_serving_policy(
        BW1000WorkloadProfile(
            target_concurrency=1,
            mean_input_tokens=2409,
            mean_output_tokens=64,
            prefix_reuse_ratio=1.0,
        ),
        BW1000LatencySLO(max_ttft_ms=70.0, max_p99_itl_ms=25.0, objective="min_latency"),
    )
    assert d_apc.selected.evidence_status == "MEASURED"
    assert d_apc.selected.slo_satisfied is True
    assert d_apc.selected.policy.enable_prefix_caching is True
    assert d_apc.selected.policy.spec_method == "mtp"
    assert d_apc.selected.predicted_ttft_ms == 68.37

    # 4. c=64 max throughput with P99 ITL <= 25 ms -> chooses TP4x2 (2522.12 tok/s, P99=22.03ms)
    d_c64_tps = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=64, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=25.0, objective="max_throughput"),
    )
    assert d_c64_tps.selected.slo_satisfied is True
    assert d_c64_tps.selected.policy.topology == "tp4x2"
    assert d_c64_tps.selected.instance_count == 2
    assert d_c64_tps.selected.predicted_output_tps == 2522.12

    # 5. c=128 strict P99 ITL <= 50 ms -> chooses TP4x2 (3511.44 tok/s, P99=38.66ms vs TP8 646.26ms)
    d_c128 = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=128, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(max_p99_itl_ms=50.0, objective="max_throughput"),
    )
    assert d_c128.selected.slo_satisfied is True
    assert d_c128.selected.policy.topology == "tp4x2"
    assert d_c128.selected.predicted_p99_itl_ms is not None
    assert d_c128.selected.predicted_p99_itl_ms < 50.0

    # 6. c=256: no-queueing picks TP4x2 (256 slots, 4255.10 tok/s) while TP8 is UNMEASURED/over-capacity
    d_c256_tps = select_bw1000_serving_policy(
        BW1000WorkloadProfile(target_concurrency=256, mean_input_tokens=512, mean_output_tokens=128),
        BW1000LatencySLO(objective="max_throughput", require_no_queueing=True),
    )
    assert d_c256_tps.selected.slo_satisfied is True
    assert d_c256_tps.selected.policy.topology == "tp4x2"
    assert d_c256_tps.selected.predicted_output_tps == 4255.10

    # Ratchet [BW1000-Receipt-03]: selector MUST fail-stop when receipt avg_in disagrees with scenario key,
    # including fractional rounding drift (511.75, 512.5) and per-request min/max token variance.
    bad_dir = tmp_path / "bad_receipts"
    bad_dir.mkdir()
    src_dir = REPO_ROOT / "knowledge_packs" / "hygon_bw1000" / "evidence"
    for fname in (
        "bw1000_gen3_tp8_chunk16k.json",
        "bw1000_gen3_tp4x2_vs_solo_tp4.json",
        "bw1000_phase3_timeline_apc_mtp.json",
    ):
        (bad_dir / fname).write_text((src_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")
    p5_orig = json.loads(
        (src_dir / "bw1000_phase5_swizzle_db_splitv_receipt.json").read_text(encoding="utf-8")
    )
    for bad_avg in (383.0, 511.75, 512.5):
        p5_mut = json.loads(json.dumps(p5_orig))
        p5_mut["e2e_http_2rep"]["tp8_base"]["in512_c1_o128"]["avg_in"] = bad_avg
        (bad_dir / "bw1000_phase5_swizzle_db_splitv_receipt.json").write_text(
            json.dumps(p5_mut), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="BW1000-Receipt-03"):
            select_bw1000_serving_policy(
                BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
                receipts_dir=bad_dir,
            )
    # Average 512.0 hiding per-request variance (511..513) must also fail-stop
    p5_var = json.loads(json.dumps(p5_orig))
    p5_var["e2e_http_2rep"]["tp8_base"]["in512_c1_o128"]["min_input_tokens"] = 511
    p5_var["e2e_http_2rep"]["tp8_base"]["in512_c1_o128"]["max_input_tokens"] = 513
    (bad_dir / "bw1000_phase5_swizzle_db_splitv_receipt.json").write_text(
        json.dumps(p5_var), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="BW1000-Receipt-03"):
        select_bw1000_serving_policy(
            BW1000WorkloadProfile(target_concurrency=1, mean_input_tokens=512, mean_output_tokens=128),
            receipts_dir=bad_dir,
        )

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
    q4_profile = REPO_ROOT / "profiles" / "dcu_bw1000_qwen4_xengine.json"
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
        image="xengine-dcu-bw1000:dtk2610-py3.12",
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
        image="xengine-dcu-bw1000:dtk2610-py3.12",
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
    q35_profile = REPO_ROOT / "profiles" / "dcu_bw1000_qwen35_xengine.json"
    with pytest.raises(ValueError, match="unsupported for model_family='qwen35_dense'"):
        export_profile_for_nebula(
            q35_profile,
            image="xengine-dcu-bw1000:dtk2610-py3.12",
            model_uid="test-q35-bad",
            model_dir="/model",
            output_dir=tmp_path / "out_q35_bad",
            policy_override_path=p_b,
            repo_root=REPO_ROOT,
        )

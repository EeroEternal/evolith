from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.hardware import (
    format_skill_pack_prompt,
    get_accelerator,
    list_skill_packs,
    resolve_skill_pack,
)
from evolith.xengine.campaigns import (
    WorkloadBottleneckObservation,
    resolve_campaign,
    select_campaign,
)
from evolith.xengine.megakernel import (
    assess_megakernel_eligibility,
    evaluate_launch_budget,
    scan_pdl_and_megakernel_safety,
)
from evolith.xengine.memory_ring import load_memory_ring
from evolith.xengine.profiling import parse_kineto_phase_profile
from evolith.xengine.redteam import RedTeamRejectedError, run_redteam_gate
from evolith.xengine.task import PatchStats, XEngineRSITask


def test_megakernel_eligibility_boundaries_and_antipatterns() -> None:
    pm = parse_kineto_phase_profile(
        {
            "cpu_wall_ms": 10.0,
            "gpu_active_ms": 6.0,
            "phases": {"collectives": 2.5, "moe_gemm": 2.0, "epilogue_norm": 1.5},
        }
    )
    assert pm is not None

    # Anti-pattern 1: Full-model multi-GPU TP8 single-launch megakernel (VibeSys 0.25x failure mode)
    v_multi = assess_megakernel_eligibility(
        pm, batch_size=1, tp_world_size=8, full_model_single_launch=True
    )
    assert v_multi.eligible is False
    assert v_multi.recommended_track == "anti_pattern_multi_gpu_full_model"

    # Anti-pattern 2: Compute-bound large-token step (Waypoint failure mode)
    v_comp = assess_megakernel_eligibility(
        pm, batch_size=1, tp_world_size=1, compute_bound_tokens=512
    )
    assert v_comp.eligible is False
    assert v_comp.recommended_track == "anti_pattern_compute_bound"

    # Sweet spot 1: Multi-step speculative draft chain (DSpark K=5)
    v_draft = assess_megakernel_eligibility(
        pm, batch_size=4, tp_world_size=8, sequential_substeps=5
    )
    assert v_draft.eligible is True
    assert v_draft.recommended_track == "persistent_draft_subgraph"

    # Sweet spot 2: Multi-GPU local single-stream PDL + epilogue sub-graph fusion
    v_pdl = assess_megakernel_eligibility(pm, batch_size=1, tp_world_size=8)
    assert v_pdl.eligible is True
    assert v_pdl.recommended_track == "epilogue_pdl_subgraph"

    # Sweet spot 3: Single-GPU low-batch high launch-gap small model
    v_single = assess_megakernel_eligibility(
        pm, batch_size=1, tp_world_size=1, full_model_single_launch=True
    )
    assert v_single.eligible is True
    assert v_single.recommended_track == "single_gpu_small_megakernel"


def test_kineto_launch_budget_gate() -> None:
    base_trace = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": f"k{i}", "ts": i * 100, "dur": 40}
            for i in range(10)
        ]
    }
    fused_trace = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "fused_epilogue_megakernel", "ts": 0, "dur": 180}
        ]
    }
    ok = evaluate_launch_budget(
        base_trace, fused_trace, max_allowed_launches=2, min_reduction_ratio=0.5
    )
    assert ok.passed is True
    assert ok.baseline_launches == 10
    assert ok.candidate_launches == 1
    assert ok.launch_reduction_ratio == pytest.approx(0.9)

    bad = evaluate_launch_budget(
        base_trace, base_trace, max_allowed_launches=5, min_reduction_ratio=0.3
    )
    assert bad.passed is False
    assert any("exceeds launch budget" in r for r in bad.reasons)
    assert any("below required minimum" in r for r in bad.reasons)


def test_tkcc3_pdl_gdc_wait_and_grid_sync_redteam_audits(tmp_path: Path) -> None:
    # 1. Missing gdc_wait when enabling PDL -> BLOCKED
    bad_pdl_code = """
void launch_dependent(cudaStream_t stream) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchKernelEx(&cfg, downstream_norm_kernel, args);
}
"""
    findings = scan_pdl_and_megakernel_safety(
        "worker/xengine_worker/kernels_sm120/csrc/pdl.cu", bad_pdl_code
    )
    assert any(f.category == "async_lifetime" and "gdc_wait" in f.message for f in findings)

    # 1b. Commented-out `// gdc_wait` must NOT spoof the PDL memory-visibility guard
    spoofed_pdl_code = bad_pdl_code + "\n// TODO: add gdc_wait / cudaGridDependencySynchronize()\n"
    spoof_findings = scan_pdl_and_megakernel_safety(
        "worker/xengine_worker/kernels_sm120/csrc/pdl.cu",
        spoofed_pdl_code,
        full_file_text=spoofed_pdl_code,
    )
    assert any(f.category == "async_lifetime" and "gdc_wait" in f.message for f in spoof_findings)

    # 2. Producer triggers PDL on SHM/PXB pointers without preceding fence -> BLOCKED
    bad_producer_code = """
__global__ void shm_producer(uint64_t* rank_shm_ptrs) {
    rank_shm_ptrs[0] = 42;
    cudaTriggerProgrammaticLaunchCompletion();
}
"""
    prod_findings = scan_pdl_and_megakernel_safety(
        "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu",
        bad_producer_code,
    )
    assert any(f.category == "overwrite_war" and "fence" in f.message for f in prod_findings)

    # 3. Cooperative grid sync without cudaLaunchCooperativeKernel -> BLOCKED
    bad_coop_code = """
__global__ void mega_kernel() {
    cooperative_groups::this_grid().sync();
}
"""
    coop_findings = scan_pdl_and_megakernel_safety(
        "worker/xengine_worker/kernels_sm120/csrc/mega.cu", bad_coop_code
    )
    assert any(f.category == "execution_context" and "deadlock" in f.message for f in coop_findings)

    # 4. Clean SM120 PDL producer + consumer with fence + gdc_wait -> PASSED
    clean_pdl_code = """
__global__ void shm_producer(uint64_t* rank_shm_ptrs) {
    rank_shm_ptrs[0] = 42;
    __threadfence_system();
    cudaTriggerProgrammaticLaunchCompletion();
}
__global__ void downstream_norm(const float* in, float* out) {
    cudaGridDependencySynchronize();
    out[threadIdx.x] = in[threadIdx.x];
}
void launch_pair(cudaStream_t stream) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchKernelEx(&cfg, downstream_norm, in, out);
}
"""
    clean_findings = scan_pdl_and_megakernel_safety(
        "worker/xengine_worker/kernels_sm120/csrc/pdl_clean.cu", clean_pdl_code
    )
    assert clean_findings == []

    # 5. End-to-end through run_redteam_gate rejects unguarded PDL patch
    cand_dir = tmp_path / "cand"
    cu_rel = "worker/xengine_worker/kernels_sm120/csrc/pdl_bad.cu"
    (cand_dir / cu_rel).parent.mkdir(parents=True, exist_ok=True)
    (cand_dir / cu_rel).write_text(bad_pdl_code, encoding="utf-8")
    patch = (
        f"diff --git a/{cu_rel} b/{cu_rel}\n"
        f"--- a/{cu_rel}\n"
        f"+++ b/{cu_rel}\n"
        "@@ -1 +1,6 @@\n"
        + "\n".join(f"+{line}" for line in bad_pdl_code.strip().splitlines())
        + "\n"
    ).encode("utf-8")
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path)
    with pytest.raises(RedTeamRejectedError, match="gdc_wait"):
        run_redteam_gate(
            cand_dir,
            PatchStats(patch=patch, changed_lines=6, changed_files=(cu_rel,)),
            task,
            tmp_path / "ev",
        )


def test_p1_campaigns_resolve_and_auto_select() -> None:
    pdl_camp = resolve_campaign("tkcc-3")
    assert pdl_camp is not None and pdl_camp.campaign_id == "t3-1-pdl-subgraph-fusion"

    draft_camp = resolve_campaign("dspark-mega")
    assert draft_camp is not None and draft_camp.campaign_id == "t3-2-dspark-draft-megakernel"

    dec_pdl = select_campaign(
        "auto",
        observations=[
            WorkloadBottleneckObservation(
                bottleneck_key="pdl_overlap",
                measured_cost_share=0.42,
                evidence="80-call shm_v5 tail overlap",
            )
        ],
    )
    assert dec_pdl.selected is not None
    assert dec_pdl.selected.campaign_id == "t3-1-pdl-subgraph-fusion"

    dec_draft = select_campaign(
        "auto",
        observations=[
            WorkloadBottleneckObservation(
                bottleneck_key="draft_launch_overhead",
                measured_cost_share=0.38,
                evidence="DSpark K=5 draft step bubble",
            )
        ],
    )
    assert dec_draft.selected is not None
    assert dec_draft.selected.campaign_id == "t3-2-dspark-draft-megakernel"


def test_p2_hardware_skill_packs_dropin_and_multi_vendor_kineto(tmp_path: Path) -> None:
    # Built-in multi-vendor coverage in both registry and skill packs
    assert get_accelerator("amd_rocm_gfx950").vendor == "amd"
    assert get_accelerator("apple_metal_m4").vendor == "apple"

    sm120 = resolve_skill_pack("sm120-8x6000d-tp8")
    sail = resolve_skill_pack("ppu-8xzw810e-tp8")
    rocm = resolve_skill_pack("mi350x")
    metal = resolve_skill_pack("m4_max")
    assert sm120 is not None and sm120.pack_id == "nvidia_sm120"
    sm120_joined = "\n".join((*sm120.alignment_sweet_spots, *sm120.known_pitfalls))
    assert ".nv.shared" in sm120_joined and ".regcount" in sm120_joined and "S13" in sm120_joined
    assert sail is not None and sail.pack_id == "thead_ppu_zw810e"
    assert rocm is not None and rocm.pack_id == "amd_rocm"
    assert metal is not None and metal.pack_id == "apple_metal"

    # Drop-in plugin pack without editing core code
    dropin_dir = tmp_path / "hardware_packs" / "aws_trainium2"
    dropin_dir.mkdir(parents=True)
    (dropin_dir / "pack.json").write_text(
        json.dumps(
            {
                "pack_id": "aws_trainium2",
                "display_name": "AWS Trainium2 (NeuronCore-v3 / NKI)",
                "vendor": "aws",
                "arch_aliases": ["trainium2", "trn2", "nki"],
                "kernel_backend_dir": "worker/xengine_worker/kernels_nki",
                "profiler_tools": ["neuron-profile"],
                "alignment_sweet_spots": ["128-partition SBUF tiling"],
                "phase_kernel_patterns": {
                    "collectives": ["nki_cc", "collective_permute"],
                    "moe_gemm": ["nki_matmul", "nc_tensor_engine"],
                },
            }
        ),
        encoding="utf-8",
    )
    (dropin_dir / "skills.md").write_text(
        "Remove host sync graph breaks before running neuronx-cc.", encoding="utf-8"
    )
    trn2 = resolve_skill_pack("trn2", project_root=tmp_path)
    assert trn2 is not None
    assert trn2.pack_id == "aws_trainium2"
    assert trn2.source == "dropin:aws_trainium2"
    digest = format_skill_pack_prompt(trn2)
    assert "128-partition SBUF tiling" in digest
    assert "Remove host sync graph breaks" in digest
    assert any(p.pack_id == "aws_trainium2" for p in list_skill_packs(project_root=tmp_path))

    # Multi-vendor Kineto classification driven by Skill Pack patterns
    rocm_pm = parse_kineto_phase_profile(
        {
            "traceEvents": [
                {"ph": "X", "cat": "hip_kernel", "name": "rccl_ring_allreduce", "ts": 0, "dur": 3000},
                {"ph": "X", "cat": "hip_kernel", "name": "ck_tile_fused_moe", "ts": 3000, "dur": 4000},
                {"ph": "X", "cat": "hip_kernel", "name": "ck_flash_decode", "ts": 7000, "dur": 1000},
            ]
        },
        skill_pack=rocm,
    )
    assert rocm_pm is not None
    r_by_id = {s.phase_id: s for s in rocm_pm.phases}
    assert set(r_by_id) >= {"collectives", "moe_gemm", "mla_swa_attn"}
    assert "worker/xengine_worker/kernels_rocm/dsv41_native_ops.py" in r_by_id["moe_gemm"].suggested_roots

    metal_pm = parse_kineto_phase_profile(
        {
            "traceEvents": [
                {"ph": "X", "cat": "metal_kernel", "name": "winograd_conv_dispatch", "ts": 0, "dur": 5000},
                {"ph": "X", "cat": "metal_kernel", "name": "steel_attention_b1", "ts": 5000, "dur": 2000},
            ]
        },
        skill_pack=metal,
    )
    assert metal_pm is not None
    m_by_id = {s.phase_id: s for s in metal_pm.phases}
    assert "moe_gemm" in m_by_id and "mla_swa_attn" in m_by_id


def test_p2_memory_ring_arch_filtering_and_cli_skill_packs(tmp_path: Path) -> None:
    from evolith.core.knowledge import (
        CausalEvidenceKind,
        DistilledFact,
        FactKind,
        InvalidationFingerprint,
    )
    from evolith.core.knowledge_packs import export_facts_to_knowledge_pack

    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.RESOURCE_CEILING,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="sm120.pxb_ring",
                scope_roots=("worker/xengine_worker",),
                summary="SM120-ONLY-FACT: PXB ring 256 MiB",
                actionable_rule="Keep PXB ring <= 256 MiB",
                evidence_sha256="a" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="sm120"),
            )
        ],
        tmp_path / "knowledge_packs" / "nvidia_sm120",
    )
    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.CONSTRUCTIVE_RECIPE,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="sail.ozaki",
                scope_roots=("worker/xengine_worker",),
                summary="PPU-SAIL-FACT: Ozaki BF16",
                actionable_rule="Use Ozaki BF16 accumulation",
                evidence_sha256="b" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="sail_ppu"),
            )
        ],
        tmp_path / "knowledge_packs" / "sail_ppu",
    )
    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.CONSTRUCTIVE_RECIPE,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="generic.recomp",
                scope_roots=("worker/xengine_worker",),
                summary="GENERIC-FACT: zero recompilations",
                actionable_rule="Maintain triton_recompilations == 0",
                evidence_sha256="c" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="common"),
            )
        ],
        tmp_path / "knowledge_packs" / "common",
    )

    sail_ring = load_memory_ring(
        tmp_path, allowed_roots=("worker/xengine_worker",), hardware_arch="ppu_zw810e"
    )
    assert "Hardware Skill Pack: thead_ppu_zw810e" in sail_ring
    assert "PPU-SAIL-FACT" in sail_ring
    assert "GENERIC-FACT" in sail_ring
    assert "SM120-ONLY-FACT" not in sail_ring

    sm120_ring = load_memory_ring(
        tmp_path, allowed_roots=("worker/xengine_worker",), hardware_arch="sm120"
    )
    assert "Hardware Skill Pack: nvidia_sm120" in sm120_ring
    assert "SM120-ONLY-FACT" in sm120_ring
    assert "GENERIC-FACT" in sm120_ring
    assert "PPU-SAIL-FACT" not in sm120_ring

    runner = CliRunner()
    res_list = runner.invoke(app, ["xengine-skill-packs"])
    assert res_list.exit_code == 0
    assert "nvidia_sm120" in res_list.stdout
    assert "thead_ppu_zw810e" in res_list.stdout
    assert "amd_rocm" in res_list.stdout
    assert "apple_metal" in res_list.stdout

    res_show = runner.invoke(app, ["xengine-skill-packs", "--show", "sm120"])
    assert res_show.exit_code == 0
    assert "pdl_gdc_wait" in res_show.stdout


def test_ascend_910c_16die_profile_skill_pack_and_explicit_capability_gaps(
    tmp_path: Path,
) -> None:
    from evolith.xengine.hardware import resolve_hardware_profile

    assert get_accelerator("huawei_ascend_910c").default_world_size == 16
    hw = resolve_hardware_profile("ascend-16x910c-tp16")
    assert hw.world_size == 16
    assert hw.tp_size == 16
    assert hw.interconnect == "hccs_16die"
    assert hw.kernel_backend_dir == "worker/xengine_worker/kernels_ascend"

    pack = resolve_skill_pack("910c")
    assert pack is not None
    assert pack.pack_id == "ascend_910c"
    assert len(pack.explicit_capability_gaps) >= 3
    digest = format_skill_pack_prompt(pack)
    assert "Explicit Capability Gaps (DO NOT FABRICATE OR SUBSTITUTE)" in digest
    assert "16-die" in digest

    pm = parse_kineto_phase_profile(
        {
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "hccl_hccs_allreduce", "ts": 0, "dur": 4000},
                {"ph": "X", "cat": "kernel", "name": "ascendc_moe_gmm", "ts": 4000, "dur": 3500},
                {"ph": "X", "cat": "kernel", "name": "flash_attention_score_npu", "ts": 7500, "dur": 1500},
            ]
        },
        skill_pack=pack,
    )
    assert pm is not None
    by_id = {s.phase_id: s for s in pm.phases}
    assert set(by_id) >= {"collectives", "moe_gemm", "mla_swa_attn"}

    from evolith.core.knowledge import (
        CausalEvidenceKind,
        DistilledFact,
        FactKind,
        InvalidationFingerprint,
    )
    from evolith.core.knowledge_packs import export_facts_to_knowledge_pack

    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.RESOURCE_CEILING,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="sm120.only",
                summary="SM120_FACT",
                actionable_rule="SM120 rule",
                evidence_sha256="d" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="sm120"),
            )
        ],
        tmp_path / "knowledge_packs" / "nvidia_sm120",
    )
    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.CONSTRUCTIVE_RECIPE,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="ascend.topo",
                summary="ASCEND_910C_FACT",
                actionable_rule="Use 16-die HCCS",
                evidence_sha256="e" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="ascend_910c"),
            )
        ],
        tmp_path / "knowledge_packs" / "ascend_910c",
    )
    ring = load_memory_ring(tmp_path, hardware_arch="ascend_910c")
    assert "ASCEND_910C_FACT" in ring
    assert "SM120_FACT" not in ring
    assert "Explicit Capability Gaps" in ring

    runner = CliRunner()
    res = runner.invoke(app, ["xengine-skill-packs", "--show", "910c"])
    assert res.exit_code == 0
    assert "ascend_910c" in res.stdout
    assert "GAP:" in res.stdout


def test_four_arm_ablation_planner_and_anti_masking_verdict(tmp_path: Path) -> None:
    import subprocess

    from evolith.xengine.composer import (
        AblationArmMeasurement,
        build_four_arm_ablation_plan,
        evaluate_four_arm_ablation,
    )

    git_env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@local.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@local.invalid",
    }
    repo = tmp_path / "repo"
    (repo / "worker/xengine_worker/kernels_sm120").mkdir(parents=True)
    (repo / "crates/xe-scheduler/src").mkdir(parents=True)
    f_a = repo / "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py"
    f_b = repo / "crates/xe-scheduler/src/serving.rs"
    f_a.write_text("TILE = 64\n", encoding="utf-8")
    f_b.write_text("pub const BUDGET: usize = 3072;\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-qm", "base"], cwd=repo, env=git_env, check=True)

    f_a.write_text("TILE = 128\n", encoding="utf-8")
    p_a = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=repo, env=git_env, capture_output=True, check=True).stdout
    f_a.write_text("TILE = 64\n", encoding="utf-8")

    f_b.write_text("pub const BUDGET: usize = 3584;\n", encoding="utf-8")
    p_b = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=repo, env=git_env, capture_output=True, check=True).stdout
    f_b.write_text("pub const BUDGET: usize = 3072;\n", encoding="utf-8")

    ab_dir = tmp_path / "ablation-out"
    plan = build_four_arm_ablation_plan(
        repo,
        left_id="cand-a",
        left_patch=p_a,
        right_id="cand-b",
        right_patch=p_b,
        output_dir=ab_dir,
        upstream_sha="abc1234",
    )
    assert plan.closure_orthogonal is True
    assert [a.arm_id for a in plan.arms] == ["baseline", "arm_a", "arm_b", "arm_ab"]
    assert (ab_dir / "arm_a.patch").is_file()
    assert (ab_dir / "arm_b.patch").is_file()
    assert (ab_dir / "arm_ab.patch").is_file()
    assert (ab_dir / "four-arm-ablation-plan.json").is_file()

    # Case 1: Genuine synergy (A=+2.2%, B=+2.1%, A+B=+4.5%) -> promote A+B
    v_ok = evaluate_four_arm_ablation(
        AblationArmMeasurement(arm_id="arm_a", geomean_gain_vs_baseline=0.022),
        AblationArmMeasurement(arm_id="arm_b", geomean_gain_vs_baseline=0.021),
        AblationArmMeasurement(arm_id="arm_ab", geomean_gain_vs_baseline=0.045),
    )
    assert v_ok.recommended_arm == "arm_ab"
    assert v_ok.promote_combined is True
    assert v_ok.masked_regression_detected is False

    # Case 2: Masked regression (A=+6.0%, B=-2.0%, A+B=+3.9%) -> reject A+B, keep A!
    v_masked = evaluate_four_arm_ablation(
        AblationArmMeasurement(arm_id="arm_a", geomean_gain_vs_baseline=0.060),
        AblationArmMeasurement(arm_id="arm_b", geomean_gain_vs_baseline=-0.020),
        AblationArmMeasurement(arm_id="arm_ab", geomean_gain_vs_baseline=0.039),
    )
    assert v_masked.masked_regression_detected is True
    assert v_masked.promote_combined is False
    assert v_masked.recommended_arm == "arm_a"

    # Case 3: Sub-additive non-synergy (A=+4.5%, B=+0.4%, A+B=+4.6% < +4.8%) -> prefer simpler A
    v_occam = evaluate_four_arm_ablation(
        AblationArmMeasurement(arm_id="arm_a", geomean_gain_vs_baseline=0.045),
        AblationArmMeasurement(arm_id="arm_b", geomean_gain_vs_baseline=0.004),
        AblationArmMeasurement(arm_id="arm_ab", geomean_gain_vs_baseline=0.046),
    )
    assert v_occam.promote_combined is False
    assert v_occam.recommended_arm == "arm_a"

    # Case 4: Unsafe peer arm B fails parity -> never promote A+B
    v_unsafe = evaluate_four_arm_ablation(
        AblationArmMeasurement(arm_id="arm_a", geomean_gain_vs_baseline=0.040),
        AblationArmMeasurement(arm_id="arm_b", geomean_gain_vs_baseline=0.020, parity_ok=False),
        AblationArmMeasurement(arm_id="arm_ab", geomean_gain_vs_baseline=0.061),
    )
    assert v_unsafe.masked_regression_detected is True
    assert v_unsafe.promote_combined is False
    assert v_unsafe.recommended_arm == "arm_a"

    runner = CliRunner()
    res_help = runner.invoke(app, ["xengine-compose", "--help"])
    assert res_help.exit_code == 0
    assert "--ablation-dir" in res_help.stdout

"""Pluggable Multi-Hardware Skill Pack Architecture (P2).

Decouples Evolith's core optimization loop from backend-specific profiling tools,
alignment sweet spots, kernel-writing guides, Kineto/profiler operator patterns,
and static guard selections — matching VibeSys's `core + vibesys-kernels-<hw>`
plugin model while remaining 100% deterministic for Automatic Prefix Caching (APC).

Adding a new accelerator backend (e.g. ROCm, Metal, Ascend, Trainium) requires
only registering a `HardwareSkillPack` or dropping a declarative directory under
`<project_root>/hardware_packs/<pack_id>/pack.json` (plus optional `skills.md`),
with zero edits to `ZStepRSILoop`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class HardwareSkillPack(BaseModel):
    """Declarative hardware-specific knowledge & profiler plugin for Evolith."""

    pack_id: str
    display_name: str
    vendor: str
    arch_aliases: tuple[str, ...] = ()
    kernel_backend_dir: str = "worker/zstep_worker/kernels_sm120"
    profiler_tools: tuple[str, ...] = ()
    alignment_sweet_spots: tuple[str, ...] = ()
    kernel_writing_guidelines: tuple[str, ...] = ()
    known_pitfalls: tuple[str, ...] = ()
    extra_guard_rules: tuple[str, ...] = ()
    explicit_capability_gaps: tuple[str, ...] = ()
    phase_kernel_patterns: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    phase_roots_override: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    markdown_addendum: str = ""
    source: str = "builtin"


BUILTIN_SKILL_PACKS: dict[str, HardwareSkillPack] = {
    "nvidia_sm120": HardwareSkillPack(
        pack_id="nvidia_sm120",
        display_name="NVIDIA Blackwell Workstation / Consumer SM120 (RTX 6000D / RTX 5090)",
        vendor="nvidia",
        arch_aliases=("sm120", "sm_120", "sm_120a", "sm120a", "rtx6000d", "rtx5090", "cuda"),
        kernel_backend_dir="worker/zstep_worker/kernels_sm120",
        profiler_tools=(
            "torch.profiler (Kineto CPU+CUDA Chrome trace)",
            "ptxas --verbose (register spill audit)",
            "ncu (Nsight Compute SM/L2/HBM roof audit)",
        ),
        alignment_sweet_spots=(
            "MoE narrow dim I % 128 == 64 (e.g. pad I=288 -> 320 to activate b12x N64 Tensor Core kernel)",
            "128B Xeon DDIO cacheline alignment for host-pinned shm_v5 transfers",
            "16-byte pointer alignment on Triton tensor slices (prevent JIT recompilation)",
            "No TMEM on SM120: keep <=240 regs/thread via subtile register recycling & zero-spill ptxas gate",
            "Exact `.nv.shared` carveout sizing: over-declaring shared memory by even 1 KiB across an SM120 carveout boundary can halve CTA occupancy",
            "Register granule & shadow law: `.regcount N` allocates in 8-reg granules and exposes only `R0..R(N-3)` (2 shadow regs); 64-bit pairs must align on even regs and 128-bit quads/MMA tuples on multiples of 4",
        ),
        kernel_writing_guidelines=(
            "Use single-stream CUDA PDL (`cudaTriggerProgrammaticLaunchCompletion` + `cudaGridDependencySynchronize`) inside CUDAGraph rather than multi-stream SM oversubscription (156/170 SMs).",
            "Keep `shm_v5` / `shm_pxb_bfp1` collectives pinned; evolve epilogue/router/draft sub-graph fusion around them.",
            "Enforce piecewise regime dispatch (`M<=16` low-latency vs `M>=128` throughput) and pre-warm decode buckets `(24, 48, 96)`.",
        ),
        known_pitfalls=(
            "Multi-stream high-CTA aux kernels contending with 56-CTA `shm_v5_allreduce` regress M=32 by +0.24ms/step.",
            "Missing `gdc_wait` under PDL causes silent stale global-memory reads.",
            "Oversized 4-slot IPC rings breach the 100-150 MiB Engram warmup HBM ceiling.",
            "SM120 SASS predicate-guard latency floor is S13 (S12 faults or corrupts silently); atomics return via write barrier; never blindly strip/re-schedule `ptxas` control codes on complex production cubins without full silicon parity verification.",
        ),
        extra_guard_rules=(
            "pdl_gdc_wait",
            "sm120_register_wall",
            "decode_graph_sampling_orthogonality",
            "z3_pxb_ring_bounds",
        ),
        phase_kernel_patterns={
            "collectives": ("shm_v5", "pxb_allreduce", "nccl", "pcie_ipc_ar"),
            "moe_gemm": ("b12x", "gemvx", "cutlass_80", "cutlass_120", "mxfp4"),
            "mla_swa_attn": ("flash_fwd", "mla", "dsa_indexer", "swa"),
        },
    ),
    "nvidia_sm100": HardwareSkillPack(
        pack_id="nvidia_sm100",
        display_name="NVIDIA Blackwell Datacenter SM100 (B200 / B300 / GB300)",
        vendor="nvidia",
        arch_aliases=("sm100", "sm_100", "sm_100a", "sm100a", "b200", "b300", "gb300"),
        kernel_backend_dir="worker/zstep_worker/kernels_sm100",
        profiler_tools=(
            "torch.profiler (Kineto CPU+CUDA Chrome trace)",
            "ptxas --verbose",
            "ncu",
        ),
        alignment_sweet_spots=(
            "Use tcgen05 asynchronous TMEM double-buffered accumulators + 2-CTA cluster MMA.",
            "Pair CUDA Graphs with hardware PDL (`programmaticStreamSerializationAllowed`) on single stream.",
        ),
        kernel_writing_guidelines=(
            "Prefer FlashAttention-4 / CuTe DSL / FlashInfer library kernels for compute-bound large-M steps.",
            "Reserve persistent sub-graph megakernels for low-batch latency-bound decode and multi-step draft chains.",
        ),
        known_pitfalls=(
            "Avoid synthesizing full-model multi-GPU TP4/TP8 megakernels from scratch (cross-GPU sync deadlocks consume >75% budget).",
        ),
        extra_guard_rules=(
            "pdl_gdc_wait",
            "decode_graph_sampling_orthogonality",
        ),
        phase_kernel_patterns={
            "collectives": ("nvls", "nccl", "allreduce", "multimem"),
            "moe_gemm": ("tcgen05", "cutlass", "cute", "flashinfer_mm"),
            "mla_swa_attn": ("flash_fwd", "fa4", "flashinfer", "mla"),
        },
    ),
    "nvidia_sm90": HardwareSkillPack(
        pack_id="nvidia_sm90",
        display_name="NVIDIA Hopper SM90 (H100 / H200)",
        vendor="nvidia",
        arch_aliases=("sm90", "sm_90", "sm_90a", "sm90a", "h100", "h200"),
        kernel_backend_dir="worker/zstep_worker/kernels_sm90",
        profiler_tools=("torch.profiler (Kineto)", "ptxas --verbose", "ncu"),
        alignment_sweet_spots=(
            "Use async WGMMA + TMA descriptor pipelining with ping-pong warpgroup schedules.",
            "Respect 240-reg `setmaxnreg` cap across producer/consumer warpgroups.",
        ),
        kernel_writing_guidelines=(
            "Keep TMA multicast and NVSwitch collectives aligned to 128B boundaries.",
            "Eliminate host `.item()`/`.cpu()` syncs inside CUDAGraph-captured decode loops.",
        ),
        known_pitfalls=(
            "Warpgroup register starvation triggers silent local-memory spills; always check ptxas lmem=0.",
        ),
        extra_guard_rules=("decode_graph_sampling_orthogonality",),
        phase_kernel_patterns={
            "collectives": ("nccl", "nvls", "allreduce"),
            "moe_gemm": ("wgmma", "cutlass", "grouped_gemm"),
            "mla_swa_attn": ("flash_fwd", "fa3", "mla"),
        },
    ),
    "thead_ppu_zw810e": HardwareSkillPack(
        pack_id="thead_ppu_zw810e",
        display_name="T-Head PPU-ZW810E (SAIL SDK / HGGC)",
        vendor="thead",
        arch_aliases=("ppu_zw810e", "sail", "zw810e", "ppu001", "ppu"),
        kernel_backend_dir="worker/zstep_worker/kernels_sail",
        profiler_tools=(
            "sail_observer (operator share & regime profiler)",
            "hggc compiler diagnostics",
            "zstep bench-tiers + parity audit",
        ),
        alignment_sweet_spots=(
            "Ozaki BF16 split MMA for high-accuracy linear/attention ops.",
            "Exact split tiling for non-power-of-2 `inter_local` (e.g. 64+16 for `inter_local=80`), wide-tile Down (`BN=256`), wide Combine (`BC=512`).",
            "11-bit + 11-bit + conditional 10-bit early-exit radix `topk512` (avoids 4-pass HBM radix scan).",
            "Sequence-Parallel Hyper-Connection (`reduce_scatter_bf16 -> local 1/TP HC -> all_gather_bf16`).",
        ),
        kernel_writing_guidelines=(
            "Fuse QKV epilogue (`fused_epilogue_exact`) and SWA top-k fill cleanly without breaking HGGC Triton pipelining.",
            "Keep decode PPU Graphs strictly orthogonal to stochastic sampling (`STEP_FLAG_SAMPLING` / `STEP_FLAG_LOGIT_MASK`) using static `local_logits_buf`.",
            "Extend `longctx_graphs` buckets (`c<=64` @ `<=10K`, `c<=32` @ `<=32K`) while guarding HBM headroom.",
        ),
        known_pitfalls=(
            "Branching inside Triton split-K attention breaks HGGC pipelining (0.55x-0.66x regression).",
            "Uncoalesced global FP32 `tl.atomic_add` in MoE Down regresses 4.3x.",
            "`tl.dot(..., allow_tf32=False)` on FP32 falls back to scalar emulation (2.9x regression).",
            "Synthetic sparse indexer masks mispredict 64K/128K dense tile unions (-3.4% TTFT regression).",
        ),
        extra_guard_rules=(
            "decode_graph_sampling_orthogonality",
            "hggc_triton_pipelining",
            "triton_zero_recompilations",
        ),
        phase_kernel_patterns={
            "collectives": ("icnlink", "hccl", "sail_ar", "reduce_scatter", "all_gather"),
            "moe_gemm": ("ozaki", "warp_shfl_fp4", "sail_moe", "grouped_gemm"),
            "mla_swa_attn": ("qsa", "indexer_paged_score", "radix_topk", "sparse_attn_tp8"),
            "epilogue_norm": ("fused_epilogue_exact", "vec_1pass_mhc", "gdn_conv1d"),
        },
        phase_roots_override={
            "collectives": ("worker/zstep_worker/kernels_sail/comm.py", "worker/zstep_worker/kernels_sail"),
            "moe_gemm": ("worker/zstep_worker/kernels_sail/moe.py", "worker/zstep_worker/kernels_sail"),
        },
    ),
    "amd_rocm": HardwareSkillPack(
        pack_id="amd_rocm",
        display_name="AMD Instinct CDNA3/CDNA4 ROCm (MI300X / MI350X)",
        vendor="amd",
        arch_aliases=("rocm", "gfx950", "gfx942", "mi350x", "mi300x", "mi300a", "hip"),
        kernel_backend_dir="worker/zstep_worker/kernels_rocm",
        profiler_tools=(
            "rocprofv3 (HIP kernel & RCCL trace)",
            "torch.profiler (Kineto ROCm Chrome trace)",
        ),
        alignment_sweet_spots=(
            "Align GEMM/MoE tiles to MFMA wave64 shapes (16x16x16 / 32x32x8) with LDS 32-bank conflict-free swizzle.",
            "Combine `torch.compile(mode='max-autotune-no-cudagraphs')` inside a manually captured HIP Graph.",
        ),
        kernel_writing_guidelines=(
            "Use AITER CK flash attention / fused_moe or bespoke HIP/Triton sub-graph fusion for batch-1 decode.",
            "Avoid host syncs that break HIP Graph capture.",
        ),
        known_pitfalls=(
            "Excessive VGPR usage drops wave occupancy sharply on CDNA; audit register pressure per wave64.",
        ),
        extra_guard_rules=("decode_graph_sampling_orthogonality",),
        phase_kernel_patterns={
            "collectives": ("rccl", "xgmi", "allreduce", "allgather"),
            "moe_gemm": ("hipblaslt", "ck_tile", "aiter", "fused_moe", "mfma"),
            "mla_swa_attn": ("ck_flash", "aiter_attn", "sdpa", "mla"),
        },
    ),
    "apple_metal": HardwareSkillPack(
        pack_id="apple_metal",
        display_name="Apple Silicon Metal / MLX (M4 Max Unified Memory)",
        vendor="apple",
        arch_aliases=("metal", "mlx", "apple_m4", "m4_max", "apple_silicon"),
        kernel_backend_dir="worker/zstep_worker/kernels_metal",
        profiler_tools=(
            "MLX metal profiler / GPU capture",
            "Instruments Metal System Trace",
        ),
        alignment_sweet_spots=(
            "Align SIMDgroup matrix tiles to 8x8 across 32-thread simdgroups; stay within 32 KiB threadgroup memory.",
            "Fuse residual blocks / conv-LSTM stages into single Metal dispatches to eliminate command-buffer boundaries.",
        ),
        kernel_writing_guidelines=(
            "Leverage unified memory zero-copy and fuse elementwise + reduction epilogues into single Metal compute encoders.",
            "Batch small sequential windows (e.g. audio diarization / small draft steps) to saturate GPU cores.",
        ),
        known_pitfalls=(
            "Threadgroup memory >32 KiB fails pipeline state creation; verify exact bit/tolerance parity against PyTorch FP32 reference.",
        ),
        extra_guard_rules=(),
        phase_kernel_patterns={
            "collectives": ("jaccl", "ring_allreduce"),
            "moe_gemm": ("mlx_gemm", "steel_gemm", "simdgroup_mm", "winograd"),
            "mla_swa_attn": ("steel_attention", "sdpa_vector", "mlx_attn"),
            "epilogue_norm": ("rms_norm", "rope", "silu", "metal_epilogue"),
        },
    ),
    "ascend_910c": HardwareSkillPack(
        pack_id="ascend_910c",
        display_name="Huawei Ascend 910C (16-Die HCCS/SIO + CANN / AscendC)",
        vendor="huawei",
        arch_aliases=("ascend_910c", "910c", "ascend910c", "npu_910c", "huawei_ascend_910c", "cann"),
        kernel_backend_dir="worker/zstep_worker/kernels_ascend",
        profiler_tools=(
            "msprof (CANN AscendC & HCCL timeline)",
            "torch_npu.profiler",
            "npu-smi topo / hccn_tool (16-die HCCS/SIO topology probe)",
        ),
        alignment_sweet_spots=(
            "16-die dual-die package hierarchy: separate intra-package die-to-die SIO links from inter-package HCCS rings before tuning TP16/EPxTP collectives.",
            "Align Cube GEMM/MoE tiles to 16x16 FRACTAL_NZ and Unified Buffer (UB) 32-byte boundaries.",
            "Keep ACL Graph capture active across decode buckets with zero host syncs.",
        ),
        kernel_writing_guidelines=(
            "Record 16-die topology/collective bandwidth, real-weight greedy parity, and online mixed-load latency separately.",
            "Never substitute SM120 or PPU-ZW810E benchmark numbers when 910C hardware evidence is absent.",
        ),
        known_pitfalls=(
            "Ignoring dual-die SIO vs HCCS asymmetry causes severe TP16 AllReduce stragglers.",
            "Unaligned UB DMA slices trigger silent scalar fallback in AscendC vector pipelines.",
        ),
        extra_guard_rules=(
            "decode_graph_sampling_orthogonality",
            "explicit_capability_gap_gate",
        ),
        explicit_capability_gaps=(
            "16-die HCCS/SIO topology & collective bandwidth baseline not yet recorded on live 910C hardware.",
            "Real-weight single/batched/chunked greedy parity not yet verified on live 910C hardware.",
            "Online mixed-load latency & stall evidence not yet captured on live 910C hardware (never substitute other accelerators).",
        ),
        phase_kernel_patterns={
            "collectives": ("hccl", "hccs", "sio", "allreduce", "allgather", "reduce_scatter"),
            "moe_gemm": ("ascendc_moe", "grouped_matmul", "cube_gemm", "gmm", "npu_grouped"),
            "mla_swa_attn": ("flash_attention_score", "mla_npu", "paged_attn", "npu_topk"),
            "epilogue_norm": ("npu_rms_norm", "npu_swiglu", "npu_rotary", "npu_quant"),
        },
    ),
}


def load_project_skill_packs(project_root: Path | None) -> dict[str, HardwareSkillPack]:
    """Load optional drop-in Hardware Skill Packs from `<project_root>/hardware_packs/*/pack.json`."""
    loaded: dict[str, HardwareSkillPack] = {}
    if project_root is None:
        return loaded
    packs_dir = project_root / "hardware_packs"
    if not packs_dir.is_dir():
        return loaded
    for pack_json in sorted(packs_dir.glob("*/pack.json")):
        if not pack_json.is_file():
            continue
        try:
            raw = json.loads(pack_json.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            skills_md = pack_json.parent / "skills.md"
            if skills_md.is_file() and not raw.get("markdown_addendum"):
                raw["markdown_addendum"] = skills_md.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
            raw["source"] = f"dropin:{pack_json.parent.name}"
            pack = HardwareSkillPack.model_validate(raw)
            loaded[pack.pack_id] = pack
        except (OSError, ValueError):
            continue
    return loaded


def list_skill_packs(*, project_root: Path | None = None) -> list[HardwareSkillPack]:
    """Return all built-in + drop-in Hardware Skill Packs (drop-ins override matching pack_id)."""
    merged = dict(BUILTIN_SKILL_PACKS)
    merged.update(load_project_skill_packs(project_root))
    return [merged[k] for k in sorted(merged)]


def resolve_skill_pack(
    arch_or_name: str,
    *,
    project_root: Path | None = None,
) -> HardwareSkillPack | None:
    """Resolve a `HardwareSkillPack` by pack_id, vendor arch tag, or alias."""
    raw = arch_or_name.strip().lower()
    if not raw:
        return None
    packs = list_skill_packs(project_root=project_root)
    alias_map: dict[str, HardwareSkillPack] = {}
    for pack in packs:
        alias_map[pack.pack_id.lower()] = pack
        for alias in pack.arch_aliases:
            alias_map[alias.strip().lower()] = pack

    if raw in alias_map:
        return alias_map[raw]
    compact = raw.replace("-", "_").replace(" ", "_")
    if compact in alias_map:
        return alias_map[compact]
    stripped = compact.rstrip("af")
    if stripped in alias_map:
        return alias_map[stripped]
    # Substring fallback for composite profile IDs like `sm120-8x6000d-tp8` or `ppu-8xzw810e-tp8`
    for alias, pack in sorted(alias_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        if len(alias) >= 4 and alias in compact:
            return pack
    return None


def format_skill_pack_prompt(pack: HardwareSkillPack) -> str:
    """Render a deterministic, APC-cache-friendly prompt digest for a `HardwareSkillPack`."""
    lines: list[str] = [
        f"[Hardware Skill Pack: {pack.pack_id} — {pack.display_name} (source={pack.source})]"
    ]
    if pack.profiler_tools:
        lines.append("  - Profiler & Audit Tools: " + "; ".join(pack.profiler_tools))
    if pack.alignment_sweet_spots:
        lines.append("  - Hardware Alignment Sweet Spots:")
        for item in pack.alignment_sweet_spots:
            lines.append(f"    * {item}")
    if pack.kernel_writing_guidelines:
        lines.append("  - Kernel & Execution Guidelines:")
        for item in pack.kernel_writing_guidelines:
            lines.append(f"    * {item}")
    if pack.known_pitfalls:
        lines.append("  - Known Backend Pitfalls (DO NOT REPEAT):")
        for item in pack.known_pitfalls:
            lines.append(f"    * {item}")
    if pack.extra_guard_rules:
        lines.append("  - Active Backend Guards: " + ", ".join(pack.extra_guard_rules))
    if pack.explicit_capability_gaps:
        lines.append("  - Explicit Capability Gaps (DO NOT FABRICATE OR SUBSTITUTE):")
        for gap in pack.explicit_capability_gaps:
            lines.append(f"    * GAP: {gap}")
    if pack.markdown_addendum:
        lines.append("  - Drop-In Skill Notes:\n" + pack.markdown_addendum[:2000])
    return "\n".join(lines)

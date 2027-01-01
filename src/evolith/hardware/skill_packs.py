"""Pluggable Multi-Hardware Skill Pack Architecture (P2).

Decouples Evolith's core optimization loop from backend-specific profiling tools,
alignment sweet spots, kernel-writing guides, Kineto/profiler operator patterns,
and static guard selections — matching VibeSys's `core + vibesys-kernels-<hw>`
plugin model while remaining 100% deterministic for Automatic Prefix Caching (APC).

Adding a new accelerator backend (e.g. ROCm, Metal, Ascend, Trainium) requires
only registering a `HardwareSkillPack` or dropping a declarative directory under
`<project_root>/hardware_packs/<pack_id>/pack.json` (plus optional `skills.md`),
with zero edits to `XEngineRSILoop`.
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
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120"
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
        kernel_backend_dir="worker/xengine_worker/kernels_sm120",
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
            "Missing `gdc_wait` under PDL causes silent stale global-memory reads; never read `.global` buffers in a PDL prerequisite after `launch_dependents` (reads dependent's pre-wait writes 100% of the time, Lachesis T888/L042), and never rely on completion-started PDL dependents for in-flight `red.add` visibility before `griddepcontrol.wait` (T893).",
            "Oversized 4-slot IPC rings breach the 100-150 MiB Engram warmup HBM ceiling.",
            "SM120 SASS predicate-guard latency floor is S13 (S12 faults or corrupts silently); atomics return via write barrier; never blindly strip/re-schedule `ptxas` control codes on complex production cubins without full silicon parity verification.",
            "Fence price law (Lachesis costs.md): `.cluster`/`.gpu` acquire fences emit `CCTL.IVALL` (L1 flush, 2.6x-4.0x slowdown on L1-resident tables); prefer `fence.acquire.cta` (scoreboard NOP) or `fence.sc.cta` (+6-8 cycles when bulk store reads are pending, T618), and elect single-lane TMA stores via `elect.sync` rather than `%laneid == 0` (T1385).",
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
        kernel_backend_dir="worker/xengine_worker/kernels_sm100",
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
            "Blackwell `tcgen05` / TMA ordering law (Lachesis): emit zero-cost `tcgen05.fence::after_thread_sync` after waits before `tcgen05.{mma,ld}` and `tcgen05.fence::before_thread_sync` (NOP, <=0.29%) after `tcgen05.{wait::ld,wait::st,alloc}` before `mbarrier.arrive`/`bar.*`; guard TMA tensor stores with `elect.sync` (never `%laneid == 0`, T1385), insert `fence.proxy.async.shared::cta` after `cp.async.bulk.wait_group.read` (E-px-read), hoist mbarrier re-acquire waits outside `elect.sync` (0.07% vs 5.38% cost), and keep single total-byte `expect_tx` per mbarrier phase (piecewise `complete-tx` T1318).",
            "Under CUDA PDL, never execute `.global` loads after `griddepcontrol.launch_dependents` in prerequisite kernels (T888/L042), and avoid `.cluster`/`.gpu` acquire fences (`CCTL.IVALL` L1 flush) when `.cta` scope suffices.",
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
        kernel_backend_dir="worker/xengine_worker/kernels_sm90",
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
        kernel_backend_dir="worker/xengine_worker/kernels_sail",
        profiler_tools=(
            "sail_observer (operator share & regime profiler)",
            "hggc compiler diagnostics",
            "xengine bench-tiers + parity audit",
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
            "collectives": ("worker/xengine_worker/kernels_sail/ppu_collectives.py", "worker/xengine_worker/kernels_sail"),
            "moe_gemm": (
                "worker/xengine_worker/kernels_sail/dsv41_sail_ops.py",
                "worker/xengine_worker/kernels_sail/dsv41_sail_ops",
                "worker/xengine_worker/kernels_sail",
            ),
        },
    ),
    "amd_rocm": HardwareSkillPack(
        pack_id="amd_rocm",
        display_name="AMD Instinct CDNA3/CDNA4 ROCm (MI300X / MI350X)",
        vendor="amd",
        arch_aliases=("rocm", "gfx950", "gfx942", "mi350x", "mi300x", "mi300a", "hip"),
        kernel_backend_dir="worker/xengine_worker/kernels_rocm",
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
    "hygon_bw1000": HardwareSkillPack(
        pack_id="hygon_bw1000",
        display_name="Hygon DCU BW1000_H (C-3000 HCU, gfx936, 8x HSW, DTK 26.10)",
        vendor="hygon",
        arch_aliases=(
            "hygon_dcu_bw1000",
            "hygon_bw1000",
            "hygon_dcu",
            "hygon",
            "bw1000",
            "bw1000_h",
            "dcu",
            "gfx936",
            "c3000",
        ),
        kernel_backend_dir="worker/xengine_worker/kernels_dcu",
        profiler_tools=(
            "rocprofiler / hipprofiler / roctracer (HIP kernel & RCCL/HSW trace)",
            "hy-smi --showtopo --showmeminfo vram (8-card HSW & HBM telemetry)",
            "XENGINE_DCU_OBSERVE_PATH (per-bucket decode/verify/prefill timing)",
        ),
        alignment_sweet_spots=(
            "80 CUs, Wave64, 64 KB LDS, 8 MB L2, 64 GiB HBM (4096-bit @ 1800 MHz, 1106-1169 GB/s measured streaming BW).",
            "Decode skinny GEMV (M <= 8, K % 8 == 0): custom Wave64 uint4 skinny GEMV beats hipblasLt 150.3 us floor by 1.30x-3.35x (44.9 us / 1168.6 GB/s at M=1, 5120x5120).",
            "FP8/MXFP4 decode weights: 1 KB LDS 256-entry FP8-E4M3FN LUT reaches 27.0 us (1939.2 GB/s eff BF16 BW, 5.56x vs hipblasLt); MXFP4-E2M1 block-32 LUT reaches 42.0 us (1249.9 GB/s eff, 3.58x).",
            "8-card full-mesh HSW interconnect (1-hop cross-NUMA, 175.5 GB/s uni / 328.9 GB/s bi): piecewise HSW P2P AllReduce uses 1-shot <= 64 KiB (22.8 us vs 86.7 us RCCL, 3.81x) and 2-shot 64 KiB..8 MiB (35.3-172.5 us vs 69.1-208.1 us RCCL).",
            "Prefill / M > 8: BF16 Matrix Core (301.6 TFLOPS in hipblasLt) outperforms FP16 (112.8 TFLOPS) and INT8 (51.2 TFLOPS); bulk-dequantize FP8/MXFP4 to BF16 before hipblasLt.",
        ),
        kernel_writing_guidelines=(
            "Compile HIP C++ kernels with `--offload-arch=gfx936` and include `<hip/hip_bfloat16.h>` for `hip_bfloat16` (`<hip/hip_bf16.h>` only declares `__hip_bfloat16`).",
            "Allocate cross-HCU P2P staging and barrier flag buffers with `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` so HSW atomic acquire/release works inside `hipGraph` capture.",
            "Keep `Fused HSW AllReduce + Residual + RMSNorm` gated to `M >= 8` (at M <= 4, launching 1 block/row under-utilizes 80 CUs vs 16-block 1-shot + separate RMSNorm).",
            "Capture HIP Graphs over decode/verify buckets (1.65 us/kernel vs 2.49 us/kernel eager) while keeping sampling/logit-mask flags strictly post-replay.",
        ),
        known_pitfalls=(
            "`hipblasLt` on `gfx936` returns `HIPBLAS_STATUS_NOT_SUPPORTED` for `HIP_R_8F_E4M3` and `HIP_R_8F_E4M3_FNUZ`; never dispatch native FP8 hipblasLt on BW1000_H.",
            "Branchy per-element bit-decoding of FP8 weights in Wave64 VALU stalls HBM throughput (48.9 us vs 27.0 us with a 1 KB LDS 256-entry LUT).",
            "`directManagedMemAccessFromHost` is 0 on BW1000_H; use explicit `hipHostMallocMapped` or fine-grained HSW P2P buffers instead of HMM managed memory.",
        ),
        extra_guard_rules=(
            "decode_graph_sampling_orthogonality",
            "DG-BW1000-NO-NATIVE-FP8-HIPBLASLT-01",
            "DG-BW1000-HIP-BFLOAT16-HEADER-01",
            "DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01",
            "DG-BW1000-HIPBLAS-BATCHED-VS-STRIDED-01",
        ),
        explicit_capability_gaps=(
            "BW1000_H (`gfx936`) does not support native FP8 Matrix Core GEMM in `hipblasLt` (unlike BW1100); FP8/MXFP4 checkpoints require on-the-fly LDS-LUT dequantization to BF16/FP32.",
            "`directManagedMemAccessFromHost == 0` on BW1000_H (rock-6.4.x / DTK 26.10); host-to-device unified managed memory is unsupported.",
        ),
        phase_kernel_patterns={
            "collectives": ("hsw_allreduce", "hsw_1shot", "hsw_2shot", "rccl", "dushmem"),
            "moe_gemm": ("dcu_skinny_gemv", "hipblaslt", "rocblas", "tilelang", "mmac"),
            "mla_swa_attn": ("dcu_paged_mla", "dcu_paged_gqa", "dcu_gdn", "sdpa"),
            "epilogue_norm": ("dcu_rmsnorm", "dcu_swiglu", "dcu_rope_neox"),
        },
    ),
    "apple_metal": HardwareSkillPack(
        pack_id="apple_metal",
        display_name="Apple Silicon Metal / MLX (M4 Max Unified Memory)",
        vendor="apple",
        arch_aliases=("metal", "mlx", "apple_m4", "m4_max", "apple_silicon"),
        kernel_backend_dir="worker/xengine_worker/kernels_metal",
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
        display_name="Huawei Ascend 910C / Atlas A3 (16-Die HCCS/SIO + CANN 9.3 / AscendC)",
        vendor="huawei",
        arch_aliases=(
            "ascend_910c",
            "910c",
            "ascend910c",
            "npu_910c",
            "huawei_ascend_910c",
            "cann",
            "ascend910_93",
            "ascend910_9362",
            "ascend910_9392",
            "atlas_a3",
        ),
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        profiler_tools=(
            "msprof / torch_npu.profiler (Level1 + PipeUtilization kernel_details.csv)",
            "XENGINE_ASCEND_OBSERVE_PATH (zero-overhead per-bucket verify/prefill/spec telemetry)",
            "npu-smi info / npu-smi topo / hccn_tool (16-die HCCS/SIO topology & HBM probe)",
        ),
        alignment_sweet_spots=(
            "16-die dual-die package hierarchy (card=die//2, chip=die%2): separate intra-package SIO from inter-package HCCS rings; default DP=2/TP=8/EP=16 for low-latency decode (`b1`/`l4k`) and DP=4/TP=4/EP=16 for high-concurrency throughput (`c32`/`c64`).",
            "Parameterize by AIV core count: 40-AIV `Ascend910_9362` favors W8A8 `wq_b/wo_a` and `BMM <= 20` (`aux_aiv <= 32`), whereas 48-AIV `Ascend910_9392` (192 MB L2) favors BF16 FRACTAL_NZ `wq_b/wo_a`, `BMM <= 80`, and `aux_aiv <= 40`.",
            "Align Cube GEMM/MoE weights to 16x16 FRACTAL_NZ and Unified Buffer (UB, 192 KiB) DMA transfers to 32-byte boundaries (`DataCopyPad` for scalar/unaligned tail reads).",
            "Short-circuit 15/16 (93.75%) out-of-shard Engram hashes before HBM reads and execute block-32 QuaRot inverse rotations on AIC Cube (`torch.mm`, ~7.4 us) rather than 32-iteration AIV loops.",
            "Use A3 `GLOBAL_SLICE` CPU/IRQ/NUMA binding (`>= 5` CPUs/NPU) with `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` and `TASK_QUEUE_ENABLE=1` for low-CV cold-container AB/BA measurements.",
        ),
        kernel_writing_guidelines=(
            "Fuse fragmented PyTorch/aclnn index/gather/cast chains into single `__aicore__` Ascend C kernels (always run a clean rebuild of `csrc/build` and `libxengine_ascend_ops.so` to avoid stale `merge_aic_obj_text` objects).",
            "Keep `_aux_stream` AIV concurrency strictly bounded (`<= aiv_cores - 8`) and verify `NPUGraph + MIX-24 (N=4608)` zero-deadlock stress tests on both 40-AIV and 48-AIV profiles.",
            "Keep full 40-layer + DSpark `NPUGraph` buckets (`decode`/`verify`/`prefill`/`mixed`) free of host `.item()`/`.cpu()` syncs and register all new env knobs in `AscendRuntimeConfig` (`XEngine-AST-08`).",
            "Never substitute SM120 or PPU-ZW810E benchmark numbers when 910C hardware evidence is absent.",
        ),
        known_pitfalls=(
            "Ascend910_93 compiler miscompiles `uint64_t` `CeilDiv` to 0 stride; use `int32_t`/`uint32_t` for work-item partitioning.",
            "CANN 9.3 `arch22` `aclnnMegaMoe` silently zeroes fused shared-expert outputs and faults (`0x800000`) on `DP=4` single-request `>512` tokens when idle DP groups pass all-zero `x_active_mask`.",
            "Combining `ACL_HOST_REG_PINNED` with `ACL_HOST_REG_MAPPED` fails on new HDK; use `ACL_HOST_REG_MAPPED` alone.",
            "Passing raw signed `sorted_indices` without `torch.abs()` to `npu_moe_token_unpermute` corrupts A2/A3 outputs.",
            "A3 Cube quantized lightning-indexer optimized `Mmad` over-accumulates; fallback to plain `Mmad` and avoid Triton-Ascend `D > 256` (`BD >= 512`) UB MLIR overflow.",
            "C2 compressor `compressor.wgate.weight` on real DeepSeek-V4.1-Flash is `[512, 5120]`; padding `(0, 15)` turns `1024 -> 1039` and truncating `c_sc[:, 512:513]` silently drops 511 gate channels.",
        ),
        extra_guard_rules=(
            "decode_graph_sampling_orthogonality",
            "explicit_capability_gap_gate",
            "DG-ASCEND910C-UINT64-CEILDIV-01",
            "DG-ASCEND910C-MEGAMOE-SHARED-01",
            "DG-ASCEND910C-UVA-HOST-REG-01",
            "DG-ASCEND910C-UNPERMUTE-ABS-01",
            "DG-ASCEND910C-AUX-AIV-CAP-01",
        ),
        explicit_capability_gaps=(
            "16-die CANN 9.3 `aclnnMegaMoe` faults with `0x800000` on `DP=4` single-request long-context (`>512` tokens) when idle DP groups pass all-zero `x_active_mask` (upstream CANN defect; use `DP=2` or a non-MegaMoE fallback).",
            "CANN 9.3 `arch22` `aclnnMegaMoe` shared-expert fusion silently zeroes shared-expert outputs; keep shared experts executed separately on `_aux_stream`.",
            "Native FP8/MXFP8 tensor-core pipelines (Ascend 950 / A5 `arch35`) are unavailable on 16-die Ascend 910C (`arch22`, 192 KiB UB); stay on W4A8/W8A8 INT8 + BF16 FRACTAL_NZ.",
            "Standalone `torch.npu.super_kernel_scope` inside `NPUGraph` without `npugraph_ex` + `StaticKernel` yields negligible gain (`<0.5%`), and `StaticKernel` blacklists `QuantBatchMatmulV3`, `TopKV2`, and `GenericBlockSparseAttention` on 910C.",
        ),
        phase_kernel_patterns={
            "collectives": (
                "hccl",
                "hccs",
                "sio",
                "allreduce",
                "allgather",
                "reduce_scatter",
                "dsv41_hccs_p2p",
                "p2p_reducescatter",
                "p2p_allgather",
            ),
            "moe_gemm": (
                "megamoe",
                "aclnnmegamoe",
                "ascendc_moe",
                "grouped_matmul",
                "quantmatmul",
                "quantbatchmatmul",
                "matmulweightnz",
                "matmulcommon",
                "cube_gemm",
                "gmm",
                "npu_grouped",
                "dsv41_router_topk",
                "dsv41_swiglu_quant",
            ),
            "mla_swa_attn": (
                "flash_attention_score",
                "sparse_flash_attention",
                "mla_npu",
                "paged_attn",
                "npu_topk",
                "dsv41_swa_mla_kv_gather",
                "dsv41_attn_sink_softmax",
                "dsv41_comp_cr2",
                "batchmatmul",
                "dsv41_qkv_norm_rope",
            ),
            "epilogue_norm": (
                "npu_rms_norm",
                "npu_swiglu",
                "npu_rotary",
                "npu_quant",
                "dsv41_mhc_",
                "dsv41_rope_inplace",
                "dsv41_engram_",
                "dsv41_tp_top",
                "dsv41_bf16_top",
                "gatherv3",
                "indexcheck",
                "indexput",
            ),
        },
        phase_roots_override={
            "collectives": (
                "worker/xengine_worker/kernels_ascend/hccl_collectives.py",
                "worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp",
            ),
            "moe_gemm": (
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops",
                "worker/xengine_worker/kernels_ascend/csrc/dsv41_cube_kernels.cpp",
                "worker/xengine_worker/kernels_ascend/csrc/dsv41_mix_kernels.cpp",
            ),
            "mla_swa_attn": (
                "worker/xengine_worker/models/deepseek_v41_ascend.py",
                "worker/xengine_worker/models/_deepseek_v41_ascend",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops",
            ),
            "epilogue_norm": (
                "worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp",
                "worker/xengine_worker/kernels_ascend/csrc/torch_bridge.cpp",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops",
                "worker/xengine_worker/env_config.py",
            ),
        },
    ),
    "huawei_ascend_950pr": HardwareSkillPack(
        pack_id="huawei_ascend_950pr",
        display_name="Huawei Ascend 950PR (Atlas A5 / arch35, 28 AIC / 56 AIV, 84 GiB HBM)",
        vendor="huawei",
        arch_aliases=(
            "ascend_950pr",
            "950pr",
            "ascend950pr",
            "ascend950pr_957c",
            "ascend950",
            "npu_950",
            "huawei_ascend_950pr",
            "atlas_a5",
        ),
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        profiler_tools=(
            "msprof / torch_npu.profiler (Level1 + PipeUtilization kernel_details.csv)",
            "XENGINE_ASCEND_OBSERVE_PATH (zero-overhead per-bucket verify/prefill/spec telemetry)",
            "npu-smi info (single-die 84 GiB HBM per NPU, 28 AIC / 56 AIV)",
        ),
        alignment_sweet_spots=(
            "Single-die package (1 die per NPU, 84 GiB HBM, 28 AIC / 56 AIV, 112 MB L2): prefer TP=2/4 for Qwen4-35B and TP=8 or DP=2xTP=4/EP=8 for DeepSeek-V4.1-Flash.",
            "56 AIV cores exceed the 48-AIV threshold: BF16 FRACTAL_NZ `wq_b/wo_a` is preferred over W8A8 attention (`XENGINE_ASCEND_W8A8_ATTN=auto` resolves to disabled).",
            "Ascend 950 (`arch35`) supports `aclnnMegaMoe` shared-expert fusion (`mega_moe_supports_shared_fusion('Ascend950PR_957c') == True`) and native FP8/MXFP8 pipelines.",
        ),
        kernel_writing_guidelines=(
            "Build AOT Ascend C libraries with host arch awareness (`x86_64-linux` or `aarch64-linux` CANN paths) and `--soc Ascend950PR_957c`.",
            "Keep full-layer `NPUGraph` buckets free of host `.item()`/`.cpu()` syncs and register all new env knobs in `AscendRuntimeConfig` (`XEngine-AST-08`).",
            "Never substitute 910C, SM120, or PPU-ZW810E benchmark numbers when 950PR hardware evidence is absent.",
        ),
        known_pitfalls=(
            "Ascend 950PR hosts do not expose `/dev/devmm_svm`; mount only `/dev/davinci<id>`, `/dev/davinci_manager`, `/dev/hisi_hdc`, and `/usr/local/Ascend/driver`.",
            "Do not assume `aarch64-linux` CANN layout on x86_64 Ascend 950PR servers; resolve `${CMAKE_SYSTEM_PROCESSOR}-linux` or `x86_64-linux`.",
        ),
        extra_guard_rules=(
            "decode_graph_sampling_orthogonality",
            "explicit_capability_gap_gate",
        ),
        phase_kernel_patterns={
            "collectives": ("hccl", "hccs", "allreduce", "allgather", "reduce_scatter"),
            "moe_gemm": ("megamoe", "aclnnmegamoe", "grouped_matmul", "quantmatmul", "cube_gemm"),
            "mla_swa_attn": ("flash_attention_score", "sparse_flash_attention", "mla_npu", "npu_topk"),
            "epilogue_norm": ("npu_rms_norm", "npu_swiglu", "npu_rotary", "npu_quant"),
        },
        phase_roots_override={
            "collectives": ("worker/xengine_worker/kernels_ascend/hccl_collectives.py",),
            "moe_gemm": (
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py",
                "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops",
            ),
            "mla_swa_attn": (
                "worker/xengine_worker/models/deepseek_v41_ascend.py",
                "worker/xengine_worker/models/_deepseek_v41_ascend",
            ),
            "epilogue_norm": (
                "worker/xengine_worker/kernels_ascend/qwen4_ascend_ops.py",
                "worker/xengine_worker/kernels_ascend/qwen4_ascend_ops",
            ),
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

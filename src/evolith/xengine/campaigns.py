from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from evolith.models import EvolutionPlane
from evolith.xengine.task import XEngineRSITask


@dataclass(frozen=True)
class WorkloadBottleneckObservation:
    """Measured workload cost signal used to rank supported campaigns."""

    bottleneck_key: str
    measured_cost_share: float
    evidence: str = ""


@dataclass(frozen=True)
class ArchivedNicheOutcome:
    """Aggregated historical archive outcomes & GPU-hour economics for a campaign niche."""

    niche_key: str
    attempts: int
    accepted: int
    rejected: int
    best_gain: float
    mean_gain: float
    near_misses: int = 0
    empirical_trials: int = 0
    total_gpu_hours: float = 0.0
    mean_gpu_hours: float = 0.0


@dataclass(frozen=True)
class CampaignSpec:
    campaign_id: str
    aliases: tuple[str, ...]
    priority_rank: str
    title: str
    plane: EvolutionPlane
    expected_gain: str
    primary_niche_key: str
    allowed_roots: tuple[str, ...]
    complexity_free_lines: int
    max_changed_lines: int
    blueprint: str
    extra_pinned_files: tuple[str, ...] = ()
    target_bottlenecks: tuple[str, ...] = ()
    model_type: str | None = None
    parity_reference_json: str | None = None


@dataclass(frozen=True)
class CampaignSelectionDecision:
    selected: CampaignSpec | None
    rationale: str
    ranked_candidates: tuple[dict[str, object], ...] = ()
    capability_gap: dict[str, object] | None = None


CAMPAIGNS: tuple[CampaignSpec, ...] = (
    CampaignSpec(
        campaign_id="t1-1-device-decode",
        aliases=("t1-1", "device-decode"),
        priority_rank="T1-1",
        title="Device-Resident Decode + GPU Engram Lookback Window",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="+5% ~ +12% TPOT & c1-c32 throughput",
        primary_niche_key="(plane=l2_scheduler,focus=dsv41_device_token_overlap)",
        allowed_roots=(
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        ),
        complexity_free_lines=180,
        max_changed_lines=320,
        blueprint=(
            "[Active Campaign T1-1 Blueprint — Device-Resident Decode + GPU Engram Window]\n"
            "  - Reference Blueprint: `worker/xengine_worker/models/qwen35_moe.py` & `deepseek_v41_sm120.py` "
            "(`launch`/`finish` split, `parity = header.step_id & 1` double-buffered host staging & "
            "CUDA events, `STEP_FLAG_DEVICE_TOKENS`, already wired in pinned `crates/xe-server/src/lib.rs`).\n"
            "  - Optimization Focus at `2bea5a1`: eliminate any remaining host-staging overhead, redundant "
            "event waits, or lookback/token scatter bottlenecks inside `DeepSeekV41StepRunner` (`deepseek_v41_sm120.py`) "
            "and `shm_allreduce.py` while strictly preserving:\n"
            "    1. CRITICAL TP8 Agreement (`shm_allreduce.py`): all 8 ranks must merge `slot_pairs` into "
            "`out_top2_tokens` identically on `STEP_FLAG_DEVICE_TOKENS` steps.\n"
            "    2. Per-Slot GPU State (`deepseek_v41_sm120.py`): `last_token_gpu[max_seqs]` and "
            "`slot_lookback_gpu[max_seqs, 3]` (`[t-1, t-2, t-3]`) with `torch.int64` index tensors for "
            "`index_select`/`index_copy_`, re-seeded on non-`STEP_FLAG_DEVICE_TOKENS` steps.\n"
            "    3. Parity Double-Buffering: `parity = header.step_id & 1` for host pinned staging "
            "buffers and `start_events[parity]`/`end_events[parity]` so `launch(step N+1)` never overwrites "
            "buffers still read by `step N`."
        ),
        target_bottlenecks=("device_decode", "host_staging", "engram_lookup"),
    ),
    CampaignSpec(
        campaign_id="t1-2-dispatch-buckets",
        aliases=("t1-2", "dispatch-buckets"),
        priority_rank="T1-2",
        title="SM120 Shape-Bucket Ladder & Hybrid SHM/NCCL/MegaGate Dispatch Table",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="+4% ~ +10% multi-tier geomean throughput",
        primary_niche_key="(plane=l1_kernel,focus=sm120_dispatch_buckets)",
        allowed_roots=(
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/p2p_probe.py",
            "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        ),
        complexity_free_lines=90,
        max_changed_lines=180,
        blueprint=(
            "[Active Campaign T1-2 Blueprint — SM120 Shape-Bucket & Dispatch Threshold Optimization]\n"
            "  - High-Leverage Knobs Backed by Audited Telemetry:\n"
            "    1. Finer Decode CUDAGraph Bucket Ladder in `deepseek_v41_sm120.py`: stock `(1,2,4,8,16,32,64,128)` "
            "pads `num_seqs=17..24` to `32` and `num_seqs=33..48` to `64` (~2x wasted MoE/MLA rows under "
            "`c32`/`c128` mixed retirement). Adding intermediate runner-local buckets (e.g. `24, 48, 96`) "
            "eliminates padding waste without altering SHM wire layout.\n"
            "    2. Hybrid AllReduce Crossover (`XENGINE_SHM_MAX_AR_NUMEL`, `DEFAULT_ONE_SHOT_MAX_VECS`): "
            "telemetry shows `one_shot_max_vecs=4096` only covers `M<=6` at `H=5120`, forcing `M=8..32` "
            "decode into two-shot SHM, and NCCL vs `shm_v5` has a sharp crossover between `T=192` and `T=4096`.\n"
            "    3. Inspect the measured MoE dispatch path in `dsv41_native_ops.py` before choosing thresholds.\n"
            "  - Formal Verification Guard: Evolith's `dispatch_verifier` exhaustively checks bucket "
            "coverage, bounds (`num_seqs <= bucket <= max_bucket`), monotonicity, idempotence, and "
            "128-bit vector alignment (`% 8 == 0`) before GPU execution."
        ),
        target_bottlenecks=("dispatch_buckets", "allreduce_crossover", "decode_padding"),
    ),
    CampaignSpec(
        campaign_id="t1-3-chunked-prefill",
        aliases=("t1-3", "chunked-prefill"),
        priority_rank="T1-3",
        title="Adaptive Rust Chunked-Prefill & Mixed-Step Token Budget",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="+5% ~ +15% c32-c128 throughput within 5% P99 ITL cap",
        primary_niche_key="(plane=l2_scheduler,focus=adaptive_chunked_prefill)",
        allowed_roots=(
            "crates/xe-scheduler/src",
        ),
        complexity_free_lines=120,
        max_changed_lines=240,
        blueprint=(
            "[Active Campaign T1-3 Blueprint — Adaptive Chunked-Prefill & Mixed-Step Budget]\n"
            "  - Target: `crates/xe-scheduler/src/serving.rs` (`max_prefill_chunk=2048`, `max_mixed_step_tokens=3072`).\n"
            "  - Mechanism: dynamically scale piggybacked prefill chunk budget based on active in-flight "
            "decode sequence count and remaining KV headroom so `c16/c32` saturates SM120 tensor cores "
            "while `c128` protects `p99_itl_ms` and `mean_tpot_ms` from prefill head-of-line stalls.\n"
            "  - Preserve all `xe-scheduler` RAII slot/KV reservation & `chunked_schedule` exposure invariants."
        ),
        target_bottlenecks=("chunked_prefill", "prefill_hol", "mixed_step_itl"),
    ),
    CampaignSpec(
        campaign_id="t2-1-step-overlap",
        aliases=("t2-1", "step-overlap"),
        priority_rank="T2-1",
        title="Ping-Pong Host Step Preparation & SHM Staging Overlap",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="+3% ~ +7% step-bubble reduction",
        primary_niche_key="(plane=l2_scheduler,focus=pingpong_host_staging)",
        allowed_roots=(
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/runtime_loop.py",
            "crates/xe-scheduler/src",
        ),
        complexity_free_lines=140,
        max_changed_lines=260,
        blueprint=(
            "[Active Campaign T2-1 Blueprint — Ping-Pong Host Staging & Consolidated Decode I/O]\n"
            "  - Consolidate fragmented host-to-device metadata copies and overlap CPU numpy/table "
            "preparation for step N+1 with GPU execution of step N using strict parity-indexed "
            "double buffers and CUDA Event synchronization (zero single-buffer WAR hazards).\n"
            "  - veriserve Safety Prerequisite: NEVER return cancelled `BlockLease` pages or parity "
            "slots to `FREE` while an overlapped GPU `step N` may still read/write them (`DRAINING` "
            "until `finish(step N)` stop-evidence; `QUARANTINED`/`signal_abort()` on unstopped timeout)."
        ),
        extra_pinned_files=("crates/xe-kv/src/lib.rs", "crates/xe-kv/src/ledger.rs"),
        target_bottlenecks=("host_step_bubble", "host_staging"),
    ),
    CampaignSpec(
        campaign_id="t2-2-sm120-fusion",
        aliases=("t2-2", "sm120-fusion"),
        priority_rank="T2-2",
        title="SM120 Epilogue / Router / Norm+Quant Lightweight Kernel Fusion",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="+2% ~ +5% kernel launch & bandwidth reduction",
        primary_niche_key="(plane=l1_kernel,focus=sm120_lightweight_fusion)",
        allowed_roots=(
            "worker/xengine_worker/kernels_sm120/norm_quant.py",
            "worker/xengine_worker/kernels_sm120/moe_router.py",
            "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        ),
        complexity_free_lines=120,
        max_changed_lines=240,
        blueprint=(
            "[Active Campaign T2-2 Blueprint — SM120 Lightweight Kernel Fusion & Register-Slot Recycling]\n"
            "  - Fuse adjacent lightweight elementwise/reduction/router operations in SM120 helper "
            "kernels without introducing runtime `@triton.autotune` or dynamic `tl.constexpr` shapes "
            "(strict `0 Triton recompilations` and `0 bytes local-memory spill` gates).\n"
            "  - SM120 Register-Wall Priors (`>= 85%` of 65,536 regs/SM on synchronous warp MMA):\n"
            "    1. `subtile_score_slot_recycling`: maintain full-tile online reduction stats, pack half-tile "
            "into narrow MMA operands (FP4/FP8/BF16), and immediately overwrite dead FP32 score registers "
            "with the next tile's GEMM1/QK rather than allocating a second full accumulator buffer.\n"
            "    2. `reverse_traversal_prologue_mask_peel`: traverse tiles high-to-low so causal/tail masks "
            "run only in the prologue, keeping the steady-state loop branch-free with a separate drain.\n"
            "    3. `algebraic_coord_over_identity_tensor`: compute logical `(row, col)` from `(lane, idx)` "
            "bit-shifts instead of keeping CuTe `identity_tensor` registers live across loops."
        ),
        target_bottlenecks=("kernel_fusion", "router_overhead", "norm_quant"),
    ),
    CampaignSpec(
        campaign_id="t2-3-spec-decode-graph",
        aliases=("t2-3", "spec-decode"),
        priority_rank="T2-3",
        title="Segmented Speculative Draft/Verify CUDAGraph & Lease-Safe Rollback",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="1.8x ~ 3.3x single-stream & low-concurrency serving throughput",
        primary_niche_key="(plane=l2_scheduler,focus=spec_decode_verify_graph)",
        allowed_roots=(
            "worker/xengine_worker/spec_decode.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
            "worker/xengine_worker/models/qwen35_moe.py",
            "worker/xengine_worker/models/qwen35_mtp.py",
            "crates/xe-scheduler/src",
        ),
        complexity_free_lines=160,
        max_changed_lines=300,
        blueprint=(
            "[Active Campaign T2-3 Blueprint — Segmented Speculative Draft/Verify CUDAGraph]\n"
            "  - Invariants Distilled from Live 8x RTX 6000D DSpark/MTP Verification:\n"
            "    1. Zero Host Sync & Zero NCCL: never call `.item()`/`.cpu()` or `dist.broadcast` "
            "inside draft/verify loops; capture segmented `verify_graphs` across `spec_verify_width` "
            "and keep `--speculative-method none` (`M=1` graph) 100% unregressed.\n"
            "    2. Recurrent State Rollback (`qwen35_moe.py` / `qwen35_mtp.py`): on partial draft "
            "rejection, rewind 30-layer GDN `(conv_state, ssm_state_vk)` to the step-start snapshot "
            "and guard SHM `compressor_slot_ids` behind `num_recurrent_checkpoints > 0`.\n"
            "    3. Prefix Lease Page Accounting (`serving.rs`): after `promote_completed_prefixes_in_batch`, "
            "enforce `seq.page_ids.len() == prefix_lease.pages() + seq.kv_leases.len()` on cross-page "
            "rejection rewind so online `idle_kv_cache_usage == 0.0` always holds; never reclaim pages "
            "on timeout without GPU step completion evidence."
        ),
        extra_pinned_files=("crates/xe-kv/src/lib.rs", "crates/xe-kv/src/ledger.rs"),
        target_bottlenecks=("spec_decode", "spec_verify_overhead"),
    ),
    CampaignSpec(
        campaign_id="t2-4-agent-adaptive-kv-sched",
        aliases=("t2-4", "agent-adaptive"),
        priority_rank="T2-4",
        title="Branch-Aware Agent Prefix Cache & Online NNLS SLO-Bounded Chunked Prefill",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="+5% ~ +20% multi-branch agent KV reuse & long-context P99 ITL stability",
        primary_niche_key="(plane=l2_scheduler,focus=agent_branch_kv_and_nnls_sched)",
        allowed_roots=(
            "crates/xe-kv/src",
            "crates/xe-scheduler/src",
        ),
        complexity_free_lines=160,
        max_changed_lines=320,
        blueprint=(
            "[Active Campaign T2-4 Blueprint — Branch-Aware Agent Prefix Cache & Online NNLS Step Scheduler]\n"
            "  - Grounded in `EvolvingInfra` (arXiv:2611.12304, Algorithms E.1/E.2 & Section 5.2):\n"
            "    1. Branch-Aware Prefix Cache (`crates/xe-kv/src/prefix_cache.rs`): track `branch_ref_count` "
            "separately from active GPU `pin_count`; maintain `BranchState { version, node_path }` per "
            "`branch_id` so `/compact` context rewrites (`old_path` not a prefix of `new_path`) immediately "
            "decrement `branch_ref_count` on orphaned blocks, and evict `(branch_ref_count > 0, last_access_tick)` "
            "so paused tool-call/sub-agent branches survive eviction ahead of compacted histories.\n"
            "    2. Online NNLS Step-Time Predictor & SLO-Bounded Chunking (`crates/xe-scheduler/src`): fit "
            "the 7-parameter MoE/MLA iteration-time model (`expert_fraction`, quadratic causal `attention_pairs`, "
            "KV load, residual/router terms) via non-negative least squares (`nnls`) with 70/30 chronological "
            "holdout validation, solve the quadratic prefill chunk cap under `cached_tokens`, and clamp "
            "pure-prefill mixed steps to `max_mixed_step_tokens` (`3072`) so SM120 stays on `shm_v5_pxb`."
        ),
        extra_pinned_files=("crates/xe-kv/src/lib.rs", "crates/xe-kv/src/ledger.rs"),
        target_bottlenecks=("prefix_cache_miss", "longctx_itl", "chunked_prefill"),
    ),
    CampaignSpec(
        campaign_id="t2-5-qwen4-sail-longctx-prefill",
        aliases=("t2-5", "qwen4-sail", "sail-longctx"),
        priority_rank="T2-5",
        title="Qwen4-Exp SAIL Long-Context Prefill, Radix Sparse Decode & Sharded Gumbel-Max Sampling",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="1.6x ~ 3.3x long-context throughput & 23x ~ 83x temp>0 sampling speedup on 8x PPU-ZW810E",
        primary_niche_key="(plane=l1_kernel,focus=qwen4_sail_longctx_prefill_and_sampling)",
        allowed_roots=(
            "worker/xengine_worker/models/qwen4_exp_sail.py",
            "worker/xengine_worker/kernels_sail/qwen4_exp_ops.py",
            "worker/xengine_worker/kernels_sail/qwen4_exp_ops",
            "worker/xengine_worker/kernels_sail/ppu_collectives.py",
            "worker/xengine_worker/sampler.py",
            "worker/xengine_worker/models/_deepseek_v41_common.py",
        ),
        complexity_free_lines=180,
        max_changed_lines=380,
        blueprint=(
            "[Active Campaign T2-5 Blueprint — Qwen4-Exp SAIL Long-Context & Sampling Evolution]\n"
            "  - Verified Invariants from 8x PPU-ZW810E (`TP=8`, `SAIL 1.7`) Whole-Engine Audits:\n"
            "    1. Sequence-Parallel Hyper-Connection (`SP=world_size`): after PLE, shard row-wise HC "
            "via `reduce_scatter_bf16 -> local 1/TP HC -> all_gather_bf16(dim=0)` (same collective byte "
            "volume as AllReduce, 8x less HC compute/HBM).\n"
            "    2. GDN Prefill Parallelism: tile 4-tap causal conv1d in 2D `(seq, token_tile, c_blk)` "
            "with race-free tail state commit, and use `BLOCK_V=32` in chunk recurrence.\n"
            "    3. QSA Long-Context Sparsity: use tiled Block-4 Top-512 sparse prefill (`pos >= budget`) "
            "and fused 4096-bin radix histogram + early-exit gather in decode CUDA/PPU Graphs.\n"
            "    4. Prefill MoE Tiling: avoid padding waste on non-power-of-2 `inter_local` (e.g. exact "
            "64+16 split for `inter_local=80`), wide-tile Down (`BN=256`), and wide Combine (`BC=512`).\n"
            "    5. Sampling Orthogonality & Sharded Gumbel-Max: keep decode graphs active for `temp > 0`; "
            "guard full-vocab `torch.sort` behind `no_truncation_hint` / `max_top_k_hint` and use local "
            "shard Gumbel-Max + 8-byte Top-2 gather when `top_k <= 0, top_p >= 1.0`.\n"
            "  - Archived PPU-ZW810E Anti-Patterns (DO NOT REPEAT):\n"
            "    * Uncoalesced global FP32 `tl.atomic_add` in MoE Down (4.3x regression).\n"
            "    * `tl.dot(..., allow_tf32=False)` on FP32 matrices (2.9x scalar emulation regression).\n"
            "    * Materializing GDN `attn_intra` to HBM across V-blocks (+4.6 ms HBM traffic regression)."
        ),
        target_bottlenecks=(
            "sp_hyper_connection",
            "gdn_prefill_parallelism",
            "longctx_sparse_qsa",
            "prefill_moe_tiling",
            "stochastic_sampling",
        ),
    ),
    CampaignSpec(
        campaign_id="t2-6-qwen4-sm120-mtp-qsa",
        aliases=("t2-6", "qwen4-sm120", "qwen4-6000d", "qwen4-5090"),
        priority_rank="T2-6",
        title="Qwen4-35B-A3B SM120 Single/Multi-GPU (TP=1/2/4/8, DP=2xTP=4) HC/PLE Fusion, QSA & MTP Verify Graph",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="1.8x ~ 3.2x MTP speculative decode & long-context QSA throughput on SM120 (RTX 6000D / RTX 5090)",
        primary_niche_key="(plane=l1_kernel,focus=qwen4_sm120_mtp_qsa_and_hc)",
        allowed_roots=(
            "worker/xengine_worker/models/qwen4_sm120.py",
            "worker/xengine_worker/models/qwen4_mtp.py",
            "worker/xengine_worker/kernels_sm120/qwen4_ops.py",
            "worker/xengine_worker/kernels_sm120/qwen35_ops.py",
            "worker/xengine_worker/kernels_sm120/csrc",
            "worker/xengine_worker/sampler.py",
        ),
        complexity_free_lines=180,
        max_changed_lines=380,
        blueprint=(
            "[Active Campaign T2-6 Blueprint — Qwen4-35B-A3B SM120 Single/Multi-GPU & MTP Evolution]\n"
            "  - Verified Invariants on SM120 (RTX 6000D 84 GiB / RTX 5090 32 GiB; TP=1/2/4/8 & DP=2xTP=4 + 1-Layer QSA MTP):\n"
            "    1. 4-Stream Hyper-Connection Rounding: fuse `combine_and_mix_norm` across layers 1..38 "
            "(never across layer 0 -> layer 1 PLE!), rounding post-combine `hyper` to BF16 BEFORE "
            "computing `GroupedGemmaRMSNorm` variance.\n"
            "    2. PLE Layer 1 (`16` n-gram heads, `9`-frame dilated conv1d): clamp `t2` to `eos_id` "
            "iff `prev1 == eos_id` (never on current `t0`), enable host-offloaded PLE (`XENGINE_QWEN4_PLE_OFFLOAD=on`) "
            "for single-GPU `TP=1`, keep vocab-sharded lookup + `shm_v5_pxb` AllReduce inside decode/verify CUDA Graphs "
            "for `TP=2/4/8`, and commit intermediate verify snapshots in O(1).\n"
            "    3. GDN Sigmoid Output Gate: use `output_gate_type='sigmoid'` (`normed * sigmoid(z)`) in "
            "SM120 cluster-2 / vhead512 / prefill CUDA kernels with FP32 `[4, 128, 128]` `[V, K]` state.\n"
            "    4. QSA Block-4 Sparse Attention & MTP (`K=3 -> W=4`): dense exact fast-path for `L <= 2051`, "
            "Block-4 mean -> BF16 -> GemmaRMSNorm(128) -> RoPE(4*b) + ReLU Top-512 + open tail for `L > 2051`, "
            "ungrouped full-8192 `GemmaRMSNorm` on `mtp.pre_fc_norm_hidden`, and GPU-only verify rollback.\n"
            "    5. RTX 5090 32 GiB VRAM Budget & Sampling Orthogonality: bound PXB scratch (`<=128/160 MiB`) and "
            "KV pages (`qwen4-5090-tp1` / `qwen4-5090-multi`); keep decode & verify CUDA Graphs active when "
            "`temperature > 0` or structured/tool constraints are active; run `sample_tp8_logits` post-replay."
        ),
        target_bottlenecks=(
            "qwen4_sm120_hc_ple",
            "qwen4_sm120_mtp_verify",
            "longctx_sparse_qsa",
            "spec_decode",
        ),
        model_type="qwen4_moe",
        parity_reference_json="docs/benchmarks/qwen4_35b_a3b_greedy_reference.json",
    ),
    CampaignSpec(
        campaign_id="t3-1-pdl-subgraph-fusion",
        aliases=("t3-1", "pdl-fusion", "tkcc-3"),
        priority_rank="T3-1",
        title="Single-Stream SM120 PDL Tail-to-Head Overlap & Epilogue Sub-Graph Fusion",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="+3% ~ +8% decode TPOT & multi-tier throughput without SM oversubscription",
        primary_niche_key="(plane=l1_kernel,focus=sm120_pdl_subgraph_fusion)",
        allowed_roots=(
            "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
            "worker/xengine_worker/kernels_sm120/csrc",
            "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ),
        complexity_free_lines=140,
        max_changed_lines=260,
        blueprint=(
            "[Active Campaign T3-1 Blueprint — Single-Stream PDL & Local Sub-Graph Fusion (TKCC-3)]\n"
            "  - Strategy: Instead of fragile full-model multi-GPU megakernels (0.25x failure mode), "
            "fuse local high-fragmentation epilogue chains (`RMSNorm + Quant + Router` / `QKV + RoPE`) "
            "into stage-level mini-megakernels and overlap `shm_v5_allreduce` tail with downstream "
            "epilogue prologue inside the SAME `CUDAGraph` stream via hardware PDL.\n"
            "  - Mandatory TKCC-3 RedTeam Safety Invariants:\n"
            "    1. Producer kernel MUST issue `__threadfence()` / `__threadfence_system()` (or "
            "`st.release`) before `cudaTriggerProgrammaticLaunchCompletion()` on SHM/PXB paths.\n"
            "    2. Dependent kernel launched with `cudaLaunchAttributeProgrammaticStreamSerialization` "
            "MUST call `cudaGridDependencySynchronize()` / `griddepcontrol.wait` (`gdc_wait`) "
            "before reading upstream global buffers.\n"
            "    3. Stay on the single main stream (never oversubscribe SM120 156 SMs with aux streams)."
        ),
        target_bottlenecks=("pdl_overlap", "epilogue_fragmentation"),
    ),
    CampaignSpec(
        campaign_id="t3-2-dspark-draft-megakernel",
        aliases=("t3-2", "draft-megakernel", "dspark-mega"),
        priority_rank="T3-2",
        title="Multi-Step Speculative Draft Sub-Graph Mini-Megakernel (DSpark / MTP)",
        plane=EvolutionPlane.L1_KERNEL,
        expected_gain="+8% ~ +20% c1-c8 speculative decode throughput via draft launch collapse",
        primary_niche_key="(plane=l1_kernel,focus=dspark_draft_megakernel)",
        allowed_roots=(
            "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
            "worker/xengine_worker/spec_decode.py",
        ),
        complexity_free_lines=140,
        max_changed_lines=260,
        blueprint=(
            "[Active Campaign T3-2 Blueprint — Persistent Multi-Step Draft Sub-Graph Megakernel]\n"
            "  - Strategy: Multi-step sequential draft chains (`DSpark K=5` / `MTP K=3`, batch=1..8) "
            "share the exact latency-bound profile of CSM-1B depth steps and pi0.5 Euler steps.\n"
            "  - Focus: Collapse per-step draft head launches, KV/token staging, and activation "
            "round-trips into fused sub-graph dispatches / segmented CUDAGraph capture with zero "
            "host `.item()`/`.cpu()` syncs and 100% lossless greedy parity."
        ),
        target_bottlenecks=("draft_launch_overhead", "spec_draft_bubble"),
    ),
)

# Opt-in safety-locked campaigns resolved explicitly by name/alias (kept separate
# from the ROI-ordered `CAMPAIGNS` tuple used by `auto` selection).
EXPLICIT_CAMPAIGNS: tuple[CampaignSpec, ...] = (
    CampaignSpec(
        campaign_id="xe-ledger-locked",
        aliases=("xe_ledger_locked", "vs-1"),
        priority_rank="VS-1",
        title="VS-1 Locked XeLedger Peripheral Scheduler & Kernel Optimization",
        plane=EvolutionPlane.L2_SCHEDULER,
        expected_gain="Enables safe async overlap (T2-1) and DRAM KV tiering (T2-4) with locked XeLedger",
        primary_niche_key="(plane=l2_scheduler,focus=xe_ledger_locked_async_overlap)",
        allowed_roots=(
            "crates/xe-scheduler/src",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/models/qwen35_moe.py",
        ),
        complexity_free_lines=140,
        max_changed_lines=260,
        blueprint=(
            "[Active Campaign VS-1 Blueprint — Locked XeLedger Async Overlap & KV Safety]\n"
            "  - `crates/xe-kv/src/{lib,ledger,prefix_cache}.rs` are SHA-256 pinned and immutable.\n"
            "  - All physical KV page transitions and double-buffer `(slot, generation)` fences "
            "MUST flow through `XeLedger`; Evolith enforces live Rust trace replay "
            "(`TRACE_XE_LEDGER_CONFORMANCE`) against candidate code before GPU screen/verify."
        ),
        extra_pinned_files=(
            "crates/xe-kv/src/lib.rs",
            "crates/xe-kv/src/ledger.rs",
            "crates/xe-kv/src/prefix_cache.rs",
        ),
        target_bottlenecks=("host_step_bubble", "async_kv_transfer", "spec_verify_overhead"),
    ),
)

_CAMPAIGN_LOOKUP: dict[str, CampaignSpec] = {}
for _spec in (*CAMPAIGNS, *EXPLICIT_CAMPAIGNS):
    _CAMPAIGN_LOOKUP[_spec.campaign_id] = _spec
    _CAMPAIGN_LOOKUP[_spec.priority_rank.lower()] = _spec
    for _alias in _spec.aliases:
        _CAMPAIGN_LOOKUP[_alias.lower()] = _spec


def list_campaigns() -> tuple[CampaignSpec, ...]:
    return CAMPAIGNS


def summarize_archive_outcomes(
    rows: list[dict[str, object]],
) -> dict[str, ArchivedNicheOutcome]:
    """Aggregate historical candidate archive rows by `niche_key`."""
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        niche = str(row.get("niche_key", "")).strip()
        if not niche:
            continue
        grouped.setdefault(niche, []).append(row)
    summaries: dict[str, ArchivedNicheOutcome] = {}
    for niche, items in grouped.items():
        accepted = sum(1 for item in items if str(item.get("status", "")) == "accepted")
        rejected = sum(
            1
            for item in items
            if str(item.get("status", ""))
            in ("local_rejected", "screen_rejected", "verify_rejected", "failed")
        )
        empirical_trials = sum(
            1
            for item in items
            if str(item.get("status", ""))
            in ("accepted", "screen_rejected", "verify_rejected")
        )
        near_misses = 0
        gains: list[float] = []
        gpu_h_vals: list[float] = []
        for item in items:
            raw_gain = item.get("geomean_gain")
            if isinstance(raw_gain, (int, float)) and not isinstance(raw_gain, bool):
                gain_f = float(raw_gain)
                gains.append(gain_f)
                if str(item.get("status", "")) == "verify_rejected" and gain_f >= 0.015:
                    near_misses += 1
            raw_gpu_h = item.get("gpu_hours")
            if isinstance(raw_gpu_h, (int, float)) and not isinstance(raw_gpu_h, bool):
                gpu_h_vals.append(max(0.0, float(raw_gpu_h)))
        best_gain = max(gains) if gains else 0.0
        mean_gain = (sum(gains) / len(gains)) if gains else 0.0
        total_gpu_h = round(sum(gpu_h_vals), 6)
        denom_trials = max(1, empirical_trials) if total_gpu_h > 0.0 else 0
        mean_gpu_h = round(total_gpu_h / float(denom_trials), 6) if denom_trials > 0 else 0.0
        summaries[niche] = ArchivedNicheOutcome(
            niche_key=niche,
            attempts=len(items),
            accepted=accepted,
            rejected=rejected,
            best_gain=best_gain,
            mean_gain=mean_gain,
            near_misses=near_misses,
            empirical_trials=empirical_trials,
            total_gpu_hours=total_gpu_h,
            mean_gpu_hours=mean_gpu_h,
        )
    return summaries


def extract_workload_observations(
    candidate_dir: Path | None = None,
    baseline_screen_metrics: Path | None = None,
) -> list[WorkloadBottleneckObservation]:
    """Derive measured workload bottleneck observations from baseline screen telemetry and audit profiles."""
    raw_weights: dict[str, tuple[float, list[str]]] = {}

    def _add(key: str, weight: float, note: str) -> None:
        if weight <= 0.0:
            return
        prev_w, prev_notes = raw_weights.get(key, (0.0, []))
        raw_weights[key] = (prev_w + weight, [*prev_notes, note])

    if baseline_screen_metrics is not None and baseline_screen_metrics.is_file():
        try:
            payload = json.loads(baseline_screen_metrics.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        tiers = payload.get("tiers", []) if isinstance(payload, dict) else []
        if isinstance(tiers, list):
            for row in tiers:
                if not isinstance(row, dict):
                    continue
                label = str(row.get("label", "tier"))
                tpot = float(row.get("mean_tpot_ms") or 0.0)
                p99_itl = float(row.get("p99_itl_ms") or 0.0)
                ttft = float(row.get("median_ttft_ms") or 0.0)
                if tpot > 0.0 and p99_itl > 0.0:
                    tail_ratio = p99_itl / tpot
                    if tail_ratio > 2.5:
                        _add(
                            "chunked_prefill",
                            min(1.0, (tail_ratio - 2.0) * 0.25),
                            f"{label} p99_itl/tpot={tail_ratio:.2f}x ({p99_itl:.1f}/{tpot:.1f}ms)",
                        )
                acc_len = row.get("mean_acceptance_length")
                if isinstance(acc_len, (int, float)) and float(acc_len) > 0.0:
                    _add(
                        "spec_decode",
                        0.45,
                        f"{label} mean_acceptance_length={float(acc_len):.2f}",
                    )
                hit_rate = row.get("prefix_cache_hit_rate")
                if isinstance(hit_rate, (int, float)) and float(hit_rate) < 0.5 and ttft > 200.0:
                    _add(
                        "prefix_cache_miss",
                        min(0.6, (0.5 - float(hit_rate)) + 0.15),
                        f"{label} prefix_cache_hit_rate={float(hit_rate):.2%}, ttft={ttft:.1f}ms",
                    )
                steps = row.get("steps")
                overlapped = row.get("overlapped_decode_steps")
                if isinstance(steps, int) and steps > 0 and isinstance(overlapped, int):
                    overlap_ratio = overlapped / steps
                    if overlap_ratio < 0.8:
                        _add(
                            "host_step_bubble",
                            min(0.6, 1.0 - overlap_ratio),
                            f"{label} overlap_ratio={overlap_ratio:.2%}",
                        )

    if candidate_dir is not None:
        ar_path = candidate_dir / "docs/benchmarks/step_05b_pcie_allreduce_8gpu.json"
        if ar_path.is_file():
            try:
                ar_data = json.loads(ar_path.read_text(encoding="utf-8"))
                shm_rows = ar_data.get("host_mapped_shm", {}).get("results", {})
                if isinstance(shm_rows, dict):
                    t4096 = shm_rows.get("4096", {})
                    if isinstance(t4096, dict) and t4096.get("80_call_budget_ms"):
                        budget_ms = float(t4096["80_call_budget_ms"])
                        _add(
                            "allreduce_crossover",
                            min(0.8, budget_ms / 100.0),
                            f"step_05b T4096 80-call shm budget={budget_ms:.2f}ms",
                        )
            except (OSError, ValueError, TypeError):
                pass
        moe_path = candidate_dir / "docs/benchmarks/step_03_moe_mxfp4_sm120.json"
        if moe_path.is_file():
            try:
                moe_data = json.loads(moe_path.read_text(encoding="utf-8"))
                router = moe_data.get("router", {}).get("with_correction_bias", {})
                if isinstance(router, dict):
                    r48 = router.get("48", {})
                    if isinstance(r48, dict) and r48.get("latency_us"):
                        lat_us = float(r48["latency_us"])
                        _add(
                            "router_overhead",
                            min(0.4, lat_us / 500.0),
                            f"step_03 router T48={lat_us:.1f}us",
                        )
            except (OSError, ValueError, TypeError):
                pass

    total_w = sum(w for w, _ in raw_weights.values())
    if total_w <= 0.0:
        return []
    observations = [
        WorkloadBottleneckObservation(
            bottleneck_key=key,
            measured_cost_share=round(weight / total_w, 4),
            evidence="; ".join(notes),
        )
        for key, (weight, notes) in raw_weights.items()
    ]
    observations.sort(key=lambda item: (-item.measured_cost_share, item.bottleneck_key))
    return observations


def _compute_empirical_roi_adjustment(
    hist: ArchivedNicheOutcome | None,
    *,
    is_falsified_niche: bool = False,
) -> tuple[float, float]:
    """Compute `(archive_adjustment, gpu_hour_efficiency_scale)` from second-order archive telemetry."""
    eff_scale = 1.0
    if hist is not None and hist.mean_gpu_hours > 0.0:
        eff_scale = max(0.5, min(2.0, 2.0 / max(0.5, hist.mean_gpu_hours)))

    adj = 0.0
    if hist is not None and hist.attempts > 0:
        if hist.accepted > 0 and hist.best_gain > 0.0:
            denom = max(1, hist.empirical_trials or hist.attempts)
            accept_rate = hist.accepted / float(denom)
            adj = min(0.35, hist.best_gain * 2.0 * eff_scale) * accept_rate
        elif hist.near_misses > 0 and hist.best_gain > 0.0:
            # Preserve positive stepping-stone momentum (`+1.5%..+2.99%`) for surgical polish
            adj = min(0.15, max(0.02, hist.best_gain * 3.0)) * min(1.25, eff_scale)
        elif hist.rejected >= 2 and hist.accepted == 0:
            burn_scale = 1.0 + min(1.0, hist.total_gpu_hours / 8.0)
            adj = -min(0.55, 0.15 * hist.rejected * burn_scale)

    if is_falsified_niche:
        adj -= 0.35
    return adj, round(eff_scale, 4)


def select_campaign(
    campaign_selector: str,
    blocked_niches: dict[str, list[str]] | None = None,
    *,
    observations: list[WorkloadBottleneckObservation] | None = None,
    archive_outcomes: dict[str, ArchivedNicheOutcome] | None = None,
    falsified_niches: Collection[str] = (),
) -> CampaignSelectionDecision:
    """
    Selects a campaign and records why it won (or reports an explicit capability gap
    when the largest measured workload bottleneck is unsupported).
    """
    key = campaign_selector.strip().lower()
    if not key or key == "none":
        return CampaignSelectionDecision(
            selected=None,
            rationale="campaign selector is 'none'; running unconstrained search",
        )
    if key != "auto":
        if key not in _CAMPAIGN_LOOKUP:
            valid = ", ".join(["auto", "none", *[c.campaign_id for c in CAMPAIGNS]])
            raise ValueError(f"Unknown campaign `{campaign_selector}`; valid options: {valid}")
        spec = _CAMPAIGN_LOOKUP[key]
        return CampaignSelectionDecision(
            selected=spec,
            rationale=f"explicitly requested campaign `{spec.campaign_id}`",
        )

    blocked = blocked_niches or {}
    available = [spec for spec in CAMPAIGNS if spec.primary_niche_key not in blocked]
    if not available:
        return CampaignSelectionDecision(
            selected=None,
            rationale="all supported campaigns are blocked by the premise strike breaker",
        )

    obs_list = [o for o in (observations or []) if o.measured_cost_share > 0.0]
    outcomes = archive_outcomes or {}
    falsified_set = {n.strip() for n in falsified_niches if n.strip()}

    if not obs_list and not outcomes and not falsified_set:
        winner = available[0]
        return CampaignSelectionDecision(
            selected=winner,
            rationale=(
                f"no workload observations or archive outcomes provided; "
                f"selected first unblocked campaign `{winner.campaign_id}` ({winner.priority_rank})"
            ),
            ranked_candidates=tuple(
                {
                    "campaign_id": spec.campaign_id,
                    "workload_score": 0.0,
                    "archive_adjustment": 0.0,
                    "gpu_efficiency_scale": 1.0,
                    "total_score": 0.0,
                    "matched_bottlenecks": [],
                }
                for spec in available
            ),
        )

    capability_gap: dict[str, object] | None = None
    if obs_list:
        top_obs = max(obs_list, key=lambda o: o.measured_cost_share)
        all_supported_for_top = [
            spec for spec in CAMPAIGNS if top_obs.bottleneck_key in spec.target_bottlenecks
        ]
        unblocked_for_top = [
            spec for spec in available if top_obs.bottleneck_key in spec.target_bottlenecks
        ]
        if not unblocked_for_top:
            if all_supported_for_top:
                gap_reason = (
                    f"largest measured bottleneck `{top_obs.bottleneck_key}` "
                    f"(cost_share={top_obs.measured_cost_share:.2%}) is only covered by "
                    f"blocked campaign(s): {[s.campaign_id for s in all_supported_for_top]}"
                )
            else:
                gap_reason = (
                    f"largest measured bottleneck `{top_obs.bottleneck_key}` "
                    f"(cost_share={top_obs.measured_cost_share:.2%}) is unsupported by any campaign"
                )
            capability_gap = {
                "bottleneck_key": top_obs.bottleneck_key,
                "measured_cost_share": top_obs.measured_cost_share,
                "evidence": top_obs.evidence,
                "reason": gap_reason,
            }

    scored: list[tuple[float, float, int, CampaignSpec, dict[str, object], list[str]]] = []
    for idx, spec in enumerate(available):
        matched = [o for o in obs_list if o.bottleneck_key in spec.target_bottlenecks]
        matched_keys = [o.bottleneck_key for o in matched]
        workload_score = sum(o.measured_cost_share for o in matched)
        hist = outcomes.get(spec.primary_niche_key)
        archive_adj, eff_scale = _compute_empirical_roi_adjustment(
            hist,
            is_falsified_niche=(spec.primary_niche_key in falsified_set),
        )
        total_score = workload_score + archive_adj
        entry: dict[str, object] = {
            "campaign_id": spec.campaign_id,
            "workload_score": round(workload_score, 4),
            "archive_adjustment": round(archive_adj, 4),
            "gpu_efficiency_scale": eff_scale,
            "total_score": round(total_score, 4),
            "matched_bottlenecks": matched_keys,
        }
        scored.append((total_score, workload_score, -idx, spec, entry, matched_keys))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    ranked_entries = tuple(item[4] for item in scored)
    best_total, best_workload, _, winner, winner_entry, winner_matched = scored[0]

    # If workload observations exist and NO unblocked campaign matches ANY measured bottleneck,
    # report the capability gap explicitly instead of fabricating an unrelated campaign target.
    if obs_list and best_workload <= 0.0 and capability_gap is not None:
        return CampaignSelectionDecision(
            selected=None,
            rationale=(
                f"capability gap: {capability_gap['reason']}; "
                "no unblocked supported campaign matches any observed workload bottleneck"
            ),
            ranked_candidates=ranked_entries,
            capability_gap=capability_gap,
        )

    matched_str = ", ".join(winner_matched) or "archive_outcomes"
    rationale = (
        f"selected `{winner.campaign_id}` (total_score={best_total:+.4f}, "
        f"workload_score={best_workload:.4f}, archive_adjustment={winner_entry['archive_adjustment']:+.4f}, "
        f"drivers=[{matched_str}])"
    )
    if capability_gap is not None:
        rationale = f"{rationale}; CAPABILITY_GAP reported: {capability_gap['reason']}"
    return CampaignSelectionDecision(
        selected=winner,
        rationale=rationale,
        ranked_candidates=ranked_entries,
        capability_gap=capability_gap,
    )


def resolve_campaign(
    campaign_selector: str,
    blocked_niches: dict[str, list[str]] | None = None,
    *,
    observations: list[WorkloadBottleneckObservation] | None = None,
    archive_outcomes: dict[str, ArchivedNicheOutcome] | None = None,
    falsified_niches: Collection[str] = (),
) -> CampaignSpec | None:
    """
    Resolves a campaign selector (`'none'`, `'auto'`, or a campaign ID/alias like `'t1-1'`).
    In `'auto'` mode, ranks unblocked campaigns using measured workload observations and
    archived outcomes (falling back to static priority order when neither is supplied).
    """
    return select_campaign(
        campaign_selector,
        blocked_niches,
        observations=observations,
        archive_outcomes=archive_outcomes,
        falsified_niches=falsified_niches,
    ).selected


def find_campaign_for_niche(niche_key: str) -> CampaignSpec | None:
    """Return the `CampaignSpec` matching `primary_niche_key`, if any."""
    cleaned = niche_key.strip()
    for spec in CAMPAIGNS:
        if spec.primary_niche_key == cleaned:
            return spec
    return None


def apply_campaign_to_task(task: XEngineRSITask, spec: CampaignSpec | None) -> XEngineRSITask:
    if spec is None:
        return task
    merged_pins = tuple(dict.fromkeys((*task.pinned_spec_files, *spec.extra_pinned_files)))
    updates: dict[str, object] = {
        "allowed_roots": spec.allowed_roots,
        "complexity_free_lines": spec.complexity_free_lines,
        "max_changed_lines": spec.max_changed_lines,
        "pinned_spec_files": merged_pins,
    }
    if spec.model_type is not None:
        updates["model_type"] = spec.model_type
    if spec.parity_reference_json is not None:
        updates["parity_reference_json"] = spec.parity_reference_json
    return task.model_copy(update=updates)

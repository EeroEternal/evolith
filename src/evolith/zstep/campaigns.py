from __future__ import annotations

from dataclasses import dataclass

from evolith.models import EvolutionPlane
from evolith.zstep.task import ZStepRSITask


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
            "worker/zstep_worker/models/deepseek_v41.py",
            "worker/zstep_worker/kernels_sm120/shm_allreduce.py",
        ),
        complexity_free_lines=180,
        max_changed_lines=320,
        blueprint=(
            "[Active Campaign T1-1 Blueprint — Device-Resident Decode + GPU Engram Window]\n"
            "  - Reference Blueprint: `worker/zstep_worker/models/qwen35_moe.py` & `deepseek_v41.py` "
            "(`launch`/`finish` split, `parity = header.step_id & 1` double-buffered host staging & "
            "CUDA events, `STEP_FLAG_DEVICE_TOKENS`, already wired in pinned `crates/zs-server/src/lib.rs`).\n"
            "  - Optimization Focus at `2bea5a1`: eliminate any remaining host-staging overhead, redundant "
            "event waits, or lookback/token scatter bottlenecks inside `DeepSeekV41StepRunner` (`deepseek_v41.py`) "
            "and `shm_allreduce.py` while strictly preserving:\n"
            "    1. CRITICAL TP8 Agreement (`shm_allreduce.py`): all 8 ranks must merge `slot_pairs` into "
            "`out_top2_tokens` identically on `STEP_FLAG_DEVICE_TOKENS` steps.\n"
            "    2. Per-Slot GPU State (`deepseek_v41.py`): `last_token_gpu[max_seqs]` and "
            "`slot_lookback_gpu[max_seqs, 3]` (`[t-1, t-2, t-3]`) with `torch.int64` index tensors for "
            "`index_select`/`index_copy_`, re-seeded on non-`STEP_FLAG_DEVICE_TOKENS` steps.\n"
            "    3. Parity Double-Buffering: `parity = header.step_id & 1` for host pinned staging "
            "buffers and `start_events[parity]`/`end_events[parity]` so `launch(step N+1)` never overwrites "
            "buffers still read by `step N`."
        ),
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
            "worker/zstep_worker/models/deepseek_v41.py",
            "worker/zstep_worker/p2p_probe.py",
            "worker/zstep_worker/kernels_sm120/b12x_dsv41.py",
            "worker/zstep_worker/kernels_sm120/shm_allreduce.py",
        ),
        complexity_free_lines=90,
        max_changed_lines=180,
        blueprint=(
            "[Active Campaign T1-2 Blueprint — SM120 Shape-Bucket & Dispatch Threshold Optimization]\n"
            "  - High-Leverage Knobs Backed by Audited Telemetry:\n"
            "    1. Finer Decode CUDAGraph Bucket Ladder in `deepseek_v41.py`: stock `(1,2,4,8,16,32,64,128)` "
            "pads `num_seqs=17..24` to `32` and `num_seqs=33..48` to `64` (~2x wasted MoE/MLA rows under "
            "`c32`/`c128` mixed retirement). Adding intermediate runner-local buckets (e.g. `24, 48, 96`) "
            "eliminates padding waste without altering SHM wire layout.\n"
            "    2. Hybrid AllReduce Crossover (`ZSTEP_SHM_MAX_AR_NUMEL`, `DEFAULT_ONE_SHOT_MAX_VECS`): "
            "telemetry shows `one_shot_max_vecs=4096` only covers `M<=6` at `H=5120`, forcing `M=8..32` "
            "decode into two-shot SHM, and NCCL vs `shm_v5` has a sharp crossover between `T=192` and `T=4096`.\n"
            "    3. Router `DEFAULT_MEGA_GATE_MIN_TOKENS` (`32`) & `_CUTLASS_LARGE_M_THRESHOLDS` in `b12x_dsv41.py`.\n"
            "  - Formal Verification Guard: Evolith's `dispatch_verifier` exhaustively checks bucket "
            "coverage, bounds (`num_seqs <= bucket <= max_bucket`), monotonicity, idempotence, and "
            "128-bit vector alignment (`% 8 == 0`) before GPU execution."
        ),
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
            "crates/zs-scheduler/src",
        ),
        complexity_free_lines=120,
        max_changed_lines=240,
        blueprint=(
            "[Active Campaign T1-3 Blueprint — Adaptive Chunked-Prefill & Mixed-Step Budget]\n"
            "  - Target: `crates/zs-scheduler/src/serving.rs` (`max_prefill_chunk=2048`, `max_mixed_step_tokens=3072`).\n"
            "  - Mechanism: dynamically scale piggybacked prefill chunk budget based on active in-flight "
            "decode sequence count and remaining KV headroom so `c16/c32` saturates SM120 tensor cores "
            "while `c128` protects `p99_itl_ms` and `mean_tpot_ms` from prefill head-of-line stalls.\n"
            "  - Preserve all `zs-scheduler` RAII slot/KV reservation & `chunked_schedule` exposure invariants."
        ),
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
            "worker/zstep_worker/models/deepseek_v41.py",
            "worker/zstep_worker/runtime_loop.py",
            "crates/zs-scheduler/src",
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
        extra_pinned_files=("crates/zs-kv/src/lib.rs",),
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
            "worker/zstep_worker/kernels_sm120/norm_quant.py",
            "worker/zstep_worker/kernels_sm120/moe_router.py",
            "worker/zstep_worker/kernels_sm120/b12x_dsv41.py",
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
            "worker/zstep_worker/spec_decode.py",
            "worker/zstep_worker/models/deepseek_v41.py",
            "worker/zstep_worker/models/deepseek_v41_dspark.py",
            "worker/zstep_worker/models/qwen35_moe.py",
            "worker/zstep_worker/models/qwen35_mtp.py",
            "crates/zs-scheduler/src",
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
        extra_pinned_files=("crates/zs-kv/src/lib.rs",),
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
            "crates/zs-kv/src",
            "crates/zs-scheduler/src",
        ),
        complexity_free_lines=160,
        max_changed_lines=320,
        blueprint=(
            "[Active Campaign T2-4 Blueprint — Branch-Aware Agent Prefix Cache & Online NNLS Step Scheduler]\n"
            "  - Grounded in `EvolvingInfra` (arXiv:2611.12304, Algorithms E.1/E.2 & Section 5.2):\n"
            "    1. Branch-Aware Prefix Cache (`crates/zs-kv/src/prefix_cache.rs`): track `branch_ref_count` "
            "separately from active GPU `pin_count`; maintain `BranchState { version, node_path }` per "
            "`branch_id` so `/compact` context rewrites (`old_path` not a prefix of `new_path`) immediately "
            "decrement `branch_ref_count` on orphaned blocks, and evict `(branch_ref_count > 0, last_access_tick)` "
            "so paused tool-call/sub-agent branches survive eviction ahead of compacted histories.\n"
            "    2. Online NNLS Step-Time Predictor & SLO-Bounded Chunking (`crates/zs-scheduler/src`): fit "
            "the 7-parameter MoE/MLA iteration-time model (`expert_fraction`, quadratic causal `attention_pairs`, "
            "KV load, residual/router terms) via non-negative least squares (`nnls`) with 70/30 chronological "
            "holdout validation, solve the quadratic prefill chunk cap under `cached_tokens`, and clamp "
            "pure-prefill mixed steps to `max_mixed_step_tokens` (`3072`) so SM120 stays on `shm_v5_pxb`."
        ),
    ),
)

_CAMPAIGN_LOOKUP: dict[str, CampaignSpec] = {}
for _spec in CAMPAIGNS:
    _CAMPAIGN_LOOKUP[_spec.campaign_id] = _spec
    _CAMPAIGN_LOOKUP[_spec.priority_rank.lower()] = _spec
    for _alias in _spec.aliases:
        _CAMPAIGN_LOOKUP[_alias.lower()] = _spec


def list_campaigns() -> tuple[CampaignSpec, ...]:
    return CAMPAIGNS


def resolve_campaign(
    campaign_selector: str,
    blocked_niches: dict[str, list[str]] | None = None,
) -> CampaignSpec | None:
    """
    Resolves a campaign selector (`'none'`, `'auto'`, or a campaign ID/alias like `'t1-1'`).
    In `'auto'` mode, selects the highest-ROI campaign whose primary niche has not been
    frozen by the Premise 2-Strike circuit breaker.
    """
    key = campaign_selector.strip().lower()
    if not key or key == "none":
        return None
    if key == "auto":
        blocked = blocked_niches or {}
        for spec in CAMPAIGNS:
            if spec.primary_niche_key not in blocked:
                return spec
        return None
    if key not in _CAMPAIGN_LOOKUP:
        valid = ", ".join(["auto", "none", *[c.campaign_id for c in CAMPAIGNS]])
        raise ValueError(f"Unknown campaign `{campaign_selector}`; valid options: {valid}")
    return _CAMPAIGN_LOOKUP[key]


def apply_campaign_to_task(task: ZStepRSITask, spec: CampaignSpec | None) -> ZStepRSITask:
    if spec is None:
        return task
    merged_pins = tuple(dict.fromkeys((*task.pinned_spec_files, *spec.extra_pinned_files)))
    return task.model_copy(
        update={
            "allowed_roots": spec.allowed_roots,
            "complexity_free_lines": spec.complexity_free_lines,
            "max_changed_lines": spec.max_changed_lines,
            "pinned_spec_files": merged_pins,
        }
    )

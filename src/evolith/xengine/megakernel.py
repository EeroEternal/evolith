"""Mini-Megakernel Sub-Graph Eligibility, Launch-Budget Gate & SM120 PDL Auditor (P1 / TKCC-3).

Encodes empirical capability boundaries distilled from VibeSys Megakernels (2026-11)
and Evolith SM120/SAIL campaigns:
  1. Full-model multi-GPU megakernels on large TP models (e.g. DeepSeek-V4.1 TP4/TP8)
     and compute-bound high-token steps are explicit anti-patterns (`0.25x` / `0.77-1.02x`).
  2. High-ROI sweet spots are:
       - Low-batch multi-step sequential draft chains (`DSpark K=5` / `MTP K=3`),
       - Local high-fragmentation epilogue/norm/quant/router sub-graphs, and
       - Single-stream hardware PDL (Programmatic Dependent Launch) tail-to-head
         overlap inside the main `CUDAGraph` stream.
  3. Launch-budget verification counts actual GPU kernel launches from real Kineto
     traces (never trusting unverified claims of kernel fusion).
  4. Static PDL / persistent-kernel boundary auditing enforces `gdc_wait` /
     `cudaGridDependencySynchronize()` memory-visibility barriers, producer
     fences before `cudaTriggerProgrammaticLaunchCompletion()`, same-stream
     serialization, and cooperative grid-sync SM-cap safety.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from evolith.core.patch_safety import (
    RedTeamFinding,
    scan_pdl_and_megakernel_safety,
)
from evolith.xengine.profiling import StepPhaseMap

MegakernelTrack = Literal[
    "persistent_draft_subgraph",
    "epilogue_pdl_subgraph",
    "single_gpu_small_megakernel",
    "anti_pattern_multi_gpu_full_model",
    "anti_pattern_compute_bound",
]


class SubgraphMegakernelEligibility(BaseModel):
    """Explicit capability & ROI verdict before attempting megakernel/sub-graph fusion."""

    eligible: bool
    recommended_track: MegakernelTrack
    reasons: list[str] = Field(default_factory=list)
    guardrails: list[str] = Field(default_factory=list)


class LaunchBudgetVerdict(BaseModel):
    """Measured Kineto kernel-launch count reduction gate."""

    passed: bool
    baseline_launches: int = Field(ge=0)
    candidate_launches: int = Field(ge=0)
    launch_reduction_ratio: float = 0.0
    max_allowed_launches: int | None = None
    baseline_gpu_active_ms: float | None = None
    candidate_gpu_active_ms: float | None = None
    reasons: list[str] = Field(default_factory=list)


def assess_megakernel_eligibility(
    phase_map: StepPhaseMap | None,
    *,
    batch_size: int = 1,
    tp_world_size: int = 1,
    sequential_substeps: int = 1,
    full_model_single_launch: bool = False,
    compute_bound_tokens: int = 1,
) -> SubgraphMegakernelEligibility:
    """Classify whether a workload is a legitimate megakernel/sub-graph fusion target."""
    reasons: list[str] = []
    guardrails: list[str] = [
        "Verify whole-step end-to-end throughput, TTFT, TPOT, P99 ITL, and 100% greedy parity.",
        "Keep cross-GPU collectives inside trusted pinned primitives (shm_v5 / NCCL); do not synthesize ad-hoc multi-GPU spinlocks.",
    ]

    if full_model_single_launch and tp_world_size > 1:
        reasons.append(
            f"Full-model single-launch megakernel across TP={tp_world_size} risks cross-GPU "
            "synchronization deadlocks and underperforms CUDAGraph + pinned collectives "
            "(empirical VibeSys DS-V4.1 TP4 failure mode: 0.25x)."
        )
        return SubgraphMegakernelEligibility(
            eligible=False,
            recommended_track="anti_pattern_multi_gpu_full_model",
            reasons=reasons,
            guardrails=[
                "Pivot to single-stream PDL tail-to-head overlap (`t3-1-pdl-subgraph-fusion`) or "
                "local sub-graph fusion (`epilogue_norm` / `draft_head`) instead of full-model fusion."
            ],
        )

    if compute_bound_tokens >= 256 and sequential_substeps <= 1:
        reasons.append(
            f"Step has {compute_bound_tokens} active tokens (compute-bound GEMM/attention); "
            "single-launch fusion cannot beat cuBLAS/CUTLASS/FlashAttention libraries."
        )
        return SubgraphMegakernelEligibility(
            eligible=False,
            recommended_track="anti_pattern_compute_bound",
            reasons=reasons,
            guardrails=[
                "Prefer library tile alignment (e.g. b12x N64 padding), TBO overlap, and CUDAGraph capture."
            ],
        )

    launch_gap = phase_map.launch_gap_share if phase_map is not None else None
    epilogue_share = 0.0
    collectives_share = 0.0
    if phase_map is not None:
        for sl in phase_map.phases:
            if sl.phase_id == "epilogue_norm":
                epilogue_share = sl.cost_share
            elif sl.phase_id == "collectives":
                collectives_share = sl.cost_share

    if sequential_substeps >= 3 and batch_size <= 8:
        reasons.append(
            f"Multi-step sequential sub-loop ({sequential_substeps} steps @ batch={batch_size}) "
            "is a prime Persistent Draft / Sub-Graph Megakernel sweet spot."
        )
        guardrails.append(
            "Fuse consecutive draft steps or capture segmented draft CUDAGraph with zero host `.item()`/`.cpu()` syncs."
        )
        return SubgraphMegakernelEligibility(
            eligible=True,
            recommended_track="persistent_draft_subgraph",
            reasons=reasons,
            guardrails=guardrails,
        )

    if tp_world_size > 1:
        reasons.append(
            f"Multi-GPU TP={tp_world_size} regime: eligible for local single-stream PDL "
            f"(collectives={collectives_share:.1%}, epilogue={epilogue_share:.1%}) and "
            "intra-rank sub-graph epilogue fusion while keeping cross-GPU sync pinned."
        )
        guardrails.extend(
            [
                "Use single-stream CUDA PDL (`cudaTriggerProgrammaticLaunchCompletion` + `cudaGridDependencySynchronize`) — never multi-stream SM oversubscription.",
                "Audit `gdc_wait` memory visibility in RedTeam before GPU execution.",
            ]
        )
        return SubgraphMegakernelEligibility(
            eligible=True,
            recommended_track="epilogue_pdl_subgraph",
            reasons=reasons,
            guardrails=guardrails,
        )

    # Single-GPU low-batch step
    if batch_size <= 4 and (
        (launch_gap is not None and launch_gap >= 0.15)
        or epilogue_share >= 0.15
        or full_model_single_launch
    ):
        reasons.append(
            f"Single-GPU low-batch step (batch={batch_size}, launch_gap={launch_gap or 0.0:.1%}, "
            f"epilogue={epilogue_share:.1%}) is eligible for single-GPU small-model or block megakernel fusion."
        )
        return SubgraphMegakernelEligibility(
            eligible=True,
            recommended_track="single_gpu_small_megakernel",
            reasons=reasons,
            guardrails=guardrails,
        )

    reasons.append(
        f"Local sub-graph fusion + single-stream PDL recommended (batch={batch_size}, epilogue={epilogue_share:.1%})."
    )
    return SubgraphMegakernelEligibility(
        eligible=True,
        recommended_track="epilogue_pdl_subgraph",
        reasons=reasons,
        guardrails=guardrails,
    )


def count_kineto_gpu_launches(payload: dict[str, Any]) -> tuple[int, float]:
    """Count GPU kernel launch events and total GPU kernel duration (ms) in a Kineto Chrome trace."""
    events = payload.get("traceEvents")
    if not isinstance(events, list):
        return 0, 0.0
    count = 0
    total_us = 0.0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if str(ev.get("ph", "X")) != "X":
            continue
        cat = str(ev.get("cat") or "").lower()
        if cat in ("kernel", "cuda_kernel", "hip_kernel"):
            dur = float(ev.get("dur") or 0.0)
            if dur >= 0.0:
                count += 1
                total_us += dur
    return count, round(total_us / 1000.0, 4)


def evaluate_launch_budget(
    baseline_trace: dict[str, Any],
    candidate_trace: dict[str, Any],
    *,
    max_allowed_launches: int | None = None,
    min_reduction_ratio: float = 0.0,
) -> LaunchBudgetVerdict:
    """Trusted Kineto-backed launch-count gate for sub-graph/megakernel fusion candidates."""
    base_n, base_ms = count_kineto_gpu_launches(baseline_trace)
    cand_n, cand_ms = count_kineto_gpu_launches(candidate_trace)
    reasons: list[str] = []
    if base_n <= 0:
        reasons.append("Baseline Kineto trace contains 0 GPU kernel launch events")
    if cand_n <= 0:
        reasons.append("Candidate Kineto trace contains 0 GPU kernel launch events")

    reduction = ((base_n - cand_n) / base_n) if base_n > 0 else 0.0
    if max_allowed_launches is not None and cand_n > max_allowed_launches:
        reasons.append(
            f"Candidate launch count {cand_n} exceeds launch budget {max_allowed_launches}"
        )
    if base_n > 0 and min_reduction_ratio > 0.0 and reduction < min_reduction_ratio:
        reasons.append(
            f"Launch count reduction {reduction:.1%} ({base_n} -> {cand_n}) "
            f"below required minimum {min_reduction_ratio:.1%}"
        )
    return LaunchBudgetVerdict(
        passed=not reasons,
        baseline_launches=base_n,
        candidate_launches=cand_n,
        launch_reduction_ratio=round(reduction, 4),
        max_allowed_launches=max_allowed_launches,
        baseline_gpu_active_ms=base_ms,
        candidate_gpu_active_ms=cand_ms,
        reasons=reasons,
    )


__all__ = [
    "LaunchBudgetVerdict",
    "MegakernelTrack",
    "RedTeamFinding",
    "SubgraphMegakernelEligibility",
    "assess_megakernel_eligibility",
    "count_kineto_gpu_launches",
    "evaluate_launch_budget",
    "scan_pdl_and_megakernel_safety",
]

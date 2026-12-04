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

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from evolith.zstep.profiling import StepPhaseMap
from evolith.zstep.task import RedTeamFinding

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


# ---------------------------------------------------------------------------
# TKCC-3 Static PDL (`gdc_wait`) Memory-Visibility & Persistent-Kernel Auditor
# ---------------------------------------------------------------------------

_PDL_ENABLE_RE = re.compile(
    r"\b(?:"
    r"cudaLaunchAttributeProgrammaticStreamSerialization|"
    r"programmaticStreamSerializationAllowed|"
    r"programmatic_stream_serialization|"
    r"CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION|"
    r"enable_pdl\s*=\s*True|"
    r"use_pdl\s*=\s*True|"
    r"pdl_launch\s*=\s*True"
    r")\b"
)
_PDL_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"cudaTriggerProgrammaticLaunchCompletion|"
    r"griddepcontrol\.launch_dependents|"
    r"pdl_trigger"
    r")\b"
)
_PDL_WAIT_RE = re.compile(
    r"\b(?:"
    r"cudaGridDependencySynchronize|"
    r"griddepcontrol\.wait|"
    r"gdc_wait|"
    r"pdl_wait"
    r")\b"
)
_MEM_FENCE_RE = re.compile(
    r"\b(?:"
    r"__threadfence_system|"
    r"__threadfence|"
    r"st\.release|"
    r"fence\.acq_rel|"
    r"atomic_thread_fence|"
    r"tl\.debug_barrier"
    r")\b"
)
_AUX_STREAM_RE = re.compile(
    r"\b(?:cudaStreamCreate(?:WithFlags|WithPriority)?|torch\.cuda\.Stream)\s*\("
)
_STREAM_EVENT_SYNC_RE = re.compile(
    r"\b(?:cudaStreamWaitEvent|cudaStreamSynchronize|wait_stream|wait_event|record_event|synchronize)\b"
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _strip_comments_for_audit(code: str, *, is_python: bool) -> str:
    """Strip C/C++/Python comments so commented-out `// gdc_wait` cannot spoof PDL guards."""
    text = code if is_python else _BLOCK_COMMENT_RE.sub("", code)
    cleaned: list[str] = []
    for line in text.splitlines():
        if is_python:
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            line = re.sub(r"\s+#.*$", "", line)
        else:
            line = re.sub(r"//.*$", "", line)
        cleaned.append(line)
    return "\n".join(cleaned)
_GRID_SYNC_RE = re.compile(
    r"(?:\bthis_grid\s*\(\s*\)\s*\.\s*sync\s*\(\s*\)|\bcg::sync\s*\(\s*grid\b|\bcooperative_groups::sync\s*\(\s*grid\b)"
)
_COOP_LAUNCH_RE = re.compile(
    r"\b(?:cudaLaunchCooperativeKernel|cuLaunchCooperativeKernel|launch_cooperative)\b"
)
_SHARED_IPC_WRITE_RE = re.compile(
    r"\b(?:rank_shm_ptrs|pxb_hbm_ptr|my_hbm_ptr|pt_hbm_ptr|shm_ptr|ipc_ptr)\b"
)


def scan_pdl_and_megakernel_safety(
    file_path: str,
    added_code: str,
    full_file_text: str | None = None,
) -> list[RedTeamFinding]:
    """Audit SM120 PDL `gdc_wait` memory-visibility boundaries and cooperative grid-sync safety.

    Rules enforced (TKCC-3):
      1. Enabling PDL serialization without a matching `cudaGridDependencySynchronize` /
         `griddepcontrol.wait` / `gdc_wait` barrier in the edited file risks reading
         uncommitted producer memory -> blocking `async_lifetime` finding.
      2. Triggering `cudaTriggerProgrammaticLaunchCompletion` / `griddepcontrol.launch_dependents`
         on a kernel touching cross-CTA/SHM/PXB pointers without a preceding memory fence
         (`__threadfence` / `__threadfence_system` / `st.release` / `fence.acq_rel`) ->
         blocking `overwrite_war` finding.
      3. Enabling PDL alongside new auxiliary stream creation without explicit event/stream
         sync (PDL only serializes kernels within a single stream) -> blocking
         `execution_context` finding.
      4. Using cooperative grid-wide `.sync()` without `cudaLaunchCooperativeKernel` (risks
         guaranteed SM oversubscription deadlock) -> blocking `execution_context` finding.
    """
    findings: list[RedTeamFinding] = []
    if not added_code.strip():
        return findings

    is_cuda_or_py = file_path.endswith((".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".py"))
    if not is_cuda_or_py:
        return findings

    is_py = file_path.endswith(".py")
    raw_context = full_file_text if full_file_text is not None else added_code
    added_clean = _strip_comments_for_audit(added_code, is_python=is_py)
    context = _strip_comments_for_audit(raw_context, is_python=is_py)
    if not added_clean.strip():
        return findings

    pdl_enabled = bool(_PDL_ENABLE_RE.search(added_clean))
    pdl_triggered = bool(_PDL_TRIGGER_RE.search(added_clean))
    has_gdc_wait = bool(_PDL_WAIT_RE.search(context))

    # Rule 1: Dependent kernel / PDL launch enable must pair with gdc_wait visibility barrier.
    # For C++/CUDA source files where launch + kernel live together (or Python Triton kernels
    # with inline PTX/PDL), require an explicit gdc_wait barrier unless the file is purely a
    # producer-only trigger helper that never enables programmatic stream serialization on
    # a consumer launch.
    if pdl_enabled and not has_gdc_wait:
        findings.append(
            RedTeamFinding(
                category="async_lifetime",
                severity="blocking",
                file_path=file_path,
                message=(
                    "TKCC-3 PDL memory-visibility violation: programmatic stream serialization "
                    "(PDL) enabled without a corresponding `cudaGridDependencySynchronize()` / "
                    "`griddepcontrol.wait` (`gdc_wait`) barrier before dependent global-memory reads"
                ),
            )
        )

    # Rule 2: Producer trigger touching shared/SHM/PXB buffers must fence prior to trigger.
    if pdl_triggered and _SHARED_IPC_WRITE_RE.search(context):
        trigger_match = _PDL_TRIGGER_RE.search(context)
        prefix = context[: trigger_match.start()] if trigger_match else ""
        if not _MEM_FENCE_RE.search(prefix):
            findings.append(
                RedTeamFinding(
                    category="overwrite_war",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "TKCC-3 PDL producer ordering violation: "
                        "`cudaTriggerProgrammaticLaunchCompletion` / `griddepcontrol.launch_dependents` "
                        "invoked on SHM/PXB/IPC path without a preceding memory fence "
                        "(`__threadfence[_system]` / `st.release` / `fence.acq_rel`)"
                    ),
                )
            )

    # Rule 3: PDL is single-stream; pairing PDL with unsynchronized aux stream breaks ordering.
    if (pdl_enabled or pdl_triggered) and _AUX_STREAM_RE.search(added_clean):
        if not _STREAM_EVENT_SYNC_RE.search(context):
            findings.append(
                RedTeamFinding(
                    category="execution_context",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "TKCC-3 PDL stream violation: PDL only serializes kernels within the same "
                        "CUDA stream; auxiliary stream created alongside PDL without explicit "
                        "Event/wait_stream synchronization"
                    ),
                )
            )

    # Rule 4: Persistent/megakernel cooperative grid sync requires cooperative launch API.
    if _GRID_SYNC_RE.search(added_clean) and not _COOP_LAUNCH_RE.search(context):
        findings.append(
            RedTeamFinding(
                category="execution_context",
                severity="blocking",
                file_path=file_path,
                message=(
                    "Megakernel deadlock risk: `this_grid().sync()` used without "
                    "`cudaLaunchCooperativeKernel` (exceeding resident SM CTA capacity will deadlock)"
                ),
            )
        )

    return findings

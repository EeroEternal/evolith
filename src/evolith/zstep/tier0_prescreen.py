"""Tier-0 Mini-Stack Fast Pre-Screen contract & eligibility gate (Issue #7 TKCC-2).

Accelerates pre-screen rejection of broken or negative-ROI candidates before
committing to full 475 GiB 8xGPU cold-container weight loading.

Governing invariant (`AGENTS.md`):
  Tier-0 Mini-Stack is STRICTLY a Pre-Screen Accelerator. Passing Tier-0 NEVER
  approves a candidate for promotion (`cold_verify_required` is immutable `True`);
  every candidate promoted to `ACCEPTED` MUST still pass isolated cold-container
  3-round interleaved `Verify`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from evolith.zstep.task import PatchStats


class Tier0MiniStackSpec(BaseModel):
    """Representative multi-layer slice for fast GPU pre-screen (Dense + MoE + MLA + SWA + Engram)."""

    representative_layers: tuple[int, ...] = (0, 1, 2, 14, 24, 39)
    min_speedup_ratio: float = Field(default=1.005, gt=0.0)
    require_cuda_graph_capture: bool = True
    require_zero_triton_recompilations: bool = True
    require_exact_greedy_match: bool = True
    cold_verify_required: Literal[True] = True


class Tier0Eligibility(BaseModel):
    eligible: bool
    mode: Literal["persistent_worker_python_only", "cold_container_required"]
    reason: str
    touched_rust_files: tuple[str, ...] = ()
    touched_worker_files: tuple[str, ...] = ()


class Tier0MiniStackMetrics(BaseModel):
    cuda_graph_captured: bool
    triton_recompilations: int = Field(ge=0)
    greedy_exact_match_rate: float = Field(ge=0.0, le=1.0)
    baseline_step_ms: float = Field(gt=0.0)
    candidate_step_ms: float = Field(gt=0.0)
    peak_vram_mib: float | None = Field(default=None, gt=0.0)


class Tier0MiniStackDecision(BaseModel):
    passed_prescreen: bool
    speedup_ratio: float
    proceed_to_cold_verify: bool
    cold_verify_required: Literal[True] = True
    reasons: list[str] = Field(default_factory=list)


def evaluate_tier0_eligibility(patch_stats: PatchStats) -> Tier0Eligibility:
    """Classify whether a candidate patch can use persistent-worker Tier-0 pre-screen.

    Only pure `worker/zstep_worker/` Python/kernel patches are eligible to reuse a
    warm weight-resident worker for pre-screen. Any Rust (`crates/`), Cargo, or
    build-script mutation MUST use a fresh cold container build.
    """
    changed = tuple(sorted(set(patch_stats.changed_files)))
    if not changed:
        return Tier0Eligibility(
            eligible=False,
            mode="cold_container_required",
            reason="Empty changed_files; refusing persistent-worker fast path",
        )
    rust_files = tuple(f for f in changed if f.startswith("crates/") or f.endswith((".rs", "Cargo.toml")))
    worker_files = tuple(f for f in changed if f.startswith("worker/zstep_worker/"))
    other_files = tuple(f for f in changed if f not in rust_files and f not in worker_files)

    if rust_files or other_files:
        return Tier0Eligibility(
            eligible=False,
            mode="cold_container_required",
            reason=(
                "Patch touches Rust/non-worker files "
                f"{list(rust_files + other_files)}; requires full cold-container build"
            ),
            touched_rust_files=rust_files,
            touched_worker_files=worker_files,
        )
    return Tier0Eligibility(
        eligible=True,
        mode="persistent_worker_python_only",
        reason=(
            f"Pure worker/zstep_worker/ patch ({len(worker_files)} file(s)); "
            "eligible for Tier-0 persistent-worker pre-screen (cold Verify still mandatory)"
        ),
        touched_rust_files=(),
        touched_worker_files=worker_files,
    )


def evaluate_tier0_ministack_decision(
    metrics: Tier0MiniStackMetrics,
    spec: Tier0MiniStackSpec | None = None,
) -> Tier0MiniStackDecision:
    """Fail-closed Tier-0 Mini-Stack pre-screen evaluator."""
    cfg = spec or Tier0MiniStackSpec()
    reasons: list[str] = []
    speedup = metrics.baseline_step_ms / metrics.candidate_step_ms

    if cfg.require_cuda_graph_capture and not metrics.cuda_graph_captured:
        reasons.append(
            "[TKCC-2-01] Tier-0 mini-stack CUDAGraph capture failed "
            "| breaks low-latency decode graph invariant"
        )
    if cfg.require_zero_triton_recompilations and metrics.triton_recompilations > 0:
        reasons.append(
            f"[TKCC-2-02] Tier-0 observed {metrics.triton_recompilations} runtime Triton recompilation(s) "
            "| violates zero-recompilation hot-path gate"
        )
    if cfg.require_exact_greedy_match and metrics.greedy_exact_match_rate < 1.0:
        reasons.append(
            f"[TKCC-2-03] Tier-0 greedy exact match rate {metrics.greedy_exact_match_rate:.4f} < 1.0 "
            "| numerical/routing regression detected before full-model load"
        )
    if speedup < cfg.min_speedup_ratio:
        reasons.append(
            f"[TKCC-2-04] Tier-0 paired speedup {speedup:.4f}x < min {cfg.min_speedup_ratio:.4f}x "
            "| pruning negative/flat ROI candidate before 475 GiB cold verify"
        )

    passed = len(reasons) == 0
    return Tier0MiniStackDecision(
        passed_prescreen=passed,
        speedup_ratio=round(speedup, 4),
        proceed_to_cold_verify=passed,
        cold_verify_required=True,
        reasons=reasons,
    )

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from evolith.core.register_wall import (
    KernelRegisterAudit,
    format_register_wall_guidance,
    parse_ptxas_verbose_log,
    recommend_attention_register_strategy,
)
from evolith.core.topology import PrecisionTrack
from evolith.hardware import HardwareSkillPack, resolve_accelerator_by_arch, resolve_skill_pack
from evolith.model_families import get_model_family
from evolith.xengine.critical_path import (
    CTACriticalPathMap,
    format_cta_critical_path_card,
    parse_cta_critical_path_payload,
)
from evolith.xengine.hardware import XEngineDeploymentProfile

CANONICAL_PHASE_IDS: tuple[str, ...] = (
    "collectives",
    "moe_gemm",
    "mla_swa_attn",
    "epilogue_norm",
    "launch_gap",
)

_PHASE_KERNEL_PATTERNS: dict[str, tuple[str, ...]] = {
    "collectives": (
        "nccl",
        "allreduce",
        "all_reduce",
        "allgather",
        "all_gather",
        "reduce_scatter",
        "shm_v5",
        "pxb",
        "p2p",
        "collective",
    ),
    "moe_gemm": (
        "moe",
        "expert",
        "router",
        "megagate",
        "grouped_gemm",
        "grouped_mm",
        "cutlass",
        "b12x",
        "gemm",
        "gemv",
        "cublas",
        "matmul",
    ),
    "mla_swa_attn": (
        "mla",
        "swa",
        "attn",
        "attention",
        "flash",
        "sdpa",
        "indexer",
        "topk",
        "radix",
        "kv_cache",
    ),
    "epilogue_norm": (
        "rmsnorm",
        "layernorm",
        "norm",
        "rope",
        "silu",
        "swiglu",
        "quant",
        "dequant",
        "fp8",
        "mxfp4",
        "mhc",
        "engram",
        "epilogue",
        "residual",
    ),
    "launch_gap": (
        "launch_gap",
        "launch",
        "cuda_launch",
        "cudalaunch",
        "streamsync",
        "host_staging",
        "scheduler",
        "graph_bubble",
        "idle",
    ),
}


def _default_phase_roots(
    phase_id: str,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    *,
    skill_pack: HardwareSkillPack | None = None,
) -> tuple[str, ...]:
    if skill_pack is not None and phase_id in skill_pack.phase_roots_override:
        return skill_pack.phase_roots_override[phase_id]
    kdir = (
        skill_pack.kernel_backend_dir.rstrip("/")
        if skill_pack is not None and skill_pack.kernel_backend_dir
        else kernel_backend_dir.rstrip("/")
    )
    mapping: dict[str, tuple[str, ...]] = {
        "collectives": (
            f"{kdir}/shm_allreduce.py",
            f"{kdir}/csrc/shm_allreduce.cpp",
            f"{kdir}/csrc/shm_allreduce_kernels.cu",
        ),
        "moe_gemm": (
            f"{kdir}/dsv41_native_ops.py",
            f"{kdir}/moe_router.py",
            f"{kdir}/moe_kernels.py",
        ),
        "mla_swa_attn": (
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
            "worker/xengine_worker/spec_decode.py",
        ),
        "epilogue_norm": (
            "worker/xengine_worker/kv_dram_tier.py",
            "worker/xengine_worker/env_config.py",
            "worker/xengine_worker/runtime_loop.py",
            "worker/xengine_worker/cuda_driver.py",
            "worker/xengine_worker/p2p_probe.py",
        ),
        "launch_gap": (
            "crates/xe-scheduler/src",
            "crates/xe-kv/src",
            "crates/xe-server/src/serve.rs",
            "crates/xe-server/src/serve",
        ),
    }
    return mapping.get(phase_id, ())


def _default_phase_niche(phase_id: str) -> str:
    plane = "l2_scheduler" if phase_id == "launch_gap" else "l1_kernel"
    return f"(plane={plane},focus=phase_{phase_id})"


def _paths_overlap(path_a: str, path_b: str) -> bool:
    pa = PurePosixPath(path_a)
    pb = PurePosixPath(path_b)
    return pa == pb or pa in pb.parents or pb in pa.parents


def _intersect_roots_with_allowed(
    candidate_roots: tuple[str, ...],
    allowed_roots: tuple[str, ...],
) -> tuple[str, ...]:
    if not allowed_roots:
        return candidate_roots
    matched: list[str] = []
    for cand in candidate_roots:
        pc = PurePosixPath(cand)
        for allow in allowed_roots:
            pa = PurePosixPath(allow)
            if pc == pa or pa in pc.parents:
                # Candidate root is equal to or narrower than an allowed root.
                if cand not in matched:
                    matched.append(cand)
            elif pc in pa.parents:
                # Allowed root is narrower than the candidate root; stay inside allowlist.
                if allow not in matched:
                    matched.append(allow)
    return tuple(matched)


class PhaseSlice(BaseModel):
    """Single profiled phase inside an inference step (TKCC-4 / Divide-and-Conquer)."""

    phase_id: str
    duration_ms: float = Field(ge=0.0)
    cost_share: float = Field(ge=0.0, le=1.0)
    niche_key: str
    suggested_roots: tuple[str, ...] = ()
    evidence: str = ""
    amdahl_eligible: bool = True


class PhaseWorkloadSpec(BaseModel):
    """Per-phase bytes moved and dense Tensor FLOPs per GPU per inference step."""

    phase_id: str
    bytes_moved: float = Field(default=0.0, ge=0.0)
    flops: float = Field(default=0.0, ge=0.0)
    practical_bw_eff: float | None = Field(default=None, gt=0.0, le=1.0)
    practical_compute_eff: float | None = Field(default=None, gt=0.0, le=1.0)


class PhaseCeilingEstimate(BaseModel):
    """Per-phase roofline floor and recoverable latency headroom."""

    phase_id: str
    observed_ms: float = Field(ge=0.0)
    compute_floor_ms: float = Field(ge=0.0)
    memory_floor_ms: float = Field(ge=0.0)
    floor_ms: float = Field(ge=0.0)
    recoverable_ms: float = Field(ge=0.0)
    efficiency_ratio: float = Field(ge=0.0, le=1.0)
    bound_regime: Literal["memory_bound", "compute_bound", "overhead_bound", "unknown"]
    bw_utilization_pct: float = Field(default=0.0, ge=0.0)


class StepCeilingModel(BaseModel):
    """3-Factor Roofline Ceiling Cost Model (algorithm × kernel × overhead).

    Decomposes end-to-end throughput headroom into three orthogonal multipliers:
      Ceiling = (tau_best / tau) * (T_prof / T_floor) * (T_step / T_prof)
    where T_floor uses practical hardware ceilings (60% dense Tensor FLOPs,
    90% HBM/GDDR bandwidth) so agents prioritize the largest real gap instead
    of micro-tuning kernels already near the memory bandwidth wall.
    """

    hardware_arch: str
    peak_hbm_bw_gb_s: float = Field(gt=0.0)
    peak_dense_bf16_tflops: float = Field(gt=0.0)
    step_wall_ms: float = Field(ge=0.0)
    profiled_kernel_ms: float = Field(ge=0.0)
    roofline_floor_ms: float = Field(ge=0.0)
    observed_tau: float = Field(default=1.0, gt=0.0)
    target_tau: float = Field(default=1.0, gt=0.0)
    algorithm_factor: float = Field(default=1.0, ge=1.0)
    kernel_factor: float = Field(default=1.0, ge=1.0)
    overhead_factor: float = Field(default=1.0, ge=1.0)
    total_ceiling_multiplier: float = Field(default=1.0, ge=1.0)
    dominant_gap: Literal["algorithmic_tau", "kernel_roofline", "host_overhead", "near_floor"]
    phase_estimates: tuple[PhaseCeilingEstimate, ...] = ()
    modeled_kernel_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    guidance: str = ""


class StepPhaseMap(BaseModel):
    """Whole-step latency attribution across inference phases."""

    source: str
    total_step_ms: float = Field(ge=0.0)
    gpu_active_ms: float | None = None
    cpu_wall_ms: float | None = None
    launch_gap_share: float | None = None
    phases: tuple[PhaseSlice, ...] = ()
    ceiling_model: StepCeilingModel | None = None

    def select_orthogonal_fanout_phases(
        self,
        *,
        fanout: int,
        allowed_roots: tuple[str, ...],
        blocked_niches: dict[str, list[str]] | set[str] | None = None,
        min_cost_share: float = 0.05,
        rank_by_ceiling_headroom: bool = True,
    ) -> list[PhaseSlice]:
        """Select up to `fanout` Amdahl-eligible phases with strictly disjoint source roots.

        When `self.ceiling_model` supplies per-phase roofline estimates and
        `rank_by_ceiling_headroom=True`, phases are ranked by recoverable latency
        headroom (`recoverable_ms`) so divide-and-conquer workers attack phases
        furthest from the hardware roofline rather than phases already near the
        HBM bandwidth wall.
        """
        if fanout <= 0:
            return []
        blocked_set: set[str] = (
            set(blocked_niches.keys())
            if isinstance(blocked_niches, dict)
            else set(blocked_niches or ())
        )
        headroom_by_phase: dict[str, float] = {}
        if rank_by_ceiling_headroom and self.ceiling_model is not None:
            for est in self.ceiling_model.phase_estimates:
                if est.bound_regime != "unknown":
                    headroom_by_phase[est.phase_id] = est.recoverable_ms

        def _priority_key(phase: PhaseSlice) -> tuple[float, float]:
            if headroom_by_phase and phase.phase_id in headroom_by_phase:
                return (headroom_by_phase[phase.phase_id], phase.cost_share)
            if headroom_by_phase:
                return (phase.duration_ms, phase.cost_share)
            return (phase.cost_share, phase.duration_ms)

        selected: list[PhaseSlice] = []
        claimed_roots: list[str] = []
        for phase in sorted(self.phases, key=_priority_key, reverse=True):
            if len(selected) >= fanout:
                break
            if phase.cost_share < min_cost_share:
                continue
            if phase.niche_key in blocked_set:
                continue
            scoped_roots = _intersect_roots_with_allowed(phase.suggested_roots, allowed_roots)
            disjoint_roots = tuple(
                root
                for root in scoped_roots
                if not any(_paths_overlap(root, claimed) for claimed in claimed_roots)
            )
            if not disjoint_roots:
                continue
            claimed_roots.extend(disjoint_roots)
            selected.append(
                phase.model_copy(
                    update={
                        "suggested_roots": disjoint_roots,
                        "amdahl_eligible": phase.cost_share >= min_cost_share,
                    }
                )
            )
        return selected


def compute_step_ceiling_model(
    phase_map: StepPhaseMap,
    *,
    hardware_arch: str = "sm120",
    phase_workloads: dict[str, PhaseWorkloadSpec] | list[PhaseWorkloadSpec] | None = None,
    observed_tau: float = 1.0,
    target_tau: float | None = None,
    peak_hbm_bw_gb_s: float | None = None,
    peak_dense_bf16_tflops: float | None = None,
    practical_bw_eff: float | None = None,
    practical_compute_eff: float | None = None,
) -> StepCeilingModel:
    """Compute the 3-factor Roofline Ceiling Cost Model from a measured `StepPhaseMap`."""
    try:
        microarch = resolve_accelerator_by_arch(hardware_arch).microarch
    except KeyError:
        microarch = resolve_accelerator_by_arch("sm120").microarch

    bw_peak = float(peak_hbm_bw_gb_s) if peak_hbm_bw_gb_s is not None else microarch.peak_hbm_bw_gb_s
    tflops_peak = (
        float(peak_dense_bf16_tflops)
        if peak_dense_bf16_tflops is not None
        else microarch.peak_dense_bf16_tflops
    )
    bw_eff_default = (
        float(practical_bw_eff) if practical_bw_eff is not None else microarch.practical_bw_eff
    )
    comp_eff_default = (
        float(practical_compute_eff)
        if practical_compute_eff is not None
        else microarch.practical_compute_eff
    )

    workload_map: dict[str, PhaseWorkloadSpec] = {}
    if isinstance(phase_workloads, dict):
        workload_map = dict(phase_workloads)
    elif isinstance(phase_workloads, list):
        workload_map = {spec.phase_id: spec for spec in phase_workloads}

    step_wall_ms = float(phase_map.total_step_ms)
    launch_gap_ms = sum(
        float(p.duration_ms) for p in phase_map.phases if p.phase_id == "launch_gap"
    )
    if phase_map.gpu_active_ms is not None and phase_map.gpu_active_ms > 0.0:
        profiled_kernel_ms = min(step_wall_ms, float(phase_map.gpu_active_ms))
    else:
        profiled_kernel_ms = max(0.0, step_wall_ms - launch_gap_ms)
    if profiled_kernel_ms <= 0.0:
        profiled_kernel_ms = step_wall_ms

    eff_obs_tau = max(1e-6, float(observed_tau))
    eff_target_tau = max(eff_obs_tau, float(target_tau) if target_tau is not None else eff_obs_tau)
    algorithm_factor = max(1.0, eff_target_tau / eff_obs_tau)
    overhead_factor = (
        max(1.0, step_wall_ms / profiled_kernel_ms) if profiled_kernel_ms > 0.0 else 1.0
    )

    estimates: list[PhaseCeilingEstimate] = []
    modeled_gpu_ms = 0.0
    total_gpu_phase_ms = 0.0
    effective_floor_sum_ms = 0.0

    for phase in phase_map.phases:
        obs_ms = float(phase.duration_ms)
        if phase.phase_id == "launch_gap":
            estimates.append(
                PhaseCeilingEstimate(
                    phase_id=phase.phase_id,
                    observed_ms=round(obs_ms, 4),
                    compute_floor_ms=0.0,
                    memory_floor_ms=0.0,
                    floor_ms=0.0,
                    recoverable_ms=round(obs_ms, 4),
                    efficiency_ratio=0.0,
                    bound_regime="overhead_bound",
                    bw_utilization_pct=0.0,
                )
            )
            continue

        total_gpu_phase_ms += obs_ms
        spec = workload_map.get(phase.phase_id)
        if spec is None or (spec.bytes_moved <= 0.0 and spec.flops <= 0.0):
            effective_floor_sum_ms += obs_ms
            estimates.append(
                PhaseCeilingEstimate(
                    phase_id=phase.phase_id,
                    observed_ms=round(obs_ms, 4),
                    compute_floor_ms=0.0,
                    memory_floor_ms=0.0,
                    floor_ms=round(obs_ms, 4),
                    recoverable_ms=0.0,
                    efficiency_ratio=1.0 if obs_ms > 0.0 else 0.0,
                    bound_regime="unknown",
                    bw_utilization_pct=0.0,
                )
            )
            continue

        modeled_gpu_ms += obs_ms
        p_bw_eff = spec.practical_bw_eff if spec.practical_bw_eff is not None else bw_eff_default
        p_comp_eff = (
            spec.practical_compute_eff if spec.practical_compute_eff is not None else comp_eff_default
        )
        mem_floor_ms = (
            spec.bytes_moved / (bw_peak * p_bw_eff * 1e6) if spec.bytes_moved > 0.0 else 0.0
        )
        comp_floor_ms = (
            spec.flops / (tflops_peak * p_comp_eff * 1e9) if spec.flops > 0.0 else 0.0
        )
        floor_ms = max(mem_floor_ms, comp_floor_ms)
        effective_floor = min(obs_ms, floor_ms) if obs_ms > 0.0 else 0.0
        effective_floor_sum_ms += effective_floor
        recoverable_ms = max(0.0, obs_ms - floor_ms)
        eff_ratio = min(1.0, floor_ms / obs_ms) if obs_ms > 0.0 else 0.0
        bound: Literal["memory_bound", "compute_bound", "overhead_bound", "unknown"] = (
            "memory_bound" if mem_floor_ms >= comp_floor_ms else "compute_bound"
        )
        achieved_bw_gb_s = (spec.bytes_moved / (obs_ms * 1e6)) if (obs_ms > 0.0 and spec.bytes_moved > 0.0) else 0.0
        bw_util_pct = (achieved_bw_gb_s / bw_peak) * 100.0 if bw_peak > 0.0 else 0.0
        estimates.append(
            PhaseCeilingEstimate(
                phase_id=phase.phase_id,
                observed_ms=round(obs_ms, 4),
                compute_floor_ms=round(comp_floor_ms, 4),
                memory_floor_ms=round(mem_floor_ms, 4),
                floor_ms=round(floor_ms, 4),
                recoverable_ms=round(recoverable_ms, 4),
                efficiency_ratio=round(eff_ratio, 4),
                bound_regime=bound,
                bw_utilization_pct=round(bw_util_pct, 2),
            )
        )

    unattributed_gpu_ms = max(0.0, profiled_kernel_ms - total_gpu_phase_ms)
    roofline_floor_ms = effective_floor_sum_ms + unattributed_gpu_ms
    kernel_factor = (
        max(1.0, profiled_kernel_ms / roofline_floor_ms)
        if roofline_floor_ms > 0.0 and profiled_kernel_ms > 0.0
        else 1.0
    )
    total_ceiling = algorithm_factor * kernel_factor * overhead_factor
    coverage = (
        min(1.0, modeled_gpu_ms / profiled_kernel_ms) if profiled_kernel_ms > 0.0 else 0.0
    )

    factors: list[tuple[float, Literal["algorithmic_tau", "kernel_roofline", "host_overhead"]]] = [
        (algorithm_factor, "algorithmic_tau"),
        (kernel_factor, "kernel_roofline"),
        (overhead_factor, "host_overhead"),
    ]
    top_val, top_gap = max(factors, key=lambda pair: pair[0])
    dominant_gap: Literal["algorithmic_tau", "kernel_roofline", "host_overhead", "near_floor"]
    if top_val < 1.15:
        dominant_gap = "near_floor"
        guidance = (
            "All measured factors are within 15% of practical hardware/algorithm floors; "
            "avoid micro-tuning saturated kernels and instead reduce HBM weight bytes or raise accepted tokens per step."
        )
    elif top_gap == "host_overhead":
        dominant_gap = "host_overhead"
        guidance = (
            f"Host/launch overhead dominates ({overhead_factor:.2f}x gap: "
            f"step={step_wall_ms:.2f}ms vs GPU active={profiled_kernel_ms:.2f}ms); "
            "eliminate CPU syncs/Python dispatch bubbles and capture full-step CUDAGraphs."
        )
    elif top_gap == "kernel_roofline":
        dominant_gap = "kernel_roofline"
        top_phase = max(
            (e for e in estimates if e.bound_regime in ("memory_bound", "compute_bound")),
            key=lambda e: e.recoverable_ms,
            default=None,
        )
        phase_hint = (
            f" Highest recoverable phase: `{top_phase.phase_id}` "
            f"({top_phase.observed_ms:.2f}ms vs {top_phase.floor_ms:.2f}ms floor, "
            f"{top_phase.bound_regime}, BW={top_phase.bw_utilization_pct:.1f}%)."
            if top_phase is not None
            else ""
        )
        guidance = (
            f"GPU kernel roofline inefficiency dominates ({kernel_factor:.2f}x gap: "
            f"active={profiled_kernel_ms:.2f}ms vs floor={roofline_floor_ms:.2f}ms).{phase_hint}"
        )
    else:
        dominant_gap = "algorithmic_tau"
        guidance = (
            f"Speculative acceptance ceiling dominates ({algorithm_factor:.2f}x gap: "
            f"tau={eff_obs_tau:.2f} vs target={eff_target_tau:.2f}); "
            "prioritize tree verification, drafter quality, or wider candidate verification."
        )

    return StepCeilingModel(
        hardware_arch=hardware_arch,
        peak_hbm_bw_gb_s=round(bw_peak, 2),
        peak_dense_bf16_tflops=round(tflops_peak, 2),
        step_wall_ms=round(step_wall_ms, 4),
        profiled_kernel_ms=round(profiled_kernel_ms, 4),
        roofline_floor_ms=round(roofline_floor_ms, 4),
        observed_tau=round(eff_obs_tau, 4),
        target_tau=round(eff_target_tau, 4),
        algorithm_factor=round(algorithm_factor, 4),
        kernel_factor=round(kernel_factor, 4),
        overhead_factor=round(overhead_factor, 4),
        total_ceiling_multiplier=round(total_ceiling, 4),
        dominant_gap=dominant_gap,
        phase_estimates=tuple(estimates),
        modeled_kernel_coverage=round(coverage, 4),
        guidance=guidance,
    )


def format_ceiling_model_card(model: StepCeilingModel) -> str:
    """Format a compact 3-factor Roofline Ceiling Cost Model card for proposer prompts."""
    lines = [
        f"  - [3-Factor Roofline Ceiling Model] ({model.hardware_arch}, "
        f"peak_bw={model.peak_hbm_bw_gb_s:.0f} GB/s, peak_bf16={model.peak_dense_bf16_tflops:.0f} TFLOPS):",
        f"    * Total Ceiling = {model.total_ceiling_multiplier:.2f}x = "
        f"algorithm({model.algorithm_factor:.2f}x; tau={model.observed_tau:.2f}->{model.target_tau:.2f}) x "
        f"kernel({model.kernel_factor:.2f}x; prof={model.profiled_kernel_ms:.2f}ms/floor={model.roofline_floor_ms:.2f}ms, "
        f"coverage={model.modeled_kernel_coverage:.0%}) x "
        f"overhead({model.overhead_factor:.2f}x; step={model.step_wall_ms:.2f}ms/prof={model.profiled_kernel_ms:.2f}ms)",
        f"    * Dominant Gap: `{model.dominant_gap}` -> {model.guidance}",
    ]
    ranked = sorted(
        (e for e in model.phase_estimates if e.recoverable_ms > 0.0),
        key=lambda e: e.recoverable_ms,
        reverse=True,
    )
    for est in ranked[:4]:
        bw_note = f", bw_util={est.bw_utilization_pct:.1f}%" if est.bw_utilization_pct > 0.0 else ""
        lines.append(
            f"    * `{est.phase_id}`: obs={est.observed_ms:.2f}ms, floor={est.floor_ms:.2f}ms, "
            f"recoverable={est.recoverable_ms:.2f}ms ({est.bound_regime}{bw_note})"
        )
    return "\n".join(lines)


# Classification precedence: specific semantic phases (`collectives`, `mla_swa_attn`) MUST be checked
# before generic GEMM/CUTLASS patterns because FlashAttention/MLA C++ template instantiations
# frequently embed `cutlass::` or `gemm` inside their template arguments.
_CLASSIFICATION_ORDER: tuple[str, ...] = (
    "collectives",
    "mla_swa_attn",
    "moe_gemm",
    "epilogue_norm",
    "launch_gap",
)


def _classify_op_name(
    name: str,
    *,
    skill_pack: HardwareSkillPack | None = None,
) -> str:
    low = name.lower()
    if skill_pack is not None and skill_pack.phase_kernel_patterns:
        for phase_id in _CLASSIFICATION_ORDER:
            extra = skill_pack.phase_kernel_patterns.get(phase_id, ())
            if extra and any(tok.lower() in low for tok in extra):
                return phase_id
    for phase_id in _CLASSIFICATION_ORDER:
        if any(tok in low for tok in _PHASE_KERNEL_PATTERNS[phase_id]):
            return phase_id
    return "epilogue_norm"


def _merge_interval_union_us(intervals: list[tuple[float, float]]) -> float:
    """Compute total union duration across possibly overlapping GPU kernel intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: pair[0])
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _normalize_phase_slices(
    raw_items: list[dict[str, Any]],
    *,
    source: str,
    cpu_wall_ms: float | None = None,
    gpu_active_ms: float | None = None,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    skill_pack: HardwareSkillPack | None = None,
    amdahl_floor: float = 0.05,
) -> StepPhaseMap | None:
    if not raw_items:
        return None
    merged: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        pid = str(item.get("phase_id") or "").strip()
        if not pid:
            continue
        dur = max(0.0, float(item.get("duration_ms") or 0.0))
        share = item.get("cost_share")
        roots = tuple(
            str(r).strip() for r in (item.get("roots") or ()) if str(r).strip()
        )
        ev = str(item.get("evidence") or "").strip()
        niche = str(item.get("niche_key") or "").strip()
        if pid in merged:
            merged[pid]["duration_ms"] += dur
            if roots:
                merged[pid]["roots"] = tuple(dict.fromkeys([*merged[pid]["roots"], *roots]))
            if ev and ev not in merged[pid]["evidence"]:
                merged[pid]["evidence"] = (
                    f"{merged[pid]['evidence']}; {ev}" if merged[pid]["evidence"] else ev
                )
        else:
            merged[pid] = {
                "phase_id": pid,
                "duration_ms": dur,
                "explicit_share": float(share) if isinstance(share, (int, float)) else None,
                "roots": roots
                or _default_phase_roots(
                    pid, kernel_backend_dir=kernel_backend_dir, skill_pack=skill_pack
                ),
                "niche_key": niche or _default_phase_niche(pid),
                "evidence": ev,
            }

    if (
        cpu_wall_ms is not None
        and gpu_active_ms is not None
        and cpu_wall_ms > gpu_active_ms
        and "launch_gap" not in merged
    ):
        gap_ms = max(0.0, cpu_wall_ms - gpu_active_ms)
        merged["launch_gap"] = {
            "phase_id": "launch_gap",
            "duration_ms": gap_ms,
            "explicit_share": None,
            "roots": _default_phase_roots("launch_gap", kernel_backend_dir=kernel_backend_dir),
            "niche_key": _default_phase_niche("launch_gap"),
            "evidence": f"cpu_wall({cpu_wall_ms:.2f}ms) - gpu_active({gpu_active_ms:.2f}ms)",
        }

    total_ms = sum(float(v["duration_ms"]) for v in merged.values())
    if total_ms <= 0.0:
        total_explicit = sum(
            max(0.0, float(v["explicit_share"]))
            for v in merged.values()
            if v["explicit_share"] is not None
        )
        if total_explicit <= 0.0:
            return None
        for v in merged.values():
            exp_share = max(0.0, float(v["explicit_share"] or 0.0))
            v["cost_share"] = exp_share / total_explicit
        total_ms = float(cpu_wall_ms or gpu_active_ms or 0.0)
    else:
        for v in merged.values():
            v["cost_share"] = float(v["duration_ms"]) / total_ms

    slices = tuple(
        sorted(
            (
                PhaseSlice(
                    phase_id=str(v["phase_id"]),
                    duration_ms=round(float(v["duration_ms"]), 4),
                    cost_share=round(min(1.0, max(0.0, float(v["cost_share"]))), 4),
                    niche_key=str(v["niche_key"]),
                    suggested_roots=tuple(v["roots"]),
                    evidence=str(v["evidence"]),
                    amdahl_eligible=float(v["cost_share"]) >= amdahl_floor,
                )
                for v in merged.values()
                if float(v["cost_share"]) > 0.0
            ),
            key=lambda s: s.cost_share,
            reverse=True,
        )
    )
    if not slices:
        return None
    launch_slice = next((s for s in slices if s.phase_id == "launch_gap"), None)
    return StepPhaseMap(
        source=source,
        total_step_ms=round(total_ms, 4),
        gpu_active_ms=round(gpu_active_ms, 4) if gpu_active_ms is not None else None,
        cpu_wall_ms=round(cpu_wall_ms, 4) if cpu_wall_ms is not None else None,
        launch_gap_share=launch_slice.cost_share if launch_slice is not None else None,
        phases=slices,
    )


def parse_kineto_phase_profile(
    payload: dict[str, Any],
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    source: str = "kineto_profile",
    skill_pack: HardwareSkillPack | None = None,
) -> StepPhaseMap | None:
    """Parse Kineto/CUPTI Chrome trace events or pre-aggregated step phase JSON into `StepPhaseMap`."""
    if not isinstance(payload, dict):
        return None
    eff_kdir = (
        skill_pack.kernel_backend_dir
        if skill_pack is not None and skill_pack.kernel_backend_dir
        else kernel_backend_dir
    )

    cpu_wall_ms = (
        float(payload["cpu_wall_ms"])
        if isinstance(payload.get("cpu_wall_ms"), (int, float))
        else None
    )
    gpu_active_ms = (
        float(payload["gpu_active_ms"])
        if isinstance(payload.get("gpu_active_ms"), (int, float))
        else None
    )

    phases_raw = payload.get("phases")
    if isinstance(phases_raw, dict) and phases_raw:
        items: list[dict[str, Any]] = []
        for pid, val in phases_raw.items():
            if isinstance(val, (int, float)):
                items.append(
                    {
                        "phase_id": str(pid),
                        "duration_ms": float(val),
                        "evidence": f"{source}:{pid}={float(val):.3f}ms",
                    }
                )
            elif isinstance(val, dict):
                items.append(
                    {
                        "phase_id": str(pid),
                        "duration_ms": float(val.get("duration_ms") or val.get("ms") or 0.0),
                        "cost_share": val.get("cost_share", val.get("share")),
                        "roots": val.get("roots") or val.get("suggested_roots") or (),
                        "niche_key": val.get("niche_key", ""),
                        "evidence": str(val.get("evidence") or f"{source}:{pid}"),
                    }
                )
        return _normalize_phase_slices(
            items,
            source=source,
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )

    if isinstance(phases_raw, list) and phases_raw:
        items = []
        for entry in phases_raw:
            if not isinstance(entry, dict):
                continue
            pid = str(entry.get("phase_id") or entry.get("name") or "").strip()
            if not pid:
                continue
            items.append(
                {
                    "phase_id": pid,
                    "duration_ms": float(entry.get("duration_ms") or entry.get("ms") or 0.0),
                    "cost_share": entry.get("cost_share", entry.get("share")),
                    "roots": entry.get("roots") or entry.get("suggested_roots") or (),
                    "niche_key": entry.get("niche_key", ""),
                    "evidence": str(entry.get("evidence") or f"{source}:{pid}"),
                }
            )
        return _normalize_phase_slices(
            items,
            source=source,
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )

    trace_events = payload.get("traceEvents")
    if isinstance(trace_events, list) and trace_events:
        bucket_us: dict[str, float] = {}
        gpu_intervals: list[tuple[float, float]] = []
        gpu_min_ts: float | None = None
        gpu_max_end: float | None = None
        gpu_total_us = 0.0
        runtime_launch_us = 0.0
        for ev in trace_events:
            if not isinstance(ev, dict):
                continue
            if str(ev.get("ph", "X")) != "X":
                continue
            dur_us = float(ev.get("dur") or 0.0)
            if dur_us <= 0.0:
                continue
            cat = str(ev.get("cat") or "").lower()
            name = str(ev.get("name") or "")
            if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel", "hip_kernel", "metal_kernel"):
                pid = _classify_op_name(name, skill_pack=skill_pack)
                bucket_us[pid] = bucket_us.get(pid, 0.0) + dur_us
                gpu_total_us += dur_us
                ts = ev.get("ts")
                if isinstance(ts, (int, float)):
                    ts_f = float(ts)
                    end_f = ts_f + dur_us
                    gpu_intervals.append((ts_f, end_f))
                    gpu_min_ts = ts_f if gpu_min_ts is None else min(gpu_min_ts, ts_f)
                    gpu_max_end = end_f if gpu_max_end is None else max(gpu_max_end, end_f)
            elif "launch" in name.lower() or "sync" in name.lower():
                runtime_launch_us += dur_us

        union_gpu_us = _merge_interval_union_us(gpu_intervals) if gpu_intervals else gpu_total_us
        if gpu_active_ms is None and union_gpu_us > 0.0:
            gpu_active_ms = union_gpu_us / 1000.0
        if (
            cpu_wall_ms is None
            and gpu_min_ts is not None
            and gpu_max_end is not None
            and gpu_max_end > gpu_min_ts
        ):
            cpu_wall_ms = (gpu_max_end - gpu_min_ts) / 1000.0

        # Prefer measured GPU-idle wall-clock bubble (`cpu_wall_ms - gpu_active_ms`) over partial
        # `cudaLaunchKernel` runtime durations so Python eager dispatch gaps are attributed accurately.
        if cpu_wall_ms is not None and gpu_active_ms is not None and cpu_wall_ms > gpu_active_ms:
            gap_us = (cpu_wall_ms - gpu_active_ms) * 1000.0
            if gap_us > 0.0:
                bucket_us["launch_gap"] = gap_us
        elif runtime_launch_us > 0.0:
            bucket_us["launch_gap"] = runtime_launch_us

        items = [
            {
                "phase_id": pid,
                "duration_ms": us / 1000.0,
                "evidence": f"kineto:{pid}={us / 1000.0:.3f}ms",
            }
            for pid, us in bucket_us.items()
        ]
        return _normalize_phase_slices(
            items,
            source="kineto_trace",
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )
    return None


class AscendObserveSummary(BaseModel):
    """Typed summary parsed from `XENGINE_ASCEND_OBSERVE_PATH` telemetry JSON/JSONL."""

    steps: int = Field(default=0, ge=0)
    num_spec_tokens: int = Field(default=0, ge=0)
    spec_verify_steps: int = Field(default=0, ge=0)
    spec_draft_tokens: int = Field(default=0, ge=0)
    spec_accepted_tokens: int = Field(default=0, ge=0)
    spec_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    eager_steps: int = Field(default=0, ge=0)
    graph_steps: int = Field(default=0, ge=0)
    bucket_mean_ms: dict[str, float] = Field(default_factory=dict)
    bucket_counts: dict[str, int] = Field(default_factory=dict)


def parse_ascend_observe_summary(
    payload: dict[str, Any] | str,
) -> AscendObserveSummary | None:
    """Parse `XENGINE_ASCEND_OBSERVE_PATH` summary JSON or JSONL step records."""
    if isinstance(payload, str):
        lines = [ln.strip() for ln in payload.splitlines() if ln.strip()]
        if not lines:
            return None
        try:
            first = json.loads(payload)
            if isinstance(first, dict):
                payload = first
            else:
                return None
        except json.JSONDecodeError:
            counts: dict[str, int] = {}
            sums_us: dict[str, float] = {}
            spec_verify_steps = 0
            spec_draft_tokens = 0
            spec_accepted_tokens = 0
            num_spec_tokens = 0
            for ln in lines:
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                bucket = str(rec.get("bucket") or rec.get("key") or rec.get("mode") or "").strip()
                dur_us = float(rec.get("duration_us") or rec.get("step_us") or 0.0)
                if bucket and dur_us > 0.0:
                    counts[bucket] = counts.get(bucket, 0) + 1
                    sums_us[bucket] = sums_us.get(bucket, 0.0) + dur_us
                draft = int(rec.get("spec_draft_tokens") or 0)
                acc = int(rec.get("spec_accepted_tokens") or 0)
                if draft > 0:
                    spec_verify_steps += 1
                    spec_draft_tokens += draft
                    spec_accepted_tokens += acc
                if int(rec.get("num_spec_tokens") or 0) > num_spec_tokens:
                    num_spec_tokens = int(rec["num_spec_tokens"])
            if not counts:
                return None
            payload = {
                "steps": sum(counts.values()),
                "num_spec_tokens": num_spec_tokens,
                "counts": counts,
                "mean_us": {k: sums_us[k] / counts[k] for k in counts},
                "spec_verify_steps": spec_verify_steps,
                "spec_draft_tokens": spec_draft_tokens,
                "spec_accepted_tokens": spec_accepted_tokens,
                "spec_alpha": (
                    spec_accepted_tokens / spec_draft_tokens if spec_draft_tokens > 0 else 0.0
                ),
            }

    if not isinstance(payload, dict):
        return None
    raw_counts = payload.get("counts")
    raw_mean_us = payload.get("mean_us")
    if not isinstance(raw_counts, dict) or not isinstance(raw_mean_us, dict):
        return None

    bucket_counts: dict[str, int] = {}
    bucket_mean_ms: dict[str, float] = {}
    eager_steps = 0
    graph_steps = 0
    for k, cnt_val in raw_counts.items():
        key = str(k)
        cnt = int(cnt_val or 0)
        if cnt <= 0:
            continue
        bucket_counts[key] = cnt
        if key.startswith("eager:"):
            eager_steps += cnt
        elif key.startswith("graph:"):
            graph_steps += cnt
        mu = raw_mean_us.get(k)
        if isinstance(mu, (int, float)) and float(mu) >= 0.0:
            bucket_mean_ms[key] = round(float(mu) / 1000.0, 4)

    total_steps = int(payload.get("steps") or sum(bucket_counts.values()))
    draft_tok = int(payload.get("spec_draft_tokens") or 0)
    acc_tok = int(payload.get("spec_accepted_tokens") or 0)
    raw_alpha = payload.get("spec_alpha")
    if isinstance(raw_alpha, (int, float)):
        alpha = max(0.0, min(1.0, float(raw_alpha)))
    else:
        alpha = max(0.0, min(1.0, (acc_tok / draft_tok) if draft_tok > 0 else 0.0))
    return AscendObserveSummary(
        steps=total_steps,
        num_spec_tokens=int(payload.get("num_spec_tokens") or 0),
        spec_verify_steps=int(payload.get("spec_verify_steps") or 0),
        spec_draft_tokens=draft_tok,
        spec_accepted_tokens=acc_tok,
        spec_alpha=round(alpha, 4),
        eager_steps=eager_steps,
        graph_steps=graph_steps,
        bucket_mean_ms=bucket_mean_ms,
        bucket_counts=bucket_counts,
    )


def parse_ascend_msprof_kernel_csv(
    csv_text: str,
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_ascend",
    source: str = "msprof_kernel_csv",
    skill_pack: HardwareSkillPack | None = None,
    num_steps: int | None = None,
    inferred_num_steps: int | None = None,
    cpu_wall_ms: float | None = None,
) -> StepPhaseMap | None:
    """Parse CANN `msprof` / `torch_npu.profiler` `kernel_details.csv` into a `StepPhaseMap`."""
    if not csv_text or not csv_text.strip():
        return None
    eff_pack = skill_pack if skill_pack is not None else resolve_skill_pack("ascend_910c")
    eff_kdir = (
        eff_pack.kernel_backend_dir
        if eff_pack is not None and eff_pack.kernel_backend_dir
        else kernel_backend_dir
    )

    reader = csv.DictReader(StringIO(csv_text))
    if not reader.fieldnames:
        return None

    bucket_us: dict[str, float] = {}
    bucket_counts: dict[str, int] = {}
    intervals: list[tuple[float, float]] = []
    seen_step_ids: set[str] = set()
    min_ts: float | None = None
    max_end: float | None = None
    total_ops = 0

    for row in reader:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or row.get("Op Name") or row.get("Kernel Name") or "").strip()
        if not name:
            continue
        raw_step = row.get("Step ID") or row.get("Step Id") or row.get("step_id")
        if raw_step is not None:
            step_tok = str(raw_step).strip()
            if step_tok and step_tok.lower() not in ("-", "n/a", "none", "null"):
                seen_step_ids.add(step_tok)
        raw_dur = (
            row.get("Duration(us)")
            or row.get("Task Duration(us)")
            or row.get("Duration")
            or "0"
        )
        try:
            dur_us = float(str(raw_dur).strip())
        except ValueError:
            continue
        if dur_us <= 0.0:
            continue

        pid = _classify_op_name(name, skill_pack=eff_pack)
        bucket_us[pid] = bucket_us.get(pid, 0.0) + dur_us
        bucket_counts[pid] = bucket_counts.get(pid, 0) + 1
        total_ops += 1

        raw_ts = row.get("Start Time(us)") or row.get("Task Start Time(us)")
        if raw_ts is not None and str(raw_ts).strip():
            try:
                ts_f = float(str(raw_ts).strip())
                end_f = ts_f + dur_us
                intervals.append((ts_f, end_f))
                min_ts = ts_f if min_ts is None else min(min_ts, ts_f)
                max_end = end_f if max_end is None else max(max_end, end_f)
            except ValueError:
                pass

    if not bucket_us or total_ops == 0:
        return None

    if num_steps is not None and num_steps > 0:
        step_div = float(num_steps)
    elif len(seen_step_ids) >= 1:
        step_div = float(len(seen_step_ids))
    elif inferred_num_steps is not None and inferred_num_steps > 0:
        step_div = float(inferred_num_steps)
    else:
        step_div = 1.0
    union_us = _merge_interval_union_us(intervals) if intervals else sum(bucket_us.values())
    gpu_active_ms: float | None = (union_us / 1000.0) / step_div

    eff_cpu_wall_ms = cpu_wall_ms
    if (
        eff_cpu_wall_ms is None
        and min_ts is not None
        and max_end is not None
        and max_end > min_ts
        and union_us > 0.0
        and (max_end - min_ts) <= 2.5 * union_us
    ):
        eff_cpu_wall_ms = ((max_end - min_ts) / 1000.0) / step_div

    items = [
        {
            "phase_id": pid,
            "duration_ms": (us / 1000.0) / step_div,
            "evidence": (
                f"msprof:{pid}={(us / 1000.0) / step_div:.3f}ms"
                f"({bucket_counts.get(pid, 0)} ops)"
            ),
        }
        for pid, us in bucket_us.items()
    ]
    return _normalize_phase_slices(
        items,
        source=source,
        cpu_wall_ms=eff_cpu_wall_ms,
        gpu_active_ms=gpu_active_ms,
        kernel_backend_dir=eff_kdir,
        skill_pack=eff_pack,
    )


def _build_phase_map_from_subsystem_audits(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
) -> StepPhaseMap | None:
    items: list[dict[str, Any]] = []

    step_5b = _safe_load_json(candidate_dir / "docs/benchmarks/step_05b_pcie_allreduce_8gpu.json")
    if step_5b:
        shm = step_5b.get("host_mapped_shm", {}).get("results", {})
        if isinstance(shm, dict):
            for tok in ("48", "6", "192", "4096"):
                row = shm.get(tok)
                if isinstance(row, dict) and isinstance(row.get("80_call_budget_ms"), (int, float)):
                    items.append(
                        {
                            "phase_id": "collectives",
                            "duration_ms": float(row["80_call_budget_ms"]),
                            "evidence": f"step_05b T{tok} 80-call shm={float(row['80_call_budget_ms']):.2f}ms",
                        }
                    )
                    break

    step_03 = _safe_load_json(candidate_dir / "docs/benchmarks/step_03_moe_mxfp4_sm120.json")
    if step_03:
        tp8 = step_03.get("moe", {}).get("tp8_local_rank", {}).get("results", {})
        if isinstance(tp8, dict):
            for tok in ("48", "6", "192", "4096"):
                row = tp8.get(tok)
                if isinstance(row, dict) and isinstance(row.get("latency_us"), (int, float)):
                    # Approximate 40 MoE layers budget in ms for relative phase attribution.
                    est_ms = (float(row["latency_us"]) * 40.0) / 1000.0
                    items.append(
                        {
                            "phase_id": "moe_gemm",
                            "duration_ms": est_ms,
                            "evidence": f"step_03 T{tok} MoE={float(row['latency_us']):.1f}us/layer",
                        }
                    )
                    break

    step_04 = _safe_load_json(candidate_dir / "docs/benchmarks/step_04_dsv41_attention_sm120.json")
    if step_04 and isinstance(step_04.get("cases"), list):
        for case in step_04["cases"]:
            if (
                isinstance(case, dict)
                and case.get("mode") == "decode"
                and isinstance(case.get("latency_us"), (int, float))
            ):
                est_ms = (float(case["latency_us"]) * 40.0) / 1000.0
                items.append(
                    {
                        "phase_id": "mla_swa_attn",
                        "duration_ms": est_ms,
                        "evidence": f"step_04 decode B{case.get('batch')}={float(case['latency_us']):.1f}us/layer",
                    }
                )
                break

    step_5a = _safe_load_json(candidate_dir / "docs/benchmarks/step_05a_mhc_engram_sm120.json")
    if step_5a:
        mhc_rows = step_5a.get("mhc", {}).get("results", [])
        if isinstance(mhc_rows, list):
            for row in mhc_rows:
                if isinstance(row, dict) and isinstance(row.get("latency_us"), (int, float)):
                    est_ms = (float(row["latency_us"]) * 40.0) / 1000.0
                    items.append(
                        {
                            "phase_id": "epilogue_norm",
                            "duration_ms": est_ms,
                            "evidence": f"step_05a mHC T{row.get('tokens')}={float(row['latency_us']):.1f}us/layer",
                        }
                    )
                    break

    if baseline_screen_metrics is not None:
        base_screen = _safe_load_json(baseline_screen_metrics)
        if base_screen and isinstance(base_screen.get("tiers"), list):
            non_overlap_ratios: list[float] = []
            tpot_samples: list[float] = []
            for row in base_screen["tiers"]:
                if not isinstance(row, dict):
                    continue
                tpot = row.get("mean_tpot_ms")
                if isinstance(tpot, (int, float)) and float(tpot) > 0.0:
                    tpot_samples.append(float(tpot))
                steps = row.get("steps")
                overlapped = row.get("overlapped_decode_steps")
                if isinstance(steps, int) and steps > 0 and isinstance(overlapped, int):
                    non_overlap_ratios.append(max(0.0, 1.0 - (overlapped / steps)))
            if non_overlap_ratios and tpot_samples:
                mean_non_overlap = sum(non_overlap_ratios) / len(non_overlap_ratios)
                if mean_non_overlap >= 0.05:
                    base_sum = sum(float(i["duration_ms"]) for i in items)
                    ref_ms = base_sum if base_sum > 0.0 else (sum(tpot_samples) / len(tpot_samples))
                    gap_ms = ref_ms * min(0.35, mean_non_overlap * 0.35)
                    items.append(
                        {
                            "phase_id": "launch_gap",
                            "duration_ms": gap_ms,
                            "evidence": f"baseline_screen non_overlapped_steps={mean_non_overlap:.0%}",
                        }
                    )

    return _normalize_phase_slices(
        items,
        source="subsystem_audits",
        kernel_backend_dir=kernel_backend_dir,
    )


def _extract_positive_steps_from_payload(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("num_steps", "profiled_steps", "steps"):
        raw = payload.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    counts = payload.get("counts")
    if isinstance(counts, dict) and counts:
        total = sum(
            v for v in counts.values() if isinstance(v, int) and not isinstance(v, bool) and v > 0
        )
        if total > 0:
            return total
    cases = payload.get("cases")
    if isinstance(cases, list):
        total_cases = sum(
            int(c["steps"])
            for c in cases
            if isinstance(c, dict)
            and isinstance(c.get("steps"), int)
            and not isinstance(c.get("steps"), bool)
            and int(c["steps"]) > 0
        )
        if total_cases > 0:
            return total_cases
    return None


def _infer_profile_num_steps(
    csv_path: Path,
) -> int | None:
    """Resolve measured step count strictly from co-sampled companion metadata for `csv_path`.

    Never globs arbitrary `*obs*.json` / `*telemetry*.json` or `baseline_screen_metrics` in shared
    directories, preventing unrelated multi-step experiments from dividing `csv_path` durations.
    """
    stem_sidecars: tuple[Path, ...] = (
        csv_path.with_suffix(".meta.json"),
        Path(f"{csv_path}.meta.json"),
        csv_path.parent / f"{csv_path.stem}_meta.json",
        csv_path.parent / f"{csv_path.stem}_obs.json",
    )
    for meta_path in stem_sidecars:
        if not meta_path.is_file():
            continue
        payload = _safe_load_json(meta_path)
        if isinstance(payload, dict):
            ref_csv = payload.get("csv_file") or payload.get("trace_csv") or payload.get("profile_csv")
            if isinstance(ref_csv, str) and ref_csv.strip() and Path(ref_csv).name != csv_path.name:
                continue
        found = _extract_positive_steps_from_payload(payload)
        if found is not None:
            return found

    if csv_path.name in ("kernel_details.csv", "msprof_kernel_details.csv"):
        try:
            csv_mtime = csv_path.stat().st_mtime
        except OSError:
            return None
        for shared_name in ("msprof_meta.json", "xengine_obs.json"):
            meta_path = csv_path.parent / shared_name
            if not meta_path.is_file():
                continue
            try:
                if abs(meta_path.stat().st_mtime - csv_mtime) > 120.0:
                    continue
            except OSError:
                continue
            payload = _safe_load_json(meta_path)
            if isinstance(payload, dict):
                ref_csv = (
                    payload.get("csv_file")
                    or payload.get("trace_csv")
                    or payload.get("profile_csv")
                )
                if (
                    isinstance(ref_csv, str)
                    and ref_csv.strip()
                    and Path(ref_csv).name != csv_path.name
                ):
                    continue
            found = _extract_positive_steps_from_payload(payload)
            if found is not None:
                return found
    return None


def extract_observed_tau(baseline_screen_metrics: Path | None) -> float:
    """Extract mean observed `mean_acceptance_length` (tau) from `baseline_screen_metrics` (default 1.0)."""
    if baseline_screen_metrics is None:
        return 1.0
    payload = _safe_load_json(baseline_screen_metrics)
    if not payload or not isinstance(payload.get("tiers"), list):
        return 1.0
    vals = [
        float(row["mean_acceptance_length"])
        for row in payload["tiers"]
        if isinstance(row, dict)
        and isinstance(row.get("mean_acceptance_length"), (int, float))
        and float(row["mean_acceptance_length"]) > 0.0
    ]
    return (sum(vals) / len(vals)) if vals else 1.0


def attach_step_ceiling_model(
    phase_map: StepPhaseMap,
    candidate_dir: Path,
    *,
    baseline_cache_dir: Path | None = None,
    hardware_arch: str | None = None,
    skill_pack: HardwareSkillPack | None = None,
    observed_tau: float = 1.0,
) -> StepPhaseMap:
    """Attach a unified `StepCeilingModel` to a measured `StepPhaseMap` for both loop and prompts.

    Refuses dimensionless cost-share-only maps (`multi_regime:*` without measured wall/GPU time)
    and recomputes whenever a newer `observed_tau` or `hardware_arch` is supplied.
    """
    if not phase_map.phases:
        return phase_map
    if phase_map.source == "fallback_surface" or phase_map.total_step_ms <= 0.0:
        return phase_map
    if (
        phase_map.source.startswith("multi_regime")
        and phase_map.gpu_active_ms is None
        and phase_map.cpu_wall_ms is None
    ):
        return phase_map

    pack_arch = ""
    if skill_pack is not None:
        pack_arch = skill_pack.arch_aliases[0] if skill_pack.arch_aliases else skill_pack.pack_id
    arch_tag = (hardware_arch or "").strip() or pack_arch or "sm120"

    existing = phase_map.ceiling_model
    if (
        existing is not None
        and existing.hardware_arch == arch_tag
        and abs(existing.observed_tau - float(observed_tau)) <= 1e-6
    ):
        return phase_map
    workload_specs: list[PhaseWorkloadSpec] = []
    workload_json: dict[str, Any] | None = None
    candidates_to_check: list[Path] = [
        candidate_dir / "docs/benchmarks/step_roofline_workloads.json",
    ]
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        candidates_to_check.insert(0, baseline_cache_dir / "step_roofline_workloads.json")
    for wpath in candidates_to_check:
        loaded = _safe_load_json(wpath)
        if loaded and isinstance(loaded.get("phases"), list):
            workload_json = loaded
            break
    if workload_json and isinstance(workload_json.get("phases"), list):
        for item in workload_json["phases"]:
            if isinstance(item, dict):
                try:
                    workload_specs.append(PhaseWorkloadSpec.model_validate(item))
                except ValueError:
                    continue

    raw_target_tau = workload_json.get("target_tau") if isinstance(workload_json, dict) else None
    target_tau_val = float(raw_target_tau) if isinstance(raw_target_tau, (int, float)) else None
    ceiling_model = compute_step_ceiling_model(
        phase_map,
        hardware_arch=arch_tag,
        phase_workloads=workload_specs or None,
        observed_tau=observed_tau,
        target_tau=target_tau_val,
    )
    return phase_map.model_copy(update={"ceiling_model": ceiling_model})


def build_step_phase_map(
    candidate_dir: Path,
    *,
    baseline_cache_dir: Path | None = None,
    baseline_screen_metrics: Path | None = None,
    allowed_roots: tuple[str, ...] = (),
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    skill_pack: HardwareSkillPack | None = None,
    hardware_arch: str | None = None,
) -> StepPhaseMap | None:
    """
    Build a measured whole-step Phase Map (TKCC-4) from (in priority order):
      1. Kineto / CUPTI phase profile JSON in `baseline_cache_dir` or `candidate_dir/docs/benchmarks/`.
      2. Cached `multi-regime-profile.json` in `baseline_cache_dir`.
      3. Audited subsystem microbenches + baseline screen overlap telemetry.
    """
    obs_tau = extract_observed_tau(baseline_screen_metrics)

    def _with_ceiling(pm: StepPhaseMap) -> StepPhaseMap:
        return attach_step_ceiling_model(
            pm,
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            hardware_arch=hardware_arch,
            skill_pack=skill_pack,
            observed_tau=obs_tau,
        )

    eff_kdir = (
        skill_pack.kernel_backend_dir
        if skill_pack is not None and skill_pack.kernel_backend_dir
        else kernel_backend_dir
    )
    search_files: list[Path] = []
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        for pattern in ("*phase-map*.json", "*kineto*.json", "*cupti*.json"):
            search_files.extend(
                sorted(
                    baseline_cache_dir.glob(pattern),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            )
    for rel in (
        "docs/benchmarks/step_phase_map.json",
        "docs/benchmarks/kineto_phase_profile.json",
    ):
        cand_file = candidate_dir / rel
        if cand_file.is_file():
            search_files.append(cand_file)

    for prof_path in search_files:
        payload = _safe_load_json(prof_path)
        if payload is not None:
            parsed = parse_kineto_phase_profile(
                payload,
                kernel_backend_dir=eff_kdir,
                source=f"kineto:{prof_path.name}",
                skill_pack=skill_pack,
            )
            if parsed is not None:
                return _with_ceiling(parsed)

    csv_search_files: list[Path] = []
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        for pattern in ("*kernel_details*.csv", "*msprof*.csv"):
            csv_search_files.extend(
                sorted(
                    baseline_cache_dir.glob(pattern),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            )
    for rel_csv in (
        "docs/benchmarks/kernel_details.csv",
        "docs/benchmarks/msprof_kernel_details.csv",
    ):
        cand_csv = candidate_dir / rel_csv
        if cand_csv.is_file():
            csv_search_files.append(cand_csv)

    for csv_path in csv_search_files:
        try:
            csv_text = csv_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        inferred_steps = _infer_profile_num_steps(csv_path)
        parsed_csv = parse_ascend_msprof_kernel_csv(
            csv_text,
            kernel_backend_dir=eff_kdir,
            source=f"msprof:{csv_path.name}",
            skill_pack=skill_pack,
            inferred_num_steps=inferred_steps,
        )
        if parsed_csv is not None:
            return _with_ceiling(parsed_csv)

    if baseline_cache_dir is not None:
        regime_file = baseline_cache_dir / "multi-regime-profile.json"
        raw_reg = _safe_load_json(regime_file)
        if raw_reg and isinstance(raw_reg.get("entries"), list):
            regime_weights = {
                str(r.get("regime_id")): float(r.get("weight", 1.0))
                for r in raw_reg.get("regimes", ())
                if isinstance(r, dict) and r.get("regime_id")
            }
            items: list[dict[str, Any]] = []
            for entry in raw_reg["entries"]:
                if not isinstance(entry, dict):
                    continue
                op_name = str(entry.get("operator_name") or entry.get("bottleneck_key") or "")
                share = float(entry.get("cost_share") or 0.0)
                if not op_name or share <= 0.0:
                    continue
                w = regime_weights.get(str(entry.get("regime_id") or ""), 1.0)
                pid = _classify_op_name(op_name, skill_pack=skill_pack)
                items.append(
                    {
                        "phase_id": pid,
                        "duration_ms": share * w,
                        "evidence": f"multi_regime:{op_name}({share:.0%})",
                    }
                )
            parsed_mr = _normalize_phase_slices(
                items,
                source="multi_regime_profile",
                kernel_backend_dir=eff_kdir,
                skill_pack=skill_pack,
            )
            if parsed_mr is not None:
                return _with_ceiling(parsed_mr)

    phase_map = _build_phase_map_from_subsystem_audits(
        candidate_dir,
        baseline_screen_metrics=baseline_screen_metrics,
        kernel_backend_dir=eff_kdir,
    )
    if phase_map is not None:
        return _with_ceiling(phase_map)

    # Explicit surface fallback only when caller supplied allowed_roots and zero telemetry exists:
    # map allowed_roots to canonical phases with uniform weight so divide-and-conquer can still
    # partition disjoint subsystems transparently (marked source="fallback_surface").
    if allowed_roots:
        fallback_items: list[dict[str, Any]] = []
        for pid in CANONICAL_PHASE_IDS:
            roots = _intersect_roots_with_allowed(
                _default_phase_roots(pid, kernel_backend_dir=eff_kdir, skill_pack=skill_pack),
                allowed_roots,
            )
            if roots:
                fallback_items.append(
                    {
                        "phase_id": pid,
                        "duration_ms": 1.0,
                        "roots": roots,
                        "evidence": "unprofiled_surface_partition",
                    }
                )
        return _normalize_phase_slices(
            fallback_items,
            source="fallback_surface",
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )
    return None


def format_phase_map_card(phase_map: StepPhaseMap) -> str:
    """Format a compact multi-line Phase Map summary for reflection cards & Lead logs."""
    header_parts = [f"source={phase_map.source}"]
    if phase_map.total_step_ms > 0.0:
        header_parts.append(f"total={phase_map.total_step_ms:.2f}ms")
    if phase_map.cpu_wall_ms is not None and phase_map.gpu_active_ms is not None:
        header_parts.append(
            f"cpu_wall={phase_map.cpu_wall_ms:.2f}ms vs gpu_active={phase_map.gpu_active_ms:.2f}ms"
        )
    if phase_map.launch_gap_share is not None:
        header_parts.append(f"launch_gap={phase_map.launch_gap_share:.1%}")
    lines = [f"  - [Step Phase Map Attribution ({', '.join(header_parts)})]:"]
    for sl in phase_map.phases:
        elig = "Amdahl>=5%" if sl.amdahl_eligible else "LOW-ROI(<5%)"
        ev_str = f" [{sl.evidence}]" if sl.evidence else ""
        lines.append(
            f"    * {sl.phase_id}: {sl.cost_share:.1%} ({sl.duration_ms:.2f}ms, {elig}){ev_str}"
        )
    return "\n".join(lines)


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _extract_moe_breakdown(candidate_dir: Path) -> str | None:
    moe_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/step_03_moe_mxfp4_sm120.json"
    )
    if not moe_audit:
        return None
    parts: list[str] = []
    router = moe_audit.get("router", {}).get("with_correction_bias", {})
    if isinstance(router, dict) and router:
        r_tags = [
            f"T{tok}={spec.get('latency_us')}us"
            for tok in ("6", "48", "4096")
            if isinstance((spec := router.get(tok)), dict) and spec.get("latency_us") is not None
        ]
        if r_tags:
            parts.append(f"Router({', '.join(r_tags)})")

    tp8 = moe_audit.get("moe", {}).get("tp8_local_rank", {}).get("results", {})
    if isinstance(tp8, dict) and tp8:
        m_tags = [
            f"T{tok}={spec.get('latency_us')}us@{spec.get('effective_gbps')}GB/s"
            for tok in ("6", "48", "192", "4096")
            if isinstance((spec := tp8.get(tok)), dict) and spec.get("latency_us") is not None
        ]
        if m_tags:
            parts.append(f"MXFP4_MoE_TP8({', '.join(m_tags)})")
    return "; ".join(parts) if parts else None


def _extract_attention_breakdown(candidate_dir: Path) -> str | None:
    attn_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/step_04_dsv41_attention_sm120.json"
    )
    if not attn_audit or not isinstance(attn_audit.get("cases"), list):
        return None
    picks: list[str] = []
    for case in attn_audit["cases"]:
        if not isinstance(case, dict):
            continue
        mode = case.get("mode")
        kv_len = case.get("kv_len")
        batch = case.get("batch")
        lat = case.get("latency_us")
        if mode == "decode" and kv_len == 8192 and batch in (1, 8, 32) and lat is not None:
            picks.append(f"decode_B{batch}@8k={lat}us")
        elif mode == "extend" and lat is not None:
            picks.append(f"extend_rows{case.get('rows')}@8k={lat}us")
    return ", ".join(picks) if picks else None


def _extract_mhc_engram_breakdown(candidate_dir: Path) -> str | None:
    step_5a = _safe_load_json(
        candidate_dir / "docs/benchmarks/step_05a_mhc_engram_sm120.json"
    )
    if not step_5a:
        return None
    parts: list[str] = []
    mhc_rows = step_5a.get("mhc", {}).get("results", [])
    if isinstance(mhc_rows, list) and mhc_rows:
        mhc_tags = [
            f"T{row.get('tokens')}={row.get('latency_us')}us"
            for row in mhc_rows
            if isinstance(row, dict) and row.get("tokens") in (6, 48, 192, 4096)
        ]
        if mhc_tags:
            parts.append(f"mHC({', '.join(mhc_tags)})")

    engram_layers = step_5a.get("engram", {}).get("results", [])
    if isinstance(engram_layers, list) and engram_layers:
        first = engram_layers[0]
        res = first.get("results", {}) if isinstance(first, dict) else {}
        if isinstance(res, dict):
            eg_tags = [
                f"T{tok}:pinned={spec.get('pinned_latency_us')}us/vram={spec.get('vram_latency_us')}us"
                f"({spec.get('pinned_over_vram_latency')}x)"
                for tok in ("6", "48", "192", "4096")
                if isinstance((spec := res.get(tok)), dict)
                and spec.get("pinned_latency_us") is not None
            ]
            if eg_tags:
                parts.append(f"Engram_L1({', '.join(eg_tags)})")
    return "; ".join(parts) if parts else None


def _extract_allreduce_budget(candidate_dir: Path) -> str | None:
    step_5b = _safe_load_json(
        candidate_dir / "docs/benchmarks/step_05b_pcie_allreduce_8gpu.json"
    )
    if not step_5b:
        return None
    shm = step_5b.get("host_mapped_shm", {}).get("results", {})
    nccl = step_5b.get("nccl", {}).get("results", {})
    if not isinstance(shm, dict) or not shm:
        return None
    comparisons: list[str] = []
    for tok in ("6", "48", "192", "4096"):
        s_row = shm.get(tok)
        n_row = nccl.get(tok) if isinstance(nccl, dict) else None
        if isinstance(s_row, dict) and s_row.get("80_call_budget_ms") is not None:
            shm_ms = float(s_row["80_call_budget_ms"])
            if isinstance(n_row, dict) and n_row.get("80_call_budget_ms") is not None:
                nccl_ms = float(n_row["80_call_budget_ms"])
                comparisons.append(f"T{tok}:shm={shm_ms:.2f}ms vs nccl={nccl_ms:.2f}ms")
            else:
                comparisons.append(f"T{tok}:shm={shm_ms:.2f}ms")
    return ", ".join(comparisons) if comparisons else None


def gate_timing_attribution(evidence_dir: Path) -> list[str]:
    """Infer per-stage coordinator gate durations from evidence artifact mtimes.

    P3 (issue #29): quantify how much CPU the multi-stage gate stack spends per
    candidate so the reflection card can flag low-ROI gating (呼应 playbook 定律 2:
    distinguish CPU-launch vs GPU-active cost). Uses artifact modification times as a
    cheap wall-clock proxy; returns human-readable lines (empty when no evidence).
    """
    if not evidence_dir.is_dir():
        return []
    # Ordered stage markers: (label, artifact filename).
    markers: tuple[tuple[str, str], ...] = (
        ("propose", "proposer.log"),
        ("redteam", "redteam-report.json"),
        ("dispatch", "dispatch-verification.json"),
        ("formal", "formal-verification.json"),
        ("local-gates", "local-00-cargo.log"),
        ("baseline-screen", "baseline-screen-metrics.json"),
        ("screen", "screen-metrics.json"),
        ("verify", "verify-parity.json"),
        ("decision", "decision.json"),
    )
    stamps: list[tuple[str, float]] = []
    for label, fname in markers:
        fpath = evidence_dir / fname
        if fpath.is_file():
            stamps.append((label, fpath.stat().st_mtime))
    if len(stamps) < 2:
        return []
    lines: list[str] = []
    for (prev_label, prev_t), (cur_label, cur_t) in zip(stamps, stamps[1:], strict=False):
        dt = max(0.0, cur_t - prev_t)
        lines.append(f"{prev_label}->{cur_label}: {dt:.1f}s")
    return lines


def build_hardware_reflection_card(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    blocked_niches: dict[str, list[str]] | None = None,
    candidate_screen_metrics: Path | None = None,
    *,
    hardware_profile: XEngineDeploymentProfile | None = None,
    model_type: str = "deepseek_v41",
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    phase_map: StepPhaseMap | None = None,
    baseline_cache_dir: Path | None = None,
    cta_critical_path: CTACriticalPathMap | None = None,
) -> str:
    """
    Extracts hardware & per-subsystem operator profiling evidence from xengine's
    archived benchmark audits, orthogonal hardware/model registries, and cached
    baseline screen measurements.
    """
    if hardware_profile is not None:
        topo_tag = (
            f"PP={hardware_profile.pp_size}xTP={hardware_profile.tp_size}"
            if hardware_profile.pp_size > 1
            else f"TP={hardware_profile.tp_size}"
        )
        header = (
            f"[{hardware_profile.gpu_arch.upper()} Hardware & Bottleneck Reflection Card | "
            f"{hardware_profile.world_size}x {hardware_profile.gpu_name} ({topo_tag})]"
        )
        arch_tag = hardware_profile.gpu_arch
    else:
        header = "[SM120 Hardware & Bottleneck Reflection Card | 8x NVIDIA RTX 6000D (TP=8)]"
        arch_tag = "sm120"

    lines: list[str] = [header]

    try:
        hw_spec = resolve_accelerator_by_arch(arch_tag)
    except KeyError:
        hw_spec = None
    try:
        mf_spec = get_model_family(model_type)
    except KeyError:
        mf_spec = None

    if hw_spec is not None and mf_spec is not None:
        priors = recommend_attention_register_strategy(
            hw_spec,
            mf_spec,
            precision_track=precision_track,
            operand_bits=4 if precision_track == PrecisionTrack.CALIBRATED_LOSSY else 8,
        )
        lines.append(
            f"  - Microarch & Attention Strategy ({hw_spec.name} × {mf_spec.name}, "
            f"track={precision_track.value}, mma={hw_spec.microarch.mma_execution_model}, "
            f"tmem={hw_spec.microarch.has_tensor_memory}): "
            + ", ".join(priors)
        )

    op_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/phase37_6000d_operator_audit.json"
    )
    if op_audit:
        prov = op_audit.get("provenance", {})
        sms = prov.get("multi_processor_count", 156)
        lines.append(
            f"  - Device: {prov.get('device_name', 'RTX 6000D')} "
            f"(CC {prov.get('compute_capability', '12.0')}, {sms} SMs, "
            f"PyTorch {prov.get('torch_version', 'cu130')})"
        )
        shapes = op_audit.get("block32_fp8_and_session", {}).get("shapes", {})
        op_summaries: list[str] = []
        for op_name, spec in list(shapes.items())[:4]:
            cg = spec.get("cg_us", {})
            b1 = cg.get("1", {}).get("b12x_us")
            b32 = cg.get("32", {}).get("b12x_us")
            b128 = cg.get("128", {}).get("b12x_us")
            if b1 is not None or b128 is not None:
                op_summaries.append(
                    f"{op_name}(CG us: B1={b1}, B32={b32}, B128={b128})"
                )
        if op_summaries:
            lines.append("  - Audited Linear/FP8 Kernels: " + "; ".join(op_summaries))

    comm_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/phase37_6000d_comm_audit.json"
    )
    if comm_audit:
        summary = (
            comm_audit.get("provenance", {}).get("hybrid_thresholds")
            or comm_audit.get("summary")
            or comm_audit.get("recommendations")
        )
        if isinstance(summary, dict):
            compact = ", ".join(f"{k}={v}" for k, v in list(summary.items())[:4])
            if compact:
                lines.append(f"  - PCIe/SHM AllReduce Thresholds: {compact}")

    moe_line = _extract_moe_breakdown(candidate_dir)
    if moe_line:
        lines.append(f"  - MoE & Router Microbench: {moe_line}")

    attn_line = _extract_attention_breakdown(candidate_dir)
    if attn_line:
        lines.append(f"  - MLA+SWA Attention Microbench: {attn_line}")

    mhc_line = _extract_mhc_engram_breakdown(candidate_dir)
    if mhc_line:
        lines.append(f"  - mHC & Engram Lookup Microbench: {mhc_line}")

    ar_line = _extract_allreduce_budget(candidate_dir)
    if ar_line:
        lines.append(f"  - 8xGPU 80-Call AllReduce Step Budget: {ar_line}")

    reg_audit_json = _safe_load_json(
        candidate_dir / "docs/benchmarks/sm120_ptxas_register_audit.json"
    )
    reg_audits: list[KernelRegisterAudit] = []
    if reg_audit_json and isinstance(reg_audit_json.get("kernels"), list):
        for item in reg_audit_json["kernels"]:
            if isinstance(item, dict):
                try:
                    reg_audits.append(KernelRegisterAudit.model_validate(item))
                except ValueError:
                    continue
    ptxas_log_path = candidate_dir / "docs/benchmarks/sm120_ptxas.log"
    if ptxas_log_path.is_file():
        try:
            reg_audits.extend(
                parse_ptxas_verbose_log(
                    ptxas_log_path.read_text(encoding="utf-8", errors="ignore"),
                    has_sequential_dual_mma=True,
                )
            )
        except OSError:
            pass
    if reg_audits:
        for reg_note in format_register_wall_guidance(
            reg_audits,
            hardware=hw_spec,
            model_family=mf_spec,
            precision_track=precision_track,
        ):
            lines.append(f"  - {reg_note}")

    route_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/phase310_6000d_dsv41_post_route_a_audit.json"
    )
    if route_audit:
        prov = route_audit.get("provenance", {})
        banner = prov.get("ready_banner_exp_on")
        if banner:
            lines.append(f"  - Active SM120 Runtime Config: {banner}")

    observed_tau_vals: list[float] = []
    if baseline_screen_metrics is not None:
        base_screen = _safe_load_json(baseline_screen_metrics)
        cand_screen = (
            _safe_load_json(candidate_screen_metrics)
            if candidate_screen_metrics is not None
            else None
        )
        base_by_label: dict[str, float] = {}
        if base_screen and isinstance(base_screen.get("tiers"), list):
            tier_parts: list[str] = []
            high_tau_stalled: list[str] = []
            for row in base_screen["tiers"]:
                label = str(row.get("label", ""))
                out_tps = float(row.get("output_throughput_tok_s", 0.0))
                if label and out_tps > 0.0:
                    base_by_label[label] = out_tps
                overlap_str = ""
                steps = row.get("steps")
                overlapped = row.get("overlapped_decode_steps")
                if isinstance(steps, int) and steps > 0 and isinstance(overlapped, int):
                    overlap_str = f", overlap={overlapped}/{steps}({overlapped / steps:.0%})"
                tau = row.get("mean_acceptance_length")
                if isinstance(tau, (int, float)) and float(tau) > 0.0:
                    observed_tau_vals.append(float(tau))
                tau_str = f", tau={float(tau):.2f}" if isinstance(tau, (int, float)) else ""
                apc_hit = row.get("prefix_cache_hit_rate")
                apc_str = (
                    f", apc_hit={float(apc_hit):.1%}"
                    if isinstance(apc_hit, (int, float))
                    else ""
                )
                tpot_ms = float(row.get("mean_tpot_ms", 0.0))
                tier_parts.append(
                    f"{label}: out={out_tps:.1f} tok/s, "
                    f"TTFT={float(row.get('median_ttft_ms', 0.0)):.1f}ms, "
                    f"TPOT={tpot_ms:.2f}ms{overlap_str}{tau_str}{apc_str}"
                )
                ref_tps = row.get("non_spec_throughput_tok_s")
                if (
                    isinstance(tau, (int, float))
                    and float(tau) >= 2.2
                    and isinstance(ref_tps, (int, float))
                    and float(ref_tps) > 0.0
                ):
                    speedup = out_tps / float(ref_tps)
                    if speedup < 1.05:
                        high_tau_stalled.append(
                            f"{label}(tau={float(tau):.2f}, speedup={speedup:.2f}x)"
                        )
            if cand_screen and isinstance(cand_screen.get("tiers"), list):
                for crow in cand_screen["tiers"]:
                    clabel = str(crow.get("label", ""))
                    ctau = crow.get("mean_acceptance_length")
                    ctps = float(crow.get("output_throughput_tok_s", 0.0))
                    ref = crow.get("non_spec_throughput_tok_s") or base_by_label.get(clabel)
                    if (
                        isinstance(ctau, (int, float))
                        and float(ctau) >= 2.2
                        and isinstance(ref, (int, float))
                        and float(ref) > 0.0
                    ):
                        speedup = ctps / float(ref)
                        if speedup < 1.05:
                            high_tau_stalled.append(
                                f"{clabel}(tau={float(ctau):.2f}, speedup={speedup:.2f}x)"
                            )
            if tier_parts:
                lines.append("  - Current Baseline Screen Telemetry: " + " | ".join(tier_parts))
            if high_tau_stalled:
                lines.append(
                    "  - [Algorithmic-vs-Wall-Clock Divergence]: "
                    + ", ".join(high_tau_stalled)
                    + " shows high draft acceptance (tau>=2.2) while wall-clock speedup <1.05x -> "
                    "eliminate Python `.item()`/`.cpu()` syncs & `dist.broadcast`, and capture segmented draft/verify CUDAGraphs instead of tuning K."
                )

    effective_phase_map = phase_map
    if effective_phase_map is None:
        kdir = (
            hardware_profile.kernel_backend_dir
            if hardware_profile is not None
            else "worker/xengine_worker/kernels_sm120"
        )
        resolved_pack = resolve_skill_pack(arch_tag)
        effective_phase_map = build_step_phase_map(
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            baseline_screen_metrics=baseline_screen_metrics,
            kernel_backend_dir=kdir,
            skill_pack=resolved_pack,
        )
    if effective_phase_map is not None and effective_phase_map.phases:
        lines.append(format_phase_map_card(effective_phase_map))
        mean_obs_tau = (
            sum(observed_tau_vals) / len(observed_tau_vals) if observed_tau_vals else 1.0
        )
        effective_phase_map = attach_step_ceiling_model(
            effective_phase_map,
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            hardware_arch=arch_tag,
            observed_tau=mean_obs_tau,
        )
        if effective_phase_map.ceiling_model is not None:
            lines.append(format_ceiling_model_card(effective_phase_map.ceiling_model))

    effective_cta_map = cta_critical_path
    if effective_cta_map is None:
        cta_json = _safe_load_json(candidate_dir / "docs/benchmarks/cta_critical_path.json")
        if cta_json and isinstance(cta_json.get("stamps"), list):
            try:
                effective_cta_map = parse_cta_critical_path_payload(cta_json)
            except ValueError:
                effective_cta_map = None
    if effective_cta_map is not None and effective_cta_map.segments:
        lines.append(format_cta_critical_path_card(effective_cta_map))

    if blocked_niches:
        lines.append(
            "  - [Premise 2-Strike Circuit Breaker — FROZEN NICHES (DO NOT PROPOSE)]:"
        )
        for niche_key, reasons in sorted(blocked_niches.items()):
            last_reason = reasons[-1] if reasons else "consecutive gate rejections"
            lines.append(
                f"    * BLOCKED `{niche_key}` ({len(reasons)} consecutive failures; "
                f"last: {last_reason}) -> Attack a DIFFERENT premise/niche!"
            )

    timing_lines = gate_timing_attribution(candidate_dir)
    if timing_lines:
        lines.append("  - [Gate Timing Attribution] (coordinator CPU wall-clock per stage):")
        lines.append("    " + " | ".join(timing_lines))

    lines.extend(
        [
            "  - Coordinator Contract Reminders:",
            "    1. Let measured telemetry above choose optimization targets rather than assuming a static shape hotspot.",
            "    2. Never modify coordinator-pinned files (`crates/xe-server/src/lib.rs`, `crates/xe-wire/src/lib.rs`, "
            "`worker/xengine_worker/shm_bridge.py`, `worker/tests/test_shm_layout_parity.py`, reference JSONs).",
            "    3. Keep GPU tensor operations free of host `.item()`/`.cpu()`/`.tolist()` syncs on hot execution paths.",
        ]
    )
    return "\n".join(lines)


def build_sm120_reflection_card(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    blocked_niches: dict[str, list[str]] | None = None,
    candidate_screen_metrics: Path | None = None,
) -> str:
    """Backward-compatible wrapper around `build_hardware_reflection_card`."""
    return build_hardware_reflection_card(
        candidate_dir,
        baseline_screen_metrics,
        blocked_niches=blocked_niches,
        candidate_screen_metrics=candidate_screen_metrics,
    )

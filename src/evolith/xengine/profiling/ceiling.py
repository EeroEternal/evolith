from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from evolith.hardware import HardwareSkillPack, resolve_accelerator_by_arch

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

    bw_peak = (
        float(peak_hbm_bw_gb_s) if peak_hbm_bw_gb_s is not None else microarch.peak_hbm_bw_gb_s
    )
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
            spec.practical_compute_eff
            if spec.practical_compute_eff is not None
            else comp_eff_default
        )
        mem_floor_ms = (
            spec.bytes_moved / (bw_peak * p_bw_eff * 1e6) if spec.bytes_moved > 0.0 else 0.0
        )
        comp_floor_ms = spec.flops / (tflops_peak * p_comp_eff * 1e9) if spec.flops > 0.0 else 0.0
        floor_ms = max(mem_floor_ms, comp_floor_ms)
        effective_floor = min(obs_ms, floor_ms) if obs_ms > 0.0 else 0.0
        effective_floor_sum_ms += effective_floor
        recoverable_ms = max(0.0, obs_ms - floor_ms)
        eff_ratio = min(1.0, floor_ms / obs_ms) if obs_ms > 0.0 else 0.0
        bound: Literal["memory_bound", "compute_bound", "overhead_bound", "unknown"] = (
            "memory_bound" if mem_floor_ms >= comp_floor_ms else "compute_bound"
        )
        achieved_bw_gb_s = (
            (spec.bytes_moved / (obs_ms * 1e6))
            if (obs_ms > 0.0 and spec.bytes_moved > 0.0)
            else 0.0
        )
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
    coverage = min(1.0, modeled_gpu_ms / profiled_kernel_ms) if profiled_kernel_ms > 0.0 else 0.0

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


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None

"""Online-calibrated Roofline iteration-time models for Prefill and MoE/Speculative Decode.

Implements the closed-form iteration-time equations and chronological 70/30
Non-Negative Least Squares (NNLS) calibration procedure from Evolving Infra
(arXiv:2611.12304, Section 5.1 & Appendix B.1-B.3), adapted for Evolith's L2
scheduler verification and DeepSeek-V4.1-Flash / Qwen3.5 step traces without
requiring SciPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

TRAIN_FRACTION: float = 0.7
ERROR_LIMITS: dict[str, float] = {
    "mean_relative": 0.15,
    "p95_relative": 0.30,
    "total_relative": 0.10,
}


def nnls_lawson_hanson(
    a: np.ndarray,
    b: np.ndarray,
    *,
    tol: float | None = None,
    max_iter: int | None = None,
) -> np.ndarray:
    """Solve ``min_{x >= 0} ||a @ x - b||_2`` via the Lawson-Hanson active-set algorithm."""
    a_mat = np.asarray(a, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64)
    if a_mat.ndim != 2 or b_vec.ndim != 1 or a_mat.shape[0] != b_vec.shape[0]:
        raise ValueError("Incompatible shapes for NNLS")
    m, n = a_mat.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    eps = (
        tol
        if tol is not None
        else 10.0 * np.finfo(np.float64).eps * np.linalg.norm(a_mat, 1) * max(m, n)
    )
    limit = max_iter if max_iter is not None else max(3 * n, 50)

    x: np.ndarray = np.zeros(n, dtype=np.float64)
    passive = np.zeros(n, dtype=bool)
    w = a_mat.T @ (b_vec - a_mat @ x)

    it = 0
    while np.any(~passive) and np.max(w[~passive]) > eps:
        candidates = np.where(~passive)[0]
        t = int(candidates[int(np.argmax(w[candidates]))])
        passive[t] = True

        while True:
            it += 1
            if it > limit:
                return np.maximum(x, 0.0)
            idx = np.where(passive)[0]
            z = np.zeros(n, dtype=np.float64)
            z_sub, *_ = np.linalg.lstsq(a_mat[:, idx], b_vec, rcond=None)
            z[idx] = z_sub

            if np.min(z[idx]) > 0.0:
                x = z
                break

            neg = idx[z[idx] <= 0.0]
            denom = x[neg] - z[neg]
            ratios = np.where(denom > 0.0, x[neg] / np.maximum(denom, 1e-300), 1.0)
            alpha = float(np.min(ratios))
            x = np.asarray(x + alpha * (z - x), dtype=np.float64)
            x[np.abs(x) <= 1e-15] = 0.0
            passive[x == 0.0] = False

        w = a_mat.T @ (b_vec - a_mat @ x)

    return np.maximum(x, 0.0)


def expert_fraction(
    tokens: float | Sequence[float] | np.ndarray,
    *,
    experts: int = 256,
    top_k: int = 6,
) -> np.ndarray:
    """Expected fraction ``phi(B) = 1 - (1 - k/E)^(tokens)`` of routed MoE experts read."""
    if not 0 < top_k <= experts:
        raise ValueError("Require 0 < top_k <= experts")
    arr = np.asarray(tokens, dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("Token counts must be finite and nonnegative")
    if top_k == experts:
        return (arr > 0.0).astype(np.float64)
    return -np.expm1(arr * math.log1p(-top_k / experts))


def attention_pairs(
    uncached_tokens: float | Sequence[float] | np.ndarray,
    cached_tokens: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Causal query-key pair count ``A = t_uc * t_c + t_uc * (t_uc + 1) / 2``."""
    t_uc = np.asarray(uncached_tokens, dtype=np.float64)
    t_c = np.asarray(cached_tokens, dtype=np.float64)
    if not np.isfinite(t_uc).all() or not np.isfinite(t_c).all():
        raise ValueError("Token counts must be finite")
    if (t_uc < 0.0).any() or (t_c < 0.0).any():
        raise ValueError("Token counts must be nonnegative")
    return t_uc * t_c + 0.5 * t_uc * (t_uc + 1.0)


def within_error_limits(
    errors: dict[str, float],
    limits: dict[str, float] | None = None,
) -> bool:
    bounds = limits if limits is not None else ERROR_LIMITS
    return all(errors[name] <= limit for name, limit in bounds.items())


@dataclass(frozen=True)
class StepFitReport:
    coefficients: tuple[float, ...]
    holdout_coefficients: tuple[float, ...]
    samples: int
    train_samples: int
    mean_relative_error: float
    p95_relative_error: float
    total_relative_error: float
    condition_number: float
    rank: int
    passed: bool


def fit_steps(
    features: Sequence[Sequence[float]] | np.ndarray,
    durations_sec: Sequence[float] | np.ndarray,
    *,
    minimum_samples: int = 16,
    train_samples: int | None = None,
    error_limits: dict[str, float] | None = None,
) -> StepFitReport:
    """Fit ``features @ c ~= durations_sec`` via column-scaled NNLS with chronological 70/30 holdout."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(durations_sec, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(x) < minimum_samples:
        raise ValueError(f"Insufficient step samples: got {len(y)}, need >= {minimum_samples}")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0.0).any():
        raise ValueError("Non-finite features or nonpositive step durations")

    split = int(len(y) * TRAIN_FRACTION) if train_samples is None else train_samples
    if not isinstance(split, int) or not x.shape[1] <= split < len(y):
        raise ValueError(f"Invalid chronological training split {split} for {len(y)} samples")

    scale = np.maximum(np.linalg.norm(x[:split], axis=0), 1e-30)
    scaled = x[:split] / scale
    rank = int(np.linalg.matrix_rank(scaled))
    if rank != x.shape[1]:
        raise ValueError(f"Step coefficients not identifiable: rank {rank}/{x.shape[1]}")

    holdout_coef = nnls_lawson_hanson(scaled, y[:split]) / scale
    pred = x[split:] @ holdout_coef
    truth = y[split:]
    rel = np.abs(pred - truth) / truth
    errors = {
        "mean_relative": float(rel.mean()),
        "p95_relative": float(np.quantile(rel, 0.95)),
        "total_relative": float(abs(pred.sum() / truth.sum() - 1.0)),
    }

    full_scale = np.maximum(np.linalg.norm(x, axis=0), 1e-30)
    final_coef = nnls_lawson_hanson(x / full_scale, y) / full_scale
    return StepFitReport(
        coefficients=tuple(float(v) for v in final_coef),
        holdout_coefficients=tuple(float(v) for v in holdout_coef),
        samples=len(y),
        train_samples=split,
        mean_relative_error=errors["mean_relative"],
        p95_relative_error=errors["p95_relative"],
        total_relative_error=errors["total_relative"],
        condition_number=float(np.linalg.cond(scaled)),
        rank=rank,
        passed=within_error_limits(errors, error_limits),
    )


@dataclass(frozen=True)
class PrefillStepSample:
    uncached_tokens: tuple[int, ...]
    cached_tokens: tuple[int, ...]
    restored_tokens: int = 0
    duration_sec: float = 0.0


@dataclass(frozen=True)
class DecodeStepSample:
    running_requests: int
    tokens_per_request: float = 1.0
    duration_sec: float = 0.0


@dataclass(frozen=True)
class IterationTimeModel:
    """7-parameter online-fitted Prefill + Decode iteration-time model (seconds)."""

    c0_fixed_sec: float
    c1_per_uncached_tok_sec: float
    c2_per_attn_pair_sec: float
    c3_per_restored_tok_sec: float
    d0_fixed_sec: float
    d1_routed_experts_sec: float
    d2_per_request_sec: float
    experts: int = 256
    top_k: int = 6

    @classmethod
    def fit_from_samples(
        cls,
        prefill_samples: Sequence[PrefillStepSample],
        decode_samples: Sequence[DecodeStepSample],
        *,
        experts: int = 256,
        top_k: int = 6,
        include_restore_term: bool = True,
        minimum_samples: int = 16,
    ) -> tuple[IterationTimeModel, StepFitReport, StepFitReport]:
        p_rows: list[list[float]] = []
        p_sec: list[float] = []
        for s in prefill_samples:
            if len(s.uncached_tokens) != len(s.cached_tokens):
                raise ValueError("Prefill sample uncached/cached tuple lengths must match")
            sum_uc = float(sum(s.uncached_tokens))
            sum_a = float(attention_pairs(s.uncached_tokens, s.cached_tokens).sum())
            row = [1.0, sum_uc, sum_a]
            if include_restore_term:
                row.append(float(s.restored_tokens))
            p_rows.append(row)
            p_sec.append(float(s.duration_sec))

        d_rows: list[list[float]] = []
        d_sec: list[float] = []
        for ds in decode_samples:
            fwd_tokens = float(ds.running_requests) * float(ds.tokens_per_request)
            phi = float(expert_fraction(fwd_tokens, experts=experts, top_k=top_k))
            d_rows.append([1.0, phi, float(ds.running_requests)])
            d_sec.append(float(ds.duration_sec))

        p_report = fit_steps(p_rows, p_sec, minimum_samples=minimum_samples)
        d_report = fit_steps(d_rows, d_sec, minimum_samples=minimum_samples)
        c = p_report.coefficients
        d = d_report.coefficients
        model = cls(
            c0_fixed_sec=c[0],
            c1_per_uncached_tok_sec=c[1],
            c2_per_attn_pair_sec=c[2],
            c3_per_restored_tok_sec=c[3] if include_restore_term else 0.0,
            d0_fixed_sec=d[0],
            d1_routed_experts_sec=d[1],
            d2_per_request_sec=d[2],
            experts=experts,
            top_k=top_k,
        )
        return model, p_report, d_report

    def predict_prefill_iter_sec(
        self,
        uncached_tokens: Sequence[int] | int,
        cached_tokens: Sequence[int] | int,
        *,
        restored_tokens: int = 0,
    ) -> float:
        uc = [uncached_tokens] if isinstance(uncached_tokens, int) else list(uncached_tokens)
        tc = [cached_tokens] if isinstance(cached_tokens, int) else list(cached_tokens)
        sum_uc = float(sum(uc))
        sum_a = float(attention_pairs(uc, tc).sum())
        return (
            self.c0_fixed_sec
            + self.c1_per_uncached_tok_sec * sum_uc
            + self.c2_per_attn_pair_sec * sum_a
            + self.c3_per_restored_tok_sec * float(restored_tokens)
        )

    def predict_decode_iter_sec(
        self,
        running_requests: int,
        *,
        tokens_per_request: float = 1.0,
    ) -> float:
        if running_requests <= 0:
            return 0.0
        fwd = float(running_requests) * float(tokens_per_request)
        phi = float(expert_fraction(fwd, experts=self.experts, top_k=self.top_k))
        return (
            self.d0_fixed_sec
            + self.d1_routed_experts_sec * phi
            + self.d2_per_request_sec * float(running_requests)
        )

    def recommend_prefill_chunk(
        self,
        *,
        cached_tokens: int,
        remaining_uncached_tokens: int,
        target_step_sec: float,
        decode_active_requests: int = 0,
        tokens_per_decode_request: float = 1.0,
        min_chunk: int = 64,
        max_chunk: int = 3072,
        alignment: int = 16,
    ) -> int:
        """Solve the quadratic attention-pair budget for max ``t_uc`` keeping step latency <= ``target_step_sec``."""
        if remaining_uncached_tokens <= 0:
            return 0
        decode_cost = (
            self.predict_decode_iter_sec(
                decode_active_requests, tokens_per_request=tokens_per_decode_request
            )
            if decode_active_requests > 0
            else 0.0
        )
        avail = target_step_sec - max(self.c0_fixed_sec, decode_cost)
        if avail <= 0.0:
            return min(remaining_uncached_tokens, min_chunk)

        a = 0.5 * self.c2_per_attn_pair_sec
        b = self.c1_per_uncached_tok_sec + self.c2_per_attn_pair_sec * (float(cached_tokens) + 0.5)
        if a <= 1e-18:
            u_max = avail / max(b, 1e-12)
        else:
            disc = max(b * b + 4.0 * a * avail, 0.0)
            u_max = (-b + math.sqrt(disc)) / (2.0 * a)

        bounded = int(max(min_chunk, min(max_chunk, math.floor(u_max))))
        if alignment > 1 and bounded >= alignment:
            bounded = (bounded // alignment) * alignment
        return min(remaining_uncached_tokens, max(1, bounded))


@dataclass(frozen=True)
class TopologySpec:
    """Parallelism seed specification for multi-GPU/NPU topology evaluation (INF-1)."""

    name: str
    world_size: int = 8
    tp_size: int = 8
    pp_size: int = 1
    ep_size: int = 1
    async_pp_handoff: bool = False
    dp_size: int = 1
    moe_ep_overlaps_tp: bool = False

    def __post_init__(self) -> None:
        if (
            self.world_size < 1
            or self.dp_size < 1
            or self.tp_size < 1
            or self.pp_size < 1
            or self.ep_size < 1
        ):
            raise ValueError("All parallelism degrees must be >= 1")
        if self.dp_size > 1 or self.moe_ep_overlaps_tp:
            if self.dp_size * self.tp_size * self.pp_size != self.world_size:
                raise ValueError(
                    f"Topology {self.name}: dp*tp*pp must equal world_size ({self.world_size})"
                )
            if self.ep_size > self.world_size or (self.world_size % self.ep_size) != 0:
                raise ValueError(
                    f"Topology {self.name}: ep_size ({self.ep_size}) must divide world_size ({self.world_size})"
                )
            return
        if self.pp_size > 1 and self.ep_size > 1:
            if self.tp_size * self.pp_size * self.ep_size != self.world_size:
                raise ValueError(
                    f"Topology {self.name}: tp*pp*ep must equal world_size ({self.world_size})"
                )
        elif self.pp_size > 1:
            if self.tp_size * self.pp_size != self.world_size:
                raise ValueError(
                    f"Topology {self.name}: tp*pp must equal world_size ({self.world_size})"
                )
        elif self.ep_size > 1:
            if self.tp_size * self.ep_size != self.world_size:
                raise ValueError(
                    f"Topology {self.name}: tp*ep must equal world_size ({self.world_size})"
                )
        elif self.tp_size != self.world_size:
            raise ValueError(
                f"Topology {self.name}: tp_size ({self.tp_size}) must equal world_size ({self.world_size})"
            )


@dataclass(frozen=True)
class HardwareTopologyParams:
    """Multi-GPU/NPU interconnect & MoE architecture parameters for INF-1 topology ranking."""

    num_layers: int = 40
    allreduces_per_layer: int = 2
    hidden_dim: int = 5120
    moe_intermediate_full: int = 2304
    dtype_bytes: int = 2
    base_compute_us_per_tok: float = 14.0
    active_weights_gb_per_layer: float = 0.64
    gpu_hbm_bw_gbps: float = 1600.0
    tp4_moe_gemm_speedup: float = 1.18
    pcie_allreduce_lat_us_tp8: float = 24.0
    pcie_allreduce_lat_us_tp4: float = 12.0
    pcie_allreduce_bw_gbps_tp8: float = 22.0
    pcie_allreduce_bw_gbps_tp4: float = 42.0
    ep_all2all_lat_us: float = 20.0
    ep_all2all_bw_gbps: float = 24.0
    copy_engine_lat_us: float = 6.0
    copy_engine_p2p_bw_gbps: float = 48.0
    dies_per_package: int = 1
    sio_intra_package_bw_gbps: float | None = None
    hccs_inter_package_bw_gbps: float | None = None
    hccs_allreduce_lat_us_tp16: float = 48.0
    dp_attn_kv_us_per_tok: float = 0.0


@dataclass(frozen=True)
class TopologyEvalResult:
    """Analytical step-time breakdown for one parallel topology seed (INF-1)."""

    topology: TopologySpec
    phase: Literal["prefill", "decode"]
    batch_tokens: int
    microbatches: int
    compute_ms: float
    comm_ms: float
    pp_bubble_ms: float
    total_step_ms: float
    sync_allreduce_count: int
    moe_width_per_gpu: int


def default_sm120_topology_seeds(world_size: int = 8) -> tuple[TopologySpec, ...]:
    """Return canonical 8-GPU PCIe/PXB topology seeds: TP=8, EP=2xTP=4, Prefill PP=2xTP=4."""
    if world_size != 8:
        return (TopologySpec(name=f"tp{world_size}", world_size=world_size, tp_size=world_size),)
    return (
        TopologySpec(name="tp8", world_size=8, tp_size=8, pp_size=1, ep_size=1),
        TopologySpec(name="ep2_tp4", world_size=8, tp_size=4, pp_size=1, ep_size=2),
        TopologySpec(
            name="pp2_tp4_prefill",
            world_size=8,
            tp_size=4,
            pp_size=2,
            ep_size=1,
            async_pp_handoff=True,
        ),
    )


def default_ascend_910c_topology_seeds(world_size: int = 16) -> tuple[TopologySpec, ...]:
    """Return canonical 16-die Ascend 910C (Atlas A3) DP-Attention + EP-MoE topology seeds."""
    if world_size != 16:
        return (
            TopologySpec(
                name=f"ascend_tp{world_size}_ep{world_size}",
                world_size=world_size,
                dp_size=1,
                tp_size=world_size,
                pp_size=1,
                ep_size=world_size,
                moe_ep_overlaps_tp=True,
            ),
        )
    return (
        TopologySpec(
            name="ascend_dp2_tp8_ep16",
            world_size=16,
            dp_size=2,
            tp_size=8,
            pp_size=1,
            ep_size=16,
            moe_ep_overlaps_tp=True,
        ),
        TopologySpec(
            name="ascend_dp4_tp4_ep16",
            world_size=16,
            dp_size=4,
            tp_size=4,
            pp_size=1,
            ep_size=16,
            moe_ep_overlaps_tp=True,
        ),
        TopologySpec(
            name="ascend_tp16_ep16",
            world_size=16,
            dp_size=1,
            tp_size=16,
            pp_size=1,
            ep_size=16,
            moe_ep_overlaps_tp=True,
        ),
    )


def default_ascend_910c_topology_params() -> HardwareTopologyParams:
    """Calibrated 16-die Ascend 910C (Atlas A3 dual-die SIO + HCCS) roofline parameters."""
    return HardwareTopologyParams(
        num_layers=40,
        allreduces_per_layer=2,
        hidden_dim=5120,
        moe_intermediate_full=2304,
        dtype_bytes=2,
        base_compute_us_per_tok=18.0,
        active_weights_gb_per_layer=0.52,
        gpu_hbm_bw_gbps=1600.0,
        tp4_moe_gemm_speedup=1.15,
        pcie_allreduce_lat_us_tp4=18.0,
        pcie_allreduce_lat_us_tp8=28.0,
        pcie_allreduce_bw_gbps_tp4=96.0,
        pcie_allreduce_bw_gbps_tp8=64.0,
        ep_all2all_lat_us=36.0,
        ep_all2all_bw_gbps=52.0,
        copy_engine_lat_us=8.0,
        copy_engine_p2p_bw_gbps=96.0,
        dies_per_package=2,
        sio_intra_package_bw_gbps=200.0,
        hccs_inter_package_bw_gbps=56.0,
        hccs_allreduce_lat_us_tp16=48.0,
        dp_attn_kv_us_per_tok=42.0,
    )


def effective_dual_die_collective_bw_gbps(
    tp_size: int,
    *,
    dies_per_package: int,
    sio_bw_gbps: float,
    hccs_bw_gbps: float,
) -> float:
    """Compute effective collective ring bandwidth across intra-package SIO and inter-package HCCS."""
    if tp_size <= 1:
        return sio_bw_gbps
    if dies_per_package <= 1 or tp_size <= dies_per_package:
        return sio_bw_gbps
    # In a dual-die ring spanning `packages = tp_size / dies_per_package`, one hop per
    # package stays on high-speed SIO while package-crossing hops traverse HCCS.
    intra_frac = float(dies_per_package - 1) / float(dies_per_package)
    inter_frac = 1.0 - intra_frac
    harmonic_bw = 1.0 / (intra_frac / sio_bw_gbps + inter_frac / hccs_bw_gbps)
    packages = float(tp_size) / float(dies_per_package)
    congestion = 1.0 + 0.08 * max(0.0, packages - 2.0)
    return harmonic_bw / congestion


def evaluate_parallel_topology(
    spec: TopologySpec,
    *,
    phase: Literal["prefill", "decode"],
    batch_tokens: int,
    microbatches: int = 4,
    hw: HardwareTopologyParams | None = None,
) -> TopologyEvalResult:
    """Evaluate step latency for `spec` on PCIe/PXB or dual-die SIO/HCCS hardware (INF-1)."""
    if batch_tokens <= 0:
        raise ValueError("batch_tokens must be positive")
    if microbatches <= 0:
        raise ValueError("microbatches must be positive")
    cfg = hw if hw is not None else HardwareTopologyParams()

    local_batch_tokens = float(batch_tokens) / float(spec.dp_size)
    moe_width = max(
        1,
        cfg.moe_intermediate_full // (1 if spec.moe_ep_overlaps_tp else spec.tp_size),
    )
    # Wider per-GPU MoE GEMM (e.g., I=576 at TP=4 vs I=288 at TP=8) raises Tensor Core utilization.
    gemm_eff = cfg.tp4_moe_gemm_speedup if moe_width >= (cfg.moe_intermediate_full // 4) else 1.0
    layers_per_stage = cfg.num_layers / float(spec.pp_size)
    # Total per-stage compute scales with local DP tokens / tp_size and layers / pp_size,
    # floored by HBM weight-streaming time across participating dies (dominant on low-batch decode).
    flop_us = (
        local_batch_tokens
        * cfg.base_compute_us_per_tok
        * (8.0 / float(spec.tp_size))
        * (layers_per_stage / float(cfg.num_layers))
        / gemm_eff
    )
    attn_dp_us = (
        local_batch_tokens
        * cfg.dp_attn_kv_us_per_tok
        * (layers_per_stage / float(cfg.num_layers))
    )
    stage_weight_gb = layers_per_stage * cfg.active_weights_gb_per_layer
    weight_shard_divisor = (
        float(spec.tp_size) if spec.moe_ep_overlaps_tp else float(spec.tp_size * spec.ep_size)
    )
    hbm_bw_us = (stage_weight_gb / (weight_shard_divisor * cfg.gpu_hbm_bw_gbps)) * 1e6
    compute_us = max(flop_us, hbm_bw_us) + attn_dp_us

    payload_bytes = local_batch_tokens * float(cfg.hidden_dim) * float(cfg.dtype_bytes)
    if (
        cfg.sio_intra_package_bw_gbps is not None
        and cfg.hccs_inter_package_bw_gbps is not None
    ):
        ar_bw_gbps = effective_dual_die_collective_bw_gbps(
            spec.tp_size,
            dies_per_package=cfg.dies_per_package,
            sio_bw_gbps=cfg.sio_intra_package_bw_gbps,
            hccs_bw_gbps=cfg.hccs_inter_package_bw_gbps,
        )
        if spec.tp_size <= 4:
            ar_lat_us = cfg.pcie_allreduce_lat_us_tp4
        elif spec.tp_size <= 8:
            ar_lat_us = cfg.pcie_allreduce_lat_us_tp8
        else:
            ar_lat_us = cfg.hccs_allreduce_lat_us_tp16
    else:
        is_tp4_or_smaller = spec.tp_size <= 4
        ar_lat_us = cfg.pcie_allreduce_lat_us_tp4 if is_tp4_or_smaller else cfg.pcie_allreduce_lat_us_tp8
        ar_bw_gbps = cfg.pcie_allreduce_bw_gbps_tp4 if is_tp4_or_smaller else cfg.pcie_allreduce_bw_gbps_tp8
    ring_factor = 2.0 * (spec.tp_size - 1) / float(spec.tp_size) if spec.tp_size > 1 else 0.0
    per_ar_us = ar_lat_us + (ring_factor * payload_bytes) / (ar_bw_gbps * 1e3)

    if spec.ep_size > 1:
        # Attention layers run TP AllReduce; MoE layers run EP All-to-All dispatch+combine.
        ar_count = int(round(layers_per_stage))
        a2a_count = int(round(layers_per_stage)) * 2
        a2a_bytes = payload_bytes * (1.0 - 1.0 / float(spec.ep_size))
        per_a2a_us = cfg.ep_all2all_lat_us + a2a_bytes / (cfg.ep_all2all_bw_gbps * 1e3)
        comm_us = ar_count * per_ar_us + a2a_count * per_a2a_us
    else:
        ar_count = int(round(layers_per_stage)) * cfg.allreduces_per_layer
        comm_us = ar_count * per_ar_us

    pp_handoff_us = 0.0
    pp_bubble_us = 0.0
    if spec.pp_size > 1:
        handoffs = spec.pp_size - 1
        raw_handoff_us = handoffs * (
            cfg.copy_engine_lat_us + payload_bytes / (cfg.copy_engine_p2p_bw_gbps * 1e3)
        )
        # Copy-Engine async handoff overlaps with pipelined microbatches (residual 1-microbatch tail).
        if spec.async_pp_handoff and microbatches >= 2:
            pp_handoff_us = raw_handoff_us / float(microbatches)
        else:
            pp_handoff_us = raw_handoff_us

        stage_work_us = compute_us + comm_us
        effective_mb = 1 if phase == "decode" else microbatches
        pp_bubble_us = stage_work_us * float(spec.pp_size - 1) / float(effective_mb)

    total_us = compute_us + comm_us + pp_handoff_us + pp_bubble_us
    return TopologyEvalResult(
        topology=spec,
        phase=phase,
        batch_tokens=batch_tokens,
        microbatches=microbatches,
        compute_ms=compute_us / 1000.0,
        comm_ms=(comm_us + pp_handoff_us) / 1000.0,
        pp_bubble_ms=pp_bubble_us / 1000.0,
        total_step_ms=total_us / 1000.0,
        sync_allreduce_count=ar_count,
        moe_width_per_gpu=moe_width,
    )


def rank_parallel_topology_seeds(
    *,
    phase: Literal["prefill", "decode"],
    batch_tokens: int,
    microbatches: int = 4,
    hw: HardwareTopologyParams | None = None,
    candidates: Sequence[TopologySpec] | None = None,
) -> list[TopologyEvalResult]:
    """Rank candidate parallel topology seeds by predicted `total_step_ms` ascending (INF-1)."""
    seeds = candidates if candidates is not None else default_sm120_topology_seeds()
    results = [
        evaluate_parallel_topology(
            spec,
            phase=phase,
            batch_tokens=batch_tokens,
            microbatches=microbatches,
            hw=hw,
        )
        for spec in seeds
    ]
    results.sort(key=lambda r: r.total_step_ms)
    return results


@dataclass(frozen=True)
class DeploymentConfig:
    """Candidate serving deployment configuration for Pareto frontier search (P0-2).

    `pd_uncached_threshold_tokens`:
      - `None`: infinity (pure aggregated serving on `topology.world_size` GPUs).
      - `0`: full P/D disaggregation (`prefill_gpus` + `decode_gpus`).
      - `> 0`: hybrid home-server routing (prefill locally when uncached tokens <= threshold).
    """

    topology: TopologySpec
    concurrency: int
    pd_uncached_threshold_tokens: int | None = None
    prefill_gpus: int = 0
    decode_gpus: int = 0
    draft_tokens: int = 0
    acceptance_length: float = 1.0

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.acceptance_length < 1.0:
            raise ValueError("acceptance_length must be >= 1.0")
        if self.pd_uncached_threshold_tokens is not None and self.pd_uncached_threshold_tokens < 0:
            raise ValueError("pd_uncached_threshold_tokens must be None or >= 0")
        if self.prefill_gpus < 0 or self.decode_gpus < 0:
            raise ValueError("prefill_gpus and decode_gpus must be >= 0")

    @property
    def is_disaggregated(self) -> bool:
        return self.pd_uncached_threshold_tokens is not None and self.prefill_gpus > 0

    @property
    def effective_decode_gpus(self) -> int:
        return self.decode_gpus if self.decode_gpus > 0 else self.topology.world_size

    @property
    def total_gpus(self) -> int:
        if self.is_disaggregated:
            return self.prefill_gpus + self.effective_decode_gpus
        return self.topology.world_size


@dataclass(frozen=True)
class FrontierPoint:
    """One predicted or measured point on the (interactivity, throughput/GPU) Pareto plane."""

    config: DeploymentConfig
    interactivity_tok_s_per_user: float
    throughput_tok_s_per_gpu: float
    p90_ttft_ms: float
    p90_e2el_ms: float
    is_measured: bool = False


@dataclass(frozen=True)
class CalibrationResidual:
    """Residual diagnosis emitted after comparing a predicted deployment against real hardware."""

    config: DeploymentConfig
    predicted_interactivity: float
    actual_interactivity: float
    interactivity_rel_error: float
    predicted_throughput_per_gpu: float
    actual_throughput_per_gpu: float
    throughput_rel_error: float
    predicted_ttft_ms: float
    actual_ttft_ms: float
    ttft_rel_error: float
    dominant_error_source: Literal[
        "decode_step",
        "prefill_or_ttft",
        "comm_or_kv_transfer",
        "calibrated_ok",
    ]
    diagnosis: str


def compute_pareto_frontier(points: Sequence[FrontierPoint]) -> list[FrontierPoint]:
    """Return non-dominated points on `(interactivity, throughput_per_gpu)`, sorted by interactivity."""
    if not points:
        return []
    ordered = sorted(
        points,
        key=lambda p: (-p.interactivity_tok_s_per_user, -p.throughput_tok_s_per_gpu),
    )
    frontier_desc: list[FrontierPoint] = []
    best_tput = -1.0
    for pt in ordered:
        if pt.throughput_tok_s_per_gpu > best_tput + 1e-12:
            frontier_desc.append(pt)
            best_tput = pt.throughput_tok_s_per_gpu
    frontier_desc.reverse()
    return frontier_desc


def interpolated_frontier_throughput(
    frontier: Sequence[FrontierPoint],
    interactivity: float,
) -> float | None:
    """Linearly interpolate frontier throughput/GPU at `interactivity`, or None if beyond max."""
    if not frontier:
        return None
    ordered = compute_pareto_frontier(frontier)
    if interactivity > ordered[-1].interactivity_tok_s_per_user:
        return None
    if interactivity <= ordered[0].interactivity_tok_s_per_user:
        return ordered[0].throughput_tok_s_per_gpu
    for idx in range(len(ordered) - 1):
        left = ordered[idx]
        right = ordered[idx + 1]
        if left.interactivity_tok_s_per_user <= interactivity <= right.interactivity_tok_s_per_user:
            span = right.interactivity_tok_s_per_user - left.interactivity_tok_s_per_user
            if span <= 1e-12:
                return max(left.throughput_tok_s_per_gpu, right.throughput_tok_s_per_gpu)
            frac = (interactivity - left.interactivity_tok_s_per_user) / span
            return (
                left.throughput_tok_s_per_gpu
                + frac * (right.throughput_tok_s_per_gpu - left.throughput_tok_s_per_gpu)
            )
    return ordered[-1].throughput_tok_s_per_gpu


def dominates_or_extends_frontier(
    candidate: FrontierPoint,
    frontier: Sequence[FrontierPoint],
    *,
    min_gain_ratio: float = 1.01,
    max_ttft_ms: float | None = None,
) -> bool:
    """Return True if `candidate` beats/extends `frontier` while honoring `max_ttft_ms`."""
    if max_ttft_ms is not None and candidate.p90_ttft_ms > max_ttft_ms:
        return False
    if not frontier:
        return True
    interp = interpolated_frontier_throughput(frontier, candidate.interactivity_tok_s_per_user)
    if interp is None:
        return True
    return candidate.throughput_tok_s_per_gpu >= interp * min_gain_ratio


class OnlineFrontierPredictor:
    """Online residual-calibrated deployment predictor for Pareto frontier search (P0-2).

    Implements the uSmith predict -> measure-frontier-beating -> residual-diagnosis ->
    calibrate loop over `HardwareTopologyParams`, supporting continuous P/D routing
    thresholds (`0` to `None`/infinity) and explicit TTFT gates.
    """

    def __init__(
        self,
        hw: HardwareTopologyParams | None = None,
        *,
        decode_scale: float = 1.0,
        prefill_scale: float = 1.0,
        kv_transfer_scale: float = 1.0,
    ) -> None:
        self.hw = hw if hw is not None else HardwareTopologyParams()
        self.decode_scale = float(decode_scale)
        self.prefill_scale = float(prefill_scale)
        self.kv_transfer_scale = float(kv_transfer_scale)
        self.history: list[CalibrationResidual] = []

    def predict_deployment(
        self,
        config: DeploymentConfig,
        *,
        avg_uncached_prompt_tokens: int = 2048,
        avg_cached_prompt_tokens: int = 16384,
        avg_output_tokens: int = 512,
        kv_bytes_per_token: float = 65536.0,
    ) -> FrontierPoint:
        """Predict interactivity, throughput/GPU, p90 TTFT, and p90 E2EL for `config`."""
        if avg_uncached_prompt_tokens <= 0 or avg_output_tokens <= 0:
            raise ValueError("Prompt and output token counts must be positive")

        decode_batch_tokens = max(1, config.concurrency * (1 + config.draft_tokens))
        decode_eval = evaluate_parallel_topology(
            config.topology,
            phase="decode",
            batch_tokens=decode_batch_tokens,
            microbatches=1,
            hw=self.hw,
        )
        decode_step_ms = decode_eval.total_step_ms * self.decode_scale

        prefill_eval = evaluate_parallel_topology(
            config.topology,
            phase="prefill",
            batch_tokens=max(1, avg_uncached_prompt_tokens),
            microbatches=max(1, min(4, config.concurrency)),
            hw=self.hw,
        )
        prefill_step_ms = prefill_eval.total_step_ms * self.prefill_scale

        use_disagg = (
            config.is_disaggregated
            and config.pd_uncached_threshold_tokens is not None
            and avg_uncached_prompt_tokens > config.pd_uncached_threshold_tokens
        )

        if use_disagg:
            # Disaggregated P/D: prefill runs on dedicated prefill GPUs without pausing decode,
            # while KV cache pages transfer over P2P/fabric memory before decode starts.
            total_kv_bytes = float(avg_uncached_prompt_tokens + avg_cached_prompt_tokens) * kv_bytes_per_token
            kv_transfer_ms = (
                (self.hw.copy_engine_lat_us / 1000.0)
                + total_kv_bytes / (self.hw.copy_engine_p2p_bw_gbps * 1e6)
            ) * self.kv_transfer_scale
            # Queueing factor on prefill pool scales with concurrency / prefill_gpus.
            prefill_queue = 1.0 + 0.15 * max(0.0, float(config.concurrency) / float(config.prefill_gpus) - 1.0)
            p90_ttft_ms = prefill_step_ms * prefill_queue + kv_transfer_ms
            effective_itl_ms = decode_step_ms / config.acceptance_length
        else:
            # Aggregated: prefill shares decode GPUs, introducing periodic prefill pauses
            # amortized across output steps.
            decode_steps_per_req = max(1.0, float(avg_output_tokens) / config.acceptance_length)
            prefill_pause_per_decode_step_ms = (
                prefill_step_ms * float(config.concurrency)
            ) / max(1.0, decode_steps_per_req * float(config.concurrency))
            # Aggregated queueing grows with concurrency.
            p90_ttft_ms = prefill_step_ms * (1.0 + 0.25 * max(0, config.concurrency - 1))
            effective_itl_ms = (
                decode_step_ms + 0.20 * prefill_pause_per_decode_step_ms
            ) / config.acceptance_length

        interactivity = 1000.0 / max(effective_itl_ms, 1e-6)
        decode_wall_ms = effective_itl_ms * float(avg_output_tokens)
        p90_e2el_ms = p90_ttft_ms + decode_wall_ms

        total_tokens_per_req = float(
            avg_uncached_prompt_tokens + avg_cached_prompt_tokens + avg_output_tokens
        )
        # Throughput counts every GPU in the deployment (prefill GPUs included).
        req_per_sec = float(config.concurrency) / max(p90_e2el_ms / 1000.0, 1e-6)
        throughput_per_gpu = (req_per_sec * total_tokens_per_req) / float(config.total_gpus)

        return FrontierPoint(
            config=config,
            interactivity_tok_s_per_user=round(interactivity, 3),
            throughput_tok_s_per_gpu=round(throughput_per_gpu, 3),
            p90_ttft_ms=round(p90_ttft_ms, 3),
            p90_e2el_ms=round(p90_e2el_ms, 3),
            is_measured=False,
        )

    def select_frontier_beating_candidates(
        self,
        candidates: Sequence[DeploymentConfig],
        current_frontier: Sequence[FrontierPoint],
        *,
        avg_uncached_prompt_tokens: int = 2048,
        avg_cached_prompt_tokens: int = 16384,
        avg_output_tokens: int = 512,
        max_ttft_ms: float | None = None,
        min_gain_ratio: float = 1.01,
        top_k: int = 4,
    ) -> list[FrontierPoint]:
        """Predict all candidates and return top-k expected to beat/extend `current_frontier`."""
        scored: list[tuple[float, FrontierPoint]] = []
        for cfg in candidates:
            pred = self.predict_deployment(
                cfg,
                avg_uncached_prompt_tokens=avg_uncached_prompt_tokens,
                avg_cached_prompt_tokens=avg_cached_prompt_tokens,
                avg_output_tokens=avg_output_tokens,
            )
            if not dominates_or_extends_frontier(
                pred,
                current_frontier,
                min_gain_ratio=min_gain_ratio,
                max_ttft_ms=max_ttft_ms,
            ):
                continue
            interp = interpolated_frontier_throughput(
                current_frontier, pred.interactivity_tok_s_per_user
            )
            if interp is None or interp <= 0.0:
                margin = 10.0 + pred.interactivity_tok_s_per_user / 1000.0
            else:
                margin = pred.throughput_tok_s_per_gpu / interp
            scored.append((margin, pred))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [pt for _, pt in scored[:top_k]]

    def record_measurement_and_calibrate(
        self,
        predicted: FrontierPoint,
        actual: FrontierPoint,
        *,
        learning_rate: float = 0.5,
        ok_tolerance: float = 0.08,
    ) -> CalibrationResidual:
        """Compare predicted vs. measured point, diagnose residual, and update online scales."""
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")

        int_rel = abs(predicted.interactivity_tok_s_per_user - actual.interactivity_tok_s_per_user) / max(
            actual.interactivity_tok_s_per_user, 1e-6
        )
        tput_rel = abs(predicted.throughput_tok_s_per_gpu - actual.throughput_tok_s_per_gpu) / max(
            actual.throughput_tok_s_per_gpu, 1e-6
        )
        ttft_rel = abs(predicted.p90_ttft_ms - actual.p90_ttft_ms) / max(actual.p90_ttft_ms, 1e-6)

        # Ratio > 1 means actual latency was slower than predicted.
        decode_lat_ratio = max(
            0.25,
            min(
                4.0,
                predicted.interactivity_tok_s_per_user
                / max(actual.interactivity_tok_s_per_user, 1e-6),
            ),
        )
        ttft_lat_ratio = max(
            0.25,
            min(4.0, actual.p90_ttft_ms / max(predicted.p90_ttft_ms, 1e-6)),
        )

        if max(int_rel, tput_rel, ttft_rel) <= ok_tolerance:
            source: Literal[
                "decode_step",
                "prefill_or_ttft",
                "comm_or_kv_transfer",
                "calibrated_ok",
            ] = "calibrated_ok"
            diagnosis = (
                f"Prediction within {ok_tolerance:.0%} tolerance "
                f"(interactivity_err={int_rel:.1%}, tput_err={tput_rel:.1%}, ttft_err={ttft_rel:.1%})."
            )
        elif int_rel >= ttft_rel:
            source = "decode_step"
            self.decode_scale = max(
                0.25, min(4.0, self.decode_scale * (decode_lat_ratio ** learning_rate))
            )
            diagnosis = (
                f"Decode-step latency mismatch ({int_rel:.1%} interactivity error): "
                f"calibrated decode_scale -> {self.decode_scale:.3f}."
            )
        elif actual.config.is_disaggregated:
            source = "comm_or_kv_transfer"
            self.kv_transfer_scale = max(
                0.25, min(4.0, self.kv_transfer_scale * (ttft_lat_ratio ** learning_rate))
            )
            self.prefill_scale = max(
                0.25, min(4.0, self.prefill_scale * (ttft_lat_ratio ** (0.5 * learning_rate)))
            )
            diagnosis = (
                f"Disaggregated TTFT/KV-transfer mismatch ({ttft_rel:.1%} TTFT error): "
                f"calibrated kv_transfer_scale -> {self.kv_transfer_scale:.3f}, "
                f"prefill_scale -> {self.prefill_scale:.3f}."
            )
        else:
            source = "prefill_or_ttft"
            self.prefill_scale = max(
                0.25, min(4.0, self.prefill_scale * (ttft_lat_ratio ** learning_rate))
            )
            diagnosis = (
                f"Aggregated prefill/TTFT mismatch ({ttft_rel:.1%} TTFT error): "
                f"calibrated prefill_scale -> {self.prefill_scale:.3f}."
            )

        residual = CalibrationResidual(
            config=actual.config,
            predicted_interactivity=predicted.interactivity_tok_s_per_user,
            actual_interactivity=actual.interactivity_tok_s_per_user,
            interactivity_rel_error=round(int_rel, 4),
            predicted_throughput_per_gpu=predicted.throughput_tok_s_per_gpu,
            actual_throughput_per_gpu=actual.throughput_tok_s_per_gpu,
            throughput_rel_error=round(tput_rel, 4),
            predicted_ttft_ms=predicted.p90_ttft_ms,
            actual_ttft_ms=actual.p90_ttft_ms,
            ttft_rel_error=round(ttft_rel, 4),
            dominant_error_source=source,
            diagnosis=diagnosis,
        )
        self.history.append(residual)
        return residual

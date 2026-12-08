"""Online-calibrated Roofline iteration-time models for Prefill and MoE/Speculative Decode.

Implements the closed-form iteration-time equations and chronological 70/30
Non-Negative Least Squares (NNLS) calibration procedure from Evolving Infra
(arXiv:2611.12304, Section 5.1 & Appendix B.1-B.3), adapted for Evolith's L2
scheduler verification and DeepSeek-V4.1-Flash / Qwen3.5 step traces without
requiring SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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

    x = np.zeros(n, dtype=np.float64)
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
            x = x + alpha * (z - x)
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
        for s in decode_samples:
            fwd_tokens = float(s.running_requests) * float(s.tokens_per_request)
            phi = float(expert_fraction(fwd_tokens, experts=experts, top_k=top_k))
            d_rows.append([1.0, phi, float(s.running_requests)])
            d_sec.append(float(s.duration_sec))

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

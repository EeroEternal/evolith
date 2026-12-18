"""Shadow traffic quantile calibration, vLLM backport contract & self-hosting flywheel (INF-4).

Prevents Evolith from overfitting to static `in512/in1024` tiers by synthesizing
32K-128K Agent verification tiers directly from sanitized Nebula shadow traffic
shape distributions `(cached_len, uncached_len, output_len, concurrency)`, tracks
self-hosted proposer flywheel adoption (`>= 70%`), and enforces fail-closed
quality checks for `xengine -> evolith.lab (vLLM)` SM120 kernel backports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

_SELF_HOSTED_PROPOSERS: frozenset[str] = frozenset({"openai", "xengine", "nebula", "local_openai"})


@dataclass(frozen=True)
class ShadowRequestSample:
    """Sanitized numeric shape telemetry from one Nebula shadow request (zero prompt text/PII)."""

    cached_len: int
    uncached_len: int
    output_len: int
    concurrency: int

    def __post_init__(self) -> None:
        if self.cached_len < 0 or self.uncached_len <= 0 or self.output_len <= 0 or self.concurrency <= 0:
            raise ValueError(
                "ShadowRequestSample requires cached_len >= 0 and positive uncached_len, output_len, concurrency"
            )

    @property
    def total_input_len(self) -> int:
        return self.cached_len + self.uncached_len


@dataclass(frozen=True)
class ShadowDistributionSummary:
    """Quantile summary of sanitized shadow traffic shapes."""

    sample_count: int
    input_len_p50: int
    input_len_p90: int
    input_len_p95: int
    output_len_p50: int
    output_len_p95: int
    concurrency_p50: int
    concurrency_p95: int
    cache_hit_ratio_p50: float


def _quantile_int(values: Sequence[int], q: float, *, low: int, high: int) -> int:
    val = int(round(float(np.quantile(np.asarray(values, dtype=np.float64), q))))
    return max(low, min(high, val))


def synthesize_agent_verify_tiers(
    samples: Sequence[ShadowRequestSample],
    *,
    min_ctx: int = 32768,
    max_ctx: int = 131072,
    min_samples: int = 8,
) -> tuple[str, ShadowDistributionSummary]:
    """Generate dynamic `32K-128K` Agent `verify_tiers` from sanitized shadow traffic (INF-4)."""
    if len(samples) < min_samples:
        raise ValueError(
            f"[Evolith-INF4-01] Need at least {min_samples} shadow traffic samples, got {len(samples)} | "
            "too few samples produces noisy quantile tiers | "
            "Fix: collect more sanitized Nebula shadow request shape samples."
        )
    if min_ctx <= 0 or max_ctx < min_ctx:
        raise ValueError("Require 0 < min_ctx <= max_ctx")

    inputs = [s.total_input_len for s in samples]
    outputs = [s.output_len for s in samples]
    concs = [s.concurrency for s in samples]
    hit_ratios = [s.cached_len / float(s.total_input_len) for s in samples]

    in_p50 = _quantile_int(inputs, 0.50, low=min_ctx, high=max_ctx)
    in_p90 = _quantile_int(inputs, 0.90, low=min_ctx, high=max_ctx)
    in_p95 = _quantile_int(inputs, 0.95, low=min_ctx, high=max_ctx)
    out_p50 = _quantile_int(outputs, 0.50, low=64, high=4096)
    out_p95 = _quantile_int(outputs, 0.95, low=64, high=4096)
    c_p50 = _quantile_int(concs, 0.50, low=1, high=128)
    c_p95 = _quantile_int(concs, 0.95, low=1, high=128)
    c_p90 = _quantile_int(concs, 0.90, low=1, high=128)
    hit_p50 = float(np.quantile(np.asarray(hit_ratios, dtype=np.float64), 0.50))

    tiers = (
        f"agent_p50:{c_p50}:{max(c_p50 * 2, 4)}:{in_p50}:{out_p50};"
        f"agent_p90:{c_p90}:{max(c_p90 * 2, 4)}:{in_p90}:{out_p50};"
        f"agent_p95:{c_p95}:{max(c_p95 * 2, 4)}:{in_p95}:{out_p95}"
    )
    summary = ShadowDistributionSummary(
        sample_count=len(samples),
        input_len_p50=in_p50,
        input_len_p90=in_p90,
        input_len_p95=in_p95,
        output_len_p50=out_p50,
        output_len_p95=out_p95,
        concurrency_p50=c_p50,
        concurrency_p95=c_p95,
        cache_hit_ratio_p50=hit_p50,
    )
    return tiers, summary


@dataclass(frozen=True)
class SelfHostingFlywheelReport:
    """Tracks progress toward `> 70%` self-hosted local `xengine / Nebula` proposer sessions (INF-4)."""

    total_sessions: int
    self_hosted_sessions: int
    self_hosted_ratio: float
    target_ratio: float
    meets_target: bool


def evaluate_self_hosting_flywheel(
    proposer_backends: Sequence[str],
    *,
    target_ratio: float = 0.70,
) -> SelfHostingFlywheelReport:
    """Measure the fraction of evolution sessions powered by self-hosted `xengine / Nebula`."""
    total = len(proposer_backends)
    if total == 0:
        return SelfHostingFlywheelReport(
            total_sessions=0,
            self_hosted_sessions=0,
            self_hosted_ratio=0.0,
            target_ratio=target_ratio,
            meets_target=False,
        )
    self_hosted = sum(1 for b in proposer_backends if b.strip().lower() in _SELF_HOSTED_PROPOSERS)
    ratio = float(self_hosted) / float(total)
    return SelfHostingFlywheelReport(
        total_sessions=total,
        self_hosted_sessions=self_hosted,
        self_hosted_ratio=ratio,
        target_ratio=target_ratio,
        meets_target=ratio >= target_ratio,
    )


def build_vllm_backport_manifest(
    *,
    kernel_name: str,
    source_relpath: str,
    verified_speedup_pct: float,
    gpu_arch: str = "sm120",
    parity_exact_match: float = 1.0,
) -> dict[str, object]:
    """Build a fail-closed `xengine -> evolith.lab (vLLM)` SM120 kernel backport manifest (INF-4)."""
    if parity_exact_match != 1.0:
        raise ValueError(
            f"[Evolith-INF4-01] Refusing vLLM backport for `{kernel_name}`: "
            f"parity_exact_match={parity_exact_match} != 1.0 | "
            "only 100% lossless verified kernels may backport to evolith.lab | "
            "Fix: resolve greedy parity drift before exporting backport manifest."
        )
    if verified_speedup_pct <= 0.0:
        raise ValueError(
            f"[Evolith-INF4-01] Refusing vLLM backport for `{kernel_name}`: "
            f"verified_speedup_pct={verified_speedup_pct} <= 0 | "
            "backports must demonstrate positive measured gain | "
            "Fix: verify positive end-to-end gain against incumbent first."
        )
    return {
        "schema": "evolith.vllm_backport.v1",
        "kernel_name": kernel_name,
        "source_relpath": source_relpath,
        "target_track": "evolith.lab/vllm",
        "gpu_arch": gpu_arch,
        "verified_speedup_pct": round(float(verified_speedup_pct), 4),
        "parity_exact_match": 1.0,
    }

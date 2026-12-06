"""Asymmetric Disaggregated Prefill-Decode (PD) Topology & Nebula L3 Co-Evaluation (`P2-1`).

Evaluates heterogeneous Prefill Island (e.g. `DP=2×TP=4`) + Decode Island (e.g. `TP=8`)
topologies jointly with cross-island KV-cache transfer physics and Nebula L3
prefix-affinity + short-request PD-bypass routing against a colocated incumbent.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.topology import TopologySpec


class KvTransferChannelSpec(BaseModel):
    """Physical KV-cache transport contract between disaggregated Prefill and Decode islands."""

    model_config = ConfigDict(frozen=True)

    transport: str = "rdma_rc"  # "rdma_rc" | "pcie_p2p" | "host_dram_ring"
    effective_gbps: float = Field(default=320.0, gt=0.0)
    per_transfer_setup_us: float = Field(default=45.0, ge=0.0)
    kv_bytes_per_token: int = Field(default=65536, gt=0)
    overlap_with_prefill_tail_ratio: float = Field(default=0.55, ge=0.0, le=0.95)

    def raw_transfer_ms(self, uncached_tokens: int) -> float:
        if uncached_tokens <= 0:
            return 0.0
        total_bits = float(uncached_tokens) * float(self.kv_bytes_per_token) * 8.0
        wire_ms = (total_bits / (self.effective_gbps * 1e9)) * 1000.0
        return (self.per_transfer_setup_us / 1000.0) + wire_ms

    def unoverlapped_ttft_penalty_ms(self, uncached_tokens: int) -> float:
        if uncached_tokens <= 0:
            return 0.0
        total_bits = float(uncached_tokens) * float(self.kv_bytes_per_token) * 8.0
        wire_ms = (total_bits / (self.effective_gbps * 1e9)) * 1000.0
        unoverlapped_wire = wire_ms * (1.0 - self.overlap_with_prefill_tail_ratio)
        return (self.per_transfer_setup_us / 1000.0) + unoverlapped_wire


class NebulaRoutingPolicySpec(BaseModel):
    """L3 Nebula gateway routing policy co-evaluated with disaggregated PD islands."""

    model_config = ConfigDict(frozen=True)

    prefix_affinity_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    short_prompt_bypass_max_tokens: int = Field(default=256, ge=0)
    max_kv_link_utilization: float = Field(default=0.85, gt=0.0, lt=1.0)
    decode_colocated_prefill_slowdown: float = Field(default=1.18, ge=1.0)


class DisaggregatedRegimeSample(BaseModel):
    """Per-regime colocated vs disaggregated island measurements for joint PD evaluation."""

    model_config = ConfigDict(frozen=True)

    regime_id: str
    prompt_tokens: int = Field(ge=1)
    cached_prefix_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=1)
    request_rate_qps: float = Field(gt=0.0)
    colocated_ttft_ms: float = Field(gt=0.0)
    colocated_tpot_ms: float = Field(gt=0.0)
    colocated_goodput_tok_s: float = Field(gt=0.0)
    prefill_island_compute_ms: float = Field(gt=0.0)
    decode_island_tpot_ms: float = Field(gt=0.0)
    decode_island_goodput_tok_s: float = Field(gt=0.0)


class DisaggregatedRegimeOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    regime_id: str
    route_selected: str  # "pd_disaggregated" | "decode_island_short_bypass"
    uncached_kv_tokens: int
    effective_ttft_ms: float
    effective_tpot_ms: float
    effective_goodput_tok_s: float
    kv_link_gbps_used: float
    ttft_delta_ratio: float
    tpot_delta_ratio: float
    goodput_gain_ratio: float


class DisaggregatedTopologyVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: bool
    topology_summary: str
    geomean_goodput_gain: float
    peak_kv_link_utilization: float
    outcomes: tuple[DisaggregatedRegimeOutcome, ...]
    reasons: tuple[str, ...] = ()


def evaluate_disaggregated_pd_topology(
    topology: TopologySpec,
    channel: KvTransferChannelSpec,
    routing: NebulaRoutingPolicySpec,
    samples: Sequence[DisaggregatedRegimeSample],
    *,
    min_goodput_gain: float = 0.05,
    max_ttft_regression: float = 0.05,
    max_tpot_regression: float = 0.03,
) -> DisaggregatedTopologyVerdict:
    """Jointly evaluate asymmetric Prefill/Decode islands + KV transport + Nebula L3 routing."""
    if not topology.is_disaggregated:
        raise ValueError(
            "[Evolith-PD-01] Disaggregated PD evaluation requires `topology.is_disaggregated == True` "
            "| colocated TopologySpec has no separate prefill/decode islands to co-evaluate "
            "| Fix: populate both `prefill_island` and `decode_island` with a non-'colocated' `kv_transfer_transport`."
        )
    if not samples:
        raise ValueError(
            "[Evolith-PD-02] Disaggregated PD evaluation requires at least one `DisaggregatedRegimeSample` "
            "| empty workload cannot bound KV-link saturation or SLO regressions "
            "| Fix: provide measured/calibrated regime samples across short and long-context traffic."
        )

    reasons: list[str] = []
    outcomes: list[DisaggregatedRegimeOutcome] = []
    goodput_ratios: list[float] = []
    total_kv_gbps = 0.0

    for s in samples:
        effective_cached = min(
            s.prompt_tokens,
            int(round(s.cached_prefix_tokens * (0.5 + 0.5 * routing.prefix_affinity_weight))),
        )
        uncached = max(0, s.prompt_tokens - effective_cached)

        if uncached <= routing.short_prompt_bypass_max_tokens:
            route = "decode_island_short_bypass"
            eff_ttft = s.prefill_island_compute_ms * routing.decode_colocated_prefill_slowdown
            eff_tpot = s.decode_island_tpot_ms
            eff_goodput = s.decode_island_goodput_tok_s * 0.98
            kv_gbps = 0.0
        else:
            route = "pd_disaggregated"
            xfer_penalty_ms = channel.unoverlapped_ttft_penalty_ms(uncached)
            eff_ttft = s.prefill_island_compute_ms + xfer_penalty_ms
            eff_tpot = s.decode_island_tpot_ms
            eff_goodput = s.decode_island_goodput_tok_s
            bits_per_sec = float(uncached) * float(channel.kv_bytes_per_token) * 8.0 * s.request_rate_qps
            kv_gbps = bits_per_sec / 1e9

        total_kv_gbps += kv_gbps
        ttft_delta = (eff_ttft / s.colocated_ttft_ms) - 1.0
        tpot_delta = (eff_tpot / s.colocated_tpot_ms) - 1.0
        gp_ratio = eff_goodput / s.colocated_goodput_tok_s
        goodput_ratios.append(gp_ratio)

        if ttft_delta > max_ttft_regression:
            reasons.append(
                f"{s.regime_id} TTFT regressed {ttft_delta:+.2%} > {max_ttft_regression:.2%} ({route})"
            )
        if tpot_delta > max_tpot_regression:
            reasons.append(
                f"{s.regime_id} TPOT regressed {tpot_delta:+.2%} > {max_tpot_regression:.2%} ({route})"
            )

        outcomes.append(
            DisaggregatedRegimeOutcome(
                regime_id=s.regime_id,
                route_selected=route,
                uncached_kv_tokens=uncached,
                effective_ttft_ms=round(eff_ttft, 4),
                effective_tpot_ms=round(eff_tpot, 4),
                effective_goodput_tok_s=round(eff_goodput, 4),
                kv_link_gbps_used=round(kv_gbps, 4),
                ttft_delta_ratio=round(ttft_delta, 6),
                tpot_delta_ratio=round(tpot_delta, 6),
                goodput_gain_ratio=round(gp_ratio - 1.0, 6),
            )
        )

    peak_util = total_kv_gbps / channel.effective_gbps
    if peak_util > routing.max_kv_link_utilization:
        reasons.append(
            f"KV transfer link utilization {peak_util:.1%} ({total_kv_gbps:.1f}/{channel.effective_gbps:.1f} Gbps) "
            f"exceeds max_kv_link_utilization {routing.max_kv_link_utilization:.1%}"
        )

    geomean_gp = math.exp(sum(math.log(r) for r in goodput_ratios) / len(goodput_ratios)) - 1.0
    if geomean_gp < min_goodput_gain:
        reasons.append(
            f"disaggregated geomean goodput gain {geomean_gp:+.2%} below min_goodput_gain {min_goodput_gain:.2%}"
        )

    return DisaggregatedTopologyVerdict(
        accepted=(len(reasons) == 0),
        topology_summary=topology.summary_tag(),
        geomean_goodput_gain=round(geomean_gp, 6),
        peak_kv_link_utilization=round(peak_util, 6),
        outcomes=tuple(outcomes),
        reasons=tuple(reasons),
    )

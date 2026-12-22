"""End-to-end Evolith <-> xengine execution-path audit, multi-regime targeting, and
fingerprinted piecewise policy synthesis pipeline (EeroEternal/evolith#27, xengine#106).

Wires the existing core primitives in ``evolith.core.regime``:
- ``audit_operator_dispatch``
- ``MultiRegimeLedger``
- ``PiecewisePolicySynthesizer``
directly into the main ``evolith.xengine`` campaign selection & policy emission flow so
measured workload observations and real runtime execution-path audits replace manual
``XENGINE_*`` environment variable tuning.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evolith.core.regime import (
    BackendCellMeasurement,
    DispatchAuditReport,
    MultiRegimeLedger,
    MultiRegimeTargetScore,
    PiecewiseDispatchPlan,
    PiecewisePolicySynthesizer,
    RegimeOperatorShare,
    WorkloadRegime,
    audit_operator_dispatch,
)
from evolith.core.topology import (
    HardwareTopologySnapshot,
    LossyQualityGateSpec,
    PrecisionTrack,
)
from evolith.models import EvolutionPlane
from evolith.xengine.campaigns import WorkloadBottleneckObservation

XENGINE_POLICY_SCHEMA_VERSION = "xengine.policy.v1"

# Maps runtime operator families to campaign bottleneck keys in `campaigns.py`
_OP_FAMILY_TO_BOTTLENECK: dict[str, str] = {
    "icn_allreduce": "allreduce_crossover",
    "collective.icn_allreduce": "allreduce_crossover",
    "sparse_attn_tp8": "kernel_fusion",
    "mxfp4_moe_decode": "dispatch_buckets",
    "mxfp4_moe_prefill": "chunked_prefill",
    "mhc_mixes": "kernel_fusion",
    "attn_qkv_o_proj": "kernel_fusion",
    "qkv_fusion": "kernel_fusion",
    "engram_compressor_indexer": "engram_lookup",
    "moe_router": "router_overhead",
    "lm_head": "device_decode",
    "qwen4_gdn_decode": "kernel_fusion",
    "qwen4_full_attn_paged": "dispatch_buckets",
    "qwen4_bf16_moe": "dispatch_buckets",
    "qwen4_hc_prefill": "sp_hyper_connection",
    "qwen4_gdn_conv1d": "gdn_prefill_parallelism",
    "qwen4_gdn_prefill": "gdn_prefill_parallelism",
    "qwen4_qsa_prefill": "longctx_sparse_qsa",
    "qwen4_qsa_topk": "longctx_sparse_qsa",
    "qwen4_moe_prefill": "prefill_moe_tiling",
    "qwen4_sm120_hc_ple": "qwen4_sm120_hc_ple",
    "qwen4_sm120_mtp": "qwen4_sm120_mtp_verify",
    "stochastic_sampler": "stochastic_sampling",
    "vocab_sort": "stochastic_sampling",
}


class HardwareAntiPattern(BaseModel):
    """Archived failed-trial anti-pattern scoped to a hardware arch and operator family."""

    anti_pattern_id: str
    arch_tag: str
    op_families: list[str]
    observed_regression: str
    reason: str


class CapabilityGapDiagnosis(BaseModel):
    """Explicit capability gap emitted when a whole-engine bottleneck needs source evolution."""

    op_family: str
    bottleneck_key: str
    measured_share: float
    capability_gap: str
    recommended_paradigm: str
    applicable_anti_patterns: list[HardwareAntiPattern] = Field(default_factory=list)


# Measured PPU-ZW810E failed trials preserved so autonomous search avoids known dead ends.
SAIL_810E_ANTI_PATTERNS: tuple[HardwareAntiPattern, ...] = (
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_uncoalesced_fp32_atomic_moe_down",
        arch_tag="sail_810e",
        op_families=["qwen4_moe_prefill", "qwen4_bf16_moe", "mxfp4_moe_prefill"],
        observed_regression="4.3x slower (172.8 ms -> 751.9 ms across 48L at M=16384)",
        reason="Uncoalesced global FP32 tl.atomic_add into output buffer stalls PPU memory controllers; keep coalesced pair_out + wide-vectorized combine.",
    ),
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_fp32_dot_allow_tf32_false",
        arch_tag="sail_810e",
        op_families=["qwen4_gdn_prefill", "qwen4_gdn_conv1d"],
        observed_regression="2.9x slower (50.8 ms -> 148.9 ms across 36L at M=16384)",
        reason="Triton tl.dot(..., allow_tf32=False) on FP32 matrices falls back to scalar emulation on PPU-ZW810E instead of BF16/TF32 tensor cores.",
    ),
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_hbm_heavy_gdn_attn_intra_hoist",
        arch_tag="sail_810e",
        op_families=["qwen4_gdn_prefill"],
        observed_regression="+4.6 ms slower (130.6 ms -> 135.2 ms across 36L at M=16384)",
        reason="Materializing [chunks, 6, 64, 64] intra-chunk attention to HBM and reading it 4x across V-blocks adds 48 MB/layer traffic exceeding register recompute.",
    ),
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_small_m_ptr_array_acblas_moe",
        arch_tag="sail_810e",
        op_families=["qwen4_moe_prefill", "qwen4_bf16_moe"],
        observed_regression="1.04x-1.12x slower at M<=2048 (63.5 ms -> 66.2 ms)",
        reason="Gather/scatter HBM traffic (~700 MB/layer) outweighs acBLAS GEMM gains at small-to-medium M; keep fused Triton wide-tile grouped GEMM.",
    ),
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_triton_persistent_while_breaks_pipelining",
        arch_tag="sail_810e",
        op_families=["qwen4_moe_prefill", "qwen4_bf16_moe"],
        observed_regression="+35.8 ms slower (198.2 ms -> 234.0 ms across 48L at M=16384)",
        reason="Wrapping a software-pipelined Triton K-loop (num_stages=3) inside an outer persistent while tile_id < num_valid loop breaks pipelining on PPU-ZW810E; prefer non-persistent grid with early return.",
    ),
    HardwareAntiPattern(
        anti_pattern_id="sail_810e_static_ep8_moe_without_eplb",
        arch_tag="sail_810e",
        op_families=["qwen4_moe_prefill", "qwen4_bf16_moe"],
        observed_regression="8-rank straggler skew 1.90x contiguous / 1.83x cyclic (775 ms -> 786 ms p99_itl despite -112 ms single-PPU win)",
        reason="Intrinsic hot experts in 512-expert MoE cause severe rank stragglers under static contiguous or cyclic EP=8; pair Zero-AllToAll EP=8 with startup LPT EPLB weight migration (1.92x -> 1.00x skew, -93 ms/step).",
    ),
)

_CAPABILITY_GAP_SPECS: dict[str, tuple[str, str]] = {
    "qwen4_hc_prefill": (
        "replicated_rowwise_hc_across_tp_ranks",
        "Shard row-wise Hyper-Connection across TP ranks via ReduceScatter -> local 1/TP HC -> AllGather (SP=world_size).",
    ),
    "qwen4_gdn_conv1d": (
        "low_cta_sequential_conv1d_loop",
        "Replace sequential per-sequence token loop with 2D-tiled parallel conv1d + race-free tail state commit.",
    ),
    "qwen4_gdn_prefill": (
        "underutilized_gdn_recurrence_sm_grid",
        "Split V-dimension (BLOCK_V=32) to raise SM occupancy on single/low-concurrency long-context chunks.",
    ),
    "qwen4_qsa_prefill": (
        "quadratic_dense_longctx_prefill",
        "Use tiled Block-4 Top-512 sparse prefill for pos >= budget with exact dense fallback for short prompts.",
    ),
    "qwen4_qsa_topk": (
        "full_width_torch_topk_in_decode_graph",
        "Replace torch.topk(..., k=512) with fused 4096-bin radix histogram + early-exit gather inside decode CUDA/PPU Graph.",
    ),
    "qwen4_moe_prefill": (
        "padded_non_pow2_moe_inter_local",
        "Use Zero-AllToAll EP=8 (full inter_size per rank, BN=256/W=8 Down) with startup LPT EPLB rebalancing, or exact split-N Gate/Up when TP-sharded.",
    ),
    "stochastic_sampler": (
        "full_vocab_allgather_and_sort_on_temp_gt_0",
        "Use sharded distributed Gumbel-Max Top-2 + host-known no_truncation_hint fast path when top_k<=0 and top_p>=1.0.",
    ),
    "vocab_sort": (
        "unconditional_full_vocab_sort",
        "Guard full-vocab torch.sort behind no_truncation_hint and max_top_k_hint so unconstrained sampling never sorts 248K logits.",
    ),
}


def diagnose_whole_engine_capability_gaps(
    entries: Sequence[RegimeOperatorShare],
    *,
    arch_tag: str = "sail_810e",
    min_share: float = 0.12,
) -> list[CapabilityGapDiagnosis]:
    """Identify whole-engine bottlenecks requiring source evolution and attach known anti-patterns.

    Keeps capability boundaries explicit: an operator family consuming >= `min_share`
    of measured wall time with a known structural bottleneck is emitted as a
    `CapabilityGapDiagnosis` rather than masked behind parameter search.
    """
    max_share_by_op: dict[str, float] = {}
    for entry in entries:
        op = entry.op_name
        entry_share = (
            float(entry.step_us) / float(entry.total_regime_step_us)
            if entry.total_regime_step_us > 0.0
            else 0.0
        )
        if op not in max_share_by_op or entry_share > max_share_by_op[op]:
            max_share_by_op[op] = entry_share

    diagnoses: list[CapabilityGapDiagnosis] = []
    for op, share in sorted(max_share_by_op.items(), key=lambda kv: (-kv[1], kv[0])):
        if share < min_share or op not in _CAPABILITY_GAP_SPECS:
            continue
        gap_id, paradigm = _CAPABILITY_GAP_SPECS[op]
        anti_patterns = [
            ap
            for ap in SAIL_810E_ANTI_PATTERNS
            if ap.arch_tag == arch_tag and op in ap.op_families
        ]
        diagnoses.append(
            CapabilityGapDiagnosis(
                op_family=op,
                bottleneck_key=_OP_FAMILY_TO_BOTTLENECK.get(op, "kernel_fusion"),
                measured_share=round(share, 4),
                capability_gap=gap_id,
                recommended_paradigm=paradigm,
                applicable_anti_patterns=anti_patterns,
            )
        )
    return diagnoses


class ExecutionAuditSummary(BaseModel):
    """Structured result of auditing a live ``xengine.exec_audit.v1`` JSON report."""

    dispatch_report: DispatchAuditReport
    graph_hit_rate: float = 1.0
    eager_fallbacks: int = 0
    eager_fallback_reasons: dict[str, int] = Field(default_factory=dict)
    bypassed_optimizations: list[dict[str, Any]] = Field(default_factory=list)
    policy_applied: bool | None = None
    policy_fallback_reason: str = ""
    derived_bottleneck_keys: list[str] = Field(default_factory=list)


class PolicyFingerprintSpec(BaseModel):
    """Environment fingerprint bound to a synthesized ``xengine.policy.v1`` artifact."""

    model: str
    precision: str
    device: str
    world_size: int = Field(ge=1)
    interconnect: str = "icn_p2p"
    runtime_sdk: str = ""
    compiler_version: str = ""
    source_fingerprint: str = ""

    def to_xengine_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "precision": self.precision,
            "device": self.device,
            "topology": {
                "world_size": self.world_size,
                "interconnect": self.interconnect,
            },
            "runtime": {
                "sdk": self.runtime_sdk,
                "compiler": self.compiler_version,
            },
            "source_fingerprint": self.source_fingerprint,
        }


class MultiRegimeSelectionSummary(BaseModel):
    """Ranked multi-regime bottlenecks produced by ``MultiRegimeLedger``."""

    supported_targets: list[MultiRegimeTargetScore] = Field(default_factory=list)
    capability_gaps: list[MultiRegimeTargetScore] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)


def default_topology_from_audit(audit_payload: Mapping[str, Any]) -> HardwareTopologySnapshot:
    """Construct a best-effort ``HardwareTopologySnapshot`` from a xengine audit payload."""
    env = audit_payload.get("environment")
    env_map = env if isinstance(env, Mapping) else {}
    topo = env_map.get("topology")
    topo_map = topo if isinstance(topo, Mapping) else {}
    world_size = max(
        1,
        int(topo_map.get("world_size") or audit_payload.get("world_size") or 1),
    )
    device_name = str(env_map.get("device") or "unknown-device")
    interconnect = str(topo_map.get("interconnect") or "pcie_p2p").lower()
    is_sail = "810e" in device_name.lower() or "ppu" in device_name.lower() or "icn" in interconnect
    p2p_matrix = tuple(
        tuple(True for _ in range(world_size))
        for _ in range(world_size)
    )
    return HardwareTopologySnapshot(
        vendor="other" if is_sail else "nvidia",
        arch_tag="sail_810e" if is_sail else "sm120",
        device_name=device_name,
        world_size=world_size,
        compute_units_per_device=128 if is_sail else 188,
        vram_bytes=96 * 1024 * 1024 * 1024,
        peer_p2p_matrix=p2p_matrix,
        high_speed_fabric=is_sail,
    )


def audit_xengine_execution_path(
    audit_payload: Mapping[str, Any],
    topology: HardwareTopologySnapshot | None = None,
) -> tuple[ExecutionAuditSummary, list[WorkloadBottleneckObservation]]:
    """Audit a ``xengine.exec_audit.v1`` report via ``audit_operator_dispatch``.

    Returns both the structured ``ExecutionAuditSummary`` and derived
    ``WorkloadBottleneckObservation`` items so ``select_campaign('auto', ...)``
    automatically targets real runtime fallbacks / bypassed optimizations.
    """
    topo = topology or default_topology_from_audit(audit_payload)
    raw_obs = audit_payload.get("dispatch_observations")
    dispatch_obs = [
        dict(item)
        for item in (raw_obs if isinstance(raw_obs, Sequence) else ())
        if isinstance(item, Mapping)
    ]
    report = audit_operator_dispatch(topo, dispatch_obs)

    graph_audit = audit_payload.get("graph_audit")
    graph_map = graph_audit if isinstance(graph_audit, Mapping) else {}
    graph_hit_rate = float(graph_map.get("graph_hit_rate", 1.0))
    eager_fallbacks = int(graph_map.get("eager_fallbacks", 0))
    eager_reasons = {
        str(k): int(v)
        for k, v in (graph_map.get("eager_fallback_reasons") or {}).items()
    }
    bypassed = [
        dict(item)
        for item in (audit_payload.get("bypassed_optimizations") or ())
        if isinstance(item, Mapping)
    ]
    policy_audit = audit_payload.get("policy_audit")
    policy_map = policy_audit if isinstance(policy_audit, Mapping) else {}
    policy_applied = (
        bool(policy_map["applied"]) if "applied" in policy_map else None
    )
    policy_fallback_reason = str(policy_map.get("fallback_reason") or "")

    raw_weights: dict[str, tuple[float, list[str]]] = {}

    def _add_signal(key: str, weight: float, note: str) -> None:
        if weight <= 0.0:
            return
        cur_w, notes = raw_weights.get(key, (0.0, []))
        notes.append(note)
        raw_weights[key] = (cur_w + weight, notes)

    for issue in report.issues:
        bkey = _OP_FAMILY_TO_BOTTLENECK.get(issue.op_name, "kernel_fusion")
        _add_signal(bkey, 0.25, f"dispatch_audit:{issue.severity}:{issue.op_name}")

    for item in bypassed:
        op_name = str(item.get("op_name", "unknown"))
        bkey = _OP_FAMILY_TO_BOTTLENECK.get(op_name, "kernel_fusion")
        reason = str(item.get("fallback_reason") or "configured_ne_executed")
        _add_signal(bkey, 0.30, f"bypassed:{op_name}({reason})")

    if eager_fallbacks > 0 and graph_hit_rate < 0.90:
        for reason, cnt in eager_reasons.items():
            if "sampling" in reason or "stochastic" in reason or "logit_mask" in reason:
                _add_signal(
                    "stochastic_sampling",
                    0.45 * (1.0 - graph_hit_rate),
                    f"graph_eager_fallback:{reason}x{cnt}",
                )
            elif "longctx" in reason or "bucket" in reason:
                _add_signal(
                    "dispatch_buckets",
                    0.35 * (1.0 - graph_hit_rate),
                    f"graph_eager_fallback:{reason}x{cnt}",
                )
            elif "prefill" in reason:
                _add_signal(
                    "chunked_prefill",
                    0.25 * (1.0 - graph_hit_rate),
                    f"graph_eager_fallback:{reason}x{cnt}",
                )

    total_w = sum(w for w, _ in raw_weights.values())
    observations: list[WorkloadBottleneckObservation] = []
    if total_w > 0.0:
        for key, (weight, notes) in sorted(
            raw_weights.items(), key=lambda kv: (-kv[1][0], kv[0])
        ):
            observations.append(
                WorkloadBottleneckObservation(
                    bottleneck_key=key,
                    measured_cost_share=round(weight / total_w, 4),
                    evidence="; ".join(notes),
                )
            )

    summary = ExecutionAuditSummary(
        dispatch_report=report,
        graph_hit_rate=graph_hit_rate,
        eager_fallbacks=eager_fallbacks,
        eager_fallback_reasons=eager_reasons,
        bypassed_optimizations=bypassed,
        policy_applied=policy_applied,
        policy_fallback_reason=policy_fallback_reason,
        derived_bottleneck_keys=[o.bottleneck_key for o in observations],
    )
    return summary, observations


def rank_multi_regime_workload(
    regimes: Sequence[WorkloadRegime],
    entries: Sequence[RegimeOperatorShare],
    *,
    blocked_niches: set[str] | None = None,
) -> tuple[MultiRegimeSelectionSummary, list[WorkloadBottleneckObservation]]:
    """Run ``MultiRegimeLedger`` and emit campaign-ready ``WorkloadBottleneckObservation``s."""
    ledger = MultiRegimeLedger(regimes, entries)
    supported, gaps = ledger.rank_targets(blocked_niches=blocked_niches)

    agg: dict[str, tuple[float, list[str]]] = {}
    for target in supported:
        bkey = _OP_FAMILY_TO_BOTTLENECK.get(target.op_name, target.op_name)
        cur_w, notes = agg.get(bkey, (0.0, []))
        notes.append(
            f"{target.op_name}={target.weighted_share:.2%}(dom={target.dominant_regime_id})"
        )
        agg[bkey] = (cur_w + target.weighted_share, notes)

    total_w = sum(w for w, _ in agg.values())
    observations: list[WorkloadBottleneckObservation] = []
    if total_w > 0.0:
        for bkey, (weight, notes) in sorted(
            agg.items(), key=lambda kv: (-kv[1][0], kv[0])
        ):
            observations.append(
                WorkloadBottleneckObservation(
                    bottleneck_key=bkey,
                    measured_cost_share=round(weight / total_w, 4),
                    evidence="multi_regime_ledger: " + "; ".join(notes),
                )
            )

    summary = MultiRegimeSelectionSummary(
        supported_targets=supported,
        capability_gaps=gaps,
        observations=[
            {
                "bottleneck_key": o.bottleneck_key,
                "measured_cost_share": o.measured_cost_share,
                "evidence": o.evidence,
            }
            for o in observations
        ],
    )
    return summary, observations


def load_regime_entries_from_sail_observer(
    regime: WorkloadRegime,
    observer_json: Mapping[str, Any],
    *,
    unsupported_ops: set[str] | None = None,
) -> list[RegimeOperatorShare]:
    """Convert a xengine ``_SailOperatorObserver`` JSON into ``RegimeOperatorShare`` entries."""
    unsupported = unsupported_ops or set()
    families = observer_json.get("families")
    if not isinstance(families, Mapping):
        return []
    total_us = float(observer_json.get("total_observed_us") or 0.0)
    if total_us <= 0.0:
        total_us = sum(
            float(v.get("estimated_total_us") or 0.0)
            for v in families.values()
            if isinstance(v, Mapping)
        )
    if total_us <= 0.0:
        return []

    entries: list[RegimeOperatorShare] = []
    for fam_name, stats in families.items():
        if not isinstance(stats, Mapping):
            continue
        est_us = float(stats.get("estimated_total_us") or 0.0)
        if est_us <= 0.0:
            continue
        plane = (
            EvolutionPlane.L2_SCHEDULER
            if "prefill" in fam_name or "engram" in fam_name
            else EvolutionPlane.L1_KERNEL
        )
        entries.append(
            RegimeOperatorShare(
                regime_id=regime.regime_id,
                op_name=str(fam_name),
                plane=plane,
                step_us=est_us,
                total_regime_step_us=total_us,
                supported=str(fam_name) not in unsupported,
            )
        )
    return entries


def synthesize_xengine_policy_artifact(
    *,
    policy_id: str,
    target_backend: str,
    fingerprint: PolicyFingerprintSpec,
    base_policy: Mapping[str, Any],
    op_measurements: Mapping[str, Sequence[BackendCellMeasurement]],
    incumbent_by_op: Mapping[str, str],
    allowed_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    min_speedup_guardband: float = 1.015,
    max_vram_used_mib: float | None = None,
    max_p99_itl_ms: float | None = None,
    max_ttft_ms: float | None = None,
    lossy_quality_gate: LossyQualityGateSpec | None = None,
    ranked_targets: Sequence[MultiRegimeTargetScore] = (),
    audit_summary: ExecutionAuditSummary | None = None,
) -> tuple[dict[str, Any], dict[str, PiecewiseDispatchPlan]]:
    """Synthesize a fingerprinted ``xengine.policy.v1`` artifact via ``PiecewisePolicySynthesizer``.

    Returns ``(artifact_dict, plans_by_op)``. The emitted JSON is directly loadable
    by ``xengine`` via ``XENGINE_SAIL_POLICY_PATH`` / ``XENGINE_SM120_POLICY_PATH``, and
    automatically triggers safe fallback on any environment fingerprint mismatch.
    """
    plans_by_op: dict[str, PiecewiseDispatchPlan] = {}
    piecewise_rules_out: list[dict[str, Any]] = []
    synthesized_summary: dict[str, Any] = {}

    for op_name, measurements in sorted(op_measurements.items()):
        incumbent = incumbent_by_op.get(op_name)
        if not incumbent:
            raise ValueError(f"Missing incumbent backend for op `{op_name}`")
        synth = PiecewisePolicySynthesizer(
            incumbent_backend=incumbent,
            allowed_track=allowed_track,
            min_speedup_guardband=min_speedup_guardband,
            max_vram_used_mib=max_vram_used_mib,
            max_p99_itl_ms=max_p99_itl_ms,
            max_ttft_ms=max_ttft_ms,
            lossy_quality_gate=lossy_quality_gate,
        )
        plan = synth.synthesize(measurements)
        plans_by_op[op_name] = plan
        for rule in plan.rules:
            piecewise_rules_out.append(
                {
                    "op_name": op_name,
                    "phase": rule.phase,
                    "seq_len": rule.seq_len,
                    "min_batch_tokens": rule.min_batch_tokens,
                    "max_batch_tokens": rule.max_batch_tokens,
                    "selected_backend": rule.selected_backend,
                    "cell_count": rule.cell_count,
                    "geomean_speedup_vs_incumbent": rule.geomean_speedup_vs_incumbent,
                    "worst_cell_speedup_vs_incumbent": rule.worst_cell_speedup_vs_incumbent,
                }
            )
        synthesized_summary[op_name] = {
            "incumbent_backend": plan.incumbent_backend,
            "upgraded_cells": plan.upgraded_cells,
            "total_cells": plan.total_cells,
            "overall_geomean_speedup": plan.overall_geomean_speedup,
            "rejected_candidates": list(plan.rejected_candidates),
        }

    artifact: dict[str, Any] = {
        "schema_version": XENGINE_POLICY_SCHEMA_VERSION,
        "policy_id": policy_id,
        "target_backend": target_backend,
        "fingerprint": fingerprint.to_xengine_dict(),
        "policy": dict(base_policy),
        "piecewise_rules": piecewise_rules_out,
        "provenance": {
            "synthesized_by": "evolith.PiecewisePolicySynthesizer",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "allowed_track": allowed_track.value,
            "min_speedup_guardband": min_speedup_guardband,
            "per_op_summary": synthesized_summary,
            "multi_regime_ranked_targets": [
                {
                    "op_name": t.op_name,
                    "weighted_share": t.weighted_share,
                    "dominant_regime_id": t.dominant_regime_id,
                }
                for t in ranked_targets
            ],
            "exec_audit_hit_rate": (
                audit_summary.dispatch_report.hit_rate
                if audit_summary is not None
                else None
            ),
            "exec_audit_graph_hit_rate": (
                audit_summary.graph_hit_rate
                if audit_summary is not None
                else None
            ),
        },
    }
    return artifact, plans_by_op


def write_xengine_policy_artifact(artifact: Mapping[str, Any], output_path: Path) -> Path:
    """Write a synthesized ``xengine.policy.v1`` artifact JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return output_path

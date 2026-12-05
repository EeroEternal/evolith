"""Per-Layer KL Sensitivity Probe & Mixed-Precision `CALIBRATED_LOSSY` Navigator (`P2-3`).

Guides mixed-precision quantization (e.g. NVFP4 / MXFP4 routed experts + BF16/FP8
outlier layers) via measured per-layer top-1 KL divergence and perplexity deltas,
while keeping `PrecisionTrack.CALIBRATED_LOSSY` strictly isolated from `LOSSLESS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.topology import LossyQualityGateSpec, PrecisionTrack


class LayerKlMeasurement(BaseModel):
    """Measured single-layer quantization sensitivity against the lossless incumbent."""

    model_config = ConfigDict(frozen=True)

    layer_idx: int = Field(ge=0)
    module_kind: str  # "moe_routed_experts" | "moe_shared_expert" | "mla_qkv" | "dense_mlp" | "lm_head" | "router_gate"
    candidate_format: str = "nvfp4"
    single_layer_top1_kl: float = Field(ge=0.0)
    single_layer_ppl_delta: float = Field(default=0.0, ge=0.0)
    vram_saved_mib: float = Field(default=0.0, ge=0.0)
    speedup_estimate_pct: float = Field(default=0.0, ge=0.0)


class MixedPrecisionPlan(BaseModel):
    """Synthesized mixed-precision layer assignment locked strictly to `CALIBRATED_LOSSY`."""

    model_config = ConfigDict(frozen=True)

    precision_track: Literal[PrecisionTrack.CALIBRATED_LOSSY] = PrecisionTrack.CALIBRATED_LOSSY
    quantized_layers: tuple[LayerKlMeasurement, ...]
    protected_high_precision_layers: tuple[tuple[int, str, str], ...]
    predicted_additive_kl: float
    predicted_additive_ppl_delta: float
    effective_kl_budget: float
    total_vram_saved_mib: float
    requires_full_cold_lossy_gate: Literal[True] = True


def synthesize_mixed_precision_plan(
    measurements: Sequence[LayerKlMeasurement],
    *,
    gate: LossyQualityGateSpec | None = None,
    kl_safety_factor: float = 0.80,
    single_layer_outlier_kl_ratio: float = 0.25,
    always_protect_modules: frozenset[str] = frozenset({"lm_head", "router_gate", "embed_tokens"}),
) -> MixedPrecisionPlan:
    """Select highest-ROI quantized layers within `kl_safety_factor * gate.max_top1_kl_divergence`."""
    if not (0.10 <= kl_safety_factor <= 1.0):
        raise ValueError("kl_safety_factor must be in [0.10, 1.0]")
    active_gate = gate or LossyQualityGateSpec()
    kl_budget = active_gate.max_top1_kl_divergence * kl_safety_factor
    ppl_budget = active_gate.max_ppl_delta * kl_safety_factor
    outlier_cap = active_gate.max_top1_kl_divergence * single_layer_outlier_kl_ratio

    protected: list[tuple[int, str, str]] = []
    candidates: list[tuple[float, LayerKlMeasurement]] = []
    for item in measurements:
        if item.module_kind in always_protect_modules:
            protected.append((item.layer_idx, item.module_kind, "pinned_sensitive_module"))
            continue
        if item.single_layer_top1_kl > outlier_cap:
            protected.append(
                (
                    item.layer_idx,
                    item.module_kind,
                    f"kl_outlier ({item.single_layer_top1_kl:.5f} > {outlier_cap:.5f})",
                )
            )
            continue
        if item.vram_saved_mib <= 0.0 and item.speedup_estimate_pct <= 0.0:
            protected.append((item.layer_idx, item.module_kind, "zero_benefit"))
            continue
        benefit = item.vram_saved_mib + 250.0 * item.speedup_estimate_pct
        efficiency = benefit / max(item.single_layer_top1_kl, 1e-7)
        candidates.append((efficiency, item))

    candidates.sort(key=lambda pair: (pair[0], -pair[1].layer_idx), reverse=True)

    selected: list[LayerKlMeasurement] = []
    used_kl = 0.0
    used_ppl = 0.0
    for _eff, item in candidates:
        if (
            used_kl + item.single_layer_top1_kl <= kl_budget
            and used_ppl + item.single_layer_ppl_delta <= ppl_budget
        ):
            selected.append(item)
            used_kl += item.single_layer_top1_kl
            used_ppl += item.single_layer_ppl_delta
        else:
            protected.append((item.layer_idx, item.module_kind, "budget_exhausted"))

    selected.sort(key=lambda m: (m.layer_idx, m.module_kind))
    protected.sort(key=lambda p: (p[0], p[1]))
    total_vram = sum(m.vram_saved_mib for m in selected)

    return MixedPrecisionPlan(
        quantized_layers=tuple(selected),
        protected_high_precision_layers=tuple(protected),
        predicted_additive_kl=round(used_kl, 6),
        predicted_additive_ppl_delta=round(used_ppl, 6),
        effective_kl_budget=round(kl_budget, 6),
        total_vram_saved_mib=round(total_vram, 2),
    )

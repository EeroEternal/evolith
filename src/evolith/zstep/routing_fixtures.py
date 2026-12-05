"""Real-weight MoE / MLA routing fixture contract & sampler (Issue #7 TKCC-1).

Prevents random-Gaussian MoE microbenchmark distortion (which activates 13%-38%
more experts than real production traffic) by pinning empirical per-layer expert
frequency distributions and providing deterministic skewed `topk_ids` sampling.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

PINNED_DSV41_ROUTING_FIXTURE_RELPATH = "docs/benchmarks/sm120_dsv41_routing_fixture_v1.json"
PINNED_DSV41_ROUTING_FIXTURE_SHA256 = (
    "9d1e7f45a97d84f1530e44e9e3aa00af1715361a85bac9df06fc7a34f25ef842"
)


class MoELayerRoutingStats(BaseModel):
    """Empirical routing distribution captured from a single MoE layer on real weights."""

    layer_idx: int = Field(ge=0)
    num_experts: int = Field(ge=2)
    top_k: int = Field(ge=1)
    expert_probabilities: list[float]
    mean_active_experts_by_batch: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_probabilities(self) -> MoELayerRoutingStats:
        if len(self.expert_probabilities) != self.num_experts:
            raise ValueError(
                f"layer {self.layer_idx}: expected {self.num_experts} probabilities, "
                f"got {len(self.expert_probabilities)}"
            )
        if self.top_k > self.num_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})")
        if any(p < 0.0 for p in self.expert_probabilities):
            raise ValueError(f"layer {self.layer_idx}: expert probabilities must be non-negative")
        total = float(sum(self.expert_probabilities))
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"layer {self.layer_idx}: expert probabilities must sum to 1.0 (got {total:.6f})"
            )
        return self


class MoERoutingFixture(BaseModel):
    """Hash-pinnable empirical MoE routing fixture for real-weight probe calibration."""

    schema_version: Literal["evolith.routing_fixture.v1"] = "evolith.routing_fixture.v1"
    model_family: str
    hardware: str
    prompt_set_id: str
    prompt_set_sha256: str
    num_experts: int = Field(ge=2)
    top_k: int = Field(ge=1)
    layers: list[MoELayerRoutingStats] = Field(min_length=1)

    def layer(self, layer_idx: int) -> MoELayerRoutingStats:
        for entry in self.layers:
            if entry.layer_idx == layer_idx:
                return entry
        raise KeyError(f"layer {layer_idx} not present in routing fixture for {self.model_family}")


def fixture_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_routing_fixture(fixture: MoERoutingFixture, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = fixture.model_dump_json(indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")
    return fixture_sha256(path)


def load_and_verify_routing_fixture(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> MoERoutingFixture:
    """Load a routing fixture and fail closed if its pinned SHA-256 does not match."""
    if not path.is_file():
        raise FileNotFoundError(f"Routing fixture missing: {path}")
    actual = fixture_sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"[TKCC-1-PIN] Routing fixture `{path.name}` SHA-256 mismatch "
            f"(expected {expected_sha256[:12]}, got {actual[:12]}) "
            "| tampered fixture invalidates MoE probe fidelity "
            "| Fix: restore the coordinator-pinned fixture file."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return MoERoutingFixture.model_validate(data)


def compute_routing_skew_metrics(probabilities: list[float]) -> dict[str, float]:
    """Compute normalized entropy and Gini skew of an expert routing distribution."""
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = probs / max(float(probs.sum()), 1e-12)
    n = len(probs)
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    max_entropy = float(np.log2(max(n, 2)))
    norm_entropy = entropy / max(max_entropy, 1e-12)

    sorted_p = np.sort(probs)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * sorted_p) / (n * np.sum(sorted_p))) - (n + 1.0) / n)
    return {
        "normalized_entropy": round(norm_entropy, 4),
        "gini_skew": round(max(0.0, gini), 4),
        "top10pct_mass": round(float(np.sum(sorted_p[max(0, n - max(1, n // 10)) :])), 4),
    }


def sample_realistic_topk_ids(
    layer_stats: MoELayerRoutingStats,
    num_tokens: int,
    *,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(topk_ids[M, K], topk_weights[M, K])` matching empirical layer expert skew."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    rng = np.random.default_rng(seed)
    probs = np.asarray(layer_stats.expert_probabilities, dtype=np.float64)
    probs = probs / probs.sum()
    k = layer_stats.top_k
    ids = np.empty((num_tokens, k), dtype=np.int32)
    weights = np.empty((num_tokens, k), dtype=np.float32)

    for row in range(num_tokens):
        chosen = rng.choice(layer_stats.num_experts, size=k, replace=False, p=probs)
        ids[row] = chosen.astype(np.int32)
        raw_w = probs[chosen]
        weights[row] = (raw_w / max(float(raw_w.sum()), 1e-12)).astype(np.float32)
    return ids, weights


def measure_uniform_overactivation_ratio(
    layer_stats: MoELayerRoutingStats,
    num_tokens: int,
    *,
    seed: int = 2026,
    trials: int = 16,
) -> dict[str, float]:
    """Quantify how many extra distinct experts uniform random routing activates vs real routing."""
    real_counts: list[int] = []
    unif_counts: list[int] = []
    unif_layer = MoELayerRoutingStats(
        layer_idx=layer_stats.layer_idx,
        num_experts=layer_stats.num_experts,
        top_k=layer_stats.top_k,
        expert_probabilities=[1.0 / layer_stats.num_experts] * layer_stats.num_experts,
    )
    for t in range(max(1, trials)):
        real_ids, _ = sample_realistic_topk_ids(layer_stats, num_tokens, seed=seed + t)
        unif_ids, _ = sample_realistic_topk_ids(unif_layer, num_tokens, seed=seed + 1000 + t)
        real_counts.append(int(np.unique(real_ids).size))
        unif_counts.append(int(np.unique(unif_ids).size))

    real_mean = float(np.mean(real_counts))
    unif_mean = float(np.mean(unif_counts))
    over_pct = ((unif_mean - real_mean) / max(real_mean, 1.0)) * 100.0
    return {
        "real_active_experts": round(real_mean, 2),
        "uniform_active_experts": round(unif_mean, 2),
        "uniform_overactivation_pct": round(over_pct, 2),
    }

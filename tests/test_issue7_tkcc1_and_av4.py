"""Unit tests for Issue #7 TKCC-1 (Real-Routing Fixtures) and AV-4 (Evening Gate Promoter)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evolith.xengine.gate_promoter import (
    HistoricalPatchSample,
    cluster_remote_failures,
    evaluate_monotonic_guard_promotion,
)
from evolith.xengine.routing_fixtures import (
    MoELayerRoutingStats,
    MoERoutingFixture,
    compute_routing_skew_metrics,
    load_and_verify_routing_fixture,
    measure_uniform_overactivation_ratio,
    sample_realistic_topk_ids,
    save_routing_fixture,
)


def _make_skewed_dsv41_layer(num_experts: int = 384, top_k: int = 8) -> MoELayerRoutingStats:
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    raw = 1.0 / np.power(ranks, 1.35)
    probs = (raw / raw.sum()).tolist()
    return MoELayerRoutingStats(
        layer_idx=12,
        num_experts=num_experts,
        top_k=top_k,
        expert_probabilities=probs,
        mean_active_experts_by_batch={"1": 8.0, "16": 68.0, "128": 210.0},
    )


def test_tkcc1_routing_fixture_pin_and_skew_fidelity(tmp_path: Path) -> None:
    layer = _make_skewed_dsv41_layer()
    skew = compute_routing_skew_metrics(layer.expert_probabilities)
    assert skew["gini_skew"] > 0.5
    assert skew["normalized_entropy"] < 0.85

    ids, weights = sample_realistic_topk_ids(layer, num_tokens=32, seed=2026)
    assert ids.shape == (32, 8)
    assert weights.shape == (32, 8)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)
    for row in ids:
        assert len(set(row.tolist())) == 8

    # Uniform random routing activates significantly more distinct experts than skewed real routing.
    distortion = measure_uniform_overactivation_ratio(layer, num_tokens=32, seed=2026, trials=12)
    assert distortion["uniform_active_experts"] > distortion["real_active_experts"]
    assert distortion["uniform_overactivation_pct"] >= 15.0

    fixture = MoERoutingFixture(
        model_family="deepseek_v41",
        hardware="nvidia_sm120",
        prompt_set_id="prime_squares_and_longctx_v1",
        prompt_set_sha256="a" * 64,
        num_experts=384,
        top_k=8,
        layers=[layer],
    )
    out_path = tmp_path / "dsv41_routing_fixture.json"
    pinned_sha = save_routing_fixture(fixture, out_path)

    loaded = load_and_verify_routing_fixture(out_path, expected_sha256=pinned_sha)
    assert loaded.layer(12).num_experts == 384

    # Negative control: tampered fixture fails closed with [TKCC-1-PIN].
    out_path.write_text(out_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[TKCC-1-PIN\]"):
        load_and_verify_routing_fixture(out_path, expected_sha256=pinned_sha)


def test_tkcc1_pinned_real_dsv41_routing_fixture_integrity_and_skew() -> None:
    from evolith.xengine.routing_fixtures import (
        PINNED_DSV41_ROUTING_FIXTURE_RELPATH,
        PINNED_DSV41_ROUTING_FIXTURE_SHA256,
    )

    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = repo_root / PINNED_DSV41_ROUTING_FIXTURE_RELPATH
    fixture = load_and_verify_routing_fixture(
        fixture_path,
        expected_sha256=PINNED_DSV41_ROUTING_FIXTURE_SHA256,
    )
    assert fixture.model_family == "deepseek_v41"
    assert fixture.num_experts == 384
    assert fixture.top_k == 6
    assert [layer.layer_idx for layer in fixture.layers] == [2, 8, 16, 24, 32, 39]
    distortion = measure_uniform_overactivation_ratio(fixture.layer(2), num_tokens=32, seed=2026, trials=8)
    assert distortion["uniform_overactivation_pct"] >= 40.0


def test_av4_evening_gate_promoter_enforces_monotonic_hardening() -> None:
    samples = [
        HistoricalPatchSample(
            candidate_id="g0004",
            status="screen_failed",
            failure_reason="RuntimeError: index_copy_(): Expected a long tensor for index",
            patch_text="+self.buf.index_copy_(0, self.slot_ids_gpu[:n], src)\n",
        ),
        HistoricalPatchSample(
            candidate_id="g0005",
            status="screen_failed",
            failure_reason="TypeError: where(): argument 'other' must be Tensor, not int",
            patch_text="+torch.where(mask, x, 0, out=buf)\n",
        ),
        HistoricalPatchSample(
            candidate_id="g0008",
            status="accepted",
            failure_reason="",
            patch_text="+self.buf.index_copy_(0, self.slot_ids_gpu[:n].to(torch.int64), src)\n",
        ),
    ]

    clusters = cluster_remote_failures(samples)
    sigs = {c.signature for c in clusters}
    assert {"int32_index", "where_scalar_out"}.issubset(sigs)

    # Good guard: catches g0004 without touching accepted g0008 -> promoted!
    good = evaluate_monotonic_guard_promotion(
        "RT-INT32-IDX",
        lambda p: "index_copy_" in p and "int64" not in p,
        samples,
    )
    assert good.promoted is True
    assert good.failures_caught == ("g0004",)
    assert good.accepted_false_positives == ()

    # Negative control 1: overly broad guard blocks accepted g0008 -> rejected!
    overbroad = evaluate_monotonic_guard_promotion(
        "RT-BAD-BROAD",
        lambda p: "index_copy_" in p,
        samples,
    )
    assert overbroad.promoted is False
    assert overbroad.accepted_false_positives == ("g0008",)

    # Negative control 2: vacuous guard catches 0 failures -> rejected!
    vacuous = evaluate_monotonic_guard_promotion(
        "RT-VACUOUS",
        lambda p: "never_matches_anything" in p,
        samples,
    )
    assert vacuous.promoted is False
    assert vacuous.failures_caught == ()

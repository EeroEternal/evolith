"""Unit tests for graph-bucket & cost-curve adaptive draft width synthesizer."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from evolith.xengine.adaptive_draft import (
    ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION,
    AdaptiveDraftPolicyExport,
    AdaptiveDraftPolicyTable,
    DraftWidthEvaluation,
    DraftWidthPolicyEntry,
    StepTimingSample,
    build_cost_tables_from_curves,
    export_adaptive_draft_policy_json,
    fit_draft_cost_curve,
    fit_verify_cost_model,
    synthesize_adaptive_draft_policy,
)


def test_fit_verify_cost_model_separates_dense_and_kv_costs() -> None:
    true_kv_ms = 0.0005  # 0.5 us per KV token
    true_dense = {16: 4.0, 32: 4.5, 64: 6.0, 96: 12.0}
    samples: list[StepTimingSample] = []
    for tokens, dense_ms in true_dense.items():
        for kv_tokens in (4_000, 32_000):
            for jitter in (-0.02, 0.0, 0.02):
                samples.append(
                    StepTimingSample(
                        num_reqs=max(1, tokens // 4),
                        num_target_tokens=tokens,
                        num_kv_tokens=kv_tokens,
                        drafter_ms=0.8,
                        forward_ms=dense_ms + true_kv_ms * kv_tokens + jitter,
                        full_cudagraph=tokens <= 64,
                    )
                )

    dense_curve, kv_ms = fit_verify_cost_model(samples)
    assert kv_ms == pytest.approx(true_kv_ms, rel=1e-6)
    assert dict(dense_curve) == pytest.approx(true_dense, rel=1e-6)


def test_build_cost_tables_step_below_limit_and_linear_above() -> None:
    draft_curve = [(1, 0.5), (16, 1.0)]
    verify_curve = [(16, 4.0), (32, 5.0), (64, 6.0), (80, 11.0), (120, 15.0)]

    draft_table, verify_table = build_cost_tables_from_curves(
        draft_curve=draft_curve,
        verify_curve=verify_curve,
        max_num_reqs=16,
        max_batch_tokens=160,
        cudagraph_limit=64,
    )
    # Below/at cudagraph_limit=64: step function padding up to next captured size.
    assert verify_table[1] == pytest.approx(4.0)
    assert verify_table[16] == pytest.approx(4.0)
    assert verify_table[17] == pytest.approx(5.0)
    assert verify_table[32] == pytest.approx(5.0)
    assert verify_table[33] == pytest.approx(6.0)
    assert verify_table[64] == pytest.approx(6.0)

    # Strictly above cudagraph_limit=64: discontinuity preserved, linear interpolation above.
    assert verify_table[65] == pytest.approx(11.0)
    assert verify_table[80] == pytest.approx(11.0)
    assert verify_table[100] == pytest.approx(13.0)
    assert verify_table[120] == pytest.approx(15.0)
    # Extrapolation past xs[-1]=120 uses slope (15 - 11) / (120 - 80) = 0.1 ms/token.
    assert verify_table[140] == pytest.approx(17.0)
    assert np.all(draft_table >= 0.0)


def test_shorter_draft_width_beats_higher_acceptance_length_across_verify_cliff() -> None:
    """Prove shorter draft width beats higher-acceptance-length width when verify latency jumps."""
    kv_ms = 0.0002
    # Batch=16:
    #   w=3 -> 64 verify tokens (inside cudagraph_limit=64 -> dense verify 5.0 ms)
    #   w=4 -> 80 verify tokens (past cudagraph_limit -> dense verify 12.0 ms)
    #   w=5 -> 96 verify tokens (past cudagraph_limit -> dense verify 14.0 ms)
    dense_by_tokens = {16: 4.5, 32: 4.7, 48: 4.9, 64: 5.0, 80: 12.0, 96: 14.0}
    samples = [
        StepTimingSample(
            num_reqs=16,
            num_target_tokens=tokens,
            num_kv_tokens=kv,
            drafter_ms=1.5,
            forward_ms=dense + kv_ms * kv,
            full_cudagraph=tokens <= 64,
        )
        for tokens, dense in dense_by_tokens.items()
        for kv in (8_000, 32_000)
    ]
    # Strong per-position acceptance: w=5 has strictly higher acceptance length than w=3!
    acceptance = [0.92, 0.88, 0.84, 0.80, 0.76]

    policy = synthesize_adaptive_draft_policy(
        samples=samples,
        acceptance_by_position=acceptance,
        batch_sizes=[16],
        kv_buckets=[512],
        cudagraph_limit=64,
    )
    entry = policy.lookup(16, 512)
    eval_by_w = {ev.draft_width: ev for ev in entry.evaluations}

    assert eval_by_w[5].expected_acceptance_length > eval_by_w[3].expected_acceptance_length
    assert eval_by_w[3].effective_tps > eval_by_w[5].effective_tps
    assert entry.optimal_draft_width == 3
    assert entry.effective_tps == pytest.approx(eval_by_w[3].effective_tps)


def test_shorter_draft_width_beats_longer_when_smooth_verify_latency_increases() -> None:
    """Even without a CUDA graph cliff, steeper verify latency shifts optimal width shorter."""
    acceptance = [0.85, 0.70, 0.55, 0.40, 0.25]

    def _build_samples(slope_ms_per_token: float) -> list[StepTimingSample]:
        return [
            StepTimingSample(
                num_reqs=8,
                num_target_tokens=tokens,
                num_kv_tokens=kv,
                drafter_ms=1.0,
                forward_ms=3.0 + slope_ms_per_token * tokens + 0.0001 * kv,
                full_cudagraph=True,
            )
            for tokens in (8, 16, 24, 32, 40, 48)
            for kv in (2_000, 16_000)
        ]

    low_slope_policy = synthesize_adaptive_draft_policy(
        samples=_build_samples(0.02),
        acceptance_by_position=acceptance,
        batch_sizes=[8],
        kv_buckets=[1024],
        cudagraph_limit=0,
    )
    high_slope_policy = synthesize_adaptive_draft_policy(
        samples=_build_samples(0.35),
        acceptance_by_position=acceptance,
        batch_sizes=[8],
        kv_buckets=[1024],
        cudagraph_limit=0,
    )

    low_entry = low_slope_policy.lookup(8, 1024)
    high_entry = high_slope_policy.lookup(8, 1024)
    assert high_entry.optimal_draft_width < low_entry.optimal_draft_width
    assert high_entry.expected_acceptance_length < low_entry.expected_acceptance_length
    high_evals = {ev.draft_width: ev for ev in high_entry.evaluations}
    assert high_entry.effective_tps > high_evals[low_entry.optimal_draft_width].effective_tps


def test_larger_kv_bucket_amortizes_kv_read_cost_with_wider_drafts() -> None:
    kv_ms = 0.001
    samples = [
        StepTimingSample(
            num_reqs=4,
            num_target_tokens=tokens,
            num_kv_tokens=kv,
            drafter_ms=2.0,
            forward_ms=2.0 + 0.15 * tokens + kv_ms * kv,
            full_cudagraph=True,
        )
        for tokens in (4, 8, 12, 16, 20, 24)
        for kv in (1_000, 32_000)
    ]
    acceptance = [0.85, 0.75, 0.65, 0.55, 0.45]

    policy = synthesize_adaptive_draft_policy(
        samples=samples,
        acceptance_by_position=acceptance,
        batch_sizes=[4],
        kv_buckets=[256, 16_384],
        cudagraph_limit=0,
    )
    short_ctx = policy.lookup(4, 256)
    long_ctx = policy.lookup(4, 16_384)
    assert long_ctx.optimal_draft_width >= short_ctx.optimal_draft_width
    assert long_ctx.verify_ms > short_ctx.verify_ms


def test_export_adaptive_draft_policy_json_schema_and_round_trip() -> None:
    kv_ms = 0.0002
    dense_by_tokens = {16: 4.5, 32: 4.7, 48: 4.9, 64: 5.0, 80: 12.0, 96: 14.0}
    samples = [
        StepTimingSample(
            num_reqs=16,
            num_target_tokens=tokens,
            num_kv_tokens=kv,
            drafter_ms=1.5,
            forward_ms=dense + kv_ms * kv,
            full_cudagraph=tokens <= 64,
        )
        for tokens, dense in dense_by_tokens.items()
        for kv in (8_000, 32_000)
    ]
    acceptance = [0.92, 0.88, 0.84, 0.80, 0.76]

    dense_curve, fitted_kv_ms = fit_verify_cost_model(samples)
    draft_curve = fit_draft_cost_curve(samples)
    policy = synthesize_adaptive_draft_policy(
        samples=samples,
        acceptance_by_position=acceptance,
        batch_sizes=[8, 16],
        kv_buckets=[512, 8192],
        cudagraph_limit=64,
    )

    exported = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        kv_ms_per_token=fitted_kv_ms,
        cudagraph_limit=64,
        graph_buckets=[64, 16, 32, 48],
    )
    assert exported["schema"] == ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION
    assert exported["advisory_only"] is True
    assert exported["model"] == "Qwen4-35B-A3B"
    assert exported["backend"] == "sm120"
    assert exported["hardware"] == "rtx-5090"
    assert exported["tp_size"] == 1
    assert exported["engine_revision"] is None
    assert exported["wheel_sha256"] is None
    assert exported["approval_id"] is None
    assert exported["enabled"] is True
    assert exported["kv_bucket_unit"] == "per_request_mean_tokens"
    assert exported["max_draft_tokens"] == len(acceptance)
    assert exported["graph_buckets"] == [16, 32, 48, 64]
    assert exported["cudagraph_limit"] == 64
    assert exported["dense_ms_curve"] == [[k, v] for k, v in dense_curve]
    assert exported["draft_ms_curve"] == [[k, v] for k, v in draft_curve]
    assert exported["kv_ms_per_token"] == pytest.approx(kv_ms)
    assert exported["draft_kv_ms_per_token"] == pytest.approx(0.0)
    assert exported["max_decode_kv_tokens"] == 0
    assert exported["acceptance_by_position"] == pytest.approx(acceptance)
    assert exported["ema_alpha"] == pytest.approx(0.1)
    assert len(exported["table"]) == 4

    serialized = json.dumps(exported, allow_nan=False)
    from_dict = AdaptiveDraftPolicyExport.model_validate(exported)
    from_json = AdaptiveDraftPolicyExport.model_validate_json(serialized)
    assert from_dict == from_json
    assert from_json.model_dump(mode="json", by_alias=True) == exported

    with pytest.raises(ValidationError):
        export_adaptive_draft_policy_json(
            policy,
            model="",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_ms_per_token=fitted_kv_ms,
            cudagraph_limit=64,
            graph_buckets=[16, 32, 64],
        )
    with pytest.raises(ValueError, match="duplicate"):
        export_adaptive_draft_policy_json(
            policy,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_ms_per_token=fitted_kv_ms,
            cudagraph_limit=64,
            graph_buckets=[16, 16, 32],
        )
    with pytest.raises(ValueError, match="finite"):
        export_adaptive_draft_policy_json(
            policy,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=[(16, float("nan"))],
            draft_curve=draft_curve,
            kv_ms_per_token=fitted_kv_ms,
            cudagraph_limit=64,
            graph_buckets=[16, 32],
        )


def _r20_table(
    *, kv_bucket_unit: str = "per_request_mean_tokens"
) -> AdaptiveDraftPolicyTable:
    ev3 = DraftWidthEvaluation(
        draft_width=3,
        verify_tokens=32,
        expected_tokens_per_step=24.0,
        expected_acceptance_length=3.0,
        draft_ms=1.0,
        verify_ms=5.0,
        step_ms=6.0,
        effective_tps=4000.0,
    )
    ev0 = DraftWidthEvaluation(
        draft_width=0,
        verify_tokens=8,
        expected_tokens_per_step=8.0,
        expected_acceptance_length=1.0,
        draft_ms=0.0,
        verify_ms=10.0,
        step_ms=10.0,
        effective_tps=800.0,
    )
    return AdaptiveDraftPolicyTable.model_validate(
        {
            "kv_bucket_unit": kv_bucket_unit,
            "cudagraph_limit": 64,
            "kv_ms_per_token": 0.0005,
            "acceptance_by_position": [0.9, 0.8, 0.7],
            "entries": [
                DraftWidthPolicyEntry(
                    batch_size=8,
                    kv_bucket=1024,
                    optimal_draft_width=3,
                    expected_tokens_per_step=24.0,
                    expected_acceptance_length=3.0,
                    draft_ms=1.0,
                    verify_ms=5.0,
                    effective_tps=4000.0,
                    evaluations=[ev3],
                ),
                DraftWidthPolicyEntry(
                    batch_size=8,
                    kv_bucket=8192,
                    optimal_draft_width=0,
                    expected_tokens_per_step=8.0,
                    expected_acceptance_length=1.0,
                    draft_ms=0.0,
                    verify_ms=10.0,
                    effective_tps=800.0,
                    evaluations=[ev0],
                ),
            ],
        }
    )


def test_r19_governance_fields_and_approval_gate() -> None:
    policy = _r20_table()
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]

    # 1. Default advisory_only=True requires no approval_id.
    advisory = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
    )
    assert advisory["advisory_only"] is True
    assert advisory["enabled"] is True
    assert advisory["approval_id"] is None
    assert advisory["tp_size"] == 1
    assert advisory["kv_bucket_unit"] == "per_request_mean_tokens"

    # 2. enabled=False allows advisory_only=True or False without approval_id.
    disabled = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        enabled=False,
        advisory_only=False,
    )
    assert disabled["enabled"] is False
    assert disabled["advisory_only"] is False
    assert disabled["approval_id"] is None

    # 3. advisory_only=False + enabled=True + non-empty approval_id + full identity passes.
    approved = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        enabled=True,
        advisory_only=False,
        tp_size=8,
        engine_revision="f60e986",
        wheel_sha256="a" * 64,
        approval_id="EVOLITH-APPROVAL-2026-042",
    )
    assert approved["advisory_only"] is False
    assert approved["enabled"] is True
    assert approved["tp_size"] == 8
    assert approved["engine_revision"] == "f60e986"
    assert approved["wheel_sha256"] == "a" * 64
    assert approved["approval_id"] == "EVOLITH-APPROVAL-2026-042"
    parsed = AdaptiveDraftPolicyExport.model_validate_json(json.dumps(approved))
    assert parsed.model_dump(mode="json", by_alias=True) == approved

    # 4. advisory_only=False + enabled=True WITHOUT approval_id (or whitespace) MUST fail.
    for bad_approval in (None, "", "   "):
        with pytest.raises(ValidationError, match="approval_id"):
            export_adaptive_draft_policy_json(
                policy,
                model="Qwen4-35B-A3B",
                backend="sm120",
                hardware="rtx-5090",
                dense_curve=dense_curve,
                draft_curve=draft_curve,
                enabled=True,
                advisory_only=False,
                approval_id=bad_approval,
            )

    # 5. Invalid tp_size or invalid kv_bucket_unit rejected.
    with pytest.raises(ValidationError):
        export_adaptive_draft_policy_json(
            policy,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            tp_size=0,
        )
    with pytest.raises(ValidationError):
        AdaptiveDraftPolicyExport.model_validate({**advisory, "kv_bucket_unit": "tokens"})


def test_r20_ceiling_lookup_and_kv_bucket_unit_parity_with_rust() -> None:
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]

    # R20 exact table: [(8, 1024 -> 3), (8, 8192 -> 0)] in per_request_mean_tokens.
    table = _r20_table(kv_bucket_unit="per_request_mean_tokens")
    exported = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
        )
    )
    assert exported.kv_bucket_unit == "per_request_mean_tokens"

    for obj in (table, exported):
        # Direct per-request mean boundaries: 1024, 1025, 8192, 8193 (out-of-range fallback).
        assert obj.lookup(8, 0).optimal_draft_width == 3
        assert obj.lookup(8, 960).optimal_draft_width == 3
        assert obj.lookup(8, 1024).optimal_draft_width == 3
        assert obj.lookup(8, 1025).optimal_draft_width == 0
        assert obj.lookup(8, 8192).optimal_draft_width == 0
        assert obj.lookup(8, 8193).optimal_draft_width == 0

        # Batch-total decode_kv_tokens via ceil(decode_kv_tokens / batch_size):
        # 8 * 1024 = 8192 -> mean 1024 -> 3; 8193 -> ceil(8193/8) = 1025 -> 0.
        assert obj.lookup_batch_total(8, 8192).optimal_draft_width == 3
        assert obj.lookup_batch_total(8, 8193).optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 65536).optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 65537).optimal_draft_width == 0

        # Heterogeneous batch: 7 * 512 + 4096 = 7680 -> ceil(7680 / 8) = 960 -> bucket 1024 -> 3.
        hetero_total = 7 * 512 + 4096
        assert hetero_total == 7680
        assert obj.lookup_batch_total(8, hetero_total).optimal_draft_width == 3
        assert obj.lookup_batch_total(8, hetero_total).kv_bucket == 1024

        # Out-of-range batch sizes match Rust's smallest >= B or largest declared B fallback.
        assert obj.lookup(4, 1024).batch_size == 8
        assert obj.lookup(4, 1024).optimal_draft_width == 3
        assert obj.lookup(32, 1024).batch_size == 8
        assert obj.lookup(32, 1024).optimal_draft_width == 3

    # Contrast with explicit batch_total_tokens unit: 7680 compared directly against [1024, 8192] -> 0.
    total_table = _r20_table(kv_bucket_unit="batch_total_tokens")
    total_exported = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            total_table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
        )
    )
    assert total_exported.kv_bucket_unit == "batch_total_tokens"
    for obj in (total_table, total_exported):
        assert obj.lookup_batch_total(8, 1024).optimal_draft_width == 3
        assert obj.lookup_batch_total(8, 1025).optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 7680).optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 8192).optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 8193).optimal_draft_width == 0

"""Unit tests for graph-bucket & cost-curve adaptive draft width synthesizer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from evolith.xengine.adaptive_draft import (
    ADAPTIVE_DRAFT_POLICY_SCHEMA_VERSION,
    POLICY_APPROVAL_REGISTRY_SCHEMA_VERSION,
    AdaptiveDraftPolicyExport,
    AdaptiveDraftPolicyTable,
    DraftWidthEvaluation,
    DraftWidthPolicyEntry,
    PolicyApprovalRecord,
    PolicyApprovalRegistry,
    StepTimingSample,
    _canonical_json_rfc8785,
    build_cost_tables_from_curves,
    compute_adaptive_draft_policy_sha256,
    compute_wheel_file_sha256,
    export_adaptive_draft_policy_json,
    fit_draft_cost_curve,
    fit_verify_cost_model,
    issue_policy_approval_record,
    revoke_policy_approval_record,
    synthesize_adaptive_draft_policy,
    verify_policy_approval,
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
    assert entry is not None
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
    assert low_entry is not None
    assert high_entry is not None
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
    assert short_ctx is not None
    assert long_ctx is not None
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
        # Direct per-request mean boundaries: 1024, 1025, 8192 in-range; 8193 out-of-range -> None.
        c0 = obj.lookup(8, 0)
        c960 = obj.lookup(8, 960)
        c1024 = obj.lookup(8, 1024)
        c1025 = obj.lookup(8, 1025)
        c8192 = obj.lookup(8, 8192)
        assert c0 is not None and c0.optimal_draft_width == 3
        assert c960 is not None and c960.optimal_draft_width == 3
        assert c1024 is not None and c1024.optimal_draft_width == 3
        assert c1025 is not None and c1025.optimal_draft_width == 0
        assert c8192 is not None and c8192.optimal_draft_width == 0
        assert obj.lookup(8, 8193) is None

        # Batch-total decode_kv_tokens via ceil(decode_kv_tokens / batch_size):
        # 8 * 1024 = 8192 -> mean 1024 -> 3; 8193 -> ceil(8193/8) = 1025 -> 0; 65537 -> None.
        bt8192 = obj.lookup_batch_total(8, 8192)
        bt8193 = obj.lookup_batch_total(8, 8193)
        bt65536 = obj.lookup_batch_total(8, 65536)
        assert bt8192 is not None and bt8192.optimal_draft_width == 3
        assert bt8193 is not None and bt8193.optimal_draft_width == 0
        assert bt65536 is not None and bt65536.optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 65537) is None

        # Heterogeneous batch: 7 * 512 + 4096 = 7680 -> ceil(7680 / 8) = 960 -> bucket 1024 -> 3.
        hetero_total = 7 * 512 + 4096
        assert hetero_total == 7680
        hetero_cell = obj.lookup_batch_total(8, hetero_total)
        assert hetero_cell is not None
        assert hetero_cell.optimal_draft_width == 3
        assert hetero_cell.kv_bucket == 1024

        # Batch <= max declared maps to ceiling batch 8; batch > max declared returns None.
        b4 = obj.lookup(4, 1024)
        assert b4 is not None
        assert b4.batch_size == 8
        assert b4.optimal_draft_width == 3
        assert obj.lookup(32, 1024) is None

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
        t1024 = obj.lookup_batch_total(8, 1024)
        t1025 = obj.lookup_batch_total(8, 1025)
        t7680 = obj.lookup_batch_total(8, 7680)
        t8192 = obj.lookup_batch_total(8, 8192)
        assert t1024 is not None and t1024.optimal_draft_width == 3
        assert t1025 is not None and t1025.optimal_draft_width == 0
        assert t7680 is not None and t7680.optimal_draft_width == 0
        assert t8192 is not None and t8192.optimal_draft_width == 0
        assert obj.lookup_batch_total(8, 8193) is None


def test_r26_rfc8785_canonical_json_matches_rust_vectors() -> None:
    """Verify RFC 8785 canonical JSON matches XEngine Rust `fingerprint.rs` byte-for-byte."""
    scalar_vectors: list[tuple[object, str]] = [
        (1e-7, "1e-7"),
        (1.5e-7, "1.5e-7"),
        (0.000001, "0.000001"),
        (-0.0, "0"),
        (0.0, "0"),
        (1.0, "1"),
        (0.5, "0.5"),
        (4.5, "4.5"),
        (100.0, "100"),
        (1e21, "1e+21"),
        (1e20, "100000000000000000000"),
        (float("333333333.33333329"), "333333333.3333333"),
        ((1 << 53) - 1, "9007199254740991"),
        (True, "true"),
        (False, "false"),
        (None, "null"),
    ]
    for value, expected in scalar_vectors:
        assert _canonical_json_rfc8785(value).decode("utf-8") == expected

    # Integers outside IEEE-754 safe range and non-finite floats must fail closed.
    for invalid in (1 << 53, -(1 << 53), float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _canonical_json_rfc8785(invalid)

    # RFC 8785 §3.2.3 UTF-16 code-unit key order: U+1F600 (0xD83D 0xDE00) before U+E000.
    utf16_payload = {
        "\uE000": 1,
        "\U0001F600": 2,
        "b": -0.0,
        "a": [True, False, None, 0.000001, 1e-7, 1e21],
    }
    encoded = _canonical_json_rfc8785(utf16_payload).decode("utf-8")
    assert encoded.index("\U0001F600") < encoded.index("\uE000")
    assert '"b":0' in encoded
    assert '"a":[true,false,null,0.000001,1e-7,1e+21]' in encoded

    # RFC 8785 §3.2.3 full ordering vector.
    utf16_vec = {
        "\u20AC": 0,
        "\r": 0,
        "\uFB33": 0,
        "1": 0,
        "\U0001F600": 0,
        "\u0080": 0,
        "\u00F6": 0,
    }
    encoded_vec = _canonical_json_rfc8785(utf16_vec).decode("utf-8")
    expected_keys = ["\r", "1", "\u0080", "\u00F6", "\u20AC", "\U0001F600", "\uFB33"]
    positions = [
        encoded_vec.index(_canonical_json_rfc8785(k).decode("utf-8"))
        for k in expected_keys
    ]
    assert positions == sorted(positions)

    # Non-ASCII preserved + control characters escaped identically to Rust serde_json.
    assert _canonical_json_rfc8785({"k": "é\n\x01"}).decode("utf-8") == '{"k":"é\\n\\u0001"}'


def test_r26_independent_approval_registry_and_digest_verification() -> None:
    policy = _r20_table()
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]
    pinned_wheel = "a" * 64
    other_wheel = "b" * 64
    engine_rev = "b4d8e48"

    live_payload = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        enabled=True,
        advisory_only=False,
        tp_size=8,
        engine_revision=engine_rev,
        wheel_sha256=pinned_wheel,
        approval_id="EVOLITH-APPROVAL-2026-101",
    )

    # Digest strips ONLY approval_id and policy_sha256 envelope fields.
    digest = compute_adaptive_draft_policy_sha256(live_payload)
    assert len(digest) == 64
    assert digest == digest.lower()
    assert digest == compute_adaptive_draft_policy_sha256(
        {**live_payload, "approval_id": "DIFFERENT-ID", "policy_sha256": "f" * 64}
    )
    assert digest != compute_adaptive_draft_policy_sha256(
        {**live_payload, "tp_size": 4}
    )

    record = issue_policy_approval_record(
        live_payload,
        approval_id="EVOLITH-APPROVAL-2026-101",
        approved_by="release-gate-bot",
        issued_at="2026-12-27T08:30:00Z",
    )
    assert record.status == "approved"
    assert record.policy_sha256 == digest
    registry = PolicyApprovalRegistry(records=[record])
    dumped_reg = registry.model_dump(mode="json", by_alias=True)
    assert dumped_reg["schema"] == POLICY_APPROVAL_REGISTRY_SCHEMA_VERSION
    assert PolicyApprovalRegistry.model_validate(dumped_reg) == registry

    # Duplicate approval_id in registry is forbidden.
    with pytest.raises(ValidationError, match="Duplicate approval_id"):
        PolicyApprovalRegistry(records=[record, record])

    # 1. Genuine approved record verified (including matching actual_wheel_sha256 and cuda alias).
    ok, reason = verify_policy_approval(
        {**live_payload, "policy_sha256": digest},
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="cuda",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok is True
    assert reason == f"verified:EVOLITH-APPROVAL-2026-101:{digest}"

    # 2. Forged self-asserted `not-an-issued-approval` rejected.
    forged_payload = {**live_payload, "approval_id": "not-an-issued-approval"}
    ok_forged, reason_forged = verify_policy_approval(
        forged_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_forged is False
    assert "unknown_approval_id" in reason_forged

    # 3. Unknown approval in empty registry rejected.
    ok_unknown, reason_unknown = verify_policy_approval(
        live_payload,
        PolicyApprovalRegistry(records=[]),
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_unknown is False
    assert "unknown_approval_id" in reason_unknown

    # 4. Revoked approval rejected (via both record helper and registry helper).
    revoked_record = revoke_policy_approval_record(record)
    assert isinstance(revoked_record, PolicyApprovalRecord)
    assert revoked_record.status == "revoked"
    revoked_registry = revoke_policy_approval_record(registry, "EVOLITH-APPROVAL-2026-101")
    assert isinstance(revoked_registry, PolicyApprovalRegistry)
    assert revoked_registry.records[0] == revoked_record
    ok_revoked, reason_revoked = verify_policy_approval(
        live_payload,
        revoked_registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_revoked is False
    assert "revoked_approval_id" in reason_revoked

    # 5. Post-approval table tamper rejected.
    tampered_table = [dict(cell) for cell in live_payload["table"]]
    tampered_table[1]["optimal_draft_width"] = 3
    tampered_payload = {**live_payload, "table": tampered_table}
    ok_tamper, reason_tamper = verify_policy_approval(
        tampered_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_tamper is False
    assert "policy_sha256_mismatch" in reason_tamper

    # 6. Missing runtime identity rejected (both missing policy fields and missing expected args).
    missing_rev_payload = {**live_payload, "engine_revision": None}
    ok_no_rev, reason_no_rev = verify_policy_approval(
        missing_rev_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_no_rev is False
    assert "missing_policy_runtime_identity" in reason_no_rev

    ok_empty_exp, reason_empty_exp = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision="",
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=pinned_wheel,
    )
    assert ok_empty_exp is False
    assert "missing_runtime_identity" in reason_empty_exp

    # 7. Declared wheel pin vs actual loaded wheel mismatch rejected.
    ok_wheel, reason_wheel = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=pinned_wheel,
        actual_wheel_sha256=other_wheel,
    )
    assert ok_wheel is False
    assert "wheel_sha256_runtime_mismatch" in reason_wheel


def test_r32_mandatory_actual_loaded_wheel_identity(tmp_path: Path) -> None:
    """R32: verify_policy_approval fails closed without a verified actual loaded wheel SHA-256."""
    policy = _r20_table()
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]
    engine_rev = "b4d8e48"

    wheel_bytes = b"PK\x03\x04xengine-worker-0.36.0-cp312-linux_x86_64.whl-payload"
    wheel_path = tmp_path / "xengine_worker-0.36.0-cp312-cp312-linux_x86_64.whl"
    wheel_path.write_bytes(wheel_bytes)
    real_wheel_sha = compute_wheel_file_sha256(wheel_path)
    assert real_wheel_sha == hashlib.sha256(wheel_bytes).hexdigest()

    with pytest.raises(FileNotFoundError):
        compute_wheel_file_sha256(tmp_path / "missing.whl")

    live_payload = export_adaptive_draft_policy_json(
        policy,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        enabled=True,
        advisory_only=False,
        tp_size=8,
        engine_revision=engine_rev,
        wheel_sha256=real_wheel_sha,
        approval_id="EVOLITH-APPROVAL-2026-R32",
    )
    digest = compute_adaptive_draft_policy_sha256(live_payload)
    record = issue_policy_approval_record(
        live_payload,
        approval_id="EVOLITH-APPROVAL-2026-R32",
        approved_by="release-gate-bot",
        issued_at="2026-12-27T09:00:00Z",
    )
    registry = PolicyApprovalRegistry(records=[record])

    # 1. Missing actual_wheel_sha256 (None, omitted, or whitespace) MUST fail closed.
    expected_missing_reason = (
        "missing_actual_wheel_sha256: active policy requires verified actual loaded "
        "wheel SHA-256; declared pin alone is insufficient"
    )
    ok_none, reason_none = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=real_wheel_sha,
        actual_wheel_sha256=None,
    )
    assert ok_none is False
    assert reason_none == expected_missing_reason

    ok_omitted, reason_omitted = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=real_wheel_sha,
    )
    assert ok_omitted is False
    assert reason_omitted == expected_missing_reason

    ok_blank, reason_blank = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=real_wheel_sha,
        actual_wheel_sha256="   ",
    )
    assert ok_blank is False
    assert reason_blank == expected_missing_reason

    # 2. Invalid hex digest for actual_wheel_sha256 MUST fail closed.
    for bad_hex in ("not-a-hex", "a" * 63, "g" * 64):
        ok_bad, reason_bad = verify_policy_approval(
            live_payload,
            registry,
            expected_model="Qwen4-35B-A3B",
            expected_backend="sm120",
            expected_hardware="rtx-5090",
            expected_tp_size=8,
            expected_engine_revision=engine_rev,
            expected_wheel_sha256=real_wheel_sha,
            actual_wheel_sha256=bad_hex,
        )
        assert ok_bad is False
        assert reason_bad.startswith("invalid_actual_wheel_sha256:")

    # 3. Actual loaded wheel mismatching declared pin MUST fail closed.
    other_wheel = "c" * 64
    ok_mismatch, reason_mismatch = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=real_wheel_sha,
        actual_wheel_sha256=other_wheel,
    )
    assert ok_mismatch is False
    assert reason_mismatch.startswith("wheel_sha256_runtime_mismatch:")

    # 4. 4-way parity failure: actual == expected != policy/record wheel MUST fail closed.
    ok_parity, reason_parity = verify_policy_approval(
        live_payload,
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=other_wheel,
        actual_wheel_sha256=other_wheel,
    )
    assert ok_parity is False
    assert reason_parity.startswith("runtime_identity_mismatch:wheel_sha256")
    assert f"actual={other_wheel!r}" in reason_parity

    # 5. Real wheel file hash matching pin, policy, and approval record passes verification.
    ok_verified, reason_verified = verify_policy_approval(
        {**live_payload, "policy_sha256": digest},
        registry,
        expected_model="Qwen4-35B-A3B",
        expected_backend="sm120",
        expected_hardware="rtx-5090",
        expected_tp_size=8,
        expected_engine_revision=engine_rev,
        expected_wheel_sha256=real_wheel_sha,
        actual_wheel_sha256=compute_wheel_file_sha256(wheel_path).upper(),
    )
    assert ok_verified is True
    assert reason_verified == f"verified:EVOLITH-APPROVAL-2026-R32:{digest}"


def test_r27_out_of_range_lookup_and_rust_parity_select_draft_width() -> None:
    """R27: out-of-range table lookup returns None; select_draft_width matches Rust cost-curve."""
    table = _r20_table(kv_bucket_unit="per_request_mean_tokens")
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]
    exported = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            cudagraph_limit=64,
            graph_buckets=[8, 32, 64],
        )
    )

    # Exact R27 case: table [(8, 1024 -> 3), (8, 8192 -> 0)], query batch=9, total_kv=73728.
    assert table.lookup_batch_total(9, 73728) is None
    assert table.lookup_batch_total_in_range(9, 73728) is None
    assert exported.lookup_batch_total(9, 73728) is None
    assert exported.lookup_batch_total_in_range(9, 73728) is None
    assert exported.select_draft_width(9, 73728) == 3
    assert exported.select_draft_width(9, 73728, max_k=3) == 3

    # In-range hits use table entry directly.
    assert exported.select_draft_width(8, 8 * 1024) == 3
    assert exported.select_draft_width(8, 8 * 1024 + 1) == 0
    assert exported.select_draft_width(8, 8 * 8192) == 0

    # KV above max declared bucket caps curve fallback by largest declared bucket width (0).
    assert exported.lookup_batch_total(8, 8 * 8192 + 1) is None
    assert exported.select_draft_width(8, 8 * 8192 + 1) == 0

    # Mixed step falls back to static max_k unless allow_mixed_step_adaptive=True.
    assert exported.select_draft_width(8, 8 * 8192, max_k=3, is_mixed_step=True) == 3
    allow_mixed = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            allow_mixed_step_adaptive=True,
        )
    )
    assert allow_mixed.select_draft_width(8, 8 * 8192, max_k=3, is_mixed_step=True) == 0

    # Hard max_decode_kv_tokens bypass returns 0.
    capped = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            max_decode_kv_tokens=16_384,
        )
    )
    assert capped.select_draft_width(9, 73728) == 0


def test_r27_contradictory_kv_bucket_unit_override_guard_and_explicit_conversion() -> None:
    """R27: overriding kv_bucket_unit requires convert_kv_buckets=True and converts entries."""
    per_req_table = _r20_table(kv_bucket_unit="per_request_mean_tokens")
    dense_curve = [(8, 4.0), (32, 5.0), (64, 6.0)]
    draft_curve = [(8, 1.0)]

    # 1. Contradictory override without convert_kv_buckets=True MUST raise ValueError.
    with pytest.raises(ValueError, match="Cannot override kv_bucket_unit"):
        export_adaptive_draft_policy_json(
            per_req_table,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_bucket_unit="batch_total_tokens",
        )

    # 2. Explicit convert_kv_buckets=True converts 1024 -> 8192 and 8192 -> 65536.
    converted_raw = export_adaptive_draft_policy_json(
        per_req_table,
        model="Qwen4-35B-A3B",
        backend="sm120",
        hardware="rtx-5090",
        dense_curve=dense_curve,
        draft_curve=draft_curve,
        kv_bucket_unit="batch_total_tokens",
        convert_kv_buckets=True,
    )
    converted = AdaptiveDraftPolicyExport.model_validate(converted_raw)
    assert converted.kv_bucket_unit == "batch_total_tokens"
    assert [(c.batch_size, c.kv_bucket, c.optimal_draft_width) for c in converted.table] == [
        (8, 8192, 3),
        (8, 65536, 0),
    ]
    c_hit = converted.lookup_batch_total(8, 8 * 1024)
    c_next = converted.lookup_batch_total(8, 8 * 1024 + 1)
    assert c_hit is not None and c_hit.optimal_draft_width == 3
    assert c_next is not None and c_next.optimal_draft_width == 0
    assert converted.select_draft_width(8, 8 * 1024) == 3

    # 3. Reverse conversion batch_total_tokens -> per_request_mean_tokens.
    batch_total_divisible = AdaptiveDraftPolicyTable.model_validate(
        {
            **per_req_table.model_dump(mode="python"),
            "kv_bucket_unit": "batch_total_tokens",
            "entries": [
                entry.model_copy(update={"kv_bucket": entry.kv_bucket * entry.batch_size})
                for entry in per_req_table.entries
            ],
        }
    )
    with pytest.raises(ValueError, match="Cannot override kv_bucket_unit"):
        export_adaptive_draft_policy_json(
            batch_total_divisible,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_bucket_unit="per_request_mean_tokens",
        )
    rev_converted = AdaptiveDraftPolicyExport.model_validate(
        export_adaptive_draft_policy_json(
            batch_total_divisible,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_bucket_unit="per_request_mean_tokens",
            convert_kv_buckets=True,
        )
    )
    assert [(c.batch_size, c.kv_bucket, c.optimal_draft_width) for c in rev_converted.table] == [
        (8, 1024, 3),
        (8, 8192, 0),
    ]

    # 4. Reverse conversion rejects non-divisible batch-total buckets losslessly.
    batch_total_non_div = AdaptiveDraftPolicyTable.model_validate(
        {
            **per_req_table.model_dump(mode="python"),
            "kv_bucket_unit": "batch_total_tokens",
            "entries": [
                per_req_table.entries[0].model_copy(update={"kv_bucket": 1001}),
            ],
        }
    )
    with pytest.raises(ValueError, match="not evenly divisible"):
        export_adaptive_draft_policy_json(
            batch_total_non_div,
            model="Qwen4-35B-A3B",
            backend="sm120",
            hardware="rtx-5090",
            dense_curve=dense_curve,
            draft_curve=draft_curve,
            kv_bucket_unit="per_request_mean_tokens",
            convert_kv_buckets=True,
        )

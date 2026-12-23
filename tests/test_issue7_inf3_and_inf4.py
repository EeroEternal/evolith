"""Issue #7 closeout tests: INF-3 LockstepClock / -m(tau) / Host KV Dedup & INF-4 Shadow Calibration."""

from __future__ import annotations

import pytest

from evolith.xengine.agent_replay import (
    BranchAwareBlockCache,
    HostKvDedupRegistry,
    LockstepClock,
    mean_residual_idle_time,
    validate_agent_replay_run,
)
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    ShadowRequestSample,
    build_vllm_backport_manifest,
    evaluate_self_hosting_flywheel,
    synthesize_agent_verify_tiers,
)


def test_inf3_lockstep_clock_mean_residual_idle_and_host_kv_dedup() -> None:
    """INF-3: LockstepClock, -m(tau) eviction, TP=8 single-copy Host KV dedup, and stationary entry."""
    clock = LockstepClock()
    assert clock.now() == 0
    assert clock.tick() == 1
    assert clock.tick(5) == 6

    # Heavy-tailed bimodal idle distribution: blocks idle for 1 tick have small expected
    # residual idle time (likely reused soon at T=2), whereas blocks past the short mode
    # (tau=4) have large expected remaining idle time (tail at T=50) -> evicted first under -m(tau)!
    samples = [2, 2, 2, 2, 50, 50]
    m_young = mean_residual_idle_time(1, empirical_idle_samples=samples)
    m_mid = mean_residual_idle_time(4, empirical_idle_samples=samples)
    assert m_mid > m_young

    cache = BranchAwareBlockCache(
        capacity_blocks=2,
        block_tokens=2,
        eviction_policy="mean_residual_idle",
        clock=LockstepClock(),
        empirical_idle_samples=samples,
    )
    cache.on_request("b1", [1, 2])
    cache.end_branch("b1")
    cache._clock.tick(4)  # b1 now at idle age tau >= 4 (high m(tau))
    cache.on_request("b2", [3, 4])
    cache.end_branch("b2")
    # Inserting b3 must evict b1 (higher m(tau) -> smaller -m(tau)) and keep b2!
    cache.on_request("b3", [5, 6])
    hits_b2, _ = cache.on_request("b2_check", [3, 4])
    assert hits_b2 == 1

    # TP=8 Host KV single-copy deduplication achieves 8.0x DRAM savings for replicated blocks
    dedup = HostKvDedupRegistry(tp_size=8)
    for rank in range(8):
        created = dedup.register_rank_block(rank, "blk_sha_0", 1024 * 1024)
        assert created == (rank == 0)
    assert dedup.unique_host_bytes == 1024 * 1024
    assert dedup.logical_bytes == 8 * 1024 * 1024
    assert dedup.dedup_ratio == pytest.approx(8.0)
    for rank in range(7):
        assert dedup.release_rank_block(rank, "blk_sha_0") is False
    assert dedup.release_rank_block(7, "blk_sha_0") is True
    assert dedup.unique_host_bytes == 0

    # Stationary entry mode requires warmup_completed_requests > 0
    bad_stationary = validate_agent_replay_run(
        workload_sha256="a" * 64,
        expected_workload_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        expected_tokenizer_sha256="b" * 64,
        pre_run_queue_depths=[0, 0],
        pre_run_counter_deltas=[0, 0],
        completed_requests=10,
        failed_requests=0,
        worker_request_counters={"w0": [1, 11]},
        speculative_enabled=True,
        replay_context_mode="actual_output",
        entry_mode="stationary",
        warmup_completed_requests=0,
    )
    assert bad_stationary.passed is False
    assert any("Stationary entry mode" in r for r in bad_stationary.reasons)

    ok_stationary = validate_agent_replay_run(
        workload_sha256="a" * 64,
        expected_workload_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        expected_tokenizer_sha256="b" * 64,
        pre_run_queue_depths=[0, 0],
        pre_run_counter_deltas=[0, 0],
        completed_requests=10,
        failed_requests=0,
        worker_request_counters={"w0": [1, 11]},
        speculative_enabled=True,
        replay_context_mode="actual_output",
        entry_mode="stationary",
        warmup_completed_requests=4,
    )
    assert ok_stationary.passed is True


def test_inf4_shadow_traffic_tiers_flywheel_and_vllm_backport() -> None:
    """INF-4: Sanitized shadow quantiles synthesize 32K-128K tiers, track >70% flywheel, and gate backports."""
    samples = [
        ShadowRequestSample(cached_len=28000, uncached_len=4096, output_len=256, concurrency=8),
        ShadowRequestSample(cached_len=36000, uncached_len=4096, output_len=320, concurrency=12),
        ShadowRequestSample(cached_len=48000, uncached_len=8192, output_len=384, concurrency=16),
        ShadowRequestSample(cached_len=60000, uncached_len=4096, output_len=256, concurrency=16),
        ShadowRequestSample(cached_len=64000, uncached_len=8192, output_len=512, concurrency=20),
        ShadowRequestSample(cached_len=80000, uncached_len=8192, output_len=512, concurrency=24),
        ShadowRequestSample(cached_len=96000, uncached_len=16384, output_len=768, concurrency=28),
        ShadowRequestSample(cached_len=112000, uncached_len=16384, output_len=1024, concurrency=32),
    ]
    tiers, summary = synthesize_agent_verify_tiers(samples)
    assert "agent_p50:" in tiers and "agent_p90:" in tiers and "agent_p95:" in tiers
    assert 32768 <= summary.input_len_p50 <= summary.input_len_p90 <= summary.input_len_p95 <= 131072
    assert summary.cache_hit_ratio_p50 > 0.8

    with pytest.raises(ValueError, match="Evolith-INF4-01"):
        synthesize_agent_verify_tiers(samples[:3])

    # Bare backend strings (e.g. "openai") MUST be rejected fail-closed.
    bare_labels: object = ["openai"] * 10
    with pytest.raises(TypeError, match="Evolith-INF4-02"):
        evaluate_self_hosting_flywheel(bare_labels)  # passing unattested strings fails closed

    attested_xengine = ProposerSessionAttestation(
        proposer_backend="openai",
        api_base="http://127.0.0.1:8080/v1",
        serving_engine="xengine",
        engine_commit_sha="a1b2c3d4",
        engine_instance_id="xe-replica-01",
        endpoint_verified=True,
    )
    attested_nebula = ProposerSessionAttestation(
        proposer_backend="nebula",
        api_base="http://127.0.0.1:8081/v1",
        serving_engine="nebula",
        engine_commit_sha="f00dbabe",
        engine_instance_id="nb-replica-01",
        endpoint_verified=True,
    )
    external_openai = ProposerSessionAttestation(
        proposer_backend="openai",
        api_base="https://api.openai.com/v1",
        serving_engine="external_openai",
        endpoint_verified=False,
    )
    external_gemini = ProposerSessionAttestation(
        proposer_backend="gemini",
        api_base="https://generativelanguage.googleapis.com/v1beta",
        serving_engine="external_gemini",
        endpoint_verified=False,
    )

    flywheel_ok = evaluate_self_hosting_flywheel(
        [attested_xengine] * 6 + [attested_nebula] * 2 + [external_openai, external_gemini]
    )
    assert flywheel_ok.self_hosted_sessions == 8
    assert flywheel_ok.unverified_openai_sessions == 1
    assert flywheel_ok.meets_target is True
    assert flywheel_ok.attested_engine_versions == ("nebula@f00dbabe", "xengine@a1b2c3d4")

    flywheel_low = evaluate_self_hosting_flywheel(
        [external_openai, external_openai, attested_xengine, external_gemini]
    )
    assert flywheel_low.self_hosted_sessions == 1
    assert flywheel_low.unverified_openai_sessions == 2
    assert flywheel_low.meets_target is False

    manifest = build_vllm_backport_manifest(
        kernel_name="sm120_fused_moe_epilogue",
        source_relpath="worker/xengine_worker/kernels_sm120/moe_epilogue.py",
        verified_speedup_pct=6.4,
        parity_exact_match=1.0,
    )
    assert manifest["schema"] == "evolith.vllm_backport.v1"
    assert manifest["target_track"] == "evolith.lab/vllm"

    with pytest.raises(ValueError, match="Evolith-INF4-01"):
        build_vllm_backport_manifest(
            kernel_name="lossy_kernel",
            source_relpath="worker/x.py",
            verified_speedup_pct=5.0,
            parity_exact_match=0.95,
        )

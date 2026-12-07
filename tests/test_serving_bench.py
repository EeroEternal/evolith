"""Tests for the generic multi-workload serving benchmark suite and runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.serving_bench import (
    ConcurrencyStep,
    InteractionMode,
    LengthProfile,
    PrefixCacheConfig,
    PrefixCacheMode,
    RequestSample,
    ServingScenario,
    SlaGate,
    StepIsolationMode,
    WorkloadSource,
    aggregate_step_metrics,
    build_preset_suite,
    render_suite_markdown,
)
from evolith.lab.serving_bench_runner import (
    build_step_sessions,
    plan_suite,
    run_suite,
)


def test_standard_preset_covers_four_quadrants_and_19_tiers() -> None:
    suite = build_preset_suite("standard")
    assert suite.max_model_len == 262144
    assert len(suite.scenarios) == 4

    total_steps = sum(len(sc.steps) for sc in suite.scenarios)
    assert total_steps == 19

    modes = {sc.scenario_id: sc.interaction_mode for sc in suite.scenarios}
    assert modes["agent_multiturn"] == InteractionMode.MULTI_TURN
    assert modes["long_context_prefix_reuse"] == InteractionMode.SINGLE_TURN

    cache_modes = {sc.scenario_id: sc.prefix_cache.mode for sc in suite.scenarios}
    assert cache_modes["agent_multiturn"] == PrefixCacheMode.SHARED_PREFIX
    assert cache_modes["long_context_prefix_reuse"] == PrefixCacheMode.SHARED_PREFIX
    assert cache_modes["long_generation_zero_hit"] == PrefixCacheMode.ZERO_HIT
    assert cache_modes["high_pressure_cold_prefill"] == PrefixCacheMode.ZERO_HIT

    weights = suite.normalized_weights()
    assert pytest.approx(sum(weights.values()), abs=1e-9) == 1.0
    for sc in suite.scenarios:
        assert sc.reference_concurrency == 20
        assert max(st.concurrency for st in sc.steps) == 120
        assert sc.sla.ttft_p90_ms is not None
        assert sc.sla.tpot_p90_ms == 75.0


def test_schema_rejects_illegal_configurations() -> None:
    with pytest.raises(ValidationError):
        PrefixCacheConfig(mode=PrefixCacheMode.ZERO_HIT, shared_prefix_ratio=0.5)

    with pytest.raises(ValidationError):
        PrefixCacheConfig(mode=PrefixCacheMode.SHARED_PREFIX, shared_prefix_ratio=0.0)

    with pytest.raises(ValidationError):
        ServingScenario(
            scenario_id="bad_turns",
            title="Bad Single Turn",
            interaction_mode=InteractionMode.SINGLE_TURN,
            lengths=LengthProfile(
                mean_input_tokens=100,
                max_input_tokens=200,
                mean_output_tokens=32,
                max_output_tokens=64,
                min_turns=1,
                max_turns=3,
            ),
            prefix_cache=PrefixCacheConfig(mode=PrefixCacheMode.ZERO_HIT, shared_prefix_ratio=0.0),
            steps=[ConcurrencyStep(concurrency=2, num_requests=4)],
            reference_concurrency=2,
            sla=SlaGate(ttft_p90_ms=1000.0, tpot_p90_ms=50.0),
        )

    with pytest.raises(ValidationError):
        ServingScenario(
            scenario_id="bad_ref",
            title="Bad Reference Concurrency",
            interaction_mode=InteractionMode.SINGLE_TURN,
            lengths=LengthProfile(
                mean_input_tokens=100,
                max_input_tokens=200,
                mean_output_tokens=32,
                max_output_tokens=64,
            ),
            prefix_cache=PrefixCacheConfig(mode=PrefixCacheMode.ZERO_HIT, shared_prefix_ratio=0.0),
            steps=[ConcurrencyStep(concurrency=4, num_requests=8)],
            reference_concurrency=2,
            sla=SlaGate(ttft_p90_ms=1000.0, tpot_p90_ms=50.0),
        )


def test_prefix_cache_step_isolation_and_zero_hit_nonce_uniqueness() -> None:
    suite = build_preset_suite("quick")
    shared_sc = next(s for s in suite.scenarios if s.scenario_id == "long_context_prefix_reuse")
    zero_sc = next(s for s in suite.scenarios if s.scenario_id == "long_generation_zero_hit")

    # Within a single concurrency tier, sessions in the same pool slot share byte-identical prefixes.
    c2_sessions = build_step_sessions(
        suite_id=suite.suite_id,
        scenario=shared_sc,
        concurrency=2,
        num_requests=4,
    )
    assert len(c2_sessions) == 4
    assert c2_sessions[0].system_prompt is not None
    assert c2_sessions[0].system_prompt == c2_sessions[2].system_prompt
    assert "[EVOLITH_STEP_SALT:" in c2_sessions[0].system_prompt

    # Across concurrency tiers (`step_isolated`), the first-block salt differs strictly.
    c4_sessions = build_step_sessions(
        suite_id=suite.suite_id,
        scenario=shared_sc,
        concurrency=4,
        num_requests=4,
    )
    assert c4_sessions[0].system_prompt is not None
    assert c2_sessions[0].system_prompt != c4_sessions[0].system_prompt

    # Under `zero_hit`, every request carries a unique first-block nonce.
    z_sessions = build_step_sessions(
        suite_id=suite.suite_id,
        scenario=zero_sc,
        concurrency=4,
        num_requests=8,
    )
    nonces = [s.turns[0].user_text.split()[0] for s in z_sessions]
    assert all(n.startswith("[EVOLITH_ZERO_HIT_NONCE:") for n in nonces)
    assert len(set(nonces)) == len(nonces)


def test_generic_jsonl_dataset_loader_supports_messages_turns_and_prompt(tmp_path: Path) -> None:
    ds_path = tmp_path / "generic_workload.jsonl"
    records = [
        {
            "id": "conv_1",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Inspect module A."},
                {"role": "assistant", "content": "Inspected A."},
                {"role": "user", "content": "Now patch module B."},
            ],
            "max_tokens": 64,
        },
        {"id": "turns_2", "turns": ["Step one", "Step two"], "max_tokens": 32},
        {"id": "prompt_3", "prompt": "Summarize the architecture.", "max_tokens": 48},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    sc_multi = ServingScenario(
        scenario_id="custom_agent",
        title="Custom Multi-Turn",
        interaction_mode=InteractionMode.MULTI_TURN,
        lengths=LengthProfile(
            mean_input_tokens=128,
            max_input_tokens=512,
            mean_output_tokens=64,
            max_output_tokens=128,
            min_turns=2,
            max_turns=4,
        ),
        prefix_cache=PrefixCacheConfig(
            mode=PrefixCacheMode.ZERO_HIT,
            shared_prefix_ratio=0.0,
            isolation=StepIsolationMode.STEP_ISOLATED,
            warmup_requests=0,
        ),
        steps=[ConcurrencyStep(concurrency=2, num_requests=5)],
        reference_concurrency=2,
        sla=SlaGate(ttft_p90_ms=5000.0, tpot_p90_ms=75.0),
        source=WorkloadSource(kind="jsonl", dataset_path=str(ds_path)),
    )

    sessions = build_step_sessions(
        suite_id="custom_suite",
        scenario=sc_multi,
        concurrency=2,
        num_requests=5,
    )
    assert sum(len(s.turns) for s in sessions) == 5
    # System prompt receives step salt + zero-hit nonce on record 0.
    assert sessions[0].system_prompt is not None
    assert "[EVOLITH_STEP_SALT:" in sessions[0].system_prompt
    assert "[EVOLITH_ZERO_HIT_NONCE:" in sessions[0].system_prompt
    assert len(sessions[0].turns) == 2


def test_sla_gate_enforces_p90_and_completion_rate() -> None:
    sc = build_preset_suite("quick").scenarios[0]
    step = sc.steps[0]
    passing_samples = [
        RequestSample(
            request_id=f"r{i}",
            session_id="s0",
            input_tokens=1000,
            output_tokens=100,
            ttft_ms=500.0 + i * 10.0,
            tpot_ms=20.0,
            e2el_ms=2500.0,
            itl_ms=[20.0] * 10,
            cached_tokens=700,
        )
        for i in range(step.num_requests)
    ]
    ok_metrics = aggregate_step_metrics(
        scenario=sc, step=step, samples=passing_samples, elapsed_sec=5.0, warmup_requests=2
    )
    assert ok_metrics.sla_passed is True
    assert ok_metrics.prefix_cache_hit_rate == pytest.approx(0.7, abs=1e-4)
    assert ok_metrics.ttft_p90_ms > 0.0

    failing_samples = [
        s.model_copy(update={"tpot_ms": 95.0}) if idx >= step.num_requests - 2 else s
        for idx, s in enumerate(passing_samples)
    ]
    fail_metrics = aggregate_step_metrics(
        scenario=sc, step=step, samples=failing_samples, elapsed_sec=5.0, warmup_requests=2
    )
    assert fail_metrics.sla_passed is False
    assert any("tpot_p90_ms" in v for v in fail_metrics.sla_violations)


def test_async_runner_multiturn_history_concurrency_and_report_export(tmp_path: Path) -> None:
    suite = build_preset_suite("quick")
    # Tighten request counts to keep the mock SSE run sub-second.
    compact_scenarios = [
        sc.model_copy(
            update={
                "steps": [
                    ConcurrencyStep(concurrency=2, num_requests=4),
                    ConcurrencyStep(concurrency=4, num_requests=6),
                ],
                "prefix_cache": sc.prefix_cache.model_copy(update={"warmup_requests": 1}),
            }
        )
        for sc in suite.scenarios
    ]
    compact_suite = suite.model_copy(update={"scenarios": compact_scenarios})

    in_flight = 0
    max_seen_in_flight = 0
    observed_multiturn_msg_counts: list[int] = []
    seen_prefixes: set[str] = set()

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_seen_in_flight
        in_flight += 1
        max_seen_in_flight = max(max_seen_in_flight, in_flight)
        try:
            body = json.loads(request.content.decode("utf-8"))
            messages = body["messages"]
            if len(messages) > 2:
                observed_multiturn_msg_counts.append(len(messages))

            first_block = messages[0]["content"][:64]
            prompt_tokens = sum(len(m["content"].split()) for m in messages)
            cached = int(prompt_tokens * 0.75) if first_block in seen_prefixes else 0
            seen_prefixes.add(first_block)

            await asyncio.sleep(0.002)
            sse_lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': 'alpha '}}]})}",
                f"data: {json.dumps({'choices': [{'delta': {'content': 'beta '}}]})}",
                f"data: {json.dumps({'choices': [{'delta': {'content': 'gamma'}}], 'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': 3, 'prompt_tokens_details': {'cached_tokens': cached}}})}",
                "data: [DONE]",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=("\n\n".join(sse_lines) + "\n\n").encode("utf-8"),
            )
        finally:
            in_flight -= 1

    out_dir = tmp_path / "bench_out"
    report = run_suite(
        compact_suite,
        base_url="http://mock.local",
        model="mock-model",
        output_dir=out_dir,
        transport=httpx.MockTransport(_mock_handler),
    )

    assert max_seen_in_flight <= 4
    # Multi-turn agent sessions append assistant replies and grow conversation history.
    assert any(cnt >= 4 for cnt in observed_multiturn_msg_counts)
    assert report.all_reference_tiers_passed is True
    assert report.overall_sla_passed is True
    assert report.weighted_sla_pass_rate == pytest.approx(1.0, abs=1e-6)

    # Zero-hit scenarios must observe 0% prefix-cache hit rate even with APC enabled.
    zero_report = next(
        s for s in report.scenarios if s.scenario_id == "long_generation_zero_hit"
    )
    for st in zero_report.steps:
        assert st.prefix_cache_hit_rate == 0.0
        assert st.warmup_requests == 1

    # Shared-prefix scenarios observe positive cache hit rate via cached_tokens.
    shared_report = next(
        s for s in report.scenarios if s.scenario_id == "long_context_prefix_reuse"
    )
    assert any((st.prefix_cache_hit_rate or 0.0) > 0.0 for st in shared_report.steps)

    assert (out_dir / "report.json").exists()
    assert (out_dir / "summary.md").exists()
    md = render_suite_markdown(report)
    assert "TTFT P50/P90/P99 (ms)" in md
    assert "vs C_ref Out" in md


def test_max_model_len_marks_oversized_scenarios_skipped_and_cli_dry_run() -> None:
    suite = build_preset_suite("standard", max_model_len=65536)
    plan = plan_suite(suite)
    by_id = {s["scenario_id"]: s for s in plan["scenarios"]}
    assert all(st["would_skip"] for st in by_id["long_context_prefix_reuse"]["steps"])
    assert not any(st["would_skip"] for st in by_id["long_generation_zero_hit"]["steps"])

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["serve-bench", "--model", "demo-model", "--suite", "standard", "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["suite_id"] == "standard_v2"
    assert payload["total_steps"] == 19

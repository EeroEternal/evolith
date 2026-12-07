"""Serving benchmark contracts, workload primitives, and SLA scoring.

Provides a vendor- and dataset-agnostic evaluation model covering:
- Single-turn and stateful multi-turn agent trajectories
- Ultra-long context (up to 256K+ tokens) and high concurrency sweeps
- Explicit prefix-cache modeling (controlled shared prefix ratio, cross-step
  isolation, warmup, and zero-hit first-block nonce injection while keeping
  server-side APC enabled)
- Long-output (decode-heavy) generation workloads
- P50 / P90 / P99 latency percentiles, SLA gate checks, reference-concurrency
  scaling ratios, and weighted multi-scenario aggregation
"""

from __future__ import annotations

import hashlib
import math
from enum import Enum
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator


class InteractionMode(str, Enum):
    SINGLE_TURN = "single_turn"
    MULTI_TURN = "multi_turn"


class PrefixCacheMode(str, Enum):
    SHARED_PREFIX = "shared_prefix"
    ZERO_HIT = "zero_hit"
    NATURAL = "natural"


class StepIsolationMode(str, Enum):
    STEP_ISOLATED = "step_isolated"
    SHARED = "shared"


class PrefixCacheConfig(BaseModel):
    """Controls how prompts interact with server-side Automatic Prefix Caching (APC)."""

    mode: PrefixCacheMode = PrefixCacheMode.SHARED_PREFIX
    shared_prefix_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    prefix_pool_size: int = Field(default=4, ge=1)
    isolation: StepIsolationMode = StepIsolationMode.STEP_ISOLATED
    warmup_requests: int = Field(default=4, ge=0)

    @model_validator(mode="after")
    def _validate_ratio_for_mode(self) -> PrefixCacheConfig:
        if self.mode == PrefixCacheMode.ZERO_HIT and self.shared_prefix_ratio > 0.0:
            raise ValueError(
                "shared_prefix_ratio must be 0.0 when PrefixCacheConfig.mode is 'zero_hit'"
            )
        if self.mode == PrefixCacheMode.SHARED_PREFIX and self.shared_prefix_ratio <= 0.0:
            raise ValueError(
                "shared_prefix_ratio must be > 0.0 when PrefixCacheConfig.mode is 'shared_prefix'"
            )
        return self


class LengthProfile(BaseModel):
    """Input/output sequence length and multi-turn trajectory envelope."""

    mean_input_tokens: int = Field(ge=1)
    max_input_tokens: int = Field(ge=1)
    mean_output_tokens: int = Field(ge=1)
    max_output_tokens: int = Field(ge=1)
    min_turns: int = Field(default=1, ge=1)
    max_turns: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> LengthProfile:
        if self.max_input_tokens < self.mean_input_tokens:
            raise ValueError("max_input_tokens must be >= mean_input_tokens")
        if self.max_output_tokens < self.mean_output_tokens:
            raise ValueError("max_output_tokens must be >= mean_output_tokens")
        if self.max_turns < self.min_turns:
            raise ValueError("max_turns must be >= min_turns")
        return self


class ConcurrencyStep(BaseModel):
    """One concurrency tier in a scenario sweep."""

    concurrency: int = Field(ge=1)
    num_requests: int = Field(ge=1)


class SlaGate(BaseModel):
    """P90/P99 latency and reliability thresholds for admission."""

    ttft_p90_ms: float | None = Field(default=None, gt=0.0)
    tpot_p90_ms: float | None = Field(default=None, gt=0.0)
    ttft_p99_ms: float | None = Field(default=None, gt=0.0)
    tpot_p99_ms: float | None = Field(default=None, gt=0.0)
    itl_p99_ms: float | None = Field(default=None, gt=0.0)
    min_completion_rate: float = Field(default=0.99, gt=0.0, le=1.0)


class WorkloadSource(BaseModel):
    """Decoupled workload source: deterministic synthetic generator or generic JSONL."""

    kind: Literal["synthetic", "jsonl"] = "synthetic"
    dataset_path: str | None = None
    seed: int = Field(default=2026, ge=0)

    @model_validator(mode="after")
    def _validate_source(self) -> WorkloadSource:
        if self.kind == "jsonl" and not self.dataset_path:
            raise ValueError("dataset_path is required when WorkloadSource.kind == 'jsonl'")
        return self


class ServingScenario(BaseModel):
    """A single orthogonal serving evaluation scenario."""

    scenario_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    interaction_mode: InteractionMode
    lengths: LengthProfile
    prefix_cache: PrefixCacheConfig
    steps: list[ConcurrencyStep] = Field(min_length=1)
    reference_concurrency: int = Field(ge=1)
    sla: SlaGate
    weight: float = Field(default=1.0, gt=0.0)
    source: WorkloadSource = Field(default_factory=WorkloadSource)

    @model_validator(mode="after")
    def _validate_scenario(self) -> ServingScenario:
        if self.interaction_mode == InteractionMode.SINGLE_TURN and self.lengths.max_turns > 1:
            raise ValueError("single_turn scenario cannot specify max_turns > 1")
        if self.interaction_mode == InteractionMode.MULTI_TURN and self.lengths.max_turns < 2:
            raise ValueError("multi_turn scenario must specify max_turns >= 2")
        concs = [s.concurrency for s in self.steps]
        if len(concs) != len(set(concs)):
            raise ValueError(f"scenario {self.scenario_id!r} has duplicate concurrency levels")
        if self.reference_concurrency not in concs:
            raise ValueError(
                f"scenario {self.scenario_id!r} reference_concurrency={self.reference_concurrency} "
                f"must be one of its steps {concs}"
            )
        return self


class ServingBenchSuite(BaseModel):
    """A weighted collection of orthogonal serving scenarios."""

    suite_id: str = Field(min_length=1)
    description: str = ""
    max_model_len: int = Field(default=262144, ge=1024)
    scenarios: list[ServingScenario] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_scenarios(self) -> ServingBenchSuite:
        ids = [s.scenario_id for s in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("ServingBenchSuite contains duplicate scenario_id values")
        return self

    def normalized_weights(self) -> dict[str, float]:
        total = sum(s.weight for s in self.scenarios)
        return {s.scenario_id: s.weight / total for s in self.scenarios}


class RequestSample(BaseModel):
    """Per-request (or per-turn) timing and token measurement."""

    request_id: str
    session_id: str
    turn_index: int = Field(default=0, ge=0)
    ok: bool = True
    error: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    ttft_ms: float = Field(default=0.0, ge=0.0)
    tpot_ms: float = Field(default=0.0, ge=0.0)
    e2el_ms: float = Field(default=0.0, ge=0.0)
    itl_ms: list[float] = Field(default_factory=list)
    cached_tokens: int | None = Field(default=None, ge=0)


class StepMetrics(BaseModel):
    """Aggregated latency, throughput, cache, and SLA metrics for one concurrency tier."""

    scenario_id: str
    concurrency: int
    num_requests_planned: int
    num_requests_completed: int
    num_requests_failed: int
    warmup_requests: int = 0
    elapsed_sec: float = Field(ge=0.0)
    skipped: bool = False
    skip_reason: str | None = None

    completion_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    request_throughput_rps: float = Field(default=0.0, ge=0.0)
    output_throughput_tok_s: float = Field(default=0.0, ge=0.0)
    total_throughput_tok_s: float = Field(default=0.0, ge=0.0)
    mean_input_tokens: float = Field(default=0.0, ge=0.0)
    mean_output_tokens: float = Field(default=0.0, ge=0.0)
    prefix_cache_hit_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    ttft_p50_ms: float = 0.0
    ttft_p90_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    tpot_p50_ms: float = 0.0
    tpot_p90_ms: float = 0.0
    tpot_p99_ms: float = 0.0
    itl_p50_ms: float = 0.0
    itl_p90_ms: float = 0.0
    itl_p99_ms: float = 0.0
    e2el_p50_ms: float = 0.0
    e2el_p90_ms: float = 0.0
    e2el_p99_ms: float = 0.0

    sla_passed: bool = False
    sla_violations: list[str] = Field(default_factory=list)


class ReferenceScalingRow(BaseModel):
    """Comparison of a concurrency tier against the scenario's reference tier (C_ref)."""

    concurrency: int
    output_throughput_ratio: float | None = None
    ttft_p90_ratio: float | None = None
    tpot_p90_ratio: float | None = None
    sla_passed: bool = False


class ScenarioReport(BaseModel):
    """Per-scenario summary across its concurrency ladder."""

    scenario_id: str
    title: str
    interaction_mode: InteractionMode
    prefix_cache_mode: PrefixCacheMode
    weight: float
    normalized_weight: float
    reference_concurrency: int
    steps: list[StepMetrics]
    scaling_vs_ref: list[ReferenceScalingRow]
    max_sla_concurrency: int
    max_sla_output_tok_s: float
    sla_pass_rate: float
    reference_passed: bool


class SuiteReport(BaseModel):
    """Top-level multi-scenario weighted evaluation report."""

    suite_id: str
    model: str
    base_url: str
    max_model_len: int
    scenarios: list[ScenarioReport]
    weighted_sla_pass_rate: float
    weighted_max_sla_output_tok_s: float
    all_reference_tiers_passed: bool
    overall_sla_passed: bool


def step_isolation_salt(
    suite_id: str,
    scenario_id: str,
    concurrency: int,
    seed: int,
) -> str:
    """Deterministic cross-step prefix salt so KV blocks never leak across concurrency tiers."""
    digest = hashlib.sha256(
        f"step_isolated:{suite_id}:{scenario_id}:c={concurrency}:seed={seed}".encode("utf-8")
    ).hexdigest()[:16]
    return f"[EVOLITH_STEP_SALT:{digest}]"


def zero_hit_nonce(
    suite_id: str,
    scenario_id: str,
    concurrency: int,
    request_index: int,
    turn_index: int,
    seed: int,
) -> str:
    """Unique first-block nonce that guarantees 0% prefix-cache hit with APC enabled."""
    digest = hashlib.sha256(
        f"zero_hit:{suite_id}:{scenario_id}:c={concurrency}:req={request_index}:turn={turn_index}:seed={seed}".encode(
            "utf-8"
        )
    ).hexdigest()[:20]
    return f"[EVOLITH_ZERO_HIT_NONCE:{digest}]"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def evaluate_sla(metrics: StepMetrics, sla: SlaGate) -> tuple[bool, list[str]]:
    """Evaluate a step's metrics against its SLA gate."""
    if metrics.skipped:
        return False, [f"skipped: {metrics.skip_reason or 'exceeds server capacity'}"]

    violations: list[str] = []
    if metrics.completion_rate < sla.min_completion_rate:
        violations.append(
            f"completion_rate={metrics.completion_rate:.4f} < {sla.min_completion_rate:.4f}"
        )
    if sla.ttft_p90_ms is not None and metrics.ttft_p90_ms > sla.ttft_p90_ms:
        violations.append(
            f"ttft_p90_ms={metrics.ttft_p90_ms:.2f} > {sla.ttft_p90_ms:.2f}"
        )
    if sla.tpot_p90_ms is not None and metrics.tpot_p90_ms > sla.tpot_p90_ms:
        violations.append(
            f"tpot_p90_ms={metrics.tpot_p90_ms:.2f} > {sla.tpot_p90_ms:.2f}"
        )
    if sla.ttft_p99_ms is not None and metrics.ttft_p99_ms > sla.ttft_p99_ms:
        violations.append(
            f"ttft_p99_ms={metrics.ttft_p99_ms:.2f} > {sla.ttft_p99_ms:.2f}"
        )
    if sla.tpot_p99_ms is not None and metrics.tpot_p99_ms > sla.tpot_p99_ms:
        violations.append(
            f"tpot_p99_ms={metrics.tpot_p99_ms:.2f} > {sla.tpot_p99_ms:.2f}"
        )
    if sla.itl_p99_ms is not None and metrics.itl_p99_ms > sla.itl_p99_ms:
        violations.append(
            f"itl_p99_ms={metrics.itl_p99_ms:.2f} > {sla.itl_p99_ms:.2f}"
        )
    return len(violations) == 0, violations


def aggregate_step_metrics(
    *,
    scenario: ServingScenario,
    step: ConcurrencyStep,
    samples: list[RequestSample],
    elapsed_sec: float,
    warmup_requests: int = 0,
) -> StepMetrics:
    """Compute P50/P90/P99 latency, throughput, cache hit rate, and SLA verdict."""
    ok_samples = [s for s in samples if s.ok]
    failed_count = len(samples) - len(ok_samples)
    planned = max(step.num_requests, len(samples))
    completion_rate = len(ok_samples) / planned if planned > 0 else 0.0

    total_in = sum(s.input_tokens for s in ok_samples)
    total_out = sum(s.output_tokens for s in ok_samples)
    safe_elapsed = max(elapsed_sec, 1e-9)

    ttfts = [s.ttft_ms for s in ok_samples]
    tpots = [s.tpot_ms for s in ok_samples if s.output_tokens > 0]
    e2els = [s.e2el_ms for s in ok_samples]
    itls = [lat for s in ok_samples for lat in s.itl_ms]

    cached_samples = [s for s in ok_samples if s.cached_tokens is not None and s.input_tokens > 0]
    if cached_samples:
        cached_sum = sum(s.cached_tokens or 0 for s in cached_samples)
        prompt_sum = sum(s.input_tokens for s in cached_samples)
        hit_rate: float | None = min(1.0, cached_sum / prompt_sum) if prompt_sum > 0 else 0.0
    else:
        hit_rate = None

    metrics = StepMetrics(
        scenario_id=scenario.scenario_id,
        concurrency=step.concurrency,
        num_requests_planned=planned,
        num_requests_completed=len(ok_samples),
        num_requests_failed=failed_count,
        warmup_requests=warmup_requests,
        elapsed_sec=round(elapsed_sec, 4),
        completion_rate=round(completion_rate, 6),
        request_throughput_rps=round(len(ok_samples) / safe_elapsed, 4),
        output_throughput_tok_s=round(total_out / safe_elapsed, 4),
        total_throughput_tok_s=round((total_in + total_out) / safe_elapsed, 4),
        mean_input_tokens=round(total_in / len(ok_samples), 2) if ok_samples else 0.0,
        mean_output_tokens=round(total_out / len(ok_samples), 2) if ok_samples else 0.0,
        prefix_cache_hit_rate=round(hit_rate, 4) if hit_rate is not None else None,
        ttft_p50_ms=round(_percentile(ttfts, 50), 2),
        ttft_p90_ms=round(_percentile(ttfts, 90), 2),
        ttft_p99_ms=round(_percentile(ttfts, 99), 2),
        tpot_p50_ms=round(_percentile(tpots, 50), 2),
        tpot_p90_ms=round(_percentile(tpots, 90), 2),
        tpot_p99_ms=round(_percentile(tpots, 99), 2),
        itl_p50_ms=round(_percentile(itls, 50), 2),
        itl_p90_ms=round(_percentile(itls, 90), 2),
        itl_p99_ms=round(_percentile(itls, 99), 2),
        e2el_p50_ms=round(_percentile(e2els, 50), 2),
        e2el_p90_ms=round(_percentile(e2els, 90), 2),
        e2el_p99_ms=round(_percentile(e2els, 99), 2),
    )
    passed, violations = evaluate_sla(metrics, scenario.sla)
    return metrics.model_copy(update={"sla_passed": passed, "sla_violations": violations})


def build_scenario_report(
    scenario: ServingScenario,
    steps: list[StepMetrics],
    normalized_weight: float,
) -> ScenarioReport:
    """Summarize one scenario's concurrency sweep relative to its C_ref baseline."""
    ordered = sorted(steps, key=lambda s: s.concurrency)
    ref_step = next((s for s in ordered if s.concurrency == scenario.reference_concurrency), None)

    scaling_rows: list[ReferenceScalingRow] = []
    for st in ordered:
        out_ratio: float | None = None
        ttft_ratio: float | None = None
        tpot_ratio: float | None = None
        if ref_step is not None and not ref_step.skipped and not st.skipped:
            if ref_step.output_throughput_tok_s > 0.0:
                out_ratio = round(st.output_throughput_tok_s / ref_step.output_throughput_tok_s, 4)
            if ref_step.ttft_p90_ms > 0.0:
                ttft_ratio = round(st.ttft_p90_ms / ref_step.ttft_p90_ms, 4)
            if ref_step.tpot_p90_ms > 0.0:
                tpot_ratio = round(st.tpot_p90_ms / ref_step.tpot_p90_ms, 4)
        scaling_rows.append(
            ReferenceScalingRow(
                concurrency=st.concurrency,
                output_throughput_ratio=out_ratio,
                ttft_p90_ratio=ttft_ratio,
                tpot_p90_ratio=tpot_ratio,
                sla_passed=st.sla_passed,
            )
        )

    passed_steps = [s for s in ordered if s.sla_passed]
    max_sla_conc = max((s.concurrency for s in passed_steps), default=0)
    max_sla_out = max((s.output_throughput_tok_s for s in passed_steps), default=0.0)
    sla_pass_rate = len(passed_steps) / len(ordered) if ordered else 0.0
    ref_passed = bool(ref_step and ref_step.sla_passed)

    return ScenarioReport(
        scenario_id=scenario.scenario_id,
        title=scenario.title,
        interaction_mode=scenario.interaction_mode,
        prefix_cache_mode=scenario.prefix_cache.mode,
        weight=scenario.weight,
        normalized_weight=round(normalized_weight, 6),
        reference_concurrency=scenario.reference_concurrency,
        steps=ordered,
        scaling_vs_ref=scaling_rows,
        max_sla_concurrency=max_sla_conc,
        max_sla_output_tok_s=round(max_sla_out, 4),
        sla_pass_rate=round(sla_pass_rate, 6),
        reference_passed=ref_passed,
    )


def build_suite_report(
    suite: ServingBenchSuite,
    scenario_steps: dict[str, list[StepMetrics]],
    *,
    model: str,
    base_url: str,
) -> SuiteReport:
    """Aggregate all scenarios into a weighted suite report."""
    weights = suite.normalized_weights()
    reports: list[ScenarioReport] = []
    for sc in suite.scenarios:
        steps = scenario_steps.get(sc.scenario_id, [])
        reports.append(build_scenario_report(sc, steps, weights[sc.scenario_id]))

    weighted_pass = sum(r.normalized_weight * r.sla_pass_rate for r in reports)
    weighted_max_out = sum(r.normalized_weight * r.max_sla_output_tok_s for r in reports)
    all_ref_passed = all(r.reference_passed for r in reports)
    overall_passed = all(math.isclose(r.sla_pass_rate, 1.0) for r in reports)

    return SuiteReport(
        suite_id=suite.suite_id,
        model=model,
        base_url=base_url,
        max_model_len=suite.max_model_len,
        scenarios=reports,
        weighted_sla_pass_rate=round(weighted_pass, 6),
        weighted_max_sla_output_tok_s=round(weighted_max_out, 4),
        all_reference_tiers_passed=all_ref_passed,
        overall_sla_passed=overall_passed,
    )


def render_suite_markdown(report: SuiteReport) -> str:
    """Render a concise Markdown summary covering SLA gates, P50/P90/P99, and C_ref scaling."""
    lines = [
        f"# Serving Benchmark Report (`{report.suite_id}`)",
        "",
        f"- **Model**: `{report.model}`",
        f"- **Base URL**: `{report.base_url}`",
        f"- **Max Model Len**: `{report.max_model_len}`",
        f"- **Weighted SLA Pass Rate**: `{report.weighted_sla_pass_rate:.1%}`",
        f"- **Weighted Max-SLA Output Throughput**: `{report.weighted_max_sla_output_tok_s:.2f} tok/s`",
        f"- **All Reference Tiers (`C_ref`) Passed**: `{report.all_reference_tiers_passed}`",
        "",
        "## Scenario Summary",
        "",
        "| Scenario | Mode | Prefix Cache | Weight | C_ref | Max SLA C | Max SLA Output tok/s | SLA Pass Rate |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for sc in report.scenarios:
        lines.append(
            f"| `{sc.scenario_id}` | `{sc.interaction_mode.value}` | `{sc.prefix_cache_mode.value}` "
            f"| {sc.normalized_weight:.0%} | {sc.reference_concurrency} | {sc.max_sla_concurrency} "
            f"| {sc.max_sla_output_tok_s:.2f} | {sc.sla_pass_rate:.1%} |"
        )

    for sc in report.scenarios:
        lines.extend(
            [
                "",
                f"## {sc.title} (`{sc.scenario_id}`)",
                "",
                "| C | Req (ok/plan) | Output tok/s | TTFT P50/P90/P99 (ms) | TPOT P50/P90/P99 (ms) | Cache Hit | vs C_ref Out | SLA |",
                "|---:|---:|---:|---|---|---:|---:|---|",
            ]
        )
        scaling_by_c = {row.concurrency: row for row in sc.scaling_vs_ref}
        for st in sc.steps:
            if st.skipped:
                lines.append(
                    f"| {st.concurrency} | 0/{st.num_requests_planned} | — | — | — | — | — | SKIP ({st.skip_reason}) |"
                )
                continue
            cache_str = f"{st.prefix_cache_hit_rate:.1%}" if st.prefix_cache_hit_rate is not None else "n/a"
            scale = scaling_by_c.get(st.concurrency)
            scale_str = (
                f"{scale.output_throughput_ratio:.2f}x"
                if scale is not None and scale.output_throughput_ratio is not None
                else "—"
            )
            sla_str = "PASS" if st.sla_passed else f"FAIL ({'; '.join(st.sla_violations)})"
            lines.append(
                f"| {st.concurrency} | {st.num_requests_completed}/{st.num_requests_planned} "
                f"| {st.output_throughput_tok_s:.2f} "
                f"| {st.ttft_p50_ms:.1f} / {st.ttft_p90_ms:.1f} / {st.ttft_p99_ms:.1f} "
                f"| {st.tpot_p50_ms:.2f} / {st.tpot_p90_ms:.2f} / {st.tpot_p99_ms:.2f} "
                f"| {cache_str} | {scale_str} | {sla_str} |"
            )

    return "\n".join(lines) + "\n"


def build_preset_suite(
    preset: Literal["standard", "quick", "matrix"] = "standard",
    *,
    max_model_len: int = 262144,
    dataset_path: str | None = None,
) -> ServingBenchSuite:
    """Return a generic, dataset-agnostic serving evaluation suite.

    - `standard`: 4-quadrant production workload suite covering multi-turn agents,
      ultra-long shared-prefix reuse, decode-heavy long generation (zero-hit),
      and cold high-pressure prefill stability (zero-hit), sweeping up to C=120.
    - `quick`: scaled-down 4-quadrant smoke suite for rapid dev/CI validation.
    - `matrix`: classic single-turn zero-hit Context x Concurrency sweep up to 256K.
    """
    source = (
        WorkloadSource(kind="jsonl", dataset_path=dataset_path)
        if dataset_path
        else WorkloadSource(kind="synthetic")
    )

    if preset == "standard":
        return ServingBenchSuite(
            suite_id="standard_v2",
            description=(
                "Four-quadrant serving benchmark covering multi-turn agents, ultra-long "
                "shared-prefix reuse, decode-heavy long generation, and cold prefill stability."
            ),
            max_model_len=max_model_len,
            scenarios=[
                ServingScenario(
                    scenario_id="agent_multiturn",
                    title="Agent Multi-Turn Trajectory (Long Context, 70% Prefix Reuse)",
                    interaction_mode=InteractionMode.MULTI_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=62500,
                        max_input_tokens=245760,
                        mean_output_tokens=1024,
                        max_output_tokens=1536,
                        min_turns=4,
                        max_turns=8,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.SHARED_PREFIX,
                        shared_prefix_ratio=0.70,
                        prefix_pool_size=8,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=4,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=20, num_requests=80),
                        ConcurrencyStep(concurrency=40, num_requests=160),
                        ConcurrencyStep(concurrency=60, num_requests=240),
                        ConcurrencyStep(concurrency=80, num_requests=320),
                        ConcurrencyStep(concurrency=120, num_requests=320),
                    ],
                    reference_concurrency=20,
                    sla=SlaGate(ttft_p90_ms=15000.0, tpot_p90_ms=75.0),
                    weight=0.30,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="long_context_prefix_reuse",
                    title="Ultra-Long Context Prefix Reuse (90% Shared Prefix)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=124400,
                        max_input_tokens=245760,
                        mean_output_tokens=2048,
                        max_output_tokens=2560,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.SHARED_PREFIX,
                        shared_prefix_ratio=0.90,
                        prefix_pool_size=4,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=4,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=20, num_requests=60),
                        ConcurrencyStep(concurrency=40, num_requests=80),
                        ConcurrencyStep(concurrency=60, num_requests=120),
                        ConcurrencyStep(concurrency=80, num_requests=160),
                        ConcurrencyStep(concurrency=120, num_requests=160),
                    ],
                    reference_concurrency=20,
                    sla=SlaGate(ttft_p90_ms=15000.0, tpot_p90_ms=75.0),
                    weight=0.30,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="long_generation_zero_hit",
                    title="Long-Output Generation (Decode-Heavy, Zero-Hit Nonce)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=1024,
                        max_input_tokens=2048,
                        mean_output_tokens=8192,
                        max_output_tokens=8192,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.ZERO_HIT,
                        shared_prefix_ratio=0.0,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=2,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=20, num_requests=60),
                        ConcurrencyStep(concurrency=40, num_requests=80),
                        ConcurrencyStep(concurrency=60, num_requests=120),
                        ConcurrencyStep(concurrency=80, num_requests=120),
                        ConcurrencyStep(concurrency=120, num_requests=120),
                    ],
                    reference_concurrency=20,
                    sla=SlaGate(ttft_p90_ms=10000.0, tpot_p90_ms=75.0),
                    weight=0.25,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="high_pressure_cold_prefill",
                    title="High-Pressure Cold Prefill Stability (32K-Class, Zero-Hit Nonce)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=38000,
                        max_input_tokens=40960,
                        mean_output_tokens=1024,
                        max_output_tokens=1024,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.ZERO_HIT,
                        shared_prefix_ratio=0.0,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=2,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=20, num_requests=60),
                        ConcurrencyStep(concurrency=40, num_requests=80),
                        ConcurrencyStep(concurrency=80, num_requests=160),
                        ConcurrencyStep(concurrency=120, num_requests=160),
                    ],
                    reference_concurrency=20,
                    sla=SlaGate(ttft_p90_ms=20000.0, tpot_p90_ms=75.0),
                    weight=0.15,
                    source=source,
                ),
            ],
        )

    if preset == "quick":
        return ServingBenchSuite(
            suite_id="quick_v2",
            description="Scaled-down 4-quadrant serving benchmark for fast functional verification.",
            max_model_len=max_model_len,
            scenarios=[
                ServingScenario(
                    scenario_id="agent_multiturn",
                    title="Agent Multi-Turn (Quick)",
                    interaction_mode=InteractionMode.MULTI_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=2048,
                        max_input_tokens=4096,
                        mean_output_tokens=128,
                        max_output_tokens=256,
                        min_turns=3,
                        max_turns=4,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.SHARED_PREFIX,
                        shared_prefix_ratio=0.70,
                        prefix_pool_size=2,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=2,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=2, num_requests=6),
                        ConcurrencyStep(concurrency=4, num_requests=8),
                    ],
                    reference_concurrency=2,
                    sla=SlaGate(ttft_p90_ms=15000.0, tpot_p90_ms=75.0),
                    weight=0.30,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="long_context_prefix_reuse",
                    title="Shared Prefix Reuse (Quick)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=4096,
                        max_input_tokens=8192,
                        mean_output_tokens=128,
                        max_output_tokens=256,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.SHARED_PREFIX,
                        shared_prefix_ratio=0.90,
                        prefix_pool_size=2,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=2,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=2, num_requests=4),
                        ConcurrencyStep(concurrency=4, num_requests=8),
                    ],
                    reference_concurrency=2,
                    sla=SlaGate(ttft_p90_ms=15000.0, tpot_p90_ms=75.0),
                    weight=0.30,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="long_generation_zero_hit",
                    title="Long Generation Zero-Hit (Quick)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=256,
                        max_input_tokens=512,
                        mean_output_tokens=512,
                        max_output_tokens=512,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.ZERO_HIT,
                        shared_prefix_ratio=0.0,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=1,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=2, num_requests=4),
                        ConcurrencyStep(concurrency=4, num_requests=8),
                    ],
                    reference_concurrency=2,
                    sla=SlaGate(ttft_p90_ms=10000.0, tpot_p90_ms=75.0),
                    weight=0.25,
                    source=source,
                ),
                ServingScenario(
                    scenario_id="high_pressure_cold_prefill",
                    title="Cold Prefill Stability (Quick)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=4096,
                        max_input_tokens=4096,
                        mean_output_tokens=128,
                        max_output_tokens=128,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.ZERO_HIT,
                        shared_prefix_ratio=0.0,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=1,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=2, num_requests=4),
                        ConcurrencyStep(concurrency=4, num_requests=8),
                    ],
                    reference_concurrency=2,
                    sla=SlaGate(ttft_p90_ms=20000.0, tpot_p90_ms=75.0),
                    weight=0.15,
                    source=source,
                ),
            ],
        )

    if preset == "matrix":
        matrix_rows = [
            (1024, [1, 4, 16, 32, 64, 128]),
            (4096, [1, 4, 16, 32, 64, 128]),
            (8192, [1, 4, 8, 16, 32, 64]),
            (16384, [1, 4, 8, 16, 32, 64]),
            (32768, [1, 4, 8, 16, 32, 64]),
            (65536, [1, 2, 4, 8, 16, 32]),
            (131072, [1, 2, 4, 8, 16]),
            (245760, [1, 2, 4, 8]),
        ]
        scenarios: list[ServingScenario] = []
        for ctx_len, concs in matrix_rows:
            scenarios.append(
                ServingScenario(
                    scenario_id=f"matrix_ctx_{ctx_len}",
                    title=f"Context Matrix {ctx_len} -> 512 (Zero-Hit)",
                    interaction_mode=InteractionMode.SINGLE_TURN,
                    lengths=LengthProfile(
                        mean_input_tokens=ctx_len,
                        max_input_tokens=ctx_len,
                        mean_output_tokens=512,
                        max_output_tokens=512,
                    ),
                    prefix_cache=PrefixCacheConfig(
                        mode=PrefixCacheMode.ZERO_HIT,
                        shared_prefix_ratio=0.0,
                        isolation=StepIsolationMode.STEP_ISOLATED,
                        warmup_requests=1,
                    ),
                    steps=[
                        ConcurrencyStep(concurrency=c, num_requests=max(c * 2, 8))
                        for c in concs
                    ],
                    reference_concurrency=concs[0],
                    sla=SlaGate(ttft_p90_ms=20000.0, tpot_p90_ms=75.0),
                    weight=1.0,
                    source=source,
                )
            )
        return ServingBenchSuite(
            suite_id="matrix_v2",
            description="Single-turn zero-hit Context x Concurrency matrix up to 245K tokens.",
            max_model_len=max_model_len,
            scenarios=scenarios,
        )

    raise ValueError(f"Unknown serving benchmark preset: {preset!r}")

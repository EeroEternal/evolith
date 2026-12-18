"""Async OpenAI-compatible serving benchmark runner.

Executes single-turn and stateful multi-turn agent workloads against any
OpenAI-compatible `/v1/chat/completions` endpoint (vLLM, xengine, SGLang, etc.)
with explicit prefix-cache modeling (`shared_prefix`, `step_isolated`,
`warmup_requests`, `zero_hit` first-block nonce), generic JSONL dataset
support, and P50/P90/P99 SLA reporting.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from evolith.core.serving_bench import (
    InteractionMode,
    PrefixCacheMode,
    RequestSample,
    ServingBenchSuite,
    ServingScenario,
    StepIsolationMode,
    StepMetrics,
    SuiteReport,
    aggregate_step_metrics,
    build_suite_report,
    render_suite_markdown,
    step_isolation_salt,
    zero_hit_nonce,
)

# Structured natural/code prose atoms avoid maximum-entropy random tokens that
# collapse speculative decoding acceptance rates during long-generation tests.
_PROSE_SEGMENTS: tuple[str, ...] = (
    "module runtime scheduler allocates paged kv blocks for active sequences and tracks reference counts across shared prefix trees ",
    "function inspect_context_window validates token budgets before dispatching prefill chunks to worker streams ",
    "telemetry observer records time to first token and inter token latency percentiles under concurrent load ",
    "agent tool invocation returns structured json summary containing file paths symbol indices and verification status ",
)


@dataclass(frozen=True)
class TurnSpec:
    user_text: str
    target_output_tokens: int
    estimated_input_tokens: int


@dataclass(frozen=True)
class SessionSpec:
    session_id: str
    system_prompt: str | None
    turns: list[TurnSpec] = field(default_factory=list)


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.split()))


def _build_token_text(
    target_tokens: int,
    *,
    header: str = "",
    rng: random.Random,
) -> str:
    """Synthesize deterministic structured text of approximately `target_tokens` words."""
    if target_tokens <= 0:
        return header.strip()
    parts: list[str] = []
    remaining = target_tokens
    if header:
        parts.append(header.strip())
        remaining = max(0, remaining - _approx_token_count(header))
    if remaining <= 0:
        return " ".join(parts)

    seg_idx = rng.randrange(len(_PROSE_SEGMENTS))
    seg = _PROSE_SEGMENTS[seg_idx]
    seg_words = seg.split()
    seg_len = len(seg_words)
    full_repeats, tail = divmod(remaining, seg_len)
    if full_repeats > 0:
        parts.append((seg * full_repeats).strip())
    if tail > 0:
        parts.append(" ".join(seg_words[:tail]))
    return " ".join(parts)


def _sample_bounded_int(
    rng: random.Random,
    mean_val: int,
    max_val: int,
    *,
    min_floor: int = 1,
) -> int:
    if max_val <= mean_val:
        return max(min_floor, mean_val)
    spread = max(1, min(mean_val - min_floor, max_val - mean_val))
    low = max(min_floor, mean_val - spread // 2)
    high = min(max_val, mean_val + spread // 2)
    return rng.randint(low, high)


def load_jsonl_sessions(
    dataset_path: Path,
    scenario: ServingScenario,
) -> list[SessionSpec]:
    """Load generic JSONL records (`messages`, `turns`, or `prompt`) into sessions."""
    sessions: list[SessionSpec] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            system_prompt: str | None = None
            user_turns: list[str] = []

            if isinstance(row.get("messages"), list):
                for msg in row["messages"]:
                    role = str(msg.get("role", ""))
                    content = str(msg.get("content", ""))
                    if role == "system" and system_prompt is None:
                        system_prompt = content
                    elif role == "user":
                        user_turns.append(content)
            elif isinstance(row.get("turns"), list):
                user_turns = [str(t) for t in row["turns"] if str(t)]
                if row.get("system"):
                    system_prompt = str(row["system"])
            elif isinstance(row.get("prompt"), str):
                user_turns = [row["prompt"]]
                if row.get("system"):
                    system_prompt = str(row["system"])
            else:
                raise ValueError(
                    f"Unsupported JSONL record at line {idx + 1} in {dataset_path}: "
                    "expected 'messages', 'turns', or 'prompt'"
                )

            if not user_turns:
                continue
            if scenario.interaction_mode == InteractionMode.SINGLE_TURN:
                user_turns = user_turns[:1]

            target_out = int(row.get("max_tokens", scenario.lengths.mean_output_tokens))
            turns = [
                TurnSpec(
                    user_text=u,
                    target_output_tokens=max(1, target_out),
                    estimated_input_tokens=_approx_token_count(u),
                )
                for u in user_turns
            ]
            sessions.append(
                SessionSpec(
                    session_id=str(row.get("id", f"{scenario.scenario_id}_ds_{idx}")),
                    system_prompt=system_prompt,
                    turns=turns,
                )
            )

    if not sessions:
        raise ValueError(f"No usable sessions found in dataset: {dataset_path}")
    return sessions


def _apply_cache_envelope(
    sessions: list[SessionSpec],
    *,
    suite_id: str,
    scenario: ServingScenario,
    concurrency: int,
    seed: int,
) -> list[SessionSpec]:
    """Apply `step_isolated` salt and `zero_hit` nonce to external dataset sessions."""
    salt = (
        step_isolation_salt(suite_id, scenario.scenario_id, concurrency, seed)
        if scenario.prefix_cache.isolation == StepIsolationMode.STEP_ISOLATED
        else ""
    )
    wrapped: list[SessionSpec] = []
    for req_idx, sess in enumerate(sessions):
        prefix_tags: list[str] = []
        if salt:
            prefix_tags.append(salt)
        if scenario.prefix_cache.mode == PrefixCacheMode.ZERO_HIT:
            prefix_tags.append(
                zero_hit_nonce(suite_id, scenario.scenario_id, concurrency, req_idx, 0, seed)
            )
        tag_str = " ".join(prefix_tags)
        if not tag_str:
            wrapped.append(sess)
            continue

        if sess.system_prompt is not None:
            new_sys: str | None = f"{tag_str} {sess.system_prompt}"
            new_turns = list(sess.turns)
        else:
            new_sys = None
            first = sess.turns[0]
            new_first = TurnSpec(
                user_text=f"{tag_str} {first.user_text}",
                target_output_tokens=first.target_output_tokens,
                estimated_input_tokens=first.estimated_input_tokens + _approx_token_count(tag_str),
            )
            new_turns = [new_first, *sess.turns[1:]]
        wrapped.append(
            SessionSpec(
                session_id=f"{sess.session_id}_c{concurrency}_{req_idx}",
                system_prompt=new_sys,
                turns=new_turns,
            )
        )
    return wrapped


def build_step_sessions(
    *,
    suite_id: str,
    scenario: ServingScenario,
    concurrency: int,
    num_requests: int,
    is_warmup: bool = False,
) -> list[SessionSpec]:
    """Construct the exact session/turn workload for one concurrency tier (or its warmup)."""
    base_seed = scenario.source.seed + (100_003 if is_warmup else 0)
    rng = random.Random(base_seed + concurrency * 997)

    if scenario.source.kind == "jsonl" and scenario.source.dataset_path:
        raw = load_jsonl_sessions(Path(scenario.source.dataset_path), scenario)
        selected: list[SessionSpec] = []
        total_turns = 0
        cursor = 0
        while total_turns < num_requests:
            cand = raw[cursor % len(raw)]
            cursor += 1
            remaining = num_requests - total_turns
            if len(cand.turns) > remaining:
                cand = SessionSpec(
                    session_id=f"{cand.session_id}_slice_{cursor}",
                    system_prompt=cand.system_prompt,
                    turns=cand.turns[:remaining],
                )
            selected.append(cand)
            total_turns += len(cand.turns)
        return _apply_cache_envelope(
            selected,
            suite_id=suite_id,
            scenario=scenario,
            concurrency=concurrency,
            seed=base_seed,
        )

    salt = (
        step_isolation_salt(suite_id, scenario.scenario_id, concurrency, scenario.source.seed)
        if scenario.prefix_cache.isolation == StepIsolationMode.STEP_ISOLATED
        else ""
    )

    shared_pool: list[str] = []
    shared_tokens = 0
    if scenario.prefix_cache.mode == PrefixCacheMode.SHARED_PREFIX:
        shared_tokens = max(
            1, int(scenario.lengths.mean_input_tokens * scenario.prefix_cache.shared_prefix_ratio)
        )
        for slot in range(scenario.prefix_cache.prefix_pool_size):
            slot_rng = random.Random(scenario.source.seed + slot * 7919)
            header = f"{salt} [SHARED_PREFIX_POOL:{scenario.scenario_id}:{slot}]".strip()
            shared_pool.append(_build_token_text(shared_tokens, header=header, rng=slot_rng))

    sessions: list[SessionSpec] = []
    emitted_requests = 0
    session_idx = 0

    while emitted_requests < num_requests:
        remaining = num_requests - emitted_requests
        if scenario.interaction_mode == InteractionMode.MULTI_TURN:
            n_turns = rng.randint(scenario.lengths.min_turns, scenario.lengths.max_turns)
            n_turns = min(n_turns, remaining)
        else:
            n_turns = 1

        sys_prompt: str | None = None
        if shared_pool:
            sys_prompt = shared_pool[session_idx % len(shared_pool)]

        turns: list[TurnSpec] = []
        for t_idx in range(n_turns):
            req_global_idx = emitted_requests + t_idx
            total_in = _sample_bounded_int(
                rng,
                scenario.lengths.mean_input_tokens,
                scenario.lengths.max_input_tokens,
            )
            if scenario.interaction_mode == InteractionMode.MULTI_TURN:
                unique_budget = max(
                    16, (total_in - shared_tokens) // max(1, n_turns)
                )
            else:
                unique_budget = max(16, total_in - shared_tokens)

            header_parts: list[str] = []
            if scenario.prefix_cache.mode == PrefixCacheMode.ZERO_HIT and t_idx == 0:
                header_parts.append(
                    zero_hit_nonce(
                        suite_id,
                        scenario.scenario_id,
                        concurrency,
                        req_global_idx,
                        t_idx,
                        base_seed,
                    )
                )
            elif not sys_prompt and salt and t_idx == 0:
                header_parts.append(salt)
            header_parts.append(f"[S:{session_idx}:T:{t_idx}:R:{req_global_idx}]")
            user_text = _build_token_text(
                unique_budget,
                header=" ".join(header_parts),
                rng=rng,
            )
            out_tokens = _sample_bounded_int(
                rng,
                scenario.lengths.mean_output_tokens,
                scenario.lengths.max_output_tokens,
            )
            turns.append(
                TurnSpec(
                    user_text=user_text,
                    target_output_tokens=out_tokens,
                    estimated_input_tokens=_approx_token_count(user_text),
                )
            )

        sessions.append(
            SessionSpec(
                session_id=f"{scenario.scenario_id}_c{concurrency}_s{session_idx}",
                system_prompt=sys_prompt,
                turns=turns,
            )
        )
        emitted_requests += n_turns
        session_idx += 1

    return sessions


def plan_suite(suite: ServingBenchSuite) -> dict[str, Any]:
    """Produce a dry-run execution plan without contacting any inference server."""
    plan_scenarios: list[dict[str, Any]] = []
    total_steps = 0
    total_requests = 0
    for sc in suite.scenarios:
        exceeds_limit = (
            sc.lengths.mean_input_tokens + sc.lengths.mean_output_tokens > suite.max_model_len
        )
        step_plans = []
        for st in sc.steps:
            total_steps += 1
            total_requests += st.num_requests
            step_plans.append(
                {
                    "concurrency": st.concurrency,
                    "num_requests": st.num_requests,
                    "warmup_requests": sc.prefix_cache.warmup_requests,
                    "would_skip": exceeds_limit,
                    "skip_reason": (
                        f"mean_input({sc.lengths.mean_input_tokens}) + "
                        f"mean_output({sc.lengths.mean_output_tokens}) > "
                        f"max_model_len({suite.max_model_len})"
                        if exceeds_limit
                        else None
                    ),
                }
            )
        plan_scenarios.append(
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "interaction_mode": sc.interaction_mode.value,
                "prefix_cache_mode": sc.prefix_cache.mode.value,
                "shared_prefix_ratio": sc.prefix_cache.shared_prefix_ratio,
                "isolation": sc.prefix_cache.isolation.value,
                "reference_concurrency": sc.reference_concurrency,
                "weight": sc.weight,
                "sla": sc.sla.model_dump(exclude_none=True),
                "steps": step_plans,
            }
        )
    return {
        "suite_id": suite.suite_id,
        "max_model_len": suite.max_model_len,
        "total_scenarios": len(suite.scenarios),
        "total_steps": total_steps,
        "total_requests": total_requests,
        "scenarios": plan_scenarios,
    }


async def _execute_turn(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    turn: TurnSpec,
    session_id: str,
    turn_index: int,
    request_id: str,
    ignore_eos: bool,
    timeout_sec: float,
) -> tuple[RequestSample, str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": turn.target_output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True

    t_start = time.perf_counter()
    first_token_at: float | None = None
    prev_token_at: float | None = None
    itl_list: list[float] = []
    chunks_text: list[str] = []
    stream_token_chunks = 0
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    usage_cached_tokens: int | None = None

    try:
        async with client.stream(
            "POST", endpoint, json=payload, timeout=timeout_sec
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                return (
                    RequestSample(
                        request_id=request_id,
                        session_id=session_id,
                        turn_index=turn_index,
                        ok=False,
                        error=f"HTTP {response.status_code}: {body}",
                    ),
                    "",
                )

            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        usage_prompt_tokens = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        usage_completion_tokens = usage["completion_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and isinstance(
                        details.get("cached_tokens"), int
                    ):
                        usage_cached_tokens = details["cached_tokens"]

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    elif prev_token_at is not None:
                        itl_list.append((now - prev_token_at) * 1000.0)
                    prev_token_at = now
                    stream_token_chunks += 1
                    chunks_text.append(str(piece))
    except Exception as exc:
        return (
            RequestSample(
                request_id=request_id,
                session_id=session_id,
                turn_index=turn_index,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            ),
            "",
        )

    t_end = time.perf_counter()
    e2el_ms = (t_end - t_start) * 1000.0
    ttft_ms = (first_token_at - t_start) * 1000.0 if first_token_at is not None else e2el_ms
    assistant_text = "".join(chunks_text)
    out_tokens = (
        usage_completion_tokens
        if usage_completion_tokens is not None
        else max(stream_token_chunks, _approx_token_count(assistant_text))
    )
    in_tokens = (
        usage_prompt_tokens
        if usage_prompt_tokens is not None
        else sum(_approx_token_count(m["content"]) for m in messages)
    )
    tpot_ms = (
        max(0.0, e2el_ms - ttft_ms) / max(1, out_tokens - 1)
        if out_tokens > 1
        else 0.0
    )

    return (
        RequestSample(
            request_id=request_id,
            session_id=session_id,
            turn_index=turn_index,
            ok=True,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2el_ms=e2el_ms,
            itl_ms=itl_list,
            cached_tokens=usage_cached_tokens,
        ),
        assistant_text,
    )


async def _run_session_batch(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    model: str,
    sessions: list[SessionSpec],
    concurrency: int,
    ignore_eos: bool,
    timeout_sec: float,
) -> tuple[list[RequestSample], float]:
    """Execute sessions concurrently up to `concurrency`, keeping turns serial per session."""
    sem = asyncio.Semaphore(concurrency)
    samples: list[RequestSample] = []

    async def _run_one_session(sess: SessionSpec) -> list[RequestSample]:
        history: list[dict[str, str]] = []
        if sess.system_prompt is not None:
            history.append({"role": "system", "content": sess.system_prompt})
        sess_samples: list[RequestSample] = []
        for t_idx, turn in enumerate(sess.turns):
            history.append({"role": "user", "content": turn.user_text})
            async with sem:
                sample, assistant_reply = await _execute_turn(
                    client,
                    endpoint=endpoint,
                    model=model,
                    messages=list(history),
                    turn=turn,
                    session_id=sess.session_id,
                    turn_index=t_idx,
                    request_id=f"{sess.session_id}_t{t_idx}",
                    ignore_eos=ignore_eos,
                    timeout_sec=timeout_sec,
                )
            sess_samples.append(sample)
            if not sample.ok:
                break
            history.append({"role": "assistant", "content": assistant_reply or "ok"})
        return sess_samples

    t0 = time.perf_counter()
    results = await asyncio.gather(*(_run_one_session(s) for s in sessions))
    elapsed = time.perf_counter() - t0
    for group in results:
        samples.extend(group)
    return samples, elapsed


async def run_suite_async(
    suite: ServingBenchSuite,
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    ignore_eos: bool = False,
    timeout_sec: float = 300.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SuiteReport:
    """Run all scenarios and concurrency tiers in `suite` against an OpenAI-compatible server."""
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    scenario_steps: dict[str, list[StepMetrics]] = {}
    client_kwargs: dict[str, Any] = {"headers": headers}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        for sc in suite.scenarios:
            step_results: list[StepMetrics] = []
            exceeds_limit = (
                sc.lengths.mean_input_tokens + sc.lengths.mean_output_tokens
                > suite.max_model_len
            )
            for st in sc.steps:
                if exceeds_limit:
                    reason = (
                        f"mean_input({sc.lengths.mean_input_tokens}) + "
                        f"mean_output({sc.lengths.mean_output_tokens}) > "
                        f"max_model_len({suite.max_model_len})"
                    )
                    step_results.append(
                        StepMetrics(
                            scenario_id=sc.scenario_id,
                            concurrency=st.concurrency,
                            num_requests_planned=st.num_requests,
                            num_requests_completed=0,
                            num_requests_failed=0,
                            warmup_requests=0,
                            elapsed_sec=0.0,
                            skipped=True,
                            skip_reason=reason,
                            sla_passed=False,
                            sla_violations=[f"skipped: {reason}"],
                        )
                    )
                    continue

                if sc.prefix_cache.warmup_requests > 0:
                    warmup_sessions = build_step_sessions(
                        suite_id=suite.suite_id,
                        scenario=sc,
                        concurrency=st.concurrency,
                        num_requests=sc.prefix_cache.warmup_requests,
                        is_warmup=True,
                    )
                    await _run_session_batch(
                        client,
                        endpoint=endpoint,
                        model=model,
                        sessions=warmup_sessions,
                        concurrency=min(st.concurrency, sc.prefix_cache.warmup_requests),
                        ignore_eos=ignore_eos,
                        timeout_sec=timeout_sec,
                    )

                sessions = build_step_sessions(
                    suite_id=suite.suite_id,
                    scenario=sc,
                    concurrency=st.concurrency,
                    num_requests=st.num_requests,
                    is_warmup=False,
                )
                samples, elapsed = await _run_session_batch(
                    client,
                    endpoint=endpoint,
                    model=model,
                    sessions=sessions,
                    concurrency=st.concurrency,
                    ignore_eos=ignore_eos,
                    timeout_sec=timeout_sec,
                )
                step_results.append(
                    aggregate_step_metrics(
                        scenario=sc,
                        step=st,
                        samples=samples,
                        elapsed_sec=elapsed,
                        warmup_requests=sc.prefix_cache.warmup_requests,
                    )
                )
            scenario_steps[sc.scenario_id] = step_results

    return build_suite_report(
        suite,
        scenario_steps,
        model=model,
        base_url=base_url,
    )


def run_suite(
    suite: ServingBenchSuite,
    *,
    base_url: str,
    model: str,
    output_dir: Path | None = None,
    api_key: str | None = None,
    ignore_eos: bool = False,
    timeout_sec: float = 300.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SuiteReport:
    """Synchronous entry point for CLI and scripts; optionally saves JSON + Markdown artifacts."""
    report = asyncio.run(
        run_suite_async(
            suite,
            base_url=base_url,
            model=model,
            api_key=api_key,
            ignore_eos=ignore_eos,
            timeout_sec=timeout_sec,
            transport=transport,
        )
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "summary.md").write_text(
            render_suite_markdown(report), encoding="utf-8"
        )
    return report

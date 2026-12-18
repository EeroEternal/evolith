"""Isolated XEngine/Nebula test. Requires exclusive access and a bounded APC pool."""

import argparse
import json
import random
import hashlib
import secrets
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from verify_agentic import require, workload


def read(port, path, body=None, headers=None):
    request = Request(
        f"http://127.0.0.1:{port}" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urlopen(request, timeout=300) as response:
            return response.read()
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(220)!r}") from exc


def metrics(port, sync):
    values = {}
    for server, prefix, names in [
        (
            8000,
            "xengine:",
            [
                "kv_retention_active_branches",
                "kv_retention_tracked_blocks",
                "prefix_cache_evictions_total",
                "apc_evicted_soft_pinned_total",
            ],
        ),
        (port, "nebula_router_", ["tool_pause_marked_total", "tool_continuation_hit_total"]),
    ]:
        lines = read(server, "/metrics").decode().splitlines()
        if server == port and sync:
            names.extend(
                [
                    "agent_retention_sync_ok_total",
                    "agent_retention_sync_failed_total",
                    "prefix_index_entries",
                ]
            )
        for name in names:
            values[name] = next(
                int(line.split()[1]) for line in lines if line.startswith(prefix + name + " ")
            )
    return values


def validate(args, before, paused, pressure, turns, after, end):
    require(len(turns) == args.agents, "missing branches")
    for k in ("tool_pause_marked_total", "tool_continuation_hit_total"):
        require(after[k] - before[k] == args.agents, k)
    if pressure is not None:
        require(
            pressure["prefix_cache_evictions_total"] > paused["prefix_cache_evictions_total"],
            "no eviction",
        )
    else:
        require(all(t["warm"]["cached"] >= 0.95 * t["cold"]["prompt"] for t in turns), "low reuse")
    if args.sync:
        require(
            end["agent_retention_sync_failed_total"] == before["agent_retention_sync_failed_total"],
            "retention write failed",
        )
        for earlier, later in [(before, paused), (paused, after), (after, end)]:
            require(
                later["agent_retention_sync_ok_total"] - earlier["agent_retention_sync_ok_total"]
                >= args.agents,
                "incomplete retention stage",
            )
        for values in [paused, pressure, after] if pressure is not None else [paused, after]:
            require(
                values["kv_retention_active_branches"] == args.agents
                and values["kv_retention_tracked_blocks"] >= args.agents * (args.padding // 128),
                "retention mismatch",
            )
    require(
        end["kv_retention_active_branches"] == end["kv_retention_tracked_blocks"] == 0,
        "release failed",
    )


def check_tier(tier, paused, pressure, after, turns):
    start = pressure if pressure is not None else paused
    restored = after["restored"] - start["restored"]
    require(after["GPU_BlockStored"] > 0, "missing KV events")
    if tier == "hbm":
        require(restored == 0 and after["L2_BlockStored"] == 0, "unexpected L2 activity")
    elif pressure is not None:
        require(pressure["L2_BlockStored"] > paused["L2_BlockStored"], "no offload during pause")
        require(
            restored > 0 and after["L2_BlockRemoved"] > pressure["L2_BlockRemoved"],
            "no DRAM restore during resume",
        )
        require(restored <= sum(t["warm"]["prompt"] for t in turns), "invalid restored token count")


def token_source(trial, stream):
    if trial is None:
        return secrets.token_hex
    generator = random.Random(f"{trial}:{stream}")
    return lambda count: generator.randbytes(count).hex()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--padding", type=int, default=8192)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument(
        "--tier",
        choices=("hbm", "dram"),
        help="Check an isolated KV event stream and scheduler counters",
    )
    parser.add_argument("--events", type=Path, default=Path("/tmp/events.json"))
    parser.add_argument("--trial", help="Unique paired workload ID. Use once per fresh cache.")
    args = parser.parse_args()
    filler_hex = token_source(args.trial, "filler")

    def snapshot(stage):
        counters = metrics(args.port, args.sync)
        if args.tier:
            stats = json.loads(read(8000, "/admin/step-stats"))
            events = json.loads(args.events.read_text())
            counters["restored"] = stats["prefill_restored_tokens_total"]
            for key in ("GPU_BlockStored", "GPU_BlockRemoved", "L2_BlockStored", "L2_BlockRemoved"):
                counters[key] = events.get(key, 0)
        print(json.dumps(dict(stage=stage, **counters)), flush=True)
        return counters

    def send(body, headers):
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        start = time.monotonic()
        data = json.loads(read(args.port, "/v1/chat/completions", body, headers))
        usage = data["usage"]
        return data["choices"][0], dict(
            request_sha256=digest,
            seconds=round(time.monotonic() - start, 3),
            prompt=usage["prompt_tokens"],
            cached=usage["prompt_tokens_details"]["cached_tokens"],
            output=usage["completion_tokens"],
        )

    def short(n, headers):
        return send(
            dict(
                model=args.model,
                messages=[dict(role="user", content=filler_hex(8) + " pine" * n)],
                enable_thinking=False,
                max_tokens=1,
                temperature=0,
            ),
            headers,
        )[1]

    session = secrets.token_hex(12)

    def agent(i):
        headers = {"X-Agent-Session-Id": session, "X-Agent-Branch-Id": str(i)}
        key, result, body = workload(
            args.model, args.padding, token_source(args.trial, f"agent-{i}")
        )
        body["chat_template_kwargs"] = {"enable_thinking": False}
        choice, stats = send(body, headers)
        require(choice["finish_reason"] == "tool_calls", "missing tool call")
        msg = choice["message"]
        (call,) = msg["tool_calls"]
        require(
            call["id"]
            and call["function"]["name"] == "lookup"
            and json.loads(call["function"]["arguments"]) == {"key": key},
            "wrong key",
        )
        require(stats["cached"] == 0, "unexpected warm prefix")
        body["messages"].extend([msg, dict(role="tool", tool_call_id=call["id"], content=result)])
        return headers, body, result, stats

    def resume(state):
        headers, body, result, cold = state
        choice, warm = send(body, headers)
        require(
            choice["finish_reason"] == "stop" and choice["message"]["content"].strip() == result,
            "incorrect branch result",
        )
        return dict(branch=headers["X-Agent-Branch-Id"], cold=cold, warm=warm)

    def finish(state):
        short(1, {**state[0], "X-Agent-Branch-Finish": "true"})

    before = snapshot("before")
    require(before["kv_retention_active_branches"] == 0, "not isolated")
    with ThreadPoolExecutor(max_workers=args.agents) as pool:
        states = list(pool.map(agent, range(args.agents)))
        time.sleep(1)
        paused = snapshot("paused")
        if args.pressure:
            for _ in range(2):
                print(json.dumps(dict(filler=short(90000, {}))), flush=True)
            pressure = snapshot("pressure")
        else:
            time.sleep(2)
        turns = list(pool.map(resume, states))
        print(json.dumps(dict(turns=turns)), flush=True)
        time.sleep(1)
        after = snapshot("resumed")
        list(pool.map(finish, states))
        time.sleep(1)
        end = snapshot("finish")
    validate(args, before, paused, pressure if args.pressure else None, turns, after, end)
    if args.tier:
        check_tier(args.tier, paused, pressure if args.pressure else None, after, turns)
    print(json.dumps(dict(verified=True, **vars(args)), default=str))


if __name__ == "__main__":
    main()

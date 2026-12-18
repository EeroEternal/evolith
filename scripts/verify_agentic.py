"""Exercise a real XEngine tool round trip through an isolated Nebula gateway."""

import argparse
from contextlib import ExitStack
import json
import os
import secrets
import time
import urllib.error
import urllib.request


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def workload(model, padding, token_hex=secrets.token_hex):
    key = token_hex(4)
    result = token_hex(5)
    messages = [
        {"role": "system", "content": f"Run ID {token_hex(8)}. Follow user instructions."},
        {
            "role": "user",
            "content": f"The lookup key is {key}. Ignore padding below.\n"
            + " oak" * padding
            + "\nCall lookup once with the key from the first line. "
            "After the tool responds, output only its result verbatim.",
        },
    ]
    body = dict(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=128,
        enable_thinking=False,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Return the result for a key",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
    )

    return key, result, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    parser.add_argument("--padding", type=int, default=130500)
    parser.add_argument("--pause", type=float, default=3)
    parser.add_argument(
        "--session-header",
        default="X-Agent-Session-Id",
        choices=["X-Agent-Session-Id", "X-Session-Id"],
    )
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--check-branch", action="store_true")
    parser.add_argument("--expect-expired", action="store_true")
    args = parser.parse_args()
    headers = {args.session_header: secrets.token_hex(12), "X-Agent-Branch-Id": "main"}
    if os.getenv("NEBULA_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["NEBULA_TOKEN"]

    def request(path, body=None):
        req = urllib.request.Request(
            args.url.rstrip("/") + path,
            headers={**headers, "Content-Type": "application/json"},
            data=None if body is None else json.dumps(body).encode(),
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{exc.code}: {exc.read(350)!r}") from exc

    def counters():
        values = {}
        for line in request("/metrics").decode().splitlines():
            for name in ("tool_pause_marked_total", "tool_continuation_hit_total"):
                if line.startswith("nebula_router_" + name + " "):
                    values[name] = int(float(line.split()[1]))
        require(len(values) == 2, "missing embedded router counters")
        return values

    key, result, body = workload(args.model, args.padding)
    messages = body["messages"]

    def turn(stage):
        start = time.monotonic()
        response = json.loads(request("/v1/chat/completions", body))
        usage = response["usage"]
        choice = response["choices"][0]
        print(
            json.dumps(
                dict(
                    stage=stage,
                    model=args.model,
                    padding=args.padding,
                    elapsed_s=round(time.monotonic() - start, 3),
                    usage=usage,
                    finish=choice["finish_reason"],
                    counters=counters(),
                )
            ),
            flush=True,
        )
        return choice, usage

    def finish(branch):
        headers["X-Agent-Branch-Id"] = branch
        headers["X-Agent-Branch-Finish"] = "true"
        request(
            "/v1/chat/completions",
            dict(
                model=args.model,
                messages=[dict(role="user", content="end")],
                max_tokens=1,
                temperature=0,
            ),
        )

    with ExitStack() as cleanup:
        cleanup.callback(finish, "main")
        before = counters()
        first, cold = turn("cold")
        require(first["finish_reason"] == "tool_calls", "missing tool call")
        assistant = first["message"]
        (call,) = assistant["tool_calls"]
        require(
            call["id"]
            and call["function"]["name"] == "lookup"
            and json.loads(call["function"]["arguments"]) == {"key": key},
            "wrong key or tool",
        )
        messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": result}])
        if args.check_branch:
            headers["X-Agent-Branch-Id"] = "sibling"
            cleanup.callback(finish, "sibling")
            sibling, _ = turn("sibling")
            require(sibling["message"]["content"].strip() == result, "wrong sibling result")
            require(
                counters()["tool_continuation_hit_total"] == before["tool_continuation_hit_total"],
                "sibling consumed lease",
            )
            headers["X-Agent-Branch-Id"] = "main"
        time.sleep(args.pause)
        second, warm = turn("resume")
        require(
            second["finish_reason"] == "stop" and second["message"]["content"].strip() == result,
            "wrong tool result",
        )
        after = counters()
        require(
            after["tool_pause_marked_total"] == before["tool_pause_marked_total"] + 1,
            "expected one pause",
        )
        require(
            after["tool_continuation_hit_total"]
            == before["tool_continuation_hit_total"] + int(not args.expect_expired),
            "unexpected continuation count",
        )
        require(cold["prompt_tokens_details"]["cached_tokens"] == 0, "cold prefix was cached")
        cached = warm["prompt_tokens_details"]["cached_tokens"]
        require(
            0 < cached <= warm["prompt_tokens"] and cached >= cold["prompt_tokens"] * 0.99,
            "insufficient prefix reuse",
        )
        for usage in (cold, warm):
            require(
                130048 <= usage["prompt_tokens"] and usage["total_tokens"] <= 131072,
                "outside 128K context validation range",
            )
        if args.boundary:
            headers["X-Agent-Branch-Finish"] = "true"
            messages[:] = messages[:2]
            messages[1]["content"] += " oak" * (131071 - cold["prompt_tokens"])
            body["max_tokens"] = 1
            _, edge = turn("boundary")
            require(
                edge["prompt_tokens"] == 131071 and edge["total_tokens"] == 131072,
                "expected exactly 131072 tokens",
            )
            body["max_tokens"] = 2
            try:
                request("/v1/chat/completions", body)
            except RuntimeError as error:
                require(
                    str(error).startswith("400:") and "context_length_exceeded" in str(error),
                    f"unexpected rejection: {error}",
                )
            else:
                raise RuntimeError("accepted over-limit request")
            print(json.dumps(dict(rejected_total=131073)))
    print(
        json.dumps(
            dict(
                verified=True,
                expected_expiry=args.expect_expired,
                pause_s=args.pause,
                header=args.session_header,
            )
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Diagnose sm120_candidate_mqa 100K greedy parity (evolith#51 Week 2).

Compares a policy-ON endpoint and a baseline endpoint on:
  1. A deterministic structured 100K natural-language prompt with an unambiguous
     answer (eliminates random-gibberish near-tie refusal noise), AND
  2. The original 100K random-token prompt from ``hist_100k_p10.jsonl`` with
     ``logprobs=True, top_logprobs=5`` so any token flip is paired with its exact
     Top-1 vs Top-2 logit margin.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def _build_structured_100k_prompt(repeat_blocks: int = 1600) -> str:
    block = (
        "Section {i}: The Evolith-XEngine joint verification protocol requires every "
        "participating rank to record serving-stage operator dispatch decisions "
        "without weakening correctness, precision, or admission thresholds.\n"
    )
    body = "".join(block.format(i=i) for i in range(repeat_blocks))
    return (
        body
        + "\nQuestion: Answer with a single Arabic numeral only. "
        "What is 17 + 25? Do not write any other words.\nAnswer:"
    )


def _query(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    choice = obj["choices"][0]
    content = choice["message"]["content"]
    lp_items = ((choice.get("logprobs") or {}).get("content")) or []
    margins = []
    for pos, item in enumerate(lp_items[:8]):
        tops = item.get("top_logprobs") or []
        top1 = tops[0] if len(tops) > 0 else {}
        top2 = tops[1] if len(tops) > 1 else {}
        margin = (
            float(top1["logprob"]) - float(top2["logprob"])
            if "logprob" in top1 and "logprob" in top2
            else None
        )
        margins.append(
            {
                "pos": pos,
                "token": item.get("token"),
                "top1": top1.get("token"),
                "top2": top2.get("token"),
                "margin": round(margin, 5) if margin is not None else None,
            }
        )
    return {
        "prompt_tokens": (obj.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens": (obj.get("usage") or {}).get("completion_tokens"),
        "content": content,
        "first_tokens_margin": margins,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--random-trace", default="")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out: dict[str, object] = {
        "structured_100k": _query(
            args.base_url, args.model, _build_structured_100k_prompt(), args.max_tokens
        )
    }
    if args.random_trace:
        first = json.loads(Path(args.random_trace).read_text(encoding="utf-8").splitlines()[0])
        out["random_100k"] = _query(args.base_url, args.model, first["prompt"], args.max_tokens)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

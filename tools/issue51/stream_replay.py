#!/usr/bin/env python3
"""Replay a frozen streaming trace against an OpenAI-compatible endpoint (evolith#51).

Records client-visible chunk arrival times per request and writes a
``vllm bench serve --save-detailed``-compatible JSON (``input_lens``, ``itls``
and ``ttfts`` in seconds, ``errors``) plus per-request classes and raw chunk
timestamps so stalls can be aligned with server step traces afterwards.

Client gaps are NOT device per-token times: with speculative decoding one SSE
chunk may carry several accepted tokens. ``chunk_tokens`` is recorded when the
server reports per-chunk usage; otherwise only chunk counts are known.

Usage:
  python3 stream_replay.py --trace trace.jsonl --base-url http://127.0.0.1:18000 \
      --model DeepSeek-V4.1-Flash --out result.json [--label arm-a-round1]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path

import aiohttp


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    d = sorted(vals)
    pos = (len(d) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return d[lo] if lo == hi else d[lo] + (d[hi] - d[lo]) * (pos - lo)


async def _one(session: aiohttp.ClientSession, url: str, model: str, req: dict, t0: float, timeout_s: float) -> dict:
    delay = t0 + float(req["arrival_s"]) - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": req["prompt"]}],
        "max_tokens": int(req["max_tokens"]),
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    send = time.perf_counter()
    chunks: list[float] = []
    usage = None
    err = ""
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                err = f"http_{resp.status}: {(await resp.text())[:200]}"
            else:
                buf = b""
                async for raw in resp.content.iter_any():
                    now = time.perf_counter()
                    buf += raw
                    while b"\n\n" in buf:
                        event, buf = buf.split(b"\n\n", 1)
                        for line in event.split(b"\n"):
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                continue
                            try:
                                obj = json.loads(data)
                            except ValueError:
                                continue
                            if obj.get("usage"):
                                usage = obj["usage"]
                            for ch in obj.get("choices") or ():
                                delta = ch.get("delta") or {}
                                if delta.get("content") or delta.get("reasoning_content"):
                                    chunks.append(now)
    except Exception as exc:  # noqa: BLE001 - recorded as a failed request
        err = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    ttft = (chunks[0] - send) if chunks else None
    itls = [b - a for a, b in zip(chunks, chunks[1:], strict=False)]
    if not err and not chunks:
        err = "no_content_chunks"
    return {
        "id": req["id"],
        "cls": req["cls"],
        "arrival_s": req["arrival_s"],
        "send_offset_s": send - t0,
        "input_len": req["input_len"],
        "max_tokens": req["max_tokens"],
        "ttft_s": ttft,
        "itls_s": itls,
        "chunk_offsets_s": [c - t0 for c in chunks],
        "e2e_s": end - send,
        "usage": usage,
        "error": err,
    }


async def _run(args) -> dict:
    trace_path = Path(args.trace)
    reqs = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        t0 = time.perf_counter() + 0.5
        wall0 = time.time() + 0.5
        results = await asyncio.gather(*[_one(session, url, args.model, r, t0, args.timeout_s) for r in reqs])
    results.sort(key=lambda r: (r["arrival_s"], r["id"]))
    out = {
        "label": args.label,
        "trace": trace_path.name,
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "base_url_kind": "local",
        "start_wall_time": wall0,
        "num_prompts": len(results),
        "input_lens": [r["input_len"] for r in results],
        "output_chunks": [len(r["chunk_offsets_s"]) for r in results],
        "output_tokens": [((r["usage"] or {}).get("completion_tokens")) for r in results],
        "ttfts": [r["ttft_s"] for r in results],
        "itls": [r["itls_s"] for r in results],
        "errors": [r["error"] for r in results],
        "classes": [r["cls"] for r in results],
        "requests": results,
    }
    summ = {}
    for cls in sorted({r["cls"] for r in results}):
        rs = [r for r in results if r["cls"] == cls and not r["error"]]
        gaps = [g * 1000 for r in rs for g in r["itls_s"]]
        ttfts = [r["ttft_s"] * 1000 for r in rs if r["ttft_s"] is not None]
        toks = [((r["usage"] or {}).get("completion_tokens") or 0) for r in rs]
        dec_t = [r["e2e_s"] - (r["ttft_s"] or 0) for r in rs]
        tpots = [d * 1000 / (t - 1) for d, t in zip(dec_t, toks, strict=False) if t and t > 1]
        summ[cls] = {
            "completed": len(rs),
            "failed": sum(1 for r in results if r["cls"] == cls and r["error"]),
            "ttft_ms_p50": _pct(ttfts, 50), "ttft_ms_p95": _pct(ttfts, 95), "ttft_ms_p99": _pct(ttfts, 99),
            "tpot_ms_mean": (sum(tpots) / len(tpots)) if tpots else None,
            "gap_ms_p50": _pct(gaps, 50), "gap_ms_p95": _pct(gaps, 95), "gap_ms_p99": _pct(gaps, 99),
            "gap_ms_max": max(gaps) if gaps else 0.0,
            "requests_with_gap_ge_500ms": sum(1 for r in rs if any(g >= 0.5 for g in r["itls_s"])),
            "requests_with_gap_ge_1000ms": sum(1 for r in rs if any(g >= 1.0 for g in r["itls_s"])),
            "output_tokens_total": sum(toks),
        }
    dur = max((r["send_offset_s"] + r["e2e_s"]) for r in results) if results else 0.0
    out["summary"] = {"duration_s": dur, "by_class": summ,
                      "output_tok_s": sum(s["output_tokens_total"] for s in summ.values()) / dur if dur else 0.0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    args = ap.parse_args()
    out = asyncio.run(_run(args))
    Path(args.out).write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, **out["summary"]}, indent=2))


if __name__ == "__main__":
    main()

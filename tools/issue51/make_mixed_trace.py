#!/usr/bin/env python3
"""Build a fixed, replayable long+short mixed streaming trace (evolith#51 P0).

Every request's prompt text, token length, output budget and arrival offset is
frozen into a JSONL file so all arms (incumbent / candidate, spec on/off,
prefill chunk variants) replay byte-identical traffic.

Prompts are decoded from seeded random token ids with the served model's own
tokenizer and re-encoded to verify length (cold-cache: every prompt unique).

Usage (on the GPU host, inside the serving image):
  python3 make_mixed_trace.py --tokenizer-dir /model --out trace.jsonl \
      --long-n 10 --long-in 100000 --long-out 1000 \
      --short-n 120 --short-in 1024 --short-out 128 --short-rate 2.0 --seed 20261204
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def _random_prompt(tok, rng: random.Random, target_len: int, vocab_lo: int, vocab_hi: int) -> tuple[str, int]:
    ids = [rng.randrange(vocab_lo, vocab_hi) for _ in range(target_len)]
    text = tok.decode(ids, skip_special_tokens=True)
    # Re-encode and trim/extend until the round-trip length matches within 0.5%.
    for _ in range(8):
        enc = tok.encode(text, add_special_tokens=False)
        n = len(enc)
        if abs(n - target_len) <= max(1, target_len // 200):
            return text, n
        if n > target_len:
            enc = enc[:target_len]
        else:
            enc = enc + [rng.randrange(vocab_lo, vocab_hi) for _ in range(target_len - n)]
        text = tok.decode(enc, skip_special_tokens=True)
    return text, len(tok.encode(text, add_special_tokens=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--long-n", type=int, default=10)
    ap.add_argument("--long-in", type=int, default=100_000)
    ap.add_argument("--long-out", type=int, default=1000)
    ap.add_argument("--long-arrival", type=float, default=0.0, help="all long requests arrive at this offset (burst, historical P10)")
    ap.add_argument("--short-n", type=int, default=0)
    ap.add_argument("--short-in", type=int, default=1024)
    ap.add_argument("--short-out", type=int, default=128)
    ap.add_argument("--short-rate", type=float, default=2.0, help="Poisson arrivals per second")
    ap.add_argument("--short-start", type=float, default=0.0)
    args = ap.parse_args()

    from tokenizers import Tokenizer

    class _Tok:
        def __init__(self, path: Path) -> None:
            self._t = Tokenizer.from_file(str(path))

        def __len__(self) -> int:
            return self._t.get_vocab_size()

        def decode(self, ids, skip_special_tokens=True):
            return self._t.decode(ids, skip_special_tokens=skip_special_tokens)

        def encode(self, text, add_special_tokens=False):
            return self._t.encode(text, add_special_tokens=add_special_tokens).ids

    tok = _Tok(Path(args.tokenizer_dir) / "tokenizer.json")
    vocab = len(tok)
    lo, hi = 1000, max(1001, min(vocab, 100_000))
    rng = random.Random(args.seed)
    rows = []
    for i in range(args.long_n):
        text, n = _random_prompt(tok, rng, args.long_in, lo, hi)
        rows.append({"id": f"long-{i:03d}", "cls": "long", "arrival_s": args.long_arrival, "prompt": text, "input_len": n, "max_tokens": args.long_out})
    t = args.short_start
    for i in range(args.short_n):
        t += rng.expovariate(args.short_rate) if args.short_rate > 0 else 0.0
        text, n = _random_prompt(tok, rng, args.short_in, lo, hi)
        rows.append({"id": f"short-{i:04d}", "cls": "short", "arrival_s": round(t, 6), "prompt": text, "input_len": n, "max_tokens": args.short_out})
    rows.sort(key=lambda r: (r["arrival_s"], r["id"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "trace": out.name,
        "sha256": digest,
        "args": vars(args),
        "requests": len(rows),
        "long": sum(r["cls"] == "long" for r in rows),
        "short": sum(r["cls"] == "short" for r in rows),
        "last_arrival_s": rows[-1]["arrival_s"] if rows else 0.0,
    }
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

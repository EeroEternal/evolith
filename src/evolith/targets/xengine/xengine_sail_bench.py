"""Remote container helper for `evolith` PPU/SAIL (`ZW810E * 8`) microbenchmarks & policy checks.

Executed inside the offline SAIL container. Delegates to sibling `sail_bench/` modules
synced alongside this entrypoint by `XEngineSailEvolution.prepare()`.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any


def _ensure_local_sail_bench_path() -> None:
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)


def _load_runners() -> tuple[Any, Any]:
    _ensure_local_sail_bench_path()
    micro_mod = importlib.import_module("sail_bench.micro_runner")
    model_mod = importlib.import_module("sail_bench.model_runner")
    return micro_mod._run_micro, model_mod._run_xengine_model


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_micro = sub.add_parser("micro")
    p_micro.add_argument("--family", required=True)
    p_micro.add_argument("--baseline", required=True)
    p_micro.add_argument("--candidate", required=True)
    p_micro.add_argument("--seed", type=int, required=True)
    p_micro.add_argument("--rounds", type=int, default=11)
    p_micro.add_argument("--iterations", type=int, default=30)
    p_micro.add_argument("--context-len", type=int, default=256)

    p_model = sub.add_parser("model")
    p_model.add_argument("--xengine-bin", required=True)
    p_model.add_argument("--worker-root", required=True)
    p_model.add_argument("--model-dir", required=True)
    p_model.add_argument("--policy", required=True)
    p_model.add_argument("--work-dir", required=True)
    p_model.add_argument("--prompt-ids", default="671,6102,294,8760,344")
    p_model.add_argument("--decode-tokens", type=int, default=32)
    p_model.add_argument("--bench-tier", default="evolve:8:16:256:64")
    p_model.add_argument("--warmup-prompts", type=int, default=4)
    p_model.add_argument("--max-model-len", type=int, default=None)
    p_model.add_argument("--max-pages-per-seq", type=int, default=None)
    p_model.add_argument("--max-step-tokens", type=int, default=None)
    p_model.add_argument("--max-prefill-chunk", type=int, default=None)
    p_model.add_argument("--observe", action="store_true")

    args = parser.parse_args()
    run_micro, run_model = _load_runners()
    res = run_micro(args) if args.cmd == "micro" else run_model(args)
    print(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    main()

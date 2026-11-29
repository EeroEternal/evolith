"""Remote container helper for `evolith` PPU/SAIL (`ZW810E * 8`) microbenchmarks & policy checks.

Executed inside the offline SAIL container. Delegates to sibling `sail_bench/` modules
synced alongside this entrypoint by `ZstepSailEvolution.prepare()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from sail_bench.micro_runner import _run_micro  # noqa: E402
from sail_bench.model_runner import (  # noqa: E402
    _parse_applied_sail_from_log as _parse_applied_sail_from_log,
    _run_zstep_model,
)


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
    p_model.add_argument("--zstep-bin", required=True)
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
    if args.cmd == "micro":
        res = _run_micro(args)
    else:
        res = _run_zstep_model(args)
    print(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    main()

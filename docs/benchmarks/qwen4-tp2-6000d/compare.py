"""Summarize matched XEngine run directories. No policy is installed."""

import json
import math
import statistics
import sys
from pathlib import Path

METRICS = (
    "output_throughput_tok_s",
    "median_ttft_ms",
    "median_submit_ttft_ms",
    "mean_tpot_ms",
    "p99_itl_ms",
)


def read_run(root):
    report = json.loads((root / "metrics.json").read_text())
    if report["world_size"] not in (2, 4, 8) or report["engine"] != "xengine":
        raise ValueError("Expected XEngine TP2, TP4 or TP8")
    ids = json.loads((root / "greedy.txt").read_text().removeprefix("GENERATED_IDS="))
    if len(ids) != 64 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Missing or invalid greedy output")
    rows = {}
    for r in report["tiers"]:
        key = tuple(
            r[k]
            for k in (
                "label",
                "repeat",
                "seed",
                "concurrency",
                "num_prompts",
                "input_len",
                "output_len",
            )
        )
        if key in rows or not all(math.isfinite(r[m]) and r[m] > 0 for m in METRICS):
            raise ValueError("Duplicate or invalid tier")
        rows[key] = {m: r[m] for m in METRICS}
    repeats = report["provenance"]["repeats"]
    expected = {
        (f"c{c}", rep, c, n, 128, 64) for rep in range(repeats) for c, n in [(1, 3), (8, 16)]
    }
    if repeats < 3 or len(rows) != repeats * 2 or {k[:2] + k[3:] for k in rows} != expected:
        raise ValueError("Incomplete tier matrix")
    return (
        (root / "image.txt").read_text().strip(),
        (report["model"], report["world_size"]),
        report["worker_numa_nodes"],
        ids,
        rows,
    )


def compare(a, b):
    left, right = read_run(a), read_run(b)
    x, y = left[-1], right[-1]
    if left[:-1] != right[:-1] or x.keys() != y.keys():
        raise ValueError("Image, model, NUMA, greedy output or workload mismatch")
    summary = {"image": left[0], "greedy_ids": left[3], "tiers": []}
    for key in sorted(x):
        summary["tiers"].append(dict(label=key[0], repeat=key[1], seed=key[2], a=x[key], b=y[key]))
    for label in ["c1", "c8"]:
        for m in METRICS:
            a_med, b_med = (
                statistics.median(run[k][m] for k in run if k[0] == label) for run in (x, y)
            )
            print(label, m, a_med, b_med, round((b_med / a_med - 1) * 100, 2), file=sys.stderr)
    return summary


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))

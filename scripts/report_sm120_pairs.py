"""Recompute paired output rates and latency changes from SM120 window exports."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import geometric_mean, median

DEFAULT = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen4-sm120-gen26-27/windows.csv"


def analyze(rows):
    pairs = {}
    for row in rows:
        key = (int(row["card"]), int(row["pair"]))
        arm = row["arm"]
        window = (int(row["input_len"]), int(row["repeat"]))
        if arm not in ("a", "b") or row["order"] not in ("0", "1"):
            raise ValueError("invalid arm or order")
        samples = pairs.setdefault(key, {}).setdefault(arm, {})
        if window in samples:
            raise ValueError(f"duplicate window {key} {arm} {window}")
        for field in ("wall_time_ms", "median_ttft_ms", "median_tpot_ms"):
            value = float(row[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {field}")
        if (
            min(
                window[0],
                *(int(row[k]) for k in ("num_prompts", "output_len", "steps", "concurrency")),
            )
            <= 0
        ):
            raise ValueError("invalid workload")
        samples[window] = row
    if not pairs:
        raise ValueError("no data")
    windows = None
    contract = {}
    pooled = []
    ratios = {}
    for key, arms in sorted(pairs.items()):
        if set(arms) != {"a", "b"}:
            raise ValueError(f"incomplete pair {key}")
        a, b = arms["a"], arms["b"]
        if windows is None:
            windows = set(a)
        if set(a) != windows or set(b) != windows:
            raise ValueError(f"unmatched windows in {key}")
        if any(len({r["order"] for r in arm.values()}) != 1 for arm in (a, b)):
            raise ValueError("inconsistent process order")
        for window in sorted(windows):
            x, y = a[window], b[window]
            if x["order"] == y["order"]:
                raise ValueError("overlapping order")
            for row in (x, y):
                shape = tuple(
                    int(row[f])
                    for f in ("seed", "num_prompts", "output_len", "steps", "concurrency")
                )
                if shape != contract.setdefault(window, shape):
                    raise ValueError(f"workload mismatch in {key} {window}")
            for metric in ("wall_time_ms", "median_ttft_ms", "median_tpot_ms"):
                ratio = float(y[metric]) / float(x[metric])
                if metric == "wall_time_ms":
                    ratio = 1 / ratio
                ratios.setdefault((window[0], metric), {}).setdefault(key, []).append(ratio)
        pooled.append((rate(a.values()), rate(b.values())))
    return pooled, {k: [geometric_mean(r) for r in v.values()] for k, v in ratios.items()}


def rate(rows):
    return (
        1000
        * sum(int(r["num_prompts"]) * int(r["output_len"]) for r in rows)
        / sum(float(r["wall_time_ms"]) for r in rows)
    )


def phase_totals(cards):
    """Pool event times only across runs with matching phase counts."""
    if not cards:
        raise ValueError("empty phase data")
    counts = None
    totals = {}
    for card in cards.values():
        phases = card["total"]["phases"]
        current = {name: p["n"] for name, p in phases.items()}
        if counts is not None and counts != current:
            raise ValueError("unmatched phase counts")
        counts = current
        for name, phase in phases.items():
            elapsed = phase["stream_us"]["sum"]
            if not math.isfinite(elapsed) or elapsed <= 0 or phase["n"] <= 0:
                raise ValueError("invalid phase timing")
            totals[name] = totals.get(name, 0) + elapsed
    if not totals:
        raise ValueError("missing phases")
    return totals


def report(path):
    with path.open(newline="") as stream:
        data = list(csv.DictReader(stream))
    if not data:
        raise ValueError("empty CSV")
    for gen in sorted({r["generation"] for r in data}):
        paired, ratios = analyze(r for r in data if r["generation"] == gen)
        a, b = map(geometric_mean, zip(*paired))
        print(f"Gen{gen} ({len(paired)} pairs) output tok/s A {a:.2f} B {b:.2f} ({b / a - 1:+.2%})")
        print("input  output rate   TTFT    TPOT   median absolute TPOT change")
        for n in sorted({n for n, _ in ratios}):
            values = [ratios[n, k] for k in ("wall_time_ms", "median_ttft_ms", "median_tpot_ms")]
            print(
                n,
                *(f"{geometric_mean(v) - 1:+.2%}" for v in values),
                f"{median(abs(x - 1) for x in values[2]):.2%}",
            )


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
    if len(sys.argv) == 1:
        times = phase_totals(json.loads(DEFAULT.with_name("phases.json").read_text()))
        print("Gen27 share of recorded stream time")
        for name, elapsed in sorted(times.items(), key=lambda entry: -entry[1]):
            print(name, f"{elapsed / sum(times.values()):.2%}")

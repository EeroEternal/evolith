"""Keep raw tier observations, even when the greedy check disagrees."""

import json
import statistics
import sys
from pathlib import Path


def read(root, tp):
    report = json.loads((root / "metrics.json").read_text())
    if report["world_size"] != tp or report["engine"] != "xengine":
        raise ValueError("Unexpected engine or TP")
    greedy = json.loads((root / "greedy.txt").read_text().removeprefix("GENERATED_IDS="))
    if len(greedy) != 64 or not all(type(x) is int and x >= 0 for x in greedy):
        raise ValueError("Invalid greedy output")
    tiers = report["tiers"]
    if len(tiers) != 8 or {
        (
            x["label"],
            x["repeat"],
            x["concurrency"],
            x["num_prompts"],
            x["input_len"],
            x["output_len"],
        )
        for x in tiers
    } != {(f"c{c}", r, c, n, 128, 64) for c, n in [(1, 3), (8, 16)] for r in range(4)}:
        raise ValueError("Unmatched tiers")
    return dict(
        image=(root / "image.txt").read_text().strip(),
        tp=tp,
        greedy=greedy,
        numa=report["worker_numa_nodes"],
        devices=(root / "devices.txt").read_text().strip(),
        tiers=tiers,
        init_ms=report["init_wall_ms"],
    )


def main(root):
    results = {
        tag: read(root / tag, tp) for tag, tp in [("tp8", 8), ("tp4", 4), ("probe", 4), ("tp2", 2)]
    }
    if (
        len({r["image"] for r in results.values()}) != 1
        or len(
            {
                tuple(sorted((x["label"], x["repeat"], x["seed"]) for x in r["tiers"]))
                for r in results.values()
            }
        )
        != 1
    ):
        raise ValueError("Image or workload mismatch")
    for tag, r in results.items():
        ref = results["tp4"]["greedy"]
        first = next(
            (i + 1 for i, (a, b) in enumerate(zip(ref, r["greedy"], strict=True)) if a != b), None
        )
        print(tag, "first mismatch vs TP4", first, file=sys.stderr)
        for c in ("c1", "c8"):
            tier = [x for x in r["tiers"] if x["label"] == c and x["repeat"] > 0]
            tps = statistics.median(x["output_throughput_tok_s"] for x in tier)
            print(
                c,
                tps,
                round(tps / r["tp"], 2),
                statistics.median(x["mean_tpot_ms"] for x in tier),
                file=sys.stderr,
            )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

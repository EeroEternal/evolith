"""Check and compare paired JSONL runs from verify_agentic_pressure.py."""

import argparse
import json
from pathlib import Path

from verify_agentic_pressure import check_tier, require, validate


def load_run(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    settings = records[-1]
    require(
        settings.get("verified") is True and settings.get("trial"), "need a verified paired run"
    )
    args = argparse.Namespace(**settings)
    require(args.pressure and args.sync, "need pressure with retention sync")
    stages = {row["stage"]: row for row in records if "stage" in row}
    fillers = [row["filler"] for row in records if "filler" in row]
    (turns,) = [row["turns"] for row in records if "turns" in row]
    require(len(fillers) == 2 and all(f["cached"] == 0 for f in fillers), "invalid pressure inputs")
    require(all(t["cold"]["cached"] == 0 for t in turns), "warm first turn")
    paused, pressure, resumed = (stages[s] for s in ("paused", "pressure", "resumed"))
    validate(args, stages["before"], paused, pressure, turns, resumed, stages["finish"])
    check_tier(args.tier, paused, pressure, resumed, turns)
    hashes = [t["cold"]["request_sha256"] for t in turns] + [f["request_sha256"] for f in fillers]
    warm = [t["warm"] for t in turns]
    return (
        args,
        hashes,
        dict(
            source=path.name,
            resume_seconds=[r["seconds"] for r in warm],
            output_tokens=[r["output"] for r in warm],
            prompt_tokens=[r["prompt"] for r in warm],
            cached_tokens=[r["cached"] for r in warm],
            restored_tokens=resumed["restored"] - pressure["restored"],
            evicted_blocks=pressure["prefix_cache_evictions_total"]
            - paused["prefix_cache_evictions_total"],
            observed_l2_stores=pressure["L2_BlockStored"] - paused["L2_BlockStored"],
            observed_l2_removals=resumed["L2_BlockRemoved"] - pressure["L2_BlockRemoved"],
            resume_hashes=[r["request_sha256"] for r in warm],
        ),
    )


def compare(hbm, dram):
    a, inputs, left = load_run(hbm)
    b, paired, right = load_run(dram)
    require((a.tier, b.tier) == ("hbm", "dram"), "expected HBM then DRAM")
    require(
        (a.model, a.trial, a.agents, a.padding) == (b.model, b.trial, b.agents, b.padding)
        and inputs == paired,
        "mismatched workload",
    )
    require(left["prompt_tokens"] == right["prompt_tokens"], "different resume prompt lengths")
    return dict(
        trial=a.trial,
        model=a.model,
        agents=a.agents,
        inputs_sha256=inputs,
        identical_resume_bodies=left["resume_hashes"] == right["resume_hashes"],
        hbm=left,
        dram=right,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hbm", type=Path)
    parser.add_argument("dram", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.hbm, args.dram), indent=2))

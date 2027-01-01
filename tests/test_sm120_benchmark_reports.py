import json
import runpy
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "docs/benchmarks"


@pytest.mark.parametrize("change", ["seed", "greedy", "missing", "nan"])
def test_reject_unmatched_reports(tmp_path, change):
    compare = runpy.run_path(str(BENCH / "qwen4-tp2-6000d/compare.py"))["compare"]
    data = json.loads((BENCH / "qwen4-6000d-topology/topology.json").read_text())
    for name in ("tp4", "probe"):
        row = data[name]
        root = tmp_path / name
        root.mkdir()
        (root / "image.txt").write_text(row["image"])
        (root / "greedy.txt").write_text("GENERATED_IDS=" + json.dumps(row["greedy"]))
        report = dict(
            engine="xengine",
            world_size=4,
            model="qwen4",
            worker_numa_nodes=row["numa"],
            provenance={"repeats": 4},
            tiers=row["tiers"],
        )
        (root / "metrics.json").write_text(json.dumps(report))
    left, right = tmp_path / "tp4", tmp_path / "probe"
    assert len(compare(left, right)["tiers"]) == 8
    path = right / "metrics.json"
    report = json.loads(path.read_text())
    if change == "seed":
        report["tiers"][0]["seed"] += 1
    elif change == "greedy":
        (right / "greedy.txt").write_text("GENERATED_IDS=" + json.dumps(data["tp8"]["greedy"]))
    elif change == "missing":
        report["tiers"].pop()
    else:
        report["tiers"][0]["mean_tpot_ms"] = float("nan")
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        compare(left, right)

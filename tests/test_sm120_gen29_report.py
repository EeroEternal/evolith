import csv
import json
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen4-sm120-gen29"


def _load_rows():
    with (ROOT / "windows.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def _rate(rows):
    return (
        1000.0
        * sum(int(r["num_prompts"]) * int(r["output_len"]) for r in rows)
        / sum(float(r["wall_time_ms"]) for r in rows)
    )


def test_gen29_windows_pairing_and_pooled_gain():
    rows = _load_rows()
    assert len(rows) == 120
    assert {r["generation"] for r in rows} == {"29"}
    pairs = {}
    for row in rows:
        key = (int(row["card"]), int(row["pair"]))
        pairs.setdefault(key, {}).setdefault(row["arm"], []).append(row)
    assert len(pairs) == 4
    pooled_a, pooled_b = [], []
    for key, arms in sorted(pairs.items()):
        assert set(arms) == {"a", "b"}
        assert len(arms["a"]) == len(arms["b"]) == 15
        ra, rb = _rate(arms["a"]), _rate(arms["b"])
        assert rb > ra, f"expected positive gain in pair {key}"
        pooled_a.append(ra)
        pooled_b.append(rb)
    ga, gb = geometric_mean(pooled_a), geometric_mean(pooled_b)
    assert (round(ga, 2), round(gb, 2)) == (288.28, 299.74)
    assert round((gb / ga - 1) * 100, 2) == 3.98


def test_gen29_phase_attribution():
    data = json.loads((ROOT / "phases.json").read_text())
    assert data["warmup_steps_exact"] == 60
    assert data["non_shifted_windows_exact"] == 13
    phases = data["phases"]
    tot28 = sum(p["gen28_stream_ms"] for p in phases.values())
    tot29 = sum(p["gen29_stream_ms"] for p in phases.values())
    assert round(tot28, 2) == 11709.63
    assert round(tot29, 2) == 11076.45
    assert round((tot29 / tot28 - 1) * 100, 2) == -5.41
    assert phases["draft"]["gen29_stream_ms"] < phases["draft"]["gen28_stream_ms"]

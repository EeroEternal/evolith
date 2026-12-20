import csv
import json
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen4-sm120-gen28"


def _load_rows():
    with (ROOT / "windows.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def _rate(rows):
    return (
        1000.0
        * sum(int(r["num_prompts"]) * int(r["output_len"]) for r in rows)
        / sum(float(r["wall_time_ms"]) for r in rows)
    )


def test_gen28_windows_pairing_and_pooled_gain():
    rows = _load_rows()
    assert len(rows) == 120
    assert {r["generation"] for r in rows} == {"28"}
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
    assert (round(ga, 2), round(gb, 2)) == (276.77, 289.54)
    assert round((gb / ga - 1) * 100, 2) == 4.61


def test_gen28_phase_attribution_and_exact_digests():
    data = json.loads((ROOT / "phases.json").read_text())
    assert data["steps"] == 609
    assert data["digest_mismatches"] == 0
    phases = data["phases"]
    tot27 = sum(p["gen27_stream_ms"] for p in phases.values())
    tot28 = sum(p["gen28_stream_ms"] for p in phases.values())
    assert round(tot27, 2) == 12354.30
    assert round(tot28, 2) == 11709.63
    assert round((tot28 / tot27 - 1) * 100, 2) == -5.22
    assert phases["draft"]["gen28_stream_ms"] < phases["draft"]["gen27_stream_ms"]
    assert phases["verify"]["gen28_stream_ms"] < phases["verify"]["gen27_stream_ms"]

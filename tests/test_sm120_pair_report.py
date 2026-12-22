import csv
import json
import runpy
from pathlib import Path
from statistics import geometric_mean

import pytest

tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/report_sm120_pairs.py"))
analyze = tool["analyze"]
source = tool["DEFAULT"]


def windows(generation):
    with source.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["generation"] == generation]


@pytest.mark.parametrize(("gen", "expected"), [("26", (273.24, 272.64)), ("27", (273.20, 270.99))])
def test_equal_seed_reconstruction(gen, expected):
    data = windows(gen)
    assert len(data) == 120
    pairs, ratios = analyze(reversed(data))
    assert len(pairs) == 4
    assert tuple(round(geometric_mean(v), 2) for v in zip(*pairs, strict=True)) == expected
    assert len(ratios) == 15
    assert all(len(v) == 4 for v in ratios.values())
    assert all(
        sum(int(r["steps"]) for r in data if (r["card"], r["pair"], r["arm"]) == key) == 609
        for key in {(r["card"], r["pair"], r["arm"]) for r in data}
    )


def test_reject_unpaired_or_duplicated_windows():
    data = windows("27")
    for rows in [data[:-1], data + [data[0]], []]:
        with pytest.raises(ValueError):
            analyze(rows)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("wall_time_ms", "nan"),
        ("median_tpot_ms", "0"),
        ("median_ttft_ms", "inf"),
        ("steps", "1"),
        ("seed", "123"),
        ("order", "1"),
    ],
)
def test_reject_corrupt_window(key, value):
    data = windows("27")
    data[0][key] = value
    with pytest.raises(ValueError):
        analyze(data)


def test_phase_summary_is_consistent():
    cards = json.loads(source.with_name("phases.json").read_text())
    assert set(cards) == {"0", "1"}
    totals = tool["phase_totals"](cards)
    assert round(100 * totals["verify"] / sum(totals.values()), 2) == 39.48
    for card in cards.values():
        total = card["total"]
        assert sum(x["steps"] for x in card["by_length"].values()) == total["steps"] == 609
        for phase, values in total["phases"].items():
            rows = [r["phases"][phase] for r in card["by_length"].values() if phase in r["phases"]]
            assert sum(x["n"] for x in rows) == values["n"]
            assert sum(x["stream_us"]["sum"] for x in rows) == pytest.approx(
                values["stream_us"]["sum"]
            )
        buckets = card["verify_buckets"].values()
        assert sum(b["n"] for b in buckets) == total["phases"]["verify"]["n"]
        assert sum(b["sum_ms"] for b in buckets) == pytest.approx(
            total["phases"]["verify"]["stream_us"]["sum"] / 1000
        )


def test_reject_mismatched_phase_counts():
    cards = json.loads(source.with_name("phases.json").read_text())
    cards["0"]["total"]["phases"]["verify"]["n"] -= 1
    with pytest.raises(ValueError, match="phase counts"):
        tool["phase_totals"](cards)

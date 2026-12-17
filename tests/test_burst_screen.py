import json

import pytest

from evolith.zstep.burst_screen import screen_bursts


def batch(key, times, steps=2):
    return dict(batch_id=key, arrivals_ns=times, prefill_steps=steps)


def screen(tmp_path, *batches, budget=5):
    path = tmp_path / "trace.json"
    path.write_text(
        json.dumps(
            dict(
                experiment_sha256="a" * 64,
                batches=batches,
                max_wait_us=10,
                single_request_budget_us=budget,
            )
        )
    )
    return screen_bursts(path)


def test_trace_thresholds_respect_strict_deadlines_and_order(tmp_path):
    rows = [
        batch("a", [0, 4000, 7999]),
        batch("b", [0, 1999]),
        batch("c", [0, 5000]),
        batch("d", [0, 4000, 8000, 10000]),
        batch("e", [0], 1),
        batch("f", [0, 1000], 1),
    ]
    result = screen(tmp_path, *rows)
    assert result["trials"] == screen(tmp_path, *reversed(rows))["trials"]
    assert [(t["gap_us"], t["feasible_split_batches"]) for t in result["trials"]] == [
        (0, 0),
        (2, 1),
        (5, 2),
    ]
    assert [r["reason"] for r in result["batches"]] == [
        "timing_feasible",
        "timing_feasible",
        "single_request_budget",
        "wait_cap",
        "singleton",
        "already_grouped",
    ]


def test_no_wait_budget_retains_only_control(tmp_path):
    assert screen(tmp_path, batch("a", [0, 0]), budget=0)["trials"] == [
        dict(gap_us=0, singleton_wait_us=0, feasible_split_batches=0)
    ]


@pytest.mark.parametrize("times", [[], [1], [0, -1], [0, 3, 2], [0, True], [0, 1.5]])
def test_invalid_offsets(tmp_path, times):
    with pytest.raises(ValueError):
        screen(tmp_path, batch("x", times))


def test_duplicate_batch_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        screen(tmp_path, batch("x", [0]), batch("x", [0]))


def test_threshold_counts_match_direct_strict_gap_check(tmp_path):
    rows = [batch(str(i), [0, i, i + 800]) for i in (0, 999, 1000, 1001, 2000, 2001)]
    result = screen(tmp_path, *rows)
    for trial in result["trials"]:
        gap = trial["gap_us"] * 1000
        assert trial["feasible_split_batches"] == sum(
            all(b < a + gap for a, b in zip(times, times[1:]))
            for times in (row["arrivals_ns"] for row in rows)
        )

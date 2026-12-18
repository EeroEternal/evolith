import json
from itertools import permutations

import pytest

from evolith.xengine.tactic_screen import screen_tactics


def trial(name, times, mismatches=0, unchanged=True):
    return dict(
        tactic=name,
        mismatches=mismatches,
        inputs_unchanged=unchanged,
        durations_us=times,
    )


def shape(*choices):
    return dict(mnk=[3, 4, 5], reference=trial("ref", [100] * 7), candidates=choices)


def evaluate(tmp_path, *shapes):
    p = tmp_path / "observations.json"
    p.write_text(json.dumps(dict(experiment_sha256="f" * 64, shapes=shapes)))
    return screen_tactics(p)


def test_paired_screen_is_order_independent_and_shape_exact(tmp_path):
    choices = [
        trial("slow", [98] * 7),
        trial("b", [97] * 6 + [100]),
        trial("a", [97] * 6 + [101]),
        trial("unstable", [10] * 5 + [100] * 2),
    ]
    first = None
    for order in permutations(choices):
        report = evaluate(tmp_path, shape(*order))
        assert report["diagnostic_only"]
        row, = report["shapes"]
        assert row["mnk"] == (3, 4, 5)
        assert row["proposal"] == "a"
        first = first or row
        assert first == row


def test_fast_incorrect_trials_cannot_win(tmp_path):
    row = shape(trial("error", [1] * 7, 1), trial("write", [2] * 7, unchanged=False))
    other = dict(shape(trial("fast", [3] * 7)), mnk=[4, 4, 5])
    a, b = evaluate(tmp_path, other, row)["shapes"]
    assert a["proposal"] is None and b["proposal"] == "fast"
    assert all(t["status"] == "invalid_output_or_input" for t in a["trials"])


def test_invalid_or_unpaired_measurements_raise(tmp_path):
    valid = trial("x", [1] * 7)
    row = shape(valid)
    for shapes in [
        [row, row],
        [shape(valid, valid)],
        [shape(dict(valid, tactic="ref"))],
        [dict(row, reference=dict(valid, tactic="ref", mismatches=1))],
        [dict(row, mnk=[True, 2, 3])],
        [shape(trial("x", [1] * 8))],
        [shape(trial("x", [1] * 6))],
        [shape(trial("x", [1] * 6 + [float("nan")]))],
        [shape(trial("x", [0] * 7))],
        [shape(dict(valid, mismatches=-1))],
        [shape(dict(valid, inputs_unchanged=1))],
    ]:
        with pytest.raises(ValueError):
            evaluate(tmp_path, *shapes)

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


def shape(*choices, **overrides):
    base = dict(
        mnk=[3, 4, 5],
        input_dtype="bf16",
        weight_dtype="bf16",
        output_dtype="bf16",
        accum_dtype="fp32",
        quant_format="none",
        epilogue="none",
        layout="row_major_col_major",
        graph_mode="cuda_graph_replay",
        alignment_bytes=16,
        reference=trial("ref", [100] * 7),
        candidates=list(choices),
    )
    base.update(overrides)
    return base


def evaluate(tmp_path, *shapes, **exp_overrides):
    p = tmp_path / "observations.json"
    payload = dict(
        experiment_sha256="f" * 64,
        hardware="rtx-5090-sm120",
        source_rev="934490fc",
        toolchain="cuda-13.2-torch-2.10",
        shapes=list(shapes),
    )
    payload.update(exp_overrides)
    p.write_text(json.dumps(payload))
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
        assert report["schema"] == "gemm-tactic-screen-v2"
        assert report["diagnostic_only"]
        assert report["hardware"] == "rtx-5090-sm120"
        row, = report["shapes"]
        assert row["mnk"] == (3, 4, 5)
        assert row["identity"]["output_dtype"] == "bf16"
        assert row["identity"]["row_stride"] == 5
        assert row["identity"]["out_stride"] == 4
        assert len(row["identity_sha256"]) == 64
        assert row["proposal"] == "a"
        first = first or row
        assert first == row


def test_same_mnk_distinct_output_dtype_and_epilogue_stay_isolated(tmp_path):
    bf16_row = shape(trial("bf16_fast", [80] * 7), output_dtype="bf16", epilogue="none")
    fp16_row = shape(trial("fp16_bad", [50] * 7, mismatches=1), output_dtype="fp16", epilogue="none")
    bias_row = shape(trial("bias_fast", [85] * 7), output_dtype="bf16", epilogue="bias")
    report = evaluate(tmp_path, fp16_row, bias_row, bf16_row)
    rows = report["shapes"]
    assert len(rows) == 3
    assert len({r["identity_sha256"] for r in rows}) == 3
    by_pair = {(r["identity"]["output_dtype"], r["identity"]["epilogue"]): r for r in rows}
    assert by_pair[("bf16", "none")]["proposal"] == "bf16_fast"
    assert by_pair[("bf16", "bias")]["proposal"] == "bias_fast"
    assert by_pair[("fp16", "none")]["proposal"] is None


def test_fast_incorrect_trials_cannot_win(tmp_path):
    row = shape(trial("error", [1] * 7, 1), trial("write", [2] * 7, unchanged=False))
    other = shape(trial("fast", [3] * 7), mnk=[4, 4, 5])
    a, b = evaluate(tmp_path, other, row)["shapes"]
    assert a["proposal"] is None and b["proposal"] == "fast"
    assert all(t["status"] == "invalid_output_or_input" for t in a["trials"])


def test_invalid_or_unpaired_measurements_raise(tmp_path):
    valid = trial("x", [1] * 7)
    row = shape(valid)
    for shapes in [
        [row, row],
        [row, shape(valid, row_stride=5, out_stride=4)],
        [shape(valid, valid)],
        [shape(dict(valid, tactic="ref"))],
        [dict(row, reference=dict(valid, tactic="ref", mismatches=1))],
        [dict(row, mnk=[True, 2, 3])],
        [shape(valid, output_dtype="int8")],
        [shape(valid, epilogue="unknown")],
        [shape(valid, alignment_bytes=12)],
        [shape(valid, row_stride=4)],
        [shape(valid, out_stride=3)],
        [shape(trial("x", [1] * 8))],
        [shape(trial("x", [1] * 6))],
        [shape(trial("x", [1] * 6 + [float("nan")]))],
        [shape(trial("x", [0] * 7))],
        [shape(dict(valid, mismatches=-1))],
        [shape(dict(valid, inputs_unchanged=1))],
    ]:
        with pytest.raises(ValueError):
            evaluate(tmp_path, *shapes)

    for bad_exp in [
        dict(hardware="   "),
        dict(source_rev=""),
        dict(toolchain=""),
    ]:
        with pytest.raises(ValueError):
            evaluate(tmp_path, row, **bad_exp)

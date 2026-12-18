"""Analytic FA4 rows, including subnormal and cancellation boundaries."""

import json
import math
import struct

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.formal import verify_fa4_row_checks
from evolith.formal.triton_audit import build_triton_evolution_audit_bundle
from evolith.zstep.gates import _check_lachesis_contracts_in_payload


def _fp32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _row():
    # Two logits in base 2 give weights 1 and 2, so the output is exactly 1.
    return dict(
        query=[1] + [0] * 127,
        keys=[[0] * 128, [1] * 128],
        values=[[-1] * 128, [2] * 128],
        scale_log2=1,
        candidate_output=[1] * 128,
        candidate_lse=_fp32(math.log(3)),
    )


def _check(row):
    return verify_fa4_row_checks([row], output_dtype="fp16", max_reduction_depth=8192)


def test_fa4_weighted_row_and_last_column():
    row = _row()
    assert _check(row).passed
    row["candidate_output"][-1] = 1 + 2**-9
    assert _check(row).passed
    row["candidate_output"][-1] = 1 + 2**-8
    assert "candidate_output[127]" in _check(row).violations[0]


@pytest.mark.parametrize(
    "override",
    [
        {"keys": []},
        {"keys": [[0] * 127] * 2},
        {"values": [[0] * 128]},
        {"query": [True] * 128},
        {"query": [1 + 2**-11] * 128},
        {"values": [[32800] * 128] * 2},
        {"candidate_output": [float("nan")] * 128},
        {"candidate_lse": float("inf")},
        {"candidate_lse": math.log(3)},
        {"candidate_lse": _fp32(math.log2(3))},
        {"scale_log2": 0},
        {"scale_log2": -1},
        {"scale_log2": 1 + 2**-24},
        {"kappa": 0},
    ],
)
def test_fa4_bad_rows(override):
    assert not _check(_row() | override).passed


def test_fa4_subnormal_charge_exact_budget_and_extreme_scores():
    for sign in (-1, 1):
        row = _row() | dict(
            query=[sign * 8] * 128,
            keys=[[1] * 128],
            values=[[1] * 128],
            candidate_lse=_fp32(sign * 1024 * math.log(2)),
        )
        assert _check(row).passed
        # One extra subnormal raises the charge above 1024 despite cancellation.
        row.update(query=[8] * 126 + [16, -(2**-24)])
        assert "kappa" in _check(row).violations[0]
    row.update(query=[2**-24] * 128, scale_log2=2**17, candidate_lse=_fp32(math.log(2)))
    assert _check(row).passed
    row["scale_log2"] += 1
    assert "kappa" in _check(row).violations[0]


def test_fa4_second_block_and_cancellation():
    row = _row() | dict(
        keys=[[0] * 128] * 129,
        values=[[1] * 128, [-1] * 128] * 64 + [[0] * 128],
        candidate_output=[0] * 128,
        candidate_lse=_fp32(math.log(129)),
    )
    report = _check(row)
    assert report.passed
    row["candidate_output"][0] = 2**-10
    expected = (3 / 2048 + 2 / 2**17) * 128 / 129 + 10 / 2**20 + 2**-25
    assert _check(row).max_bound_utilization == pytest.approx(2**-10 / expected)
    row["candidate_output"][0] = 2**-9
    assert not _check(row).passed


def test_fa4_bundle_and_gate_recheck():
    source = "@triton.jit\ndef kernel(x, out_ptr):\n    tl.store(out_ptr, tl.load(x))\n"
    args = dict(
        incumbent_triton_source=source,
        candidate_triton_source=source,
        output_dtype="fp16",
        require_compiled_ptx=False,
    )
    sample = _row()
    bundle = build_triton_evolution_audit_bundle(**args, fa4_row_checks=[sample])
    sample["keys"][0][0] = 100
    assert bundle.passed, bundle.violations
    payload = json.loads(json.dumps(bundle.gate_payload))
    reasons = []
    _check_lachesis_contracts_in_payload(payload, reasons)
    assert not reasons
    _check_lachesis_contracts_in_payload(payload, reasons, max_reduction_depth=1)
    assert any("TL-07" in reason for reason in reasons)
    for bad in ([], None, [_row(), _row() | {"candidate_lse": 0}]):
        reasons = []
        _check_lachesis_contracts_in_payload(payload | {"fa4_row_checks": bad}, reasons)
        assert any("TL-07" in reason for reason in reasons)
    payload["reduction_layout_audit"]["output_dtype"] = "bf16"
    reasons = []
    _check_lachesis_contracts_in_payload(payload, reasons)
    assert any("TL-07" in reason for reason in reasons)
    failed = build_triton_evolution_audit_bundle(
        **args, fa4_row_checks=[_row() | {"candidate_lse": 0}]
    )
    assert failed.gate_payload["kernel_audit_passed"] is False


def test_fa4_measurements_cli(tmp_path):
    source = tmp_path / "kernel.py"
    source.write_text("@triton.jit\ndef kernel(x, out_ptr):\n    tl.store(out_ptr, tl.load(x))\n")
    measurements = tmp_path / "measurements.json"
    output = tmp_path / "gate.json"
    args = [
        "zstep-build-kernel-audit",
        "--incumbent-source",
        str(source),
        "--candidate-source",
        str(source),
        "--allow-missing-ptx",
        "--output-dtype",
        "fp16",
        "--measurements-json",
        str(measurements),
        "--output-gate-json",
        str(output),
    ]
    runner = CliRunner()
    for rows in (None, [], [_row() | {"candidate_lse": 1}]):
        measurements.write_text(json.dumps({"fa4_row_checks": rows}))
        result = runner.invoke(app, args)
        assert result.exit_code != 0
        assert not output.exists()
    measurements.write_text(json.dumps({"fa4_row_checks": [_row()]}))
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["fa4_row_checks"] == [_row()]


def test_lachesis_host_witness_and_range_end():
    # Proofs/FA4/Output/HostWitness.lean fills all input bytes with 0x38.
    v = 135 / 256
    score = 18225 / 512
    row = dict(
        query=[v] * 128,
        keys=[[v] * 128],
        values=[[v] * 128],
        scale_log2=1,
        candidate_output=[v + 2**-11] * 128,
        candidate_lse=_fp32(score * math.log(2)),
    )
    bound = (3 / 2048 + (1 + score) / 2**17 + 5 / 2**20) * v + 2**-25
    assert _check(row).max_bound_utilization == pytest.approx(2**-11 / bound)
    # RangeEnd.lean has a finite, positive scale but no qualifying row.
    row.update(
        query=[1 / 64] * 128,
        keys=[[1] * 128],
        values=[[1] * 128],
        scale_log2=2**127,
        candidate_output=[1] * 128,
        candidate_lse=0,
    )
    assert "kappa" in _check(row).violations[0]

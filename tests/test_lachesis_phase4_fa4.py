"""Analytic FA4 rows, including subnormal and cancellation boundaries."""

import json
import math
import struct

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.formal import verify_fa4_row_checks
from evolith.formal.triton_audit import build_triton_evolution_audit_bundle
from evolith.xengine.gates import _check_lachesis_contracts_in_payload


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
        "xengine-build-kernel-audit",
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


def test_fa4_digest_binds_decoded_inputs_only():
    sample = _row()
    digest = _check(sample).inputs_sha256
    assert digest and len(digest) == 64
    assert _check(sample | {"scale_log2": 1.0}).inputs_sha256 == digest
    assert _check(sample | {"candidate_output": [1 + 2**-10] * 128}).inputs_sha256 == digest
    for name in ("query", "keys", "values"):
        changed = _row()
        if name == "query":
            changed[name][-1] = -0.0
        elif name == "keys":
            changed[name][0][-1] = 1
        else:
            changed[name][0][-1] = -1 + 2**-11
        report = _check(changed)
        assert report.passed and report.inputs_sha256 != digest
    for invalid in (True, None, float("nan"), 0):
        assert not verify_fa4_row_checks(
            [sample], output_dtype="fp16", max_reduction_depth=invalid
        ).passed


def test_fa4_trusted_rows_required_in_hot_and_parity(tmp_path):
    from evolith.xengine.gates import diagnose_parity_report, evaluate_hot_prescreen

    first = _row()
    second = _row()
    second["keys"][0][-1] = 2
    rows = [first, second]
    digest = verify_fa4_row_checks(
        rows, output_dtype="fp16", max_reduction_depth=8192
    ).inputs_sha256
    assert digest
    path = tmp_path / "probe.json"
    payload = dict(
        geomean_speedup=1.05,
        max_abs_err=0.001,
        triton_recompilations=0,
        cases=[
            {
                "name": "prime_squares_table",
                **{
                    f"{mode}_match": {"exact_token_match_rate": 1.0}
                    for mode in ("single", "chunked", "batched")
                },
            }
        ],
        reduction_layout_audit=dict(
            incumbent_layout="serial", candidate_layout="serial", output_dtype="fp16"
        ),
    )
    for samples in (rows, None, [first], [second, first], [first, first], rows + [first]):
        path.write_text(
            json.dumps(payload if samples is None else payload | {"fa4_row_checks": samples})
        )
        hot = evaluate_hot_prescreen(path, fa4_inputs_sha256=digest)
        parity = diagnose_parity_report(path, fa4_inputs_sha256=digest)
        assert hot.passed == (samples is rows), hot.reasons
        assert parity["passed"] == (samples is rows), parity["reasons"]
        if samples is not rows:
            assert any("TL-07" in msg for msg in hot.reasons)
            assert any("TL-07" in msg for msg in parity["reasons"])


def test_fa4_task_pin_cannot_be_removed(tmp_path):
    from evolith.xengine.gates import (
        build_gate_contract,
        evaluate_screen,
        validate_monotonic_gate_contract,
    )
    from evolith.xengine.task import XEngineRSITask

    args = dict(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
    )
    with pytest.raises(ValueError):
        XEngineRSITask(**args, fa4_inputs_sha256="invalid")
    task = XEngineRSITask(**args, fa4_inputs_sha256="a" * 64)
    pinned, digest = build_gate_contract(task)
    for replacement in (None, "b" * 64):
        changed, new_digest = build_gate_contract(
            XEngineRSITask(**args, fa4_inputs_sha256=replacement)
        )
        assert digest != new_digest
        assert not validate_monotonic_gate_contract(pinned, changed)[0]
    screen = evaluate_screen(tmp_path / "metrics.json", None, task)
    assert any("TL-07" in msg for msg in screen.reasons)

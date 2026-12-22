"""Fresh FA4 batch, end-to-end dispatch and optimizer numerical controls."""

import json
import math
import struct

import pytest

from evolith.formal.adam import verify_adam_checks
from evolith.formal.triton_audit import build_triton_evolution_audit_bundle
from evolith.xengine.fa4_execution import check_fa4_execution
from evolith.xengine.fa4_model import validate_dispatch
from evolith.xengine.fa4_probe import challenge_inputs, output_digest
from evolith.xengine.gates import (
    _check_lachesis_contracts_in_payload,
    build_gate_contract,
    validate_monotonic_gate_contract,
)
from evolith.xengine.task import XEngineRSITask


def task(root, **options):
    spec = dict(entrypoint="xengine_worker.attention:forward", keys=1, batch_invariance=True)
    return XEngineRSITask(project_root=root, source_repo=root, fa4_execution=spec | options)


def batch_response(req):
    q, k, v = challenge_inputs(req["seed"], 1)
    outputs = []
    for row in q:
        score = sum(a * b for a, b in zip(row, k[0], strict=True)) / 8
        outputs.append([v[0], struct.unpack("f", struct.pack("f", score))[0]])
    return dict(
        seed=req["seed"],
        source_hash=req["source_hash"],
        outputs=outputs,
        batch_digests=dict.fromkeys(("repeat", "first", "last"), output_digest(outputs)),
    )


def test_fresh_batch_controls(tmp_path):
    spec = task(tmp_path)
    assert not check_fa4_execution(spec, "a" * 64, batch_response, tmp_path)
    for key in ("repeat", "first", "last"):

        def altered(req, _key=key):
            result = batch_response(req)
            result["batch_digests"][_key] = "0" * 64
            return result

        assert check_fa4_execution(spec, "a" * 64, altered, tmp_path)
    assert output_digest([([0.0] * 128, 0.0)]) != output_digest([([-0.0] * 128, 0.0)])
    assert output_digest([([0.0] * 128, 0.0)]) != output_digest([([0.0] * 128, -0.0)])


def model_spec():
    return dict(
        weights_sha256="a" * 64, config_sha256="b" * 64, layers=2, prompt_ids=[1, 2, 3], steps=2
    )


def test_contract_pins_batch_and_model(tmp_path):
    def contract(**changes):
        return build_gate_contract(
            task(tmp_path, **(dict(mode="bf16_causal", model_check=model_spec()) | changes))
        )[0]

    original = json.loads(json.dumps(contract()))
    assert validate_monotonic_gate_contract(original, contract())[0]
    for edit in (
        dict(batch_invariance=False),
        dict(model_check=None),
        dict(model_check=model_spec() | {"weights_sha256": "c" * 64}),
        dict(model_check=model_spec() | {"prompt_ids": [2, 3]}),
    ):
        assert not validate_monotonic_gate_contract(original, contract(**edit))[0]
    with pytest.raises(ValueError):
        task(tmp_path, model_check=model_spec())


def test_real_dispatch_requires_every_layer_and_cuda_launch():
    spec = model_spec()
    report = dict(
        config_sha256=spec["config_sha256"],
        weights_sha256=spec["weights_sha256"],
        reference=[9, 8],
        candidate=[9, 8],
        max_logit_drift=0.1,
        calls=[[0, 0, 3, 3], [0, 1, 3, 3], [1, 0, 1, 4], [1, 1, 1, 4]],
        launches_per_call=[1] * 4,
        cuda_kernels={"FlashAttentionForwardSm120": 4},
    )
    request = dict(model_check=spec, max_logit_drift=1.0)
    validate_dispatch(report, request)
    for change in (
        dict(reference=[9, 7]),
        dict(config_sha256=None),
        dict(weights_sha256="b" * 64),
        dict(calls=report["calls"][:-1]),
        dict(calls=report["calls"][::-1]),
        dict(cuda_kernels={"FlashAttentionForwardSm120": 3}),
        dict(cuda_kernels={"other": 4}),
        dict(max_logit_drift=math.nan),
        dict(max_logit_drift=1.1),
        dict(launches_per_call=[0, 2, 1, 1]),
        dict(candidate=[9, 8.0]),
    ):
        with pytest.raises(ValueError):
            validate_dispatch(report | change, request)


def sample():
    return dict(
        mode="adamw",
        p=2,
        m=0,
        v=0,
        g=1,
        beta1=0,
        beta2=0,
        correction1=1,
        correction2=1,
        epsilon=1,
        rate=0.5,
        decay=0.5,
        output=dict(p=1.25, m=1, v=1),
    )


def test_decay_modes_and_zero():
    assert verify_adam_checks([sample()]).passed
    l2 = sample() | dict(mode="l2")
    assert not verify_adam_checks([l2]).passed
    l2["output"] = dict(p=struct.unpack("f", struct.pack("f", 5 / 3))[0], m=2, v=4)
    assert verify_adam_checks([l2]).passed
    zero = sample() | dict(g=0, output=dict(p=1.5, m=0, v=0))
    assert verify_adam_checks([zero]).passed
    assert not verify_adam_checks([zero | {"epsilon": 0}]).passed


@pytest.mark.parametrize(
    "change",
    [
        {"p": True},
        {"m": 0.1},
        {"g": math.inf},
        {"v": math.nan},
        {"mode": "other"},
        {"correction1": 0},
        {"correction2": -1},
        {"g": 2**-80},
        {"g": 2**70},
        {"beta2": 2},
        {"epsilon": -1},
    ],
)
def test_adam_domain(change):
    assert not verify_adam_checks([sample() | change]).passed


def test_optimizer_bundle_and_independent_replay():
    source = "@triton.jit\ndef kernel(x, out_ptr):\n    tl.store(out_ptr, tl.load(x))\n"
    args = dict(
        incumbent_triton_source=source, candidate_triton_source=source, require_compiled_ptx=False
    )
    assert not build_triton_evolution_audit_bundle(**args, adam_checks=[sample()]).passed
    bundle = build_triton_evolution_audit_bundle(
        **args, output_dtype="fp32", adam_checks=[sample()]
    )
    assert bundle.passed, bundle.violations
    reasons = []
    _check_lachesis_contracts_in_payload(bundle.gate_payload, reasons)
    assert not reasons
    for field in ("p", "m", "v"):
        bad = sample()
        bad["output"][field] = 0
        reasons = []
        _check_lachesis_contracts_in_payload(bundle.gate_payload | {"adam_checks": [bad]}, reasons)
        assert any("TL-11" in reason for reason in reasons)


def test_missing_model_report_rejected_after_valid_batch(tmp_path):
    spec = task(tmp_path, mode="bf16_causal", model_check=model_spec())

    def missing(req):
        response = batch_response(req)
        # One KV token for four causal queries leaves three fully masked rows.
        response["outputs"][:3] = [[[0.0] * 128, "-inf"] for _ in range(3)]
        response["batch_digests"] = dict.fromkeys(
            ("repeat", "first", "last"), output_digest(response["outputs"])
        )
        return response

    errors = check_fa4_execution(spec, "a" * 64, missing, tmp_path)
    assert len(errors) == 1 and "TL-10" in errors[0], errors
    receipt = json.loads(next(tmp_path.glob("fa4-execution-*.json")).read_text())
    assert not receipt["passed"] and "response" not in receipt

"""FA4Clc numerical premises and grouped-query execution controls."""

import math
import struct

import pytest

from evolith.formal.fa4 import verify_fa4_row_checks
from evolith.xengine.fa4_execution import check_fa4_execution
from evolith.xengine.fa4_probe import challenge_inputs
from evolith.xengine.gates import build_gate_contract, validate_monotonic_gate_contract
from evolith.xengine.task import XEngineRSITask


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def row():
    return dict(
        query=[0] * 128,
        keys=[[0] * 128] * 2,
        values=[[1] * 128, [3] * 128],
        query_index=0,
        query_length=2,
        scale_log2=1,
        candidate_output=[1] * 128,
        candidate_lse=0,
    )


def check(**changes):
    return verify_fa4_row_checks([row() | changes], output_dtype="bf16", max_reduction_depth=8192)


def test_right_alignment_and_sentinel():
    assert check().passed
    assert check(query_length=1, candidate_output=[2] * 128, candidate_lse=fp32(math.log(2))).passed
    assert not check(query_index=1).passed
    empty = dict(query_length=3, candidate_output=[0] * 128, candidate_lse="-inf")
    assert check(**empty).passed
    for k, v in (
        ("candidate_lse", 0),
        ("candidate_lse", float("-inf")),
        ("candidate_output", [2**-133] * 128),
    ):
        assert not check(**(empty | {k: v})).passed
    assert not check(candidate_lse="-inf").passed


@pytest.mark.parametrize(
    "override",
    [
        {"query_index": True},
        {"query_length": False},
        {"query_index": -1},
        {"query_index": 2},
        {"query_length": 2**31 - 1},
        {"query": [2**17] * 128},
        {"query": [2**-134] * 128},
        {"keys": [[0] * 128, [2**17] * 128]},
        {"values": [[1] * 128, [2**16] * 128]},
        {"candidate_output": [1 + 2**-8] * 128},
        {"candidate_lse": float("nan")},
    ],
)
def test_bf16_premises_include_masked_inputs(override):
    assert not check(**override).passed


def test_clc_tile_visits_and_masked_tail_digest():
    # The first row retains one key but the tile visits two blocks.
    mat = dict(
        query_length=257,
        keys=[[0] * 128] * 257,
        values=[[1] * 128] * 257,
        candidate_output=[1 + 2**-7] * 128,
    )
    result = check(**mat)
    assert result.passed
    bound = 9 / 1024 + 2 / 2**17 + 10 / 2**23 + 2**-134
    assert result.max_bound_utilization == pytest.approx(2**-7 / bound, rel=1e-12)
    changed = check(**(mat | {"values": [[1] * 128] * 256 + [[2] * 128]}))
    assert changed.passed and result.inputs_sha256 != changed.inputs_sha256
    assert not check(**(mat | {"candidate_output": [1 + 2**-6] * 128})).passed


def test_clc_witness_and_budget_floor():
    v = 191 / 256
    scale = struct.unpack("<f", struct.pack("<I", 0x3E0293EE))[0]
    assert check(
        query=[v] * 128,
        keys=[[v] * 128] * 2,
        values=[[v] * 128] * 2,
        candidate_output=[v] * 128,
        scale_log2=scale,
        candidate_lse=fp32(scale * 128 * v * v * math.log(2)),
    ).passed
    # Nonzero bf16 subnormals are charged as 2^-126; the signed score is smaller.
    args = dict(
        query=[2**-133] * 128,
        keys=[[1] * 128] * 2,
        scale_log2=2**127,
        candidate_lse=fp32(2 * math.log(2)),
    )
    assert check(**args).passed
    assert not check(**(args | {"keys": [[8] * 128] * 2})).passed
    # The minimum column maximum covers tiny absolute errors even on all-zero V.
    assert check(values=[[0] * 128] * 2, candidate_output=[2**-127] * 128).passed
    assert not check(values=[[0] * 128] * 2, candidate_output=[2**-120] * 128).passed


def make_task(tmp_path, **opts):
    spec = dict(
        entrypoint="xengine_worker.attention:forward",
        keys=1,
        mode="bf16_causal",
        query_heads=4,
        kv_heads=2,
    )
    return XEngineRSITask(project_root=tmp_path, source_repo=tmp_path, fa4_execution=spec | opts)


def test_gqa_group_mapping_and_causal_rows(tmp_path):
    task = make_task(tmp_path)

    def respond(req, swap=False):
        q, k, v = challenge_inputs(req["seed"], 1, 4, 2)
        pairs = []
        for i, query in enumerate(q):
            head = (i % 4) // 2 ^ int(swap)
            score = sum(a * b for a, b in zip(query, k[head], strict=True)) * 0.125
            pairs.append([[0] * 128, "-inf"] if i < 12 else [v[head], fp32(score)])
        return dict(seed=req["seed"], source_hash=req["source_hash"], outputs=pairs)

    assert not check_fa4_execution(task, "a" * 64, respond, tmp_path)
    assert check_fa4_execution(task, "a" * 64, lambda req: respond(req, True), tmp_path)
    assert len(list(tmp_path.glob("fa4-execution-*.json"))) == 2


def test_gqa_config_is_locked(tmp_path):
    original, _ = build_gate_contract(make_task(tmp_path))
    for changes in (dict(mode="fp16"), dict(kv_heads=1), dict(query_heads=6)):
        changed, _ = build_gate_contract(make_task(tmp_path, **changes))
        assert not validate_monotonic_gate_contract(original, changed)[0]
    for changes in (dict(kv_heads=3), dict(query_heads=True), dict(mode="bf16")):
        with pytest.raises(ValueError):
            make_task(tmp_path, **changes)
    old, _ = build_gate_contract(make_task(tmp_path, mode="fp16", query_heads=1, kv_heads=1))
    assert set(old["fa4_execution"]) == {"keys", "entrypoint", "image"}


def test_bf16_gates_require_geometry_and_bind_masked_tail():
    from evolith.formal.triton_audit import build_triton_evolution_audit_bundle
    from evolith.xengine.gates import _check_lachesis_contracts_in_payload

    source = "@triton.jit\ndef kernel(x, out_ptr):\n    tl.store(out_ptr, tl.load(x))\n"
    sample = row() | dict(query_length=3, candidate_output=[0] * 128, candidate_lse="-inf")
    bundle = build_triton_evolution_audit_bundle(
        incumbent_triton_source=source,
        candidate_triton_source=source,
        output_dtype="bf16",
        require_compiled_ptx=False,
        fa4_row_checks=[sample],
    )
    assert bundle.passed, bundle.violations
    digest = check(**sample).inputs_sha256
    assert digest
    reasons = []
    _check_lachesis_contracts_in_payload(bundle.gate_payload, reasons, fa4_inputs_sha256=digest)
    assert not reasons
    for change in ({"query_length": 4}, {"keys": [[1] * 128] * 2}, {"candidate_lse": 0}):
        reasons = []
        _check_lachesis_contracts_in_payload(
            bundle.gate_payload | {"fa4_row_checks": [sample | change]},
            reasons,
            fa4_inputs_sha256=digest,
        )
        assert any("TL-07" in msg for msg in reasons)


def test_causal_prefix_and_visits_across_query_tile_boundaries():
    from evolith.formal.fa4 import _causal_counts

    for keys in (1, 2, 127, 128, 129, 255, 256, 257, 513, 8192):
        for length in (1, 4, 127, 128, 129, 255, 256, 257, 511, 512, 513):
            # For each tile, use the number of
            # queries still to come to locate the right-aligned diagonal.
            for start in range(0, length, 256):
                stop = min(start + 256, length)
                tile_keys = keys - (length - stop)
                expected_visits = max(1, math.ceil(tile_keys / 128))
                for position in range(start, stop):
                    suffix = length - position - 1
                    assert _causal_counts(length, position, keys) == (
                        max(0, keys - suffix),
                        expected_visits,
                    )

"""evolith#51 week-1: policy execution evidence verdict and pre-registered stall gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.xengine.execution_evidence import (
    NEGATIVE_CONTROL_BASELINE_ONLY,
    NEGATIVE_CONTROL_MISSING_RANK,
    NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS,
    ExpectedRegimeHit,
    evaluate_policy_execution_evidence,
)
from evolith.xengine.stall_gate import (
    HotScreenAgreementSpec,
    StallGateSpec,
    compute_stall_round,
    evaluate_hot_screen_agreement,
    evaluate_stall_gate,
    load_preregistered_contract,
    verify_stall_gate_contract,
)

REPO = Path(__file__).resolve().parents[1]
CONTRACT = REPO / "src" / "evolith" / "xengine" / "contracts" / "issue51_preregistered_gates.json"
OP = "all_reduce_prefill"


def _resolution(regime: str, *, matched: bool, resolved: str, executed: str, ranks=(0, 1, 2, 3), stage="serving", calls_per_rank=5):
    return {
        "op_name": OP,
        "phase": "prefill",
        "stage": stage,
        "regime": regime,
        "policy_id": "pw-1",
        "rule_matched": matched,
        "resolved_backend": resolved,
        "default_backend": "shm_v5_pxb",
        "executed_backend": executed,
        "calls": calls_per_rank * len(ranks),
        "ranks": list(ranks),
        "calls_by_rank": {str(r): calls_per_rank for r in ranks},
    }


def _merged(**over):
    base = {
        "schema_version": "xengine.exec_audit.merged.v2",
        "world_size": 4,
        "ranks_merged": [0, 1, 2, 3],
        "rank_coverage_complete": True,
        "missing_ranks": [],
        "policy_audit": {"policy_id": "pw-1", "applied": True, "fallback_reason": ""},
        "policy_audit_consistent": True,
        "dispatch_divergence": [],
        "policy_resolutions": [
            _resolution("tokens<=4096", matched=True, resolved="shm_v5_pxb", executed="shm_v5_pxb"),
            _resolution("tokens>4096", matched=True, resolved="nccl", executed="nccl"),
            _resolution("tokens>65536", matched=False, resolved="shm_v5_pxb", executed="shm_v5_pxb"),
        ],
    }
    base.update(over)
    return base


EXPECTED = [
    ExpectedRegimeHit(op_name=OP, regime="tokens<=4096", expected_backend="shm_v5_pxb"),
    ExpectedRegimeHit(op_name=OP, regime="tokens>4096", expected_backend="nccl"),
    ExpectedRegimeHit(op_name=OP, regime="tokens>65536", expected_backend="shm_v5_pxb", expect_rule_match=False),
]


def _verdict(merged, **kw):
    return evaluate_policy_execution_evidence(
        merged, expected_world_size=4, target_ops=[OP], expected_policy_id="pw-1", expected_regimes=EXPECTED, **kw
    )


def test_verified_when_both_regimes_hit_and_unmatched_falls_back() -> None:
    v = _verdict(_merged())
    assert v.verdict == "verified" and v.promotable, v.reasons
    assert v.serving_policy_calls_by_rank == {"0": 15, "1": 15, "2": 15, "3": 15}


def test_negative_control_zero_target_requests() -> None:
    only_init = [
        _resolution("tokens>4096", matched=True, resolved="nccl", executed="nccl", stage="init_registration"),
        _resolution("tokens>4096", matched=True, resolved="nccl", executed="nccl", stage="graph_capture"),
    ]
    for res in ([], only_init):
        v = _verdict(_merged(policy_resolutions=res))
        assert v.verdict == "unverified" and not v.promotable
        assert NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS in v.negative_controls_triggered


@pytest.mark.parametrize(
    "over",
    [
        {"ranks_merged": [0, 1, 2], "rank_coverage_complete": False, "missing_ranks": [3]},
        {"world_size": 2, "ranks_merged": [0, 1]},
        {"schema_version": "xengine.exec_audit.v1"},  # legacy rank-0-only merge
    ],
)
def test_negative_control_missing_participating_rank(over) -> None:
    v = _verdict(_merged(**over))
    assert not v.promotable
    assert NEGATIVE_CONTROL_MISSING_RANK in v.negative_controls_triggered


def test_rank_silent_on_serving_path_is_missing_rank() -> None:
    res = [
        _resolution("tokens<=4096", matched=True, resolved="shm_v5_pxb", executed="shm_v5_pxb", ranks=(0, 1, 2)),
        _resolution("tokens>4096", matched=True, resolved="nccl", executed="nccl", ranks=(0, 1, 2)),
    ]
    v = evaluate_policy_execution_evidence(_merged(policy_resolutions=res), expected_world_size=4, target_ops=[OP])
    assert NEGATIVE_CONTROL_MISSING_RANK in v.negative_controls_triggered
    assert not v.promotable


@pytest.mark.parametrize(
    "over",
    [
        {"policy_audit": None},
        {"policy_audit": {"policy_id": "pw-1", "applied": False, "fallback_reason": "fingerprint_mismatch"}},
        {"policy_audit_consistent": False},
        {
            "policy_resolutions": [
                _resolution("tokens<=4096", matched=True, resolved="shm_v5_pxb", executed="shm_v5_pxb"),
                _resolution("tokens>65536", matched=False, resolved="shm_v5_pxb", executed="shm_v5_pxb"),
            ]
        },
    ],
)
def test_negative_control_baseline_only(over) -> None:
    v = evaluate_policy_execution_evidence(_merged(**over), expected_world_size=4, target_ops=[OP])
    assert not v.promotable
    assert NEGATIVE_CONTROL_BASELINE_ONLY in v.negative_controls_triggered


def test_resolved_but_not_executed_and_divergence_fail_closed() -> None:
    res = [
        _resolution("tokens<=4096", matched=True, resolved="shm_v5_pxb", executed="shm_v5_pxb"),
        _resolution("tokens>4096", matched=True, resolved="nccl", executed="shm_v5_pxb"),
    ]
    v = _verdict(_merged(policy_resolutions=res))
    assert not v.promotable and any("executed" in r for r in v.reasons)
    div = [{"op_name": OP, "stage": "serving", "executed_by_rank": {"0": ["nccl"], "3": ["shm_v5_pxb"]}}]
    v2 = _verdict(_merged(dispatch_divergence=div))
    assert not v2.promotable and any("divergence" in r for r in v2.reasons)


# ---------------------------------------------------------------- stall gate


def _spec(**over) -> StallGateSpec:
    stall, _, _ = load_preregistered_contract(CONTRACT)
    return stall.model_copy(update=over) if over else stall


def _round(n_short=100, n_long=10, stall_every=0, gap_s=0.02, stall_s=1.5, tokens=64):
    lens, itls, ttfts, errs = [], [], [], []
    for i in range(n_short):
        g = [gap_s] * tokens
        if stall_every and i % stall_every == 0:
            g[5] = stall_s
        lens.append(1024)
        itls.append(g)
        ttfts.append(0.2)
        errs.append("")
    for _ in range(n_long):
        lens.append(100_000)
        itls.append([gap_s] * tokens)
        ttfts.append(40.0)
        errs.append("")
    return {"input_lens": lens, "itls": itls, "ttfts": ttfts, "errors": errs}


def test_preregistered_contract_is_intact_and_frozen() -> None:
    stall, hot, contract = load_preregistered_contract(CONTRACT)
    assert stall.stall_gap_ms == 1000.0
    assert hot.min_winner_agreement == 0.8
    assert verify_stall_gate_contract(stall, CONTRACT)
    with pytest.raises(RuntimeError):
        verify_stall_gate_contract(stall.model_copy(update={"stall_gap_ms": 2000.0}), CONTRACT)
    tampered = json.loads(CONTRACT.read_text())
    tampered["contract"]["stall_gate"]["max_p99_itl_regression"] = 0.5
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        StallGateSpec.model_validate({**tampered["contract"]["stall_gate"], "unknown": 1})
    assert contract["policy_execution_evidence"]["require_full_rank_coverage"] is True


def test_compute_stall_round_counts_short_and_long_separately() -> None:
    m = compute_stall_round(_round(stall_every=10), _spec())
    assert m.short_requests == 100 and m.long_requests == 10
    assert m.stalled_short_requests == 10
    assert m.stalled_short_ratio == pytest.approx(0.10)
    assert m.max_gap_ms == pytest.approx(1500.0)


def test_stall_gate_pass_fail_and_insufficient() -> None:
    spec = _spec()
    inc = [_round(stall_every=10) for _ in range(3)]
    same = [_round(stall_every=10) for _ in range(3)]
    assert evaluate_stall_gate(inc, same, spec).verdict == "pass"

    worse = [_round(stall_every=5) for _ in range(3)]  # 20% vs 10%
    d = evaluate_stall_gate(inc, worse, spec)
    assert d.verdict == "fail" and not d.promotable

    # goodput-style mean stays flat but the tail regresses: still rejected
    slow_tail = [_round(stall_every=10, stall_s=3.0) for _ in range(3)]
    for r in slow_tail:
        for g in r["itls"][:100]:
            g[10] = 0.9  # sub-stall but lifts P99 well above +5%
    d2 = evaluate_stall_gate(inc, slow_tail, spec)
    assert d2.verdict == "fail" and any("p99_itl" in x for x in d2.reasons)

    few = [_round(n_short=50) for _ in range(3)]
    d3 = evaluate_stall_gate(inc, few, spec)
    assert d3.verdict == "insufficient_evidence" and not d3.promotable
    d4 = evaluate_stall_gate(inc[:2], same[:2], spec)
    assert d4.verdict == "insufficient_evidence"


def test_failed_request_rejects_candidate() -> None:
    spec = _spec()
    inc = [_round() for _ in range(3)]
    cand = [_round() for _ in range(3)]
    cand[1]["errors"][0] = "http_500"
    assert evaluate_stall_gate(inc, cand, spec).verdict == "fail"


def test_hot_screen_agreement_rule() -> None:
    spec = HotScreenAgreementSpec(min_paired_candidates=10, min_winner_agreement=0.8, max_correctness_disagreements=0)
    good = [(True, True, True)] * 8 + [(True, False, True)] * 2
    assert evaluate_hot_screen_agreement(good, spec)[0] == "keep"
    bad = [(True, True, True)] * 7 + [(True, False, True)] * 3
    assert evaluate_hot_screen_agreement(bad, spec)[0] == "drop"
    assert evaluate_hot_screen_agreement(good[:5], spec)[0] == "insufficient_evidence"
    assert evaluate_hot_screen_agreement(good[:9] + [(True, True, False)], spec)[0] == "drop"


# ---------------------------------------------------------------- stage costs


def test_stage_cost_ledger_records_stages_and_efficiency(tmp_path: Path) -> None:
    from evolith.xengine.stage_costs import StageCostLedger, summarize_stage_costs

    dirs = []
    for i, status in enumerate(["accepted", "screen_rejected", "verify_rejected"]):
        ev = tmp_path / f"c{i}"
        ev.mkdir()
        led = StageCostLedger(ev, f"c{i}", world_size=8)
        for st in ("propose", "build_local_gates", "screen", "cold_verify"):
            led.begin(st)
        if i == 0:
            (ev / "remote-stage-timings-verify.json").write_text(
                json.dumps({"load_s": 120.0, "graph_capture_s": 30.0, "replay_s": 300.0})
            )
        snap = led.finish(status)
        assert led.finish(status)["stages"] == snap["stages"]  # idempotent
        assert [s["stage"] for s in snap["stages"]] == ["propose", "build_local_gates", "screen", "cold_verify"]
        assert all(s["gpu_hours"] == 0.0 for s in snap["stages"][:2])
        dirs.append(ev)
    first = json.loads((dirs[0] / "stage-costs.json").read_text())
    assert first["remote_substages_s"] == {"load": 120.0, "graph_capture": 30.0, "replay": 300.0}
    assert first["unmeasured_substages"] == []
    second = json.loads((dirs[1] / "stage-costs.json").read_text())
    assert second["unmeasured_substages"] == ["load", "graph_capture", "replay"]
    summary = summarize_stage_costs(dirs)
    assert summary["candidates"] == 3
    assert summary["valid_verifications"] == 2
    assert summary["unmeasured_substage_counts"]["load"] == 2

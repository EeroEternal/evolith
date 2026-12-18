import json
from pathlib import Path

import pytest

from evolith.core.source_graph import check_composition
from evolith.core.surface import TargetSurface, UnitDecl, analyze_changeset_blast_radius
from evolith.xengine.gates import (
    _check_extended_verification_gates,
    build_gate_contract,
    validate_monotonic_gate_contract,
)
from evolith.xengine.replay_contract import ReplayContract
from evolith.xengine.task import XEngineRSITask


def _frame(t: int, c: int) -> dict:
    return {"time_ms": t, "counters": {"a": c, "b": 4}, "queues": {"a": 0, "b": 0}}


def test_replay_uses_registered_spec(tmp_path: Path) -> None:
    spec = ReplayContract(
        workers=("a", "b"),
        quiet_ms=10,
        window_ms=20,
        max_gap_ms=10,
        workload_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        speculative_enabled=True,
        entry_mode="cold",
    )
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path, agent_replay_contract=spec)
    contract, digest = build_gate_contract(task)
    unregistered = task.model_copy(update={"agent_replay_contract": None})
    other, other_digest = build_gate_contract(unregistered)
    assert other_digest != digest
    assert not validate_monotonic_gate_contract(contract, other)[0]
    path = tmp_path / "agent-replay-receipt.json"
    receipt = dict(
        schema_version="agent-replay-v1",
        run_id=tmp_path.name,
        candidate_sha256="c" * 64,
        workload_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        quiet=[_frame(0, 1), _frame(10, 1)],
        window=[_frame(10, 1), _frame(20, 2), _frame(30, 3)],
        completed_requests=2,
        failed_requests=0,
        warmup_completed_requests=0,
        entry_mode="cold",
        speculative_enabled=True,
        replay_context_mode="actual_output",
    )

    def reasons_for(target: XEngineRSITask) -> list[str]:
        reasons: list[str] = []
        _check_extended_verification_gates(target, tmp_path, reasons, "c" * 64)
        return reasons

    assert reasons_for(task)
    path.write_text(json.dumps(receipt))
    assert not reasons_for(task)
    assert reasons_for(unregistered)
    for diff in [
        {"workload_sha256": "d" * 64, "expected_workload_sha256": "d" * 64},
        {"workload_sha256": "d" * 64},
        {"tokenizer_sha256": "d" * 64},
        {"candidate_sha256": "d" * 64},
        {"run_id": "another"},
        {"quiet": []},
        {"quiet": [_frame(1, 1), _frame(10, 1)]},
        {"quiet": [_frame(0, 0), _frame(10, 1)]},
        {"window": [_frame(10, 1), _frame(30, 2)]},
        {"window": [_frame(10, 1), _frame(20, 5), _frame(30, 3)]},
        {"window": [_frame(10, 1), dict(_frame(20, 2), counters={"a": 2}), _frame(30, 3)]},
        {"entry_mode": "stationary"},
        {"failed_requests": 1},
        {"failed_requests": 0.1},
        {"speculative_enabled": False},
        {"replay_context_mode": "recorded_output"},
    ]:
        path.write_text(json.dumps(receipt | diff))
        assert reasons_for(task), diff


def test_both_revisions_and_transitive_composition(tmp_path: Path) -> None:
    base, new = tmp_path / "base", tmp_path / "new"
    for root, target in ((base, "old"), (new, "new")):
        package = root / "worker/pkg"
        package.mkdir(parents=True)
        (package / f"{target}.py").write_text("value = 1")
        (package / "redirect.py").write_text(f"from . import {target}")
        (package / "consumer.py").write_text("import pkg.redirect")
        (package / "other.py").write_text("from pkg import redirect")
    surface = TargetSurface(
        target_name="test",
        units=tuple(
            UnitDecl(unit_id=name, path_prefixes=(f"worker/pkg/{name}.py",))
            for name in ("old", "new", "redirect", "consumer", "other")
        ),
    )
    for module in ("old", "new"):
        plan = analyze_changeset_blast_radius(
            surface, changed_files=(f"worker/pkg/{module}.py",), baseline_root=base, source_root=new
        )
        assert set(plan.reload_closure_units) == {module, "redirect", "consumer", "other"}
    with pytest.raises(ValueError, match="Shared Python"):
        check_composition(base, new, [("worker/pkg/consumer.py",), ("worker/pkg/other.py",)])
    (new / "worker/pkg/consumer.py").write_text("invalid code")
    plan = analyze_changeset_blast_radius(
        surface, changed_files=("worker/pkg/old.py",), baseline_root=base, source_root=new
    )
    assert not plan.can_hot_apply_in_workbench


def test_shadow_approval_cost_uncertainty_and_holdout(tmp_path: Path) -> None:
    from evolith.xengine.shadow_policy import shadow_report, write_shadow_report

    engine = "a" * 64
    portfolio = tmp_path / "portfolio"
    portfolio.write_text(
        json.dumps(
            dict(
                incumbent="current",
                engine_sha256=engine,
                min_gain=0.02,
                se_multiplier=2,
                approved_regimes={"current": ["mixed"], "fast": ["mixed"], "other": ["long"]},
            )
        )
    )
    windows = tmp_path / "windows"
    rows = []
    for key, rates, loss in [
        ("benefit", (125, 125), 0),
        ("cost", (125, 125), 3),
        ("noise", (101, 149), 0),
    ]:
        rows.append(
            json.dumps(
                dict(
                    window_id=key,
                    regime="mixed",
                    engine_sha256=engine,
                    horizon_seconds=10,
                    transitions={"fast": {"switch_seconds": loss, "cache_recovery_seconds": 0}},
                    slices=[dict(current=100, fast=x, other=200, unknown=400) for x in rates],
                )
            )
        )
    windows.write_text("\n".join(rows))
    result = shadow_report(portfolio, windows)
    assert [d["suggestion"] for d in result["decisions"]] == ["fast", "current", "current"]
    assert result["mean_absolute_error"] is None
    assert result["decisions"][0]["counterfactual"] == "unverified"
    holdout = tmp_path / "holdout"
    observed = dict(
        window_id="benefit",
        engine_sha256=engine,
        incumbent="current",
        alternative="fast",
        incumbent_goodput=100,
        alternative_goodput_including_transition=90,
        incumbent_p99_gap_ms=10,
        alternative_p99_gap_ms=12,
    )
    holdout.write_text(json.dumps(observed))
    audit = shadow_report(portfolio, windows, holdout)
    assert audit["below_margin_fraction"] == 1
    assert audit["mean_absolute_error"] == pytest.approx(0.35)
    assert audit["decisions"][0]["p99_gap_delta_ms"] == 2
    write_shadow_report(tmp_path / "audit", audit)
    with pytest.raises(FileExistsError):
        write_shadow_report(tmp_path / "audit", audit)
    holdout.write_text(json.dumps(observed | {"engine_sha256": "b" * 64}))
    with pytest.raises(ValueError):
        shadow_report(portfolio, windows, holdout)
    windows.write_text(rows[0] + "\n" + rows[0])
    with pytest.raises(ValueError):
        shadow_report(portfolio, windows)


def test_tier0_rejects_unverified_execution_and_rollback(tmp_path: Path) -> None:
    from hashlib import sha256
    from unittest.mock import Mock

    from evolith.xengine.task import PatchStats
    from evolith.xengine.tier0_prescreen import run_workbench_tier0_prescreen

    patch = PatchStats(patch=b"change", changed_lines=1, changed_files=("worker/test.py",))
    digest = sha256(patch.patch).hexdigest()
    client = Mock()
    baseline = {"ok": True, "geomean_tok_s": 10}
    applied = {
        "ok": True,
        "committed": True,
        "applied_patch_sha256": digest,
        "shadow_token_match_rate": 1.0,
    }
    measured = {
        "ok": True,
        "geomean_tok_s": 12,
        "graph_replay_steps": 1,
        "eager_fallback_steps": 0,
        "graph_guard_failures": 0,
        "triton_recompilations": 0,
        "active_patch_sha256": digest,
    }
    restored = {"ok": True, "rolled_back": True}
    for responses, failure in [
        ([baseline, applied | {"applied_patch_sha256": ""}, restored], "execution evidence"),
        ([baseline, applied, measured | {"active_patch_sha256": ""}, restored], "exercise"),
        ([baseline, applied, measured, {"ok": False}], "restoration"),
    ]:
        client.call.side_effect = responses
        with pytest.raises(RuntimeError, match=failure):
            run_workbench_tier0_prescreen("case", patch, rpc_client=client, evidence_dir=tmp_path)
        assert client.call.call_args.args == ("rollback_last",)
    assert len((tmp_path / "tier0-transitions.jsonl").read_text().splitlines()) == 3


def test_rank_by_observed_cost_preserves_distinct_symbols(tmp_path: Path) -> None:
    from evolith.xengine.kernel_observation import rank_kernel_events

    path = tmp_path / "events.json"
    path.write_text('[["gemmA", 2], ["gemmB", 7], ["gemmA", 3]]')
    report = rank_kernel_events(path, steps=2, rank=1, regime="decode")
    assert report["diagnostic_only"] and report["sum_us"] == 12
    assert report["kernels"] == [
        dict(symbol="gemmB", calls=1, us_per_step=3.5, share=7 / 12),
        dict(symbol="gemmA", calls=2, us_per_step=2.5, share=5 / 12),
    ]
    for bad in ("[]", '[["",1]]', '[["op",false]]', '[["op",NaN]]', '[["op",-1]]'):
        path.write_text(bad)
        with pytest.raises(ValueError):
            rank_kernel_events(path, steps=1, rank=0, regime="decode")

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.self_host_traffic import (
    RequestCost,
    decide_traffic,
    replay_audit,
    traffic_scope_key,
)
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.task import XEngineRSITask

AUDIT = (
    Path(__file__).resolve().parents[1]
    / "docs/benchmarks/sm120_6000d_qwen4_dual_epoch_rsi_20261225/proposer-sessions-audit.json"
)


def test_live_feedback_persists_and_isolates_request_identity(tmp_path: Path) -> None:
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        proposer_backend="xengine",
        proposer_api_base="http://private.invalid/v1",
        state_dir_override=tmp_path / "state",
    )
    observed = []

    class Proposer:
        api_base = task.proposer_api_base
        last_attestation = ProposerSessionAttestation(
            proposer_backend="xengine",
            api_base=api_base,
            engine_commit_sha="abcdef12",
            serving_engine="xengine",
            endpoint_verified=True,
            engine_instance_id="worker-unit-01",
            prompt_tokens=30000,
            completion_tokens=512,
            propose_wall_s=12.5,
            ttft_ms=150.0,
        )

        def propose(self, work, prompt, evidence):
            observed.append(prompt)
            return "done"

    p = Proposer()
    path = tmp_path / "db"
    key = traffic_scope_key(task, task.proposer_model, p.api_base)
    with XEngineArchive(path) as db:
        loop = XEngineRSILoop(
            task,
            archive=db,
            proposer=p,
            workspace=SimpleNamespace(capture_patch=lambda _: b"patch"),
            remote=object(),
        )
        for gen in range(1, 10):
            loop._propose_and_capture(tmp_path, "original", tmp_path / f"g{gen}", generation=gen)
        assert observed[:8] == ["original"] * 8
        assert "30000-input, 512-output" in observed[-1]
        assert observed[-1].endswith("original")
        raw = (tmp_path / "g9" / "self-host-traffic.json").read_text()
        assert "private.invalid" not in raw and "worker-unit" not in raw
        assert json.loads(raw)["ttft_p95_ms"] == 150
        assert task.verify_tiers == loop.task.verify_tiers
        disabled = task.model_copy(update={"enable_lineage_memory": False})
        loop._propose_and_capture(
            tmp_path, "plain", tmp_path / "off", active_task=disabled, generation=10
        )
        assert observed[-1] == "plain"
        assert not (tmp_path / "off" / "self-host-traffic.json").exists()
    with XEngineArchive(path) as db:
        assert len(db.traffic_history(key, 9)) == 8
        assert db.traffic_history(traffic_scope_key(task, "other", p.api_base), 10) == []
        assert (
            db.traffic_history(
                traffic_scope_key(task, task.proposer_model, "http://changed.invalid"), 10
            )
            == []
        )
        db.record_proposer_session(
            p.last_attestation.model_copy(update={"engine_commit_sha": "fefefe1"}),
            generation=11,
            traffic_scope=key,
        )
        assert len(db.traffic_history(key, 12)) == 1
        db.record_proposer_session(
            p.last_attestation.model_copy(update={"attestation_conflict": True}),
            generation=12,
            traffic_scope=key,
        )
        assert db.traffic_history(key, 13) == []


def test_cost_target_uses_prior_windows_and_includes_failed_costs() -> None:
    rows = [
        RequestCost(
            generation=i,
            prompt_tokens=128 if i <= 8 else 32000,
            completion_tokens=512,
            propose_wall_s=2.0,
            outcome="succeeded",
        )
        for i in range(1, 17)
    ]
    rows[-1] = rows[-1].model_copy(update={"outcome": "failed"})
    decision = decide_traffic(rows, 17)
    assert decision.failed == 1 and decision.observed_wall_s == 16
    assert decision.representative_tokens == (32000, 512)
    assert decision.previous_band_current_share == 0
    assert decision.ttft_p95_ms is None
    assert decide_traffic(rows, 9) == decide_traffic(rows[:8], 9)
    rows[-1] = rows[-1].model_copy(update={"prompt_tokens": 1, "propose_wall_s": 200.0})
    assert decide_traffic(rows, 17).action == "observe"
    rows[-1] = rows[-1].model_copy(update={"prompt_tokens": 0})
    assert decide_traffic(rows, 17).guidance() == ""


def test_real_audit_cli_and_isolated_epochs(tmp_path: Path) -> None:
    output = tmp_path / "replay.json"
    args = ["xengine-replay-self-host-traffic", "--audit", str(AUDIT), "--out", str(output)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    raw = output.read_text()
    assert "candidate_id" not in raw and "created_at" not in raw and "error" not in raw
    report = json.loads(raw)
    assert report == replay_audit(AUDIT)
    assert report["next_request_coverage"] == {"scored": 60, "matched": 10, "wall_share": 0.21037}
    assert len(report["decisions"]) == 80
    assert report["decisions"][56]["observed"] == 0
    assert report["next"]["representative_tokens"] == [35631, 687]
    assert report["next"]["wall_share"] == 0.554339
    assert CliRunner().invoke(app, args).exit_code != 0
    assert raw == output.read_text()
    modified = json.loads(AUDIT.read_text())
    modified["sessions"][-1]["endpoint_verified"] = False
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="identity"):
        replay_audit(bad)

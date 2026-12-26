import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.production_telemetry import read_window
from evolith.xengine.task import XEngineRSITask

FIXTURE = Path(__file__).parent / "fixtures/nebula-telemetry-v1.json"


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    raw = FIXTURE.read_text()
    root = tmp_path / json.loads(raw)["source"]
    root.mkdir()
    path = root / "0001.json"
    path.write_text(raw)
    return path


def test_shadow_export_and_calibration(tmp_path: Path, snapshot: Path) -> None:
    output = tmp_path / "shapes.jsonl"
    args = [
        "xengine-read-telemetry",
        "--root",
        str(tmp_path),
        "--model-uid",
        "secret-model",
        "--commit",
        "abcdef1",
        "--as-of-ms",
        "60010",
        "--shadow-out",
        str(output),
    ]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["engine_commit"] == "abcdef12" and report["source"] == snapshot.parent.name
    assert report["status"] == "profile" and report["samples"] == 8
    assert report["ttft_p95_ms"] == 8 and report["tpot_p95_ms"] == 0.1
    assert report["waiting"] == 3 and report["kv_usage"] == 0.5
    assert len(output.read_text().splitlines()) == 8
    assert runner.invoke(app, args).exit_code != 0
    assert (
        runner.invoke(app, ["xengine-calibrate-shadow", "--shadow-jsonl", str(output)]).exit_code
        == 0
    )


def test_window_isolation_and_dedup(tmp_path: Path, snapshot: Path) -> None:
    def read(now=120001):
        return read_window(tmp_path, "secret-model", 0, "abcdef12", now)[0]

    data = json.loads(snapshot.read_text())
    data["ts_ms"] = 120000
    other = snapshot.with_name("0002.json")
    other.write_text(json.dumps(data))
    assert read().samples == 8
    assert read(300001).status == "unavailable"
    assert read_window(tmp_path, "other", 0, "abcdef12", 120001)[0].samples == 0
    assert read_window(tmp_path, "secret-model", 1, "abcdef12", 120001)[0].samples == 0
    with pytest.raises(ValueError, match="revision"):
        read_window(tmp_path, "secret-model", 0, "fedcba9", 120001)
    data["trace"]["samples"][0]["output_len"] = 4
    other.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Conflicting"):
        read()
    data["trace"]["epoch"] = "a" * 64
    data["trace"]["samples"] = data["trace"]["samples"][:3]
    other.write_text(json.dumps(data))
    assert read().status == "observe" and read().samples == 3
    data["trace"] = None
    other.write_text(json.dumps(data))
    assert read().status == "metrics_only" and read().guidance() == ""
    data["prompt"] = "reject this"
    other.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read()


def test_proposal_uses_only_valid_telemetry(
    tmp_path: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVOLITH_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("EVOLITH_TELEMETRY_REPLICA", "0")
    monkeypatch.setenv("EVOLITH_TELEMETRY_MODEL_MAP", '{"local-model":"secret-model"}')
    monkeypatch.setattr(
        "evolith.xengine.production_telemetry.time.time_ns", lambda: 60001 * 1000000
    )
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        model_id="local-model",
        state_dir_override=tmp_path / "state",
    )
    with XEngineArchive(tmp_path / "db") as db:
        loop = XEngineRSILoop(
            task,
            archive=db,
            proposer=SimpleNamespace(propose=lambda work, prompt, evidence: prompt),
            workspace=SimpleNamespace(capture_patch=lambda _: b"patch"),
            remote=object(),
        )
        for i, sha in enumerate(["abcdef1", "fedcba9"], 1):
            evidence = tmp_path / f"gen{i}"
            prompt, _ = loop._propose_and_capture(
                tmp_path, "original", evidence, generation=i, upstream_sha=sha
            )
            raw = (evidence / "production-telemetry.json").read_text()
            assert "secret-model" not in raw and "private-id" not in raw
            if i == 1:
                assert "32776 uncached" in prompt and prompt.endswith("original")
            else:
                assert prompt == "original" and json.loads(raw)["status"] == "unavailable"

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive

runner = CliRunner()


def test_xengine_evolve_constructs_isolated_task(
    tmp_path: Path, monkeypatch
) -> None:
    tasks = []

    class FakeLoop:
        def __init__(self, task, *, archive) -> None:
            tasks.append(task)
            self.archive = archive

        def run(self) -> list[object]:
            from evolith.xengine.task import CandidateStatus

            return [CandidateStatus.ACCEPTED]

    monkeypatch.setattr("evolith.xengine.loop.XEngineRSILoop", FakeLoop)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        [
            "xengine-evolve",
            "--host",
            "gpu-server",
            "--source",
            str(tmp_path / "xengine"),
            "--generations",
            "2",
            "--local-timeout",
            "1800",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert len(tasks) == 1
    assert tasks[0].project_root == tmp_path
    assert tasks[0].source_repo == tmp_path / "xengine"
    assert tasks[0].max_generations == 2
    assert tasks[0].local_timeout_sec == 1800
    assert "accepted" in result.stdout


def test_xengine_evolve_defaults_to_one_generation(tmp_path: Path, monkeypatch) -> None:
    tasks = []

    class FakeLoop:
        def __init__(self, task, *, archive) -> None:
            tasks.append(task)

        def run(self) -> list[str]:
            return []

    monkeypatch.setattr("evolith.xengine.loop.XEngineRSILoop", FakeLoop)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["xengine-evolve", "--help"])
    assert result.exit_code == 0
    assert "deployment" in result.stdout

    result = runner.invoke(app, ["xengine-evolve", "--host", "gpu-server"])
    assert result.exit_code == 0
    assert tasks[0].max_generations == 1
    assert tasks[0].local_timeout_sec == 600


def test_xengine_resume_status_and_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    empty = runner.invoke(app, ["xengine-status"])
    assert empty.exit_code == 0
    assert "No xengine candidates" in empty.stdout

    with XEngineArchive(tmp_path / ".evolith/xengine-rsi/archive.sqlite3") as archive:
        archive.start_candidate(
            "g0001-test",
            1,
            None,
            b"patch",
            "sha",
            changed_lines=12,
            hypothesis="Fuse epilogue",
        )
        archive.accept_candidate("g0001-test", "evidence/g0001-test", 0.04)

    status = runner.invoke(app, ["xengine-status"])
    evidence = runner.invoke(app, ["xengine-evidence", "g0001-test"])
    missing = runner.invoke(app, ["xengine-evidence", "missing"])
    resumed = runner.invoke(app, ["xengine-resume", "g0001-test", "--host", "gpu-server"])

    assert "g0001-test" in status.stdout
    assert "accepted" in status.stdout
    assert "Fuse epilogue" in status.stdout
    assert "evidence/g0001-test" in evidence.stdout
    assert missing.exit_code == 1
    assert resumed.exit_code == 0
    assert "accepted" in resumed.stdout


def test_xengine_campaigns_and_propose_only_flags(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    campaigns_out = runner.invoke(app, ["xengine-campaigns"])
    assert campaigns_out.exit_code == 0, campaigns_out.stdout
    assert "t1-1-device-decode" in campaigns_out.stdout
    assert "t1-2-dispatch-buckets" in campaigns_out.stdout
    assert "NEXT (auto)" in campaigns_out.stdout

    captured_tasks = []

    class FakeLoop:
        def __init__(self, task, *, archive) -> None:
            captured_tasks.append(task)

        def run(self) -> list[object]:
            from evolith.xengine.task import CandidateStatus

            return [CandidateStatus.PROPOSED]

    monkeypatch.setattr("evolith.xengine.loop.XEngineRSILoop", FakeLoop)
    res = runner.invoke(
        app,
        [
            "xengine-evolve",
            "--campaign",
            "t2-3",
            "--propose-only",
            "--proposer",
            "openai",
            "--proposer-api-base",
            "http://127.0.0.1:43537/v1",
            "--proposer-model",
            "Qwen3.5-35B-A3B",
            "--gpu-smoke",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert captured_tasks[0].campaign == "t2-3"
    assert captured_tasks[0].propose_only is True
    assert captured_tasks[0].proposer_backend == "openai"
    assert captured_tasks[0].proposer_api_base == "http://127.0.0.1:43537/v1"
    assert captured_tasks[0].proposer_model == "Qwen3.5-35B-A3B"
    assert captured_tasks[0].enable_gpu_smoke is True
    assert "proposed" in res.stdout


def test_xengine_submit_injects_patch_proposer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text("diff --git a/x b/x\n", encoding="utf-8")

    captured = {}

    class FakeLoop:
        def __init__(self, task, *, archive, proposer=None) -> None:
            captured["task"] = task
            captured["proposer"] = proposer

        def run(self) -> list[object]:
            from evolith.xengine.task import CandidateStatus

            return [CandidateStatus.PROPOSED]

    monkeypatch.setattr("evolith.xengine.loop.XEngineRSILoop", FakeLoop)
    res = runner.invoke(
        app,
        [
            "xengine-submit",
            "--patch",
            str(patch_file),
            "--hypothesis",
            "Device-resident decode + intermediate buckets",
            "--niche-key",
            "(plane=l2_scheduler,focus=dsv41_device_token_overlap)",
            "--summary",
            "int64 index_copy_ + buckets",
            "--campaign",
            "t1-1",
            "--propose-only",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert captured["task"].max_generations == 1
    assert captured["task"].campaign == "t1-1"
    assert captured["task"].propose_only is True
    assert captured["proposer"].patch_path == patch_file.resolve()
    assert captured["proposer"].niche_key == "(plane=l2_scheduler,focus=dsv41_device_token_overlap)"
    assert "proposed" in res.stdout


def test_cli_xengine_override_and_anchor_check_commands(tmp_path: Path, monkeypatch) -> None:
    from evolith.xengine.archive import XEngineArchive

    monkeypatch.chdir(tmp_path)
    res_ov = runner.invoke(
        app,
        [
            "xengine-override",
            "--previous-sha",
            "f2c23b1",
            "--new-sha",
            "8ad676f",
            "--reason",
            "Verified multi-regime rebase",
        ],
    )
    assert res_ov.exit_code == 0, res_ov.stdout
    assert "8ad676f" in res_ov.stdout

    db_path = tmp_path / ".evolith/xengine-rsi/archive.sqlite3"
    with XEngineArchive(db_path) as archive:
        overrides = archive.list_baseline_overrides()
        assert len(overrides) == 1
        assert overrides[0]["new_sha"] == "8ad676f"
        assert overrides[0]["reason"] == "Verified multi-regime rebase"
        archive.ensure_initial_anchor(upstream_sha="f2c23b1", gate_contract_sha256="1" * 64)

    res_anchor = runner.invoke(
        app,
        [
            "xengine-anchor-check",
            "--gain",
            "0.049",
            "--passed",
            "--detail",
            "verified cumulative gain",
        ],
    )
    assert res_anchor.exit_code == 0, res_anchor.stdout
    assert "+4.90%" in res_anchor.stdout
    with XEngineArchive(db_path) as archive:
        checks = archive.list_anchor_checks()
        assert len(checks) == 1
        assert checks[0]["passed"] == 1

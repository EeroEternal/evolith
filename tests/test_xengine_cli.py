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


def test_cli_xengine_meta_eval_and_routing_fixture_and_scoped_ledger(tmp_path: Path) -> None:
    import json

    from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger

    trials_file = tmp_path / "trials.json"
    trials_payload = [
        {
            "task_id": f"task-{i}",
            "arm": arm,
            "seed": i,
            "base_model": "model-v1",
            "source_sha": "abc1234",
            "hardware_profile": "sm120_6000d",
            "budget_gpu_hours": 4.0,
            "used_gpu_hours": 2.0,
            "net_geomean_gain": gain,
            "accepted": accepted,
            "unseen_task": True,
            "manual_interventions": 0,
        }
        for i in (1, 2)
        for arm, gain, accepted in (
            ("A_bare", 0.01, True),
            ("D_full_adaptive", 0.05 + 0.005 * i, True),
        )
    ]
    trials_file.write_text(json.dumps(trials_payload), encoding="utf-8")
    out_report = tmp_path / "meta_report.json"
    res = runner.invoke(
        app,
        ["xengine-meta-eval", "--trials", str(trials_file), "--output", str(out_report)],
    )
    assert res.exit_code == 0, res.stdout
    parsed = json.loads(out_report.read_text(encoding="utf-8"))
    assert parsed["verdict"] == "PROVEN_HARNESS_GAIN"
    assert parsed["paired_task_seeds"] == 2

    # Unpaired arm must fail closed with exit code 1.
    bad_trials = tmp_path / "bad_trials.json"
    bad_trials.write_text(json.dumps(trials_payload[:1]), encoding="utf-8")
    res_bad = runner.invoke(app, ["xengine-meta-eval", "--trials", str(bad_trials)])
    assert res_bad.exit_code == 1

    # Verify default pinned real-weight routing fixture.
    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = repo_root / "docs/benchmarks/sm120_dsv41_routing_fixture_v1.json"
    res_fix = runner.invoke(
        app,
        [
            "xengine-verify-routing-fixture",
            "--fixture",
            str(fixture_path),
            "--num-tokens",
            "8",
            "--trials",
            "2",
        ],
    )
    assert res_fix.exit_code == 0, res_fix.stdout
    fix_out = json.loads(res_fix.stdout)
    assert fix_out["num_experts"] == 384
    assert len(fix_out["layers"]) >= 1

    # Tampered expected SHA must fail closed.
    res_fix_bad = runner.invoke(
        app,
        [
            "xengine-verify-routing-fixture",
            "--fixture",
            str(fixture_path),
            "--expected-sha256",
            "0" * 64,
        ],
    )
    assert res_fix_bad.exit_code != 0

    # Scoped experience ledger CLI respects strict (engine, model, hardware, tp_size) isolation.
    ledger_path = tmp_path / "scoped_experience_ledger.jsonl"
    ledger = ScopedExperienceLedger(ledger_path)
    sm120_scope = ExperienceScopeKey(
        engine="xengine", model="DeepSeek-V4.1-Flash", hardware="sm120", tp_size=8
    )
    ascend_scope = ExperienceScopeKey(
        engine="xengine", model="DeepSeek-V4.1-Flash", hardware="ascend_910c", tp_size=8
    )
    ledger.record(
        sm120_scope,
        candidate_id="g0001-sm120",
        outcome="accepted",
        summary="SM120 epilogue fusion",
        metric_delta_pct=4.2,
    )
    ledger.record(
        ascend_scope,
        candidate_id="g0002-ascend",
        outcome="accepted",
        summary="Ascend HCCL overlap",
        transferable_mechanism="overlap_allreduce_with_epilogue",
        metric_delta_pct=3.5,
    )
    res_ledger = runner.invoke(
        app,
        [
            "xengine-scoped-ledger",
            "--ledger",
            str(ledger_path),
            "--hardware",
            "sm120",
            "--transferable",
        ],
    )
    assert res_ledger.exit_code == 0, res_ledger.stdout
    ledger_out = json.loads(res_ledger.stdout)
    assert [e["candidate_id"] for e in ledger_out["entries"]] == ["g0001-sm120"]
    assert [e["candidate_id"] for e in ledger_out["transferable_mechanisms"]] == ["g0002-ascend"]


def test_cli_candidate_layer_build_and_verify_roundtrip(tmp_path: Path) -> None:
    import hashlib
    import json
    import tarfile
    from zipfile import ZipFile

    from evolith.xengine.task import XEngineRSITask
    from evolith.xengine.wheel_pin import PIN
    from evolith.xengine.workspace import XEngineWorkspace

    version = "0.2.0"
    root = tmp_path / "candidate"
    wheel_rel = f"worker/third_party/evokernels-{version}-py3-none-any.whl"
    wheel = root / wheel_rel
    wheel.parent.mkdir(parents=True)
    (root / "worker/pyproject.toml").write_text(
        f'[project.optional-dependencies]\ngpu = ["evokernels=={version}"]\n',
        encoding="utf-8",
    )
    info = f"evokernels-{version}.dist-info"
    with ZipFile(wheel, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", f"Name: evokernels\nVersion: {version}\n")
        bundle.writestr("evokernels/__init__.py", "")
        bundle.writestr("evokernels/sm120/op.py", "STAGES = 4\n")
        bundle.writestr(f"{info}/RECORD", "")
    pin = root / PIN
    pin.write_text(
        f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}\n",
        encoding="utf-8",
    )
    (root / "worker/xengine_worker").mkdir(parents=True)
    (root / "worker/xengine_worker/__init__.py").write_text("", encoding="utf-8")
    op = root / "worker/xengine_worker/kernels_sm120/op.py"
    op.parent.mkdir(parents=True)
    op.write_text("STAGES = 4\n", encoding="utf-8")

    task = XEngineRSITask(project_root=tmp_path, source_repo=root)
    frozen_tar = XEngineWorkspace(task).freeze_source(root, tmp_path / "frozen.tar.gz")

    layer_tar = tmp_path / "layer.tar"
    manifest_path = tmp_path / "manifest.json"
    res_build = runner.invoke(
        app,
        [
            "xengine-build-candidate-layer",
            "--frozen-source",
            str(frozen_tar),
            "--output-layer",
            str(layer_tar),
            "--manifest-out",
            str(manifest_path),
            "--base-manifest-sha256",
            "a" * 64,
            "--config-sha256",
            "b" * 64,
        ],
    )
    assert res_build.exit_code == 0, res_build.stdout
    assert manifest_path.is_file()

    snapshot = tmp_path / "snapshot"
    with tarfile.open(layer_tar) as stream:
        for member in stream:
            if not member.isfile():
                continue
            installed = snapshot / member.name.removeprefix("opt/evolith/worker/")
            installed.parent.mkdir(parents=True, exist_ok=True)
            installed.write_bytes(stream.extractfile(member).read())

    res_verify = runner.invoke(
        app,
        [
            "xengine-verify-candidate-layer",
            "--manifest",
            str(manifest_path),
            "--layer",
            str(layer_tar),
            "--snapshot-dir",
            str(snapshot),
        ],
    )
    assert res_verify.exit_code == 0, res_verify.stdout
    assert json.loads(res_verify.stdout)["verified"] is True


def test_xengine_loop_scoped_experience_ledger_isolation(tmp_path: Path) -> None:
    from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger
    from evolith.xengine.loop import XEngineRSILoop
    from evolith.xengine.task import XEngineRSITask

    source_repo = tmp_path / "XEngine"
    source_repo.mkdir()
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=source_repo,
        hardware_profile="sm120-8x6000d-tp8",
        model_id="DeepSeek-V4.1-Flash",
        enable_lineage_memory=True,
        enable_knowledge_packs=False,
        enable_second_order_distillation=False,
    )
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(task, archive=archive)
        loop._record_scoped_experience(
            task,
            candidate_id="g0001-sm120",
            outcome="accepted",
            summary="SM120 aligned epilogue",
            changed_files=("worker/xengine_worker/kernels_sm120/op.py",),
            metric_delta_pct=4.5,
        )
        # Write a different hardware scope into the same JSONL file; must not leak into SM120 prompt.
        ScopedExperienceLedger(task.state_dir / "scoped_experience_ledger.jsonl").record(
            ExperienceScopeKey(
                engine="xengine",
                model="DeepSeek-V4.1-Flash",
                hardware="ascend_910c",
                tp_size=8,
            ),
            candidate_id="g9999-ascend",
            outcome="rejected",
            summary="Ascend-only HCCL failure",
        )
        prompt = loop._prompt(
            parent_id=None,
            candidate_dir=source_repo,
            active_task=task,
            upstream_sha="abc1234",
        )
        assert "g0001-sm120" in prompt
        assert "SM120 aligned epilogue" in prompt
        assert "g9999-ascend" not in prompt

        bare_task = task.model_copy(update={"enable_lineage_memory": False})
        bare_prompt = loop._prompt(
            parent_id=None,
            candidate_dir=source_repo,
            active_task=bare_task,
            upstream_sha="abc1234",
        )
        assert "g0001-sm120" not in bare_prompt

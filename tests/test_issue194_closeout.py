"""Tests for Issue #194 closeout: formal/megaverify convergence, hot/cold knowledge tiering, and harness ROI loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.knowledge_tiering import (
    COLD_ARCHIVE_MANIFEST_FILENAME,
    ColdArchiveManifest,
    ColdArchiveReceiptEntry,
    audit_knowledge_pack_tiering,
)
from evolith.formal import (
    BufferSpec,
    PermGrant,
    PermMode,
    TaskExecutionContext,
    TaskSpec,
    strip_rust_comments,
    verify_megakernel,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.meta_eval import (
    build_harness_roi_report,
    evaluate_harness_ablation,
    export_archive_as_meta_eval_receipt,
)
from evolith.xengine.tier0_prescreen import HotScreenAgreementEntry, HotScreenAgreementLedger

runner = CliRunner()


def test_formal_megaverify_and_rust_comment_stripper_are_engine_agnostic() -> None:
    def copy_task(ctx: TaskExecutionContext) -> None:
        for i in range(4):
            ctx.write("out", i, ctx.read("inp", i) * 2.0)

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    report = verify_megakernel(
        kernel_name="double_vec",
        buffers=[
            BufferSpec(name="inp", size=4, immutable=True),
            BufferSpec(name="out", size=4, immutable=False),
        ],
        initial_data={"inp": x, "out": np.zeros(4, dtype=np.float64)},
        links=[],
        tasks=[
            TaskSpec(
                task_id="t0",
                fn=copy_task,
                initial_grants=[
                    PermGrant(buffer="out", start=0, end=4, mode=PermMode.WRITE),
                ],
            )
        ],
        output_buffers=["out"],
        reference_fn=lambda data: {"out": data["inp"] * 2.0},
    )
    assert report.verified is True
    assert report.traced_accesses == 8

    rust_src = 'let s = "// keep"; // strip me\n/* outer /* nested */ still comment */\nlet x = 1;\n'
    cleaned = strip_rust_comments(rust_src)
    assert '"// keep"' in cleaned
    assert "strip me" not in cleaned
    assert "nested" not in cleaned
    assert "let x = 1;" in cleaned


def test_knowledge_pack_cold_tiering_manifest_and_cli(tmp_path: Path) -> None:
    pack_dir = tmp_path / "knowledge_packs" / "nvidia_sm120"
    (pack_dir / "receipts").mkdir(parents=True)
    (pack_dir / "facts.jsonl").write_text("", encoding="utf-8")
    (pack_dir / "receipts" / "hot_run.json").write_text('{"ok": true}\n', encoding="utf-8")

    manifest = ColdArchiveManifest(
        pack_name="nvidia_sm120",
        entries=(
            ColdArchiveReceiptEntry(
                run_id="r0001",
                receipt_relpath="receipts/r0001.json",
                sha256="a" * 64,
                byte_size=4096,
                archive_uri="evalith://archive/nvidia_sm120/r0001.json",
            ),
        ),
    )
    manifest_path = pack_dir / COLD_ARCHIVE_MANIFEST_FILENAME
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    summary, violations = audit_knowledge_pack_tiering(pack_dir, max_hot_bytes=1024 * 1024)
    assert violations == []
    assert summary.hot_raw_receipt_count == 1
    assert summary.cold_archived_count == 1
    assert summary.cold_archived_bytes == 4096
    assert summary.exceeds_hot_budget is False

    # Dual hot + cold copy must be rejected by [Evolith-KDG-15].
    dup_file = pack_dir / "receipts" / "r0001.json"
    dup_file.write_text('{"dup": true}\n', encoding="utf-8")
    _, dup_violations = audit_knowledge_pack_tiering(pack_dir)
    assert any("[Evolith-KDG-15]" in v for v in dup_violations)
    dup_file.unlink()

    # Privacy leak in manifest must fail closed.
    bad_ip = ".".join(["10", "23", "51", "105"])
    manifest_path.write_text(
        manifest.model_dump_json(indent=2).replace("evalith://archive", f"https://{bad_ip}/archive"),
        encoding="utf-8",
    )
    _, priv_violations = audit_knowledge_pack_tiering(pack_dir)
    assert any("[Evolith-Priv-01]" in v for v in priv_violations)

    # Restore clean manifest and verify CLI `knowledge audit-tiering`.
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    res = runner.invoke(
        app,
        ["knowledge", "audit-tiering", "--project-root", str(tmp_path), "--enforce-budget"],
    )
    assert res.exit_code == 0, res.stdout
    out = json.loads(res.stdout)
    assert out["total_cold_bytes"] == 4096
    assert out["violations"] == []

    # Tight budget triggers exit 1 under --enforce-budget.
    res_over = runner.invoke(
        app,
        [
            "knowledge",
            "audit-tiering",
            "--project-root",
            str(tmp_path),
            "--max-hot-bytes",
            "1",
            "--enforce-budget",
        ],
    )
    assert res_over.exit_code == 1


def test_harness_roi_report_and_meta_eval_export_cli(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    db_path = state_dir / "archive.sqlite3"
    ev_dir = state_dir / "evidence" / "g0001-win"
    ev_dir.mkdir(parents=True)
    (ev_dir / "stage-costs.json").write_text(
        json.dumps(
            {
                "schema_version": "evolith.stage_costs.v1",
                "candidate_id": "g0001-win",
                "world_size": 8,
                "status": "accepted",
                "stages": [
                    {"stage": "tier0_prescreen", "wall_s": 20.0, "gpu_hours": 0.044444},
                    {"stage": "cold_verify", "wall_s": 180.0, "gpu_hours": 0.4},
                ],
                "wall_s_by_stage": {"tier0_prescreen": 20.0, "cold_verify": 180.0},
                "total_wall_s": 200.0,
                "total_gpu_hours": 0.444444,
                "unmeasured_substages": ["load"],
                "valid_verification": True,
            }
        ),
        encoding="utf-8",
    )

    with XEngineArchive(db_path) as archive:
        archive.start_candidate(
            "g0001-win",
            1,
            None,
            b"diff",
            "sha1",
            changed_lines=10,
            hypothesis="Fused epilogue",
            evidence_dir=str(ev_dir),
        )
        archive.accept_candidate("g0001-win", str(ev_dir), 0.05, gpu_hours=0.444444)

        ag_path = state_dir / "hot_screen_agreement.jsonl"
        ag_ledger = HotScreenAgreementLedger(ag_path)
        ag_ledger.record(
            HotScreenAgreementEntry(
                candidate_id="g0001-win",
                hot_screen_winner=True,
                cold_validation_winner=True,
                correctness_agreed=False,
            )
        )

        roi = build_harness_roi_report(archive, hot_screen_agreement_path=ag_path)
        assert roi.accepted_count == 1
        assert roi.total_gpu_hours == pytest.approx(0.444444)
        assert roi.accepted_speedup_per_gpu_hour == pytest.approx(0.05 / 0.444444, rel=1e-4)
        assert roi.tier0_circuit_broken is True
        assert any(h.stage == "tier0_prescreen" for h in roi.prune_candidates)

        receipt_d = export_archive_as_meta_eval_receipt(
            archive,
            task_id="t1",
            arm="D_full_adaptive",
            seed=1,
            base_model="m1",
            source_sha="abc1234",
            hardware_profile="sm120_6000d",
            budget_gpu_hours=2.0,
        )
        assert receipt_d.accepted is True
        assert receipt_d.used_gpu_hours == pytest.approx(0.444444)
        receipt_a = receipt_d.model_copy(
            update={"arm": "A_bare", "net_geomean_gain": 0.01, "accepted": True}
        )
        comp = evaluate_harness_ablation(
            [
                receipt_a,
                receipt_d,
                receipt_a.model_copy(update={"seed": 2, "net_geomean_gain": 0.012}),
                receipt_d.model_copy(update={"seed": 2, "net_geomean_gain": 0.055}),
            ]
        )
        assert comp.verdict == "PROVEN_HARNESS_GAIN"

    res = runner.invoke(app, ["xengine-harness-roi", "--state-dir", str(state_dir)])
    assert res.exit_code == 0, res.stdout
    cli_out = json.loads(res.stdout)
    assert cli_out["accepted_count"] == 1
    assert cli_out["tier0_circuit_broken"] is True

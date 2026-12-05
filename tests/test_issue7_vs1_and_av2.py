"""Issue #7 vertical slice tests: VS-1 global ZsLedger pin & AV-2 Scout->Patch hardening."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.zstep.composer import (
    execute_stage1_scout_probe,
    extract_and_validate_scout_probe,
)
from evolith.zstep.task import ZStepRSITask


def test_vs1_zs_ledger_is_globally_pinned_by_default(tmp_path: Path) -> None:
    """VS-1: `crates/zs-kv/src/ledger.rs` must be SHA-256 pinned in default task config."""
    task = ZStepRSITask(project_root=tmp_path, source_repo=tmp_path / "src")
    assert "crates/zs-kv/src/ledger.rs" in task.pinned_spec_files


@pytest.mark.parametrize(
    "forbidden_stmt",
    [
        'eval("1+1")',
        'exec("x = 1")',
        '__import__("os")',
        'compile("1", "<str>", "eval")',
        'getattr(object, "__subclasses__")',
    ],
)
def test_av2_scout_probe_blocks_dynamic_builtin_bypasses(forbidden_stmt: str) -> None:
    """AV-2: AST sandbox must reject bare builtin reflection/execution bypasses."""
    script = (
        "EVOLITH_SCOUT_PROBE_BEGIN\n"
        "import argparse, json\n"
        f"{forbidden_stmt}\n"
        "# --output\n"
        "EVOLITH_SCOUT_PROBE_END\n"
    )
    with pytest.raises(ValueError, match="Evolith-AV2-01"):
        extract_and_validate_scout_probe(script)


def test_av2_execute_stage1_scout_probe_outcomes_and_receipt(tmp_path: Path) -> None:
    """AV-2: execute_stage1_scout_probe handles skipped, rejected, error, and ok cleanly."""
    archive_path = tmp_path / "baseline.tar.gz"
    archive_path.write_bytes(b"tarball")

    # 1. Skipped when proposer emits no probe block
    ev_skip = tmp_path / "ev_skip"
    out_skip = execute_stage1_scout_probe(
        candidate_id="c1",
        proposer_output="No probe requested, proceed directly to patch.",
        baseline_archive=archive_path,
        evidence_dir=ev_skip,
        run_probe_fn=lambda *_: None,
    )
    assert out_skip.status == "skipped"
    assert out_skip.telemetry is None
    assert (ev_skip / "scout-probe-report.json").exists()

    # 2. Rejected on forbidden probe script (never crashes loop)
    ev_rej = tmp_path / "ev_rej"
    bad_out = (
        "EVOLITH_SCOUT_PROBE_BEGIN\n"
        "import subprocess\n"
        "# --output\n"
        "EVOLITH_SCOUT_PROBE_END\n"
    )
    out_rej = execute_stage1_scout_probe(
        candidate_id="c2",
        proposer_output=bad_out,
        baseline_archive=archive_path,
        evidence_dir=ev_rej,
        run_probe_fn=lambda *_: None,
    )
    assert out_rej.status == "rejected"
    assert out_rej.telemetry is not None
    assert "rejected" in out_rej.telemetry
    assert json.loads((ev_rej / "scout-probe-report.json").read_text())["status"] == "rejected"

    # 3. Error when remote probe raises or writes invalid JSON
    valid_out = (
        "EVOLITH_SCOUT_PROBE_BEGIN\n"
        "import argparse, json\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--output', required=True)\n"
        "args = parser.parse_args()\n"
        "open(args.output, 'w').write(json.dumps({'ok': True}))\n"
        "EVOLITH_SCOUT_PROBE_END\n"
    )
    ev_err = tmp_path / "ev_err"

    def _boom(_cid: str, _arch: Path, _py: Path, _out: Path) -> None:
        raise RuntimeError("gpu busy")

    out_err = execute_stage1_scout_probe(
        candidate_id="c3",
        proposer_output=valid_out,
        baseline_archive=archive_path,
        evidence_dir=ev_err,
        run_probe_fn=_boom,
    )
    assert out_err.status == "error"
    assert out_err.probe_script_sha256 is not None
    assert "gpu busy" in out_err.reason

    ev_bad_json = tmp_path / "ev_bad_json"

    def _write_corrupt(_cid: str, _arch: Path, _py: Path, out_json: Path) -> None:
        out_json.write_text("{not valid json", encoding="utf-8")

    out_bad_json = execute_stage1_scout_probe(
        candidate_id="c4",
        proposer_output=valid_out,
        baseline_archive=archive_path,
        evidence_dir=ev_bad_json,
        run_probe_fn=_write_corrupt,
    )
    assert out_bad_json.status == "error"
    assert "invalid JSON" in out_bad_json.reason

    # 4. Success with valid JSON telemetry and persistent receipt
    ev_ok = tmp_path / "ev_ok"

    def _write_ok(_cid: str, _arch: Path, _py: Path, out_json: Path) -> None:
        out_json.write_text(json.dumps({"allreduce_us": 42.5, "bw_gbps": 612.0}), encoding="utf-8")

    out_ok = execute_stage1_scout_probe(
        candidate_id="c5",
        proposer_output=valid_out,
        baseline_archive=archive_path,
        evidence_dir=ev_ok,
        run_probe_fn=_write_ok,
    )
    assert out_ok.status == "ok"
    assert out_ok.probe_script_sha256 is not None
    assert out_ok.telemetry is not None
    assert json.loads(out_ok.telemetry) == {"allreduce_us": 42.5, "bw_gbps": 612.0}
    report = json.loads((ev_ok / "scout-probe-report.json").read_text())
    assert report["status"] == "ok"
    assert report["probe_script_sha256"] == out_ok.probe_script_sha256

"""Issue #7 vertical slice tests: VS-1 global XeLedger pin & AV-2 Scout->Patch hardening."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.xengine.composer import (
    execute_stage1_scout_probe,
    extract_and_validate_scout_probe,
)
from evolith.xengine.task import XEngineRSITask


def test_vs1_xe_ledger_is_globally_pinned_by_default(tmp_path: Path) -> None:
    """VS-1: `crates/xe-kv/src/ledger.rs` must be SHA-256 pinned in default task config."""
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "src")
    assert "crates/xe-kv/src/ledger.rs" in task.pinned_spec_files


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


def test_openai_proposer_reasoning_budget_and_stage1_scout_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ratchet from 6000D live run: reasoning max_tokens, effort, and Stage-1-only scout passthrough."""
    import httpx

    from evolith.xengine.proposer import OpenAICompatibleProposer

    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "src")
    monkeypatch.setenv("EVOLITH_PROPOSER_REASONING_EFFORT", "low")
    monkeypatch.setenv("EVOLITH_PROPOSER_MAX_TOKENS", "65536")

    seen_payloads: list[dict[str, object]] = []
    scout_reply = (
        "EVOLITH_SCOUT_PROBE_BEGIN\n"
        "import argparse\n"
        "# --output\n"
        "EVOLITH_SCOUT_PROBE_END\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": scout_reply}}]},
        )

    proposer = OpenAICompatibleProposer(task, transport=httpx.MockTransport(_handler))
    assert proposer.max_tokens == 65536
    assert proposer.reasoning_effort == "low"

    cand = tmp_path / "cand"
    cand.mkdir()
    ev = tmp_path / "ev"

    # Stage-1 prompt allows Scout-only output without requiring a unified diff
    stage1_out = proposer.propose(cand, "Optional Stage-1 Scout Probe Protocol:\nmeasure", ev)
    assert "EVOLITH_SCOUT_PROBE_BEGIN" in stage1_out
    assert seen_payloads[-1]["max_tokens"] == 65536
    assert seen_payloads[-1]["effort"] == "low"

    # Non-DeepSeek OpenAI endpoints use standard `reasoning_effort`
    oai_proposer = OpenAICompatibleProposer(
        task,
        api_base="https://api.openai.com/v1",
        model="o3-mini",
        transport=httpx.MockTransport(_handler),
    )
    oai_proposer.propose(cand, "Optional Stage-1 Scout Probe Protocol:\nmeasure", ev)
    assert seen_payloads[-1]["reasoning_effort"] == "low"

    # Stage-2 prompt (without Optional Stage-1 header) must reject Scout-only output as missing diff
    with pytest.raises(ValueError, match="diff --git"):
        proposer.propose(cand, "Measured Stage-1 8-GPU Scout Probe Telemetry:\n{}", ev)


def test_t26_qwen4_campaign_sets_qwen4_moe_model_type(tmp_path: Path) -> None:
    """T2-6 Qwen4 SM120 campaign must switch task.model_type to qwen4_moe."""
    from evolith.xengine.campaigns import apply_campaign_to_task, resolve_campaign

    base = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "src")
    assert base.model_type == "deepseek_v41"
    applied = apply_campaign_to_task(base, resolve_campaign("t2-6"))
    assert applied.model_type == "qwen4_moe"
    assert applied.parity_reference_json == "docs/benchmarks/qwen4_35b_a3b_greedy_reference.json"



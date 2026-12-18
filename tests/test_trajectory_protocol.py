"""Unit & integration tests for Evolith `(State, Action, Receipt, Parent)` Trajectory v1 protocol."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.evalith_receipt import (
    EvalithEngineFingerprint,
    EvalithGateCaseResult,
    EvalithGateSuiteResult,
    EvalithLogprobDriftResult,
    EvalithReceiptV1,
    EvalithScenarioMetrics,
    EvalithTelemetryAnomaly,
    EvalithVerdictStatus,
    adjudicate_evalith_receipt,
)
from evolith.core.trajectory import (
    TrajectoryRecordV1,
    compute_trajectory_reward,
    export_dpo_dataset,
    export_grpo_dataset,
    export_sft_dataset,
    load_trajectories,
    summarize_recent_failures_for_harness,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.evalith_bridge import ingest_evalith_receipt_into_archive
from evolith.xengine.gdrive_sync import GDriveBenchmarkSync

_BAD_PATCH = b"""diff --git a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
--- a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
+++ b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
@@ -1,2 +1,2 @@
-USE_WY_INV = True
+USE_WY_INV = False
"""

_GOOD_PATCH = b"""diff --git a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
--- a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
+++ b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
@@ -1,2 +1,2 @@
-BLOCK_V = 64
+BLOCK_V = 16
"""


def _mk_receipt(
    *,
    run_id: str,
    version: str,
    tps: float,
    ttft: float,
    tpot: float,
    itl_p99: float = 40.0,
    gate_ok: bool = True,
    logprob_ok: bool = True,
    anomalous: bool = False,
) -> EvalithReceiptV1:
    return EvalithReceiptV1(
        run_id=run_id,
        created_at_utc="2026-12-11T02:00:00+00:00",
        suite_id="qwen4_plan1_plan2",
        fingerprint=EvalithEngineFingerprint(
            engine="xengine",
            version=version,
            model="Qwen/Qwen4-35B-A3B",
            hardware="ppu-zw810e",
            tp_size=2,
        ),
        gates=EvalithGateSuiteResult(
            passed=gate_ok,
            cases=[
                EvalithGateCaseResult(
                    case_id="needle_4k_repeated_cold",
                    kind="needle_repeated_cold",
                    passed=gate_ok,
                    reason="" if gate_ok else "missing '739184'",
                )
            ],
            failed_case_ids=[] if gate_ok else ["needle_4k_repeated_cold"],
        ),
        scenarios=[
            EvalithScenarioMetrics(
                scenario_id="p1_32k_0pct_c16",
                title="Plan1 32K / 0% / C16",
                num_requests=16,
                completed_requests=16,
                avg_input_tokens=32648.0,
                avg_cached_tokens=0.0,
                total_output_tokens=16384,
                ttft_mean_ms=ttft,
                ttft_p50_ms=ttft,
                ttft_p90_ms=ttft,
                ttft_p99_ms=ttft,
                tpot_mean_ms=tpot,
                tpot_p90_ms=tpot,
                tpot_p99_ms=tpot,
                itl_p99_ms=itl_p99,
                output_tps=tps,
                wall_s=40.0,
                completion_rate=1.0,
            )
        ],
        telemetry_anomalies=(
            [
                EvalithTelemetryAnomaly(
                    scenario_id="p1_32k_0pct_c16",
                    code="TPOT_NEAR_ZERO",
                    message="tpot=0.0ms",
                )
            ]
            if anomalous
            else []
        ),
        logprob_drift=(
            EvalithLogprobDriftResult(
                passed=logprob_ok,
                mode="teacher_forced",
                num_prompts=4,
                num_tokens_compared=128,
                exact_top1_match_rate=1.0 if logprob_ok else 0.7,
                mean_js_divergence=0.001 if logprob_ok else 0.09,
                max_token_kl=0.02 if logprob_ok else 0.75,
                reason="" if logprob_ok else "mean_js_divergence > 0.02",
            )
        ),
    )


class _FakeGDrive:
    def __init__(self) -> None:
        self._seq = 0
        self.children: dict[str, list[dict[str, Any]]] = {"ROOT_DRV": []}
        self.uploaded_names: list[str] = []

    def run(self, cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        ns, sub = cmd[1], cmd[2]
        if ns == "readonly" and sub == "ls":
            parent = cmd[3]
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(self.children.get(parent, [])), stderr=""
            )
        if ns == "mutate" and sub == "mkdir":
            name = cmd[3]
            parent = cmd[cmd.index("--parent") + 1]
            self._seq += 1
            fid = f"fld_{self._seq:012d}"
            self.children.setdefault(parent, []).append(
                {"id": fid, "name": name, "mimeType": "application/vnd.google-apps.folder"}
            )
            self.children.setdefault(fid, [])
            return subprocess.CompletedProcess(cmd, 0, stdout=fid, stderr="")
        if ns == "mutate" and sub == "upload":
            fpath = Path(cmd[3])
            parent = cmd[cmd.index("--parent") + 1]
            self._seq += 1
            fid = f"fil_{self._seq:012d}"
            self.children.setdefault(parent, []).append(
                {"id": fid, "name": fpath.name, "mimeType": "application/octet-stream"}
            )
            self.uploaded_names.append(fpath.name)
            return subprocess.CompletedProcess(cmd, 0, stdout=fid, stderr="")
        if ns == "mutate" and sub == "update":
            fpath = Path(cmd[4])
            self.uploaded_names.append(f"updated:{fpath.name}")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")


def test_hierarchical_verifiable_reward_and_v04_itl_gate() -> None:
    inc = _mk_receipt(run_id="inc", version="v1.6.4", tps=300.0, ttft=18000.0, tpot=24.0, itl_p99=200.0)

    # Gate failure -> strict -0.5 regardless of +100% TPS
    bad_gate = _mk_receipt(run_id="gbad", version="v", tps=600.0, ttft=9000.0, tpot=12.0, gate_ok=False)
    v_gate = adjudicate_evalith_receipt(bad_gate, incumbent=inc)
    assert v_gate.status == EvalithVerdictStatus.REJECTED
    assert compute_trajectory_reward(bad_gate, v_gate) == -0.5

    # Logprob drift failure -> strict -0.5
    bad_lp = _mk_receipt(run_id="lpbad", version="v", tps=500.0, ttft=10000.0, tpot=15.0, logprob_ok=False)
    v_lp = adjudicate_evalith_receipt(bad_lp, incumbent=inc)
    assert v_lp.status == EvalithVerdictStatus.REJECTED
    assert compute_trajectory_reward(bad_lp, v_lp) == -0.5

    # Telemetry anomaly -> -0.25
    bad_tel = _mk_receipt(run_id="tbad", version="v", tps=400.0, ttft=15000.0, tpot=18.0, anomalous=True)
    v_tel = adjudicate_evalith_receipt(bad_tel, incumbent=inc)
    assert v_tel.status == EvalithVerdictStatus.REJECTED
    assert compute_trajectory_reward(bad_tel, v_tel) == -0.25

    # ITL p99 decode stall regression (200ms -> 600ms, +200%) -> REJECTED (-0.2)
    bad_itl = _mk_receipt(run_id="itlbad", version="v", tps=340.0, ttft=17000.0, tpot=22.0, itl_p99=600.0)
    v_itl = adjudicate_evalith_receipt(bad_itl, incumbent=inc)
    assert v_itl.status == EvalithVerdictStatus.REJECTED
    assert "ITL p99 regressed" in v_itl.failure_summary()
    assert compute_trajectory_reward(bad_itl, v_itl) == -0.2

    # Clean win (+20% TPS, better ITL p99) -> positive reward (+2.5)
    win = _mk_receipt(run_id="win", version="v1.6.5", tps=360.0, ttft=15000.0, tpot=19.0, itl_p99=180.0)
    v_win = adjudicate_evalith_receipt(win, incumbent=inc)
    assert v_win.status == EvalithVerdictStatus.ACCEPTED
    assert compute_trajectory_reward(win, v_win) == 2.5


def test_end_to_end_trajectory_binding_repair_chain_gdrive_and_exports(tmp_path: Path) -> None:
    inc = _mk_receipt(run_id="inc_tp2", version="v1.6.4", tps=250.0, ttft=25000.0, tpot=30.0, itl_p99=300.0)
    failed_cand = _mk_receipt(
        run_id="trial_bad",
        version="exp-1",
        tps=420.0,
        ttft=14000.0,
        tpot=18.0,
        itl_p99=220.0,
        gate_ok=False,
    )
    repaired_cand = _mk_receipt(
        run_id="trial_fix",
        version="exp-2",
        tps=375.0,
        ttft=16000.0,
        tpot=20.0,
        itl_p99=210.0,
        gate_ok=True,
    )

    fake_drv = _FakeGDrive()
    syncer = GDriveBenchmarkSync("ROOT_DRV", runner=fake_drv.run, max_workers=1)
    ev_root = tmp_path / "evidence"
    db_path = tmp_path / "archive.sqlite"

    with XEngineArchive(db_path) as archive:
        r1 = ingest_evalith_receipt_into_archive(
            archive,
            failed_cand,
            evidence_root=ev_root,
            incumbent=inc,
            candidate_id="cand-001",
            patch_bytes=_BAD_PATCH,
            hypothesis="Replace WY triangular solve with Neumann approximation",
            reasoning_trace="Attempting faster linear attention recurrence on SAIL.",
            bottleneck_summary="p1_32k_0pct_c16 lagging competitor by -18% TPS.",
            file_contexts={"worker/xengine_worker/kernels_sail/qwen4_exp_ops.py": "USE_WY_INV = True\n"},
            auto_sync_engines=False,
            gdrive_syncer=syncer,
        )
        assert r1.verdict.status == EvalithVerdictStatus.REJECTED
        assert r1.scalar_reward == -0.5
        assert Path(r1.trajectory_path).is_file()
        assert (Path(r1.evidence_dir) / "attempted.xengine.patch").is_file()
        assert "trajectory.v1.json" in fake_drv.uploaded_names
        assert "attempted.xengine.patch" in fake_drv.uploaded_names
        assert "trajectories.jsonl" in fake_drv.uploaded_names

        r2 = ingest_evalith_receipt_into_archive(
            archive,
            repaired_cand,
            evidence_root=ev_root,
            incumbent=inc,
            candidate_id="cand-002",
            parent_candidate_id="cand-001",
            repair_of_failure=r1.verdict.failure_summary(),
            patch_bytes=_GOOD_PATCH,
            hypothesis="Keep exact IEEE WY solve and reduce BLOCK_V=16 for register pressure",
            reasoning_trace="Neumann failed repeated-key needle; exact WY with BLOCK_V=16 fixes precision and speeds up.",
            bottleneck_summary="p1_32k_0pct_c16 lagging competitor by -18% TPS.",
            auto_sync_engines=False,
            gdrive_syncer=syncer,
        )
        assert r2.verdict.status == EvalithVerdictStatus.ACCEPTED
        assert r2.parent_candidate_id == "cand-001"
        assert r2.scalar_reward > 2.0

    ledger = Path(r2.trajectory_ledger_path)
    loaded = load_trajectories(ledger)
    assert len(loaded) == 2
    assert all(isinstance(r, TrajectoryRecordV1) for r in loaded)
    assert loaded[1].parent_candidate_id == "cand-001"

    # Export SFT (multi-turn repair conversation), DPO (direct repair pair), and GRPO.
    sft_out = tmp_path / "sft.jsonl"
    dpo_out = tmp_path / "dpo.jsonl"
    grpo_out = tmp_path / "grpo.jsonl"
    assert export_sft_dataset(loaded, sft_out) == 1
    assert export_dpo_dataset(loaded, dpo_out) == 1
    assert export_grpo_dataset(loaded, grpo_out) == 2

    sft_row = json.loads(sft_out.read_text(encoding="utf-8").splitlines()[0])
    # System + parent user + parent bad assistant + Evalith rejection feedback + repaired assistant
    assert len(sft_row["messages"]) == 5
    assert "needle_4k_repeated_cold" in sft_row["messages"][3]["content"]

    dpo_row = json.loads(dpo_out.read_text(encoding="utf-8").splitlines()[0])
    assert dpo_row["metadata"]["pair_type"] == "direct_repair"
    assert "BLOCK_V = 16" in dpo_row["chosen"]
    assert "USE_WY_INV = False" in dpo_row["rejected"]

    grpo_rows = [json.loads(line) for line in grpo_out.read_text(encoding="utf-8").splitlines()]
    assert grpo_rows[0]["reward"] == -0.5
    assert grpo_rows[1]["reward"] > 2.0

    # Harness negative-memory distillation + CLI export command
    mem = summarize_recent_failures_for_harness(loaded, hardware="ppu-zw810e", tp_size=2)
    assert "cand-001" in mem
    assert "needle_4k_repeated_cold" in mem

    runner = CliRunner()
    cli_dpo = tmp_path / "cli_dpo.jsonl"
    res_cli = runner.invoke(
        app,
        ["evalith-export-trajectories", str(ledger), "--format", "dpo", "--out", str(cli_dpo)],
    )
    assert res_cli.exit_code == 0, res_cli.output
    assert cli_dpo.is_file()

    res_mem = runner.invoke(
        app,
        ["evalith-export-trajectories", str(ledger), "--format", "harness-memory"],
    )
    assert res_mem.exit_code == 0, res_mem.output
    assert "cand-001" in res_mem.output


def test_trajectory_rejects_private_ip_leak(tmp_path: Path) -> None:
    inc = _mk_receipt(run_id="inc_p", version="v1.6.4", tps=300.0, ttft=15000.0, tpot=20.0)
    cand = _mk_receipt(run_id="cand_p", version="v1.6.5", tps=360.0, ttft=12000.0, tpot=18.0)
    ip = ".".join(["10", "255", "0", "99"])
    with XEngineArchive(tmp_path / "p.sqlite") as archive:
        with pytest.raises(ValueError, match="Evolith-Traj-Priv-01"):
            ingest_evalith_receipt_into_archive(
                archive,
                cand,
                evidence_root=tmp_path / "ev",
                incumbent=inc,
                bottleneck_summary=f"measured on {ip}",
                auto_sync_engines=False,
            )

"""Integration & adversarial tests for Issue #73 P0-1 & P0-3.

Covers:
1. `P0-1`: `XEngineRSILoop` <-> resident `WorkbenchGpuDaemon` RPC Tier-0 bridge,
   `sleep`/`wake` VRAM lending around cold verification, Rust/non-worker cold
   bypass, and `HotScreenAgreementLedger` fail-closed circuit breaker.
2. `P0-3`: First-class wiring of `stall_gate.py`, `execution_evidence.py`,
   `agent_replay.py`, `shadow_calibration.py`, and `perf_model.py` into
   `gates.py`, `task.py`, `loop.py`, and `cli_xengine.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gates import (
    build_gate_contract,
    evaluate_candidate,
    validate_monotonic_gate_contract,
)
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, TierMetric, XEngineRSITask
from evolith.xengine.tier0_prescreen import (
    HotScreenAgreementEntry,
    HotScreenAgreementLedger,
)


def _diff_bytes(rel_path: str, line: str) -> bytes:
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        f"@@ -1,1 +1,2 @@\n"
        f"+{line}\n"
    ).encode("utf-8")


class _MockHotScreenDaemonClient:
    """In-memory `HotScreenClientProtocol` double mirroring `WorkbenchGpuDaemon` RPC responses."""

    def __init__(self, candidate_tok_s_seq: list[float]) -> None:
        self._cand_seq = list(candidate_tok_s_seq)
        self._active_patch = ""
        self._current_cand_tok_s = 100.0
        self.calls: list[str] = []

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        import hashlib

        self.calls.append(method)
        if method == "ping":
            return {"ok": True, "verified_patch_rollback": True}
        if method == "rollback_last":
            self._active_patch = ""
            return {"ok": True, "rolled_back": True}
        if method == "inner_screen":
            tok_s = self._current_cand_tok_s if self._active_patch else 100.0
            return {
                "ok": True,
                "elapsed_ms": 12.0,
                "active_patch_sha256": hashlib.sha256(self._active_patch.encode()).hexdigest(),
                "context_len": 512,
                "geomean_tok_s": tok_s,
                "eager_fallback_steps": 0,
                "graph_guard_failures": 0,
                "graph_replay_steps": 8,
                "triton_recompilations": 0,
                "buckets": [],
            }
        if method == "hot_apply":
            patch_txt = str(params.get("patch_text") or "")
            self._active_patch = patch_txt
            if patch_txt:
                self._current_cand_tok_s = self._cand_seq.pop(0)
            return {
                "ok": True,
                "committed": True,
                "applied_patch_sha256": hashlib.sha256(patch_txt.encode()).hexdigest(),
                "rolled_back": False,
                "shadow_token_match_rate": 1.0,
            }
        if method in ("sleep", "wake"):
            return {"ok": True}
        raise AssertionError(f"Unexpected RPC method: {method}")


class _Tier0Workspace:
    def __init__(self, task: XEngineRSITask, file_seq: list[str]) -> None:
        self.task = task
        self._files = list(file_seq)

    def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
        cdir = self.task.candidates_dir / candidate_id
        cdir.mkdir(parents=True, exist_ok=True)
        return cdir

    def isolated_proposer_sandbox(self, candidate_dir: Path):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            yield candidate_dir

        return _ctx()

    def capture_patch_stats(self, sandbox_dir: Path):
        from evolith.xengine.task import PatchStats

        rel = self._files.pop(0)
        return PatchStats(
            patch=_diff_bytes(rel, "x_opt = 1"),
            changed_lines=1,
            changed_files=(rel,),
        )

    def apply_patch(self, target_dir: Path, patch: bytes) -> None:
        return None

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        from evolith.xengine.workspace import XEngineWorkspace

        module = source_dir / "worker/xengine_worker/models/deepseek_v41_sm120.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(f"revision = {destination.name!r}")
        return XEngineWorkspace(self.task).freeze_source(source_dir, destination)


class _SimpleProposer:
    def __init__(self) -> None:
        self.idx = 0

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.idx += 1
        return (
            f'EVOLITH_PROPOSAL_JSON: {{"hypothesis": "opt {self.idx}", '
            f'"niche_key": "(plane=l1_kernel,focus=opt_{self.idx})", "patch_summary": "opt"}}'
        )


class _CountingColdRemote:
    def __init__(self) -> None:
        self.cold_screen_calls = 0
        self.cold_verify_calls = 0

    def preflight(self) -> None:
        return None

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        p = baseline_archive.parent / "base-screen.json"
        p.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "in512_c1",
                            "repeat": 0,
                            "output_throughput_tok_s": 100.0,
                            "median_ttft_ms": 20.0,
                            "mean_tpot_ms": 5.0,
                            "p99_itl_ms": 6.0,
                        },
                        {
                            "label": "in512_c32",
                            "repeat": 0,
                            "output_throughput_tok_s": 800.0,
                            "median_ttft_ms": 40.0,
                            "mean_tpot_ms": 8.0,
                            "p99_itl_ms": 10.0,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return p

    def screen(self, candidate_id: str, candidate_archive: Path, evidence_dir: Path) -> Path:
        self.cold_screen_calls += 1
        (evidence_dir / "screen-parity.json").write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        p = evidence_dir / "screen-metrics.json"
        p.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "in512_c1",
                            "repeat": 0,
                            "output_throughput_tok_s": 106.0,
                            "median_ttft_ms": 19.5,
                            "mean_tpot_ms": 4.8,
                            "p99_itl_ms": 5.8,
                        },
                        {
                            "label": "in512_c32",
                            "repeat": 0,
                            "output_throughput_tok_s": 850.0,
                            "median_ttft_ms": 39.0,
                            "mean_tpot_ms": 7.7,
                            "p99_itl_ms": 9.6,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return p

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence_dir: Path,
    ) -> tuple[Path, Path, Path]:
        self.cold_verify_calls += 1
        labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")
        base_rows = [
            {
                "label": lbl,
                "repeat": rep,
                "output_throughput_tok_s": 500.0,
                "median_ttft_ms": 30.0,
                "mean_tpot_ms": 6.0,
                "p99_itl_ms": 8.0,
            }
            for lbl in labels
            for rep in range(2)
        ]
        cand_rows = [
            {
                "label": lbl,
                "repeat": rep,
                "output_throughput_tok_s": 530.0,
                "median_ttft_ms": 29.0,
                "mean_tpot_ms": 5.7,
                "p99_itl_ms": 7.6,
            }
            for lbl in labels
            for rep in range(2)
        ]
        b_json = evidence_dir / "baseline-metrics.json"
        c_json = evidence_dir / "candidate-metrics.json"
        p_json = evidence_dir / "verify-parity.json"
        b_json.write_text(json.dumps({"tiers": base_rows}), encoding="utf-8")
        c_json.write_text(json.dumps({"tiers": cand_rows}), encoding="utf-8")
        p_json.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return c_json, b_json, p_json


def test_p0_1_workbench_tier0_prunes_loser_verifies_winner_and_honors_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *args, **kw: None)

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        max_generations=3,
        repeats=2,
        enable_tier0_prescreen=True,
        tier0_min_speedup=1.02,
    )
    # Gen 1: slow worker patch (96 tok/s < 100 tok/s -> 0.96x) -> pruned at Tier-0 (0 cold runs!)
    # Gen 2: fast worker patch (108 tok/s -> 1.08x) -> passes Tier-0, sleeps daemon, runs cold Verify, wakes daemon!
    # Gen 3: Rust scheduler patch -> ineligible for Tier-0 -> goes straight to cold Screen + Verify!
    hot_client = _MockHotScreenDaemonClient([96.0, 108.0])
    cold_remote = _CountingColdRemote()
    ws = _Tier0Workspace(
        task,
        [
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "crates/xe-scheduler/src/serving.rs",
        ],
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    loop = XEngineRSILoop(
        task,
        workspace=ws,
        archive=archive,
        proposer=_SimpleProposer(),
        remote=cold_remote,
        hot_screen_client=hot_client,
    )
    statuses = loop.run()
    assert statuses == [
        CandidateStatus.SCREEN_REJECTED,
        CandidateStatus.ACCEPTED,
        CandidateStatus.ACCEPTED,
    ]
    # Gen 1 was pruned before touching cold containers -> only 2 cold Screen/Verify runs!
    assert cold_remote.cold_screen_calls == 2
    assert cold_remote.cold_verify_calls == 2
    assert "sleep" in hot_client.calls and "wake" in hot_client.calls

    ledger = HotScreenAgreementLedger(task.hot_screen_agreement_path)
    entries = ledger.load_entries()
    assert len(entries) == 1
    assert entries[0].hot_screen_winner is True
    assert entries[0].cold_validation_winner is True
    assert ledger.status().circuit_broken is False

    # Negative control: 1 correctness disagreement trips fail-closed circuit breaker!
    st = ledger.record(
        HotScreenAgreementEntry(
            candidate_id="g-disagree",
            hot_screen_winner=True,
            cold_validation_winner=False,
            correctness_agreed=False,
        )
    )
    assert st.verdict == "drop"
    assert st.circuit_broken is True


def test_p0_3_extended_gates_shadow_calibration_and_topology_cli(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    contract_path = repo_root / "src/evolith/xengine/contracts/issue51_preregistered_gates.json"

    # 1. Shadow traffic JSONL dynamically synthesizes 32K-128K `verify_tiers` on XEngineRSITask
    shadow_file = tmp_path / "shadow.jsonl"
    shadow_rows = [
        {"cached_len": 32000, "uncached_len": 4096, "output_len": 256, "concurrency": 4 + (i % 4)}
        for i in range(10)
    ]
    shadow_file.write_text(
        "\n".join(json.dumps(r) for r in shadow_rows) + "\n", encoding="utf-8"
    )
    dyn_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        shadow_traffic_jsonl=shadow_file,
    )
    assert "agent_p50:" in dyn_task.verify_tiers
    assert "agent_p95:" in dyn_task.verify_tiers

    # 2. Monotonic gate lock protects `stall_gate_contract_sha256` and `require_policy_execution_evidence`
    strict_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        repeats=2,
        verify_tiers="t1:4:8:512:64",
        stall_gate_contract_path=contract_path,
        require_policy_execution_evidence=True,
        policy_target_ops=("sm120_candidate_mqa",),
    )
    relaxed_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        repeats=2,
        verify_tiers="t1:4:8:512:64",
        stall_gate_contract_path=None,
        require_policy_execution_evidence=False,
    )
    c_strict, _ = build_gate_contract(strict_task)
    c_relaxed, _ = build_gate_contract(relaxed_task)
    mono_ok, mono_reasons = validate_monotonic_gate_contract(c_strict, c_relaxed)
    assert mono_ok is False
    assert any("stall_gate_contract_sha256" in r for r in mono_reasons)
    assert any("require_policy_execution_evidence" in r for r in mono_reasons)

    # 3. `evaluate_candidate` enforces `StallGate`, `ExecEvidence`, and `AgentReplay` fail-closed!
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    parity_path = ev_dir / "verify-parity.json"
    parity_path.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    base_metrics = {
        "t1": [
            TierMetric(
                label="t1",
                repeat=r,
                output_throughput_tok_s=100.0,
                median_ttft_ms=20.0,
                mean_tpot_ms=5.0,
                p99_itl_ms=6.0,
            )
            for r in range(2)
        ]
    }
    cand_metrics = {
        "t1": [
            TierMetric(
                label="t1",
                repeat=r,
                output_throughput_tok_s=108.0,
                median_ttft_ms=19.0,
                mean_tpot_ms=4.8,
                p99_itl_ms=5.8,
            )
            for r in range(2)
        ]
    }
    # Without stall/exec-audit files -> fails closed!
    dec_missing = evaluate_candidate(base_metrics, cand_metrics, parity_path, strict_task)
    assert dec_missing.accepted is False
    assert any("[StallGate]" in r for r in dec_missing.reasons)
    assert any("[ExecEvidence]" in r for r in dec_missing.reasons)

    # 4. CLI checks for `xengine-calibrate-shadow` and `xengine-rank-topologies`
    runner = CliRunner()
    res_cal = runner.invoke(
        app,
        [
            "xengine-calibrate-shadow",
            "--shadow-jsonl",
            str(shadow_file),
            "--backport-kernel",
            "sm120_mhc_sinkhorn",
            "--source-relpath",
            "worker/xengine_worker/kernels_sm120/mhc.cu",
            "--verified-speedup-pct",
            "10.77",
        ],
    )
    assert res_cal.exit_code == 0, res_cal.stdout
    cal_json = json.loads(res_cal.stdout)
    assert "vllm_backport_manifest" in cal_json

    res_topo = runner.invoke(
        app,
        ["xengine-rank-topologies", "--phase", "prefill", "--batch-tokens", "8192"],
    )
    assert res_topo.exit_code == 0, res_topo.stdout
    topo_json = json.loads(res_topo.stdout)
    assert len(topo_json) == 3

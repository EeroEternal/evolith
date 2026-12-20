from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import httpx
import pytest

from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    FactKind,
    FactLedger,
    InvalidationFingerprint,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.memory_ring import (
    load_memory_ring_with_ids,
    load_session_knowledge_delta_with_ids,
)
from evolith.xengine.proposer import GeminiProposer
from evolith.xengine.task import CandidateStatus, XEngineRSITask


def _init_mini_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    target = repo / "worker" / "xengine_worker" / "models" / "deepseek_v41_sm120.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()


def _make_fact(subject: str, summary: str, *, kind: FactKind = FactKind.CONSTRUCTIVE_RECIPE) -> DistilledFact:
    return DistilledFact(
        kind=kind,
        evidence_kind=CausalEvidenceKind.PAIRED_REPEAT_WINNER,
        subject_key=subject,
        scope_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        summary=summary,
        actionable_rule=f"Apply {subject}",
        evidence_sha256=hashlib.sha256(subject.encode()).hexdigest(),
        source_candidate_ids=("g0001-aaaa1111",),
        fingerprint=InvalidationFingerprint(gpu_arch="sm120"),
    )


def test_memory_ring_returns_dynamic_fact_ids_and_roi_prunes_dead_facts(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    ledger = FactLedger(knowledge_dir)
    f_dead = _make_fact("dead_opt", "Dead optimization with zero accepts")
    f_winner = _make_fact("winner_opt", "High ROI optimization")
    f_delta = _make_fact("delta_opt", "Intra-session newly distilled fact")

    ledger.append_session_facts([f_dead, f_winner])
    ledger.compact_epoch()
    ledger.append_session_facts([f_delta])

    rendered, ring_ids = load_memory_ring_with_ids(
        tmp_path,
        allowed_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        hardware_arch="sm120",
        knowledge_dir=knowledge_dir,
    )
    assert "High ROI optimization" in rendered
    assert f_dead.fact_id in ring_ids
    assert f_winner.fact_id in ring_ids

    delta_rendered, delta_ids = load_session_knowledge_delta_with_ids(
        knowledge_dir,
        allowed_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        hardware_arch="sm120",
    )
    assert "Intra-session newly distilled fact" in delta_rendered
    assert delta_ids == (f_delta.fact_id,)

    # Compact with dead_fact_ids and ROI scores: dead_opt must be pruned, winner_opt retained first.
    report = ledger.compact_epoch(
        max_facts=1,
        dead_fact_ids=(f_dead.fact_id,),
        fact_roi_scores={f_winner.fact_id: 0.75, f_delta.fact_id: 0.10},
    )
    assert report.pruned_by_low_roi == 1
    snap = ledger.load_frozen_snapshot()
    assert [f.fact_id for f in snap.facts] == [f_winner.fact_id]


def test_archive_persists_proposer_backend_and_prediction_telemetry(tmp_path: Path) -> None:
    db = tmp_path / "archive.sqlite3"
    ev_dir = tmp_path / "evidence" / "g0001-1111"
    ev_dir.mkdir(parents=True)
    with XEngineArchive(db) as archive:
        archive.start_candidate(
            "g0001-1111",
            1,
            None,
            b"diff --git a/x b/x\n",
            "abc123",
            evidence_dir=str(ev_dir),
            proposer_backend="openai",
            target_segment="decode_attention",
            expected_cut_us=42.5,
            theoretical_floor_us=180.0,
        )
        archive.start_candidate(
            "g0002-2222",
            2,
            None,
            b"diff --git a/x b/x\n",
            "def456",
            proposer_backend="gemini",
        )
        row = archive.get_candidate("g0001-1111")
        assert row["proposer_backend"] == "openai"
        assert row["target_segment"] == "decode_attention"
        assert row["expected_cut_us"] == 42.5
        assert row["theoretical_floor_us"] == 180.0
        assert archive.list_proposer_backends() == ["openai", "gemini"]
        assert archive.list_evidence_dirs() == [ev_dir]


def test_gemini_proposer_accepts_stage1_scout_probe_without_diff_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_repo(repo)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir=tmp_path / "state",
        allowed_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        proposer_backend="gemini",
        propose_only=True,
    )
    probe_text = (
        "EVOLITH_SCOUT_PROBE_BEGIN\n"
        "import json, sys\n"
        "print(json.dumps({'ok': True}))\n"
        "EVOLITH_SCOUT_PROBE_END\n"
    )

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": probe_text}]},
                    }
                ]
            },
        )

    proposer = GeminiProposer(
        task,
        api_key="test-key",
        include_apc_snapshot=False,
        transport=httpx.MockTransport(_handler),
    )
    prompt = "Optional Stage-1 Scout Probe Protocol:\nMeasure bottleneck."
    out = proposer.propose(repo, prompt, tmp_path / "ev")
    assert "EVOLITH_SCOUT_PROBE_BEGIN" in out
    assert "EVOLITH_SCOUT_PROBE_END" in out


class _StubProposer:
    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.prompts: list[str] = []
        self._n = 0

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.prompts.append(prompt)
        self._n += 1
        target = candidate_dir / self.rel_path
        target.write_text(f"VALUE = {self._n + 1}\n", encoding="utf-8")
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Optimize hot path", '
            '"niche_key": "(plane=l1_kernel,focus=test)", '
            '"patch_summary": "Bump VALUE", '
            '"target_segment": "decode_step", '
            '"expected_cut_us": 25.0, '
            '"theoretical_floor_us": 120.0}\n'
        )


class _ViolationRemote:
    def preflight(self) -> None:
        return None

    @staticmethod
    def _bench(
        path: Path,
        label: str,
        tok_s: float,
        repeats: int = 1,
        *,
        idle_kv_cache_usage: float | None = None,
    ) -> Path:
        rows = []
        for rep in range(repeats):
            row: dict[str, object] = {
                "label": label,
                "repeat": rep,
                "output_throughput_tok_s": tok_s,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 20.0,
            }
            if idle_kv_cache_usage is not None:
                row["idle_kv_cache_usage"] = idle_kv_cache_usage
            rows.append(row)
        path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
        return path

    def screen(self, candidate_id: str, archive: Path, evidence_dir: Path) -> Path:
        metrics = self._bench(evidence_dir / "screen-metrics.json", "in512_c16", 1200.0, repeats=1)
        parity = evidence_dir / "screen-parity.json"
        parity.write_text(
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
        return metrics

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence_dir: Path,
    ) -> tuple[Path, Path, Path]:
        base = self._bench(evidence_dir / "baseline-metrics.json", "in512_c128", 1000.0, repeats=4)
        # Explicit idle KV cache leak triggers TraceConformance VIOLATION.
        cand = self._bench(
            evidence_dir / "candidate-metrics.json",
            "in512_c128",
            1200.0,
            repeats=4,
            idle_kv_cache_usage=0.15,
        )
        parity = evidence_dir / "verify-parity.json"
        # Explicit KV conservation violation triggers TraceConformance VIOLATION.
        parity.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "kv_pages_before": 100,
                    "kv_pages_after": 92,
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
        return cand, base, parity


def test_loop_gates_on_trace_violation_and_runs_stagnation_and_cost_estimator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    sha = _init_mini_repo(repo)
    rel_path = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    state_dir = tmp_path / "state"
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir=state_dir,
        baseline_sha=sha,
        allowed_roots=(rel_path,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=1,
        proposer_backend="openai",
        enable_tree_search=False,
        advisor_stall_trigger=2,
    )
    proposer = _StubProposer(rel_path)
    with XEngineArchive(state_dir / "archive.sqlite3") as archive:
        # Seed 2 prior rejections + 1 observed stage-costs.json so both StagnationDoctor
        # and observed cold_verify estimation activate.
        for idx in (1, 2):
            ev = state_dir / "evidence" / f"g000{idx}-seed"
            ev.mkdir(parents=True)
            (ev / "stage-costs.json").write_text(
                json.dumps({"wall_s_by_stage": {"cold_verify": 420.0}}),
                encoding="utf-8",
            )
            archive.start_candidate(
                f"g000{idx}-seed",
                idx,
                None,
                b"diff --git a/a b/a\n",
                f"hash{idx}",
                niche_key=f"(plane=l2_scheduler,focus=seed_{idx})",
                evidence_dir=str(ev),
                upstream_sha=sha,
                proposer_backend="kimi",
            )
            archive.finish_candidate(
                f"g000{idx}-seed",
                CandidateStatus.VERIFY_REJECTED,
                str(ev),
                "prior miss",
            )

        loop = XEngineRSILoop(task, archive=archive, proposer=proposer, remote=_ViolationRemote())
        assert loop._estimate_cold_verify_sec() == 420.0
        statuses = loop.run()

        assert statuses == [CandidateStatus.VERIFY_REJECTED]
        assert any("Stagnation Doctor Intervention" in p for p in proposer.prompts)
        flywheel = json.loads(
            (task.state_dir / "self-hosting-flywheel.json").read_text(encoding="utf-8")
        )
        # 2 seeded kimi + 1 openai -> 3 total sessions (not fabricated 3x openai).
        assert flywheel["total_sessions"] == 3
        assert (task.state_dir / "stage-costs-summary.json").is_file()

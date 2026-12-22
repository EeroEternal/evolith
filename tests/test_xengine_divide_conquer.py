from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.composer import (
    PatchCandidateItem,
    compose_patch_sequence,
    select_orthogonal_patch_subset,
)
from evolith.xengine.divide_conquer import (
    JudgeVerdict,
    build_divide_conquer_plan,
)
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.profiling import (
    build_hardware_reflection_card,
    build_step_phase_map,
    format_phase_map_card,
    parse_kineto_phase_profile,
)
from evolith.xengine.task import CandidateStatus, XEngineRSITask
from evolith.xengine.workspace import XEngineWorkspace

_GIT_ENV = {
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@local.invalid",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@local.invalid",
}


def _init_mini_xengine_repo(repo_dir: Path) -> str:
    """Create a real minimal git repo with disjoint phase source files and Kineto phase map."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "worker/xengine_worker/p2p_probe.py": "P2P_THRESHOLD = 4096\n",
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py": "MOE_TILE_N = 64\n",
        "worker/xengine_worker/models/deepseek_v41_sm120.py": "ATTN_BUCKET = 32\n",
        "worker/xengine_worker/runtime_loop.py": "HOST_STAGE_DEPTH = 2\n",
        "crates/xe-scheduler/src/serving.rs": "pub const MAX_MIXED_STEP_TOKENS: usize = 3072;\n",
        "worker/xengine_worker/shm_bridge.py": "# pinned wire bridge\nPINNED = 1\n",
        "docs/benchmarks/step_phase_map.json": json.dumps(
            {
                "cpu_wall_ms": 10.0,
                "gpu_active_ms": 8.0,
                "phases": {
                    "collectives": {
                        "duration_ms": 3.5,
                        "roots": ["worker/xengine_worker/p2p_probe.py"],
                        "evidence": "shm_v5 80-call allreduce",
                    },
                    "moe_gemm": {
                        "duration_ms": 3.0,
                        "roots": ["worker/xengine_worker/kernels_sm120/dsv41_native_ops.py"],
                        "evidence": "MXFP4 grouped MoE GEMM",
                    },
                    "launch_gap": {
                        "duration_ms": 2.0,
                        "roots": ["crates/xe-scheduler/src/serving.rs"],
                        "evidence": "cpu_wall - gpu_active host staging",
                    },
                    "mla_swa_attn": {
                        "duration_ms": 1.2,
                        "roots": ["worker/xengine_worker/models/deepseek_v41_sm120.py"],
                        "evidence": "MLA decode attention",
                    },
                    "epilogue_norm": {
                        "duration_ms": 0.3,
                        "roots": ["worker/xengine_worker/env_config.py"],
                        "evidence": "tiny epilogue below 5% Amdahl floor",
                    },
                },
            },
            indent=2,
        ),
    }
    for rel, content in files.items():
        path = repo_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=_GIT_ENV, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, env=_GIT_ENV, check=True)
    subprocess.run(
        ["git", "commit", "--no-gpg-sign", "-qm", "initial"],
        cwd=repo_dir,
        env=_GIT_ENV,
        check=True,
    )
    return (
        subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=repo_dir,
            env=_GIT_ENV,
            capture_output=True,
            check=True,
        )
        .stdout.decode("utf-8")
        .strip()
    )


class _StubRemote:
    def __init__(self, candidate_tps: float = 112.0) -> None:
        self.candidate_tps = candidate_tps
        self.verify_calls = 0

    def preflight(self) -> None:
        return

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        path = baseline_archive.parent / "base-screen.json"
        return self._bench(path, 100.0, labels=("in512_c1",), repeats=1)

    def screen(self, candidate_id: str, source: Path, evidence: Path) -> Path:
        self._parity(evidence / "screen-parity.json")
        return self._bench(
            evidence / "screen-metrics.json",
            self.candidate_tps,
            labels=("in512_c1",),
            repeats=1,
        )

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence: Path,
    ) -> tuple[Path, Path, Path]:
        self.verify_calls += 1
        labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")
        cand = self._bench(
            evidence / "candidate-metrics.json", self.candidate_tps, labels=labels, repeats=4
        )
        base = self._bench(
            evidence / "baseline-metrics.json", 100.0, labels=labels, repeats=4
        )
        parity = self._parity(evidence / "verify-parity.json")
        return cand, base, parity

    @staticmethod
    def _parity(path: Path) -> Path:
        path.write_text(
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
        return path

    @staticmethod
    def _bench(
        path: Path,
        throughput: float,
        *,
        labels: tuple[str, ...],
        repeats: int,
    ) -> Path:
        tiers = [
            {
                "label": lbl,
                "repeat": rep,
                "output_throughput_tok_s": throughput,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 18.0,
            }
            for lbl in labels
            for rep in range(repeats)
        ]
        path.write_text(json.dumps({"tiers": tiers}), encoding="utf-8")
        return path


def _make_task(
    project_root: Path,
    source_repo: Path,
    sha: str,
    *,
    fanout: int = 3,
    divide_and_conquer: bool = True,
    fanout_max_fix_attempts: int = 1,
    propose_only: bool = False,
) -> XEngineRSITask:
    return XEngineRSITask(
        project_root=project_root,
        source_repo=source_repo,
        baseline_sha=sha,
        remote_host="gpu.invalid",
        campaign="none",
        propose_only=propose_only,
        divide_and_conquer=divide_and_conquer,
        fanout=fanout,
        fanout_max_fix_attempts=fanout_max_fix_attempts,
        pinned_spec_files=("worker/xengine_worker/shm_bridge.py",),
        allowed_roots=(
            "worker/xengine_worker/p2p_probe.py",
            "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "crates/xe-scheduler/src/serving.rs",
            "worker/xengine_worker/runtime_loop.py",
            "worker/xengine_worker/env_config.py",
        ),
    )


def test_parse_kineto_trace_real_flash_template_and_launch_gap_bubble() -> None:
    """Regression test from real RTX 5090 Kineto trace: FlashAttention with `cutlass::` template
    args must classify as `mla_swa_attn` (not `moe_gemm`), and GPU idle bubble must dominate
    partial `cudaLaunchKernel` CPU durations.
    """
    payload = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "internal::gemvx::kernel<int, __nv_bfloat16>",
                "ts": 0.0,
                "dur": 800.0,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "void pytorch_flash::flash_fwd_splitkv_kernel<cutlass::bfloat16_t>",
                "ts": 5000.0,
                "dur": 200.0,
            },
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "ts": 100.0,
                "dur": 300.0,
            },
        ]
    }
    pm = parse_kineto_phase_profile(payload)
    assert pm is not None
    by_id = {s.phase_id: s for s in pm.phases}
    assert "mla_swa_attn" in by_id
    assert by_id["mla_swa_attn"].duration_ms == pytest.approx(0.2, abs=1e-3)
    assert by_id["moe_gemm"].duration_ms == pytest.approx(0.8, abs=1e-3)
    # GPU span = 5.2ms, GPU active = 1.0ms -> launch_gap = 4.2ms (not 0.3ms cudaLaunchKernel)
    assert by_id["launch_gap"].duration_ms == pytest.approx(4.2, abs=1e-2)
    assert pm.total_step_ms == pytest.approx(5.2, abs=1e-2)


def test_parse_kineto_trace_and_phase_map_selection(tmp_path: Path) -> None:
    payload = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "shm_v5_allreduce_kernel", "ts": 0, "dur": 4000},
            {"ph": "X", "cat": "kernel", "name": "b12x_moe_grouped_gemm", "ts": 4500, "dur": 3500},
            {"ph": "X", "cat": "kernel", "name": "mla_flash_decode", "ts": 8500, "dur": 1000},
            {"ph": "X", "cat": "kernel", "name": "rmsnorm_epilogue", "ts": 9700, "dur": 200},
        ]
    }
    pm = parse_kineto_phase_profile(payload)
    assert pm is not None
    assert pm.source == "kineto_trace"
    assert pm.gpu_active_ms == pytest.approx(8.7, abs=0.05)
    assert pm.cpu_wall_ms == pytest.approx(9.9, abs=0.05)
    # cpu_wall - gpu_active automatically produces launch_gap slice (~1.2ms)
    by_id = {s.phase_id: s for s in pm.phases}
    assert "launch_gap" in by_id
    assert by_id["collectives"].cost_share > by_id["moe_gemm"].cost_share > by_id["mla_swa_attn"].cost_share
    assert by_id["epilogue_norm"].amdahl_eligible is False

    allowed = (
        "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "crates/xe-scheduler/src",
    )
    # Block collectives via 2-strike circuit breaker and select top 2 remaining disjoint phases
    selected = pm.select_orthogonal_fanout_phases(
        fanout=2,
        allowed_roots=allowed,
        blocked_niches={"(plane=l1_kernel,focus=phase_collectives)": ["rej1", "rej2"]},
        min_cost_share=0.05,
    )
    assert [s.phase_id for s in selected] == ["moe_gemm", "launch_gap"]
    assert set(selected[0].suggested_roots).isdisjoint(set(selected[1].suggested_roots))

    card = format_phase_map_card(pm)
    assert "[Step Phase Map Attribution" in card
    assert "collectives" in card
    assert "LOW-ROI(<5%)" in card


def test_reflection_card_injects_step_phase_map_from_kineto_cache(tmp_path: Path) -> None:
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "latest-kineto-phase-map.json").write_text(
        json.dumps(
            {
                "cpu_wall_ms": 12.0,
                "gpu_active_ms": 10.0,
                "phases": {"collectives": 5.0, "moe_gemm": 4.0, "mla_swa_attn": 1.0},
            }
        ),
        encoding="utf-8",
    )
    card = build_hardware_reflection_card(cand_dir, baseline_cache_dir=cache_dir)
    assert "[Step Phase Map Attribution" in card
    assert "launch_gap" in card


def test_task_divide_and_conquer_validation_and_cli_flags(tmp_path: Path) -> None:
    t_default = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        divide_and_conquer=True,
    )
    assert t_default.fanout == 3
    assert t_default.divide_and_conquer is True

    t_fan = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path, fanout=2)
    assert t_fan.divide_and_conquer is True

    with pytest.raises(ValueError, match="divide_and_conquer requires fanout >= 2"):
        XEngineRSITask(
            project_root=tmp_path,
            source_repo=tmp_path,
            divide_and_conquer=True,
            fanout=1,
        )

    runner = CliRunner()
    res = runner.invoke(app, ["xengine-evolve", "--help"])
    assert res.exit_code == 0
    assert "--divide-and-conquer" in res.stdout
    assert "--fanout" in res.stdout
    assert "--fanout-fix-attempts" in res.stdout


def test_nway_compose_patch_sequence_and_orthogonal_subset(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_xengine_repo(repo)

    def _make_diff(rel: str, old: str, new: str) -> bytes:
        target = repo / rel
        target.write_text(new, encoding="utf-8")
        diff = subprocess.run(
            ["git", "diff", "--binary", "--full-index", "HEAD"],
            cwd=repo,
            env=_GIT_ENV,
            capture_output=True,
            check=True,
        ).stdout
        target.write_text(old, encoding="utf-8")
        return diff

    p1 = _make_diff("worker/xengine_worker/p2p_probe.py", "P2P_THRESHOLD = 4096\n", "P2P_THRESHOLD = 8192\n")
    p2 = _make_diff(
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        "MOE_TILE_N = 64\n",
        "MOE_TILE_N = 128\n",
    )
    p3 = _make_diff(
        "crates/xe-scheduler/src/serving.rs",
        "pub const MAX_MIXED_STEP_TOKENS: usize = 3072;\n",
        "pub const MAX_MIXED_STEP_TOKENS: usize = 3584;\n",
    )
    p4_same_unit = _make_diff(
        "worker/xengine_worker/runtime_loop.py",
        "HOST_STAGE_DEPTH = 2\n",
        "HOST_STAGE_DEPTH = 3\n",
    )

    items = [
        PatchCandidateItem(
            item_id="w01-collectives",
            changed_files=("worker/xengine_worker/p2p_probe.py",),
            changed_lines=2,
            patch_bytes=p1,
            priority_score=0.35,
        ),
        PatchCandidateItem(
            item_id="w02-moe_gemm",
            changed_files=("worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",),
            changed_lines=2,
            patch_bytes=p2,
            priority_score=0.30,
        ),
        PatchCandidateItem(
            item_id="w03-launch_gap",
            changed_files=("crates/xe-scheduler/src/serving.rs",),
            changed_lines=2,
            patch_bytes=p3,
            priority_score=0.20,
        ),
        PatchCandidateItem(
            item_id="w04-same-unit-conflict",
            changed_files=("worker/xengine_worker/runtime_loop.py",),
            changed_lines=2,
            patch_bytes=p4_same_unit,
            priority_score=0.15,
        ),
        PatchCandidateItem(
            item_id="w05-file-overlap",
            changed_files=("worker/xengine_worker/p2p_probe.py",),
            changed_lines=2,
            patch_bytes=p1,
            priority_score=0.10,
        ),
    ]
    selected, skipped = select_orthogonal_patch_subset(items, max_changed_lines=100)
    assert [s.item_id for s in selected] == ["w01-collectives", "w02-moe_gemm", "w03-launch_gap"]
    assert "w04-same-unit-conflict" in skipped
    assert "closure conflict" in skipped["w04-same-unit-conflict"]
    assert "w05-file-overlap" in skipped

    combined = compose_patch_sequence(repo, [(s.item_id, s.patch_bytes) for s in selected])
    text = combined.decode("utf-8")
    assert "P2P_THRESHOLD = 8192" in text
    assert "MOE_TILE_N = 128" in text
    assert "MAX_MIXED_STEP_TOKENS: usize = 3584" in text


def test_divide_and_conquer_loop_parallel_fanout_composes_and_accepts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_repo = tmp_path / "src_xengine"
    sha = _init_mini_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    # Keep local cargo/pytest fast and deterministic in unit test.
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *a, **kw: None)

    seen_sandboxes: list[Path] = []
    seen_roots: list[tuple[str, ...]] = []
    lock = threading.Lock()

    class _PhaseWorkerProposer:
        def __init__(self, worker_task: XEngineRSITask) -> None:
            self.task = worker_task

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            with lock:
                seen_sandboxes.append(sandbox_dir.resolve())
                seen_roots.append(self.task.allowed_roots)
            target_rel = self.task.allowed_roots[0]
            target = sandbox_dir / target_rel
            content = target.read_text(encoding="utf-8")
            comment = "// phase_optimized = true\n" if target_rel.endswith(".rs") else "# phase_optimized = True\n"
            target.write_text(content + comment, encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Optimize '
                + target_rel
                + '", "niche_key": "(plane=l1_kernel,focus=phase_opt)", '
                '"patch_summary": "Tuned '
                + target_rel
                + '"}'
            )

    task = _make_task(project_root, source_repo, sha, fanout=3)
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    remote = _StubRemote(candidate_tps=112.0)
    loop = XEngineRSILoop(
        task,
        workspace=XEngineWorkspace(task),
        archive=archive,
        remote=remote,
        proposer_factory=_PhaseWorkerProposer,
    )

    statuses = loop.run()
    assert statuses == [CandidateStatus.ACCEPTED]
    assert remote.verify_calls == 1
    # All 3 workers ran in distinct isolated sandboxes with disjoint roots.
    assert len(seen_sandboxes) == 3
    assert len(set(seen_sandboxes)) == 3
    assert len({r[0] for r in seen_roots}) == 3

    rows = archive.list_candidates()
    assert len(rows) == 1
    row = rows[0]
    assert row["origin"] == "divide_conquer_composed"
    changed_files = json.loads(str(row["changed_files"]))
    assert set(changed_files) == {
        "worker/xengine_worker/p2p_probe.py",
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        "crates/xe-scheduler/src/serving.rs",
    }

    ev_dir = Path(str(row["evidence_dir"]))
    assert (ev_dir / "step-phase-map.json").is_file()
    assert (ev_dir / "divide-conquer-plan.json").is_file()
    dc_res = json.loads((ev_dir / "divide-conquer-results.json").read_text(encoding="utf-8"))
    assert dc_res["composed"] is True
    assert len(dc_res["selected_worker_ids"]) == 3
    assert dc_res["ablation_plan_path"]
    assert Path(dc_res["ablation_plan_path"]).is_file()
    assert (ev_dir / "ablation" / "arm_a.patch").is_file()
    assert (ev_dir / "ablation" / "arm_b.patch").is_file()
    assert (ev_dir / "ablation" / "arm_ab.patch").is_file()

    events = archive.list_events(str(row["candidate_id"]))
    event_types = [str(e["event_type"]) for e in events]
    assert event_types.count("fanout_worker_passed") == 3
    assert "fanout_composed" in event_types
    archive.close()


def test_divide_and_conquer_fixer_recovers_and_nonrecoverable_fails_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_repo = tmp_path / "src_xengine"
    sha = _init_mini_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *a, **kw: None)

    class _MixedWorkerProposer:
        def __init__(self, worker_task: XEngineRSITask) -> None:
            self.task = worker_task

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            rel = self.task.allowed_roots[0]
            if "p2p_probe.py" in rel:
                # Worker 1: first introduces a recoverable RedTeam violation (scalar torch.where out=),
                # then Fixer repairs it cleanly on retry!
                target = sandbox_dir / rel
                if "Fresh-Context Lightweight Fixer" in prompt:
                    target.write_text("P2P_THRESHOLD = 8192\n", encoding="utf-8")
                    return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Fixed P2P threshold", "niche_key": "(plane=l1_kernel,focus=phase_collectives)", "patch_summary": "Fixed p2p"}'
                target.write_text(
                    "import torch\nP2P_THRESHOLD = 8192\n"
                    "def bad(cond, x, dst):\n"
                    "    torch.where(cond, x, 0, out=dst)\n",
                    encoding="utf-8",
                )
                return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Tune P2P", "niche_key": "(plane=l1_kernel,focus=phase_collectives)", "patch_summary": "Tuned p2p"}'
            if "dsv41_native_ops.py" in rel:
                # Worker 2: attempts forbidden out-of-scope write -> must NOT receive Fixer retry.
                (sandbox_dir / "worker/xengine_worker/runtime_loop.py").write_text(
                    "HOST_STAGE_DEPTH = 99\n", encoding="utf-8"
                )
                return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Out of scope", "niche_key": "(plane=l1_kernel,focus=phase_moe_gemm)", "patch_summary": "Bad scope"}'
            # Worker 3: clean immediate pass on Rust scheduler slice
            target = sandbox_dir / rel
            target.write_text("pub const MAX_MIXED_STEP_TOKENS: usize = 3584;\n", encoding="utf-8")
            return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Increase mixed budget", "niche_key": "(plane=l2_scheduler,focus=phase_launch_gap)", "patch_summary": "Mixed budget 3584"}'

    task = _make_task(project_root, source_repo, sha, fanout=3, fanout_max_fix_attempts=1)
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    loop = XEngineRSILoop(
        task,
        workspace=XEngineWorkspace(task),
        archive=archive,
        remote=_StubRemote(candidate_tps=115.0),
        proposer_factory=_MixedWorkerProposer,
    )

    statuses = loop.run()
    assert statuses == [CandidateStatus.ACCEPTED]
    row = archive.list_candidates()[0]
    assert row["origin"] == "divide_conquer_composed"
    ev_dir = Path(str(row["evidence_dir"]))
    dc_res = json.loads((ev_dir / "divide-conquer-results.json").read_text(encoding="utf-8"))
    workers_by_phase = {w["phase_id"]: w for w in dc_res["workers"]}
    assert workers_by_phase["collectives"]["passed"] is True
    assert workers_by_phase["collectives"]["fix_attempts_used"] == 1
    assert workers_by_phase["moe_gemm"]["passed"] is False
    assert workers_by_phase["moe_gemm"]["fix_attempts_used"] == 0
    assert workers_by_phase["launch_gap"]["passed"] is True
    assert set(dc_res["selected_worker_ids"]) == {"w01-collectives", "w03-launch_gap"}

    events = [str(e["event_type"]) for e in archive.list_events(str(row["candidate_id"]))]
    assert "fanout_worker_fixed" in events
    assert "fanout_worker_rejected" in events
    assert "fanout_composed" in events
    archive.close()


def test_divide_and_conquer_judge_and_combined_gate_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_repo = tmp_path / "src_xengine"
    sha = _init_mini_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    # Simulate combined whole-step local gate rejecting when both files are present simultaneously,
    # while individual single-phase patches pass!
    def _reject_combined_only(candidate_dir: Path, active_task: XEngineRSITask, evidence_dir: Path) -> None:
        p1 = (candidate_dir / "worker/xengine_worker/p2p_probe.py").read_text(encoding="utf-8")
        p2 = (candidate_dir / "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py").read_text(
            encoding="utf-8"
        )
        if "8192" in p1 and "128" in p2:
            raise RuntimeError("Simulated cross-phase SM contention on combined whole-step check")

    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", _reject_combined_only)

    class _TwoGoodProposer:
        def __init__(self, worker_task: XEngineRSITask) -> None:
            self.task = worker_task

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            rel = self.task.allowed_roots[0]
            if "p2p_probe.py" in rel:
                (sandbox_dir / rel).write_text("P2P_THRESHOLD = 8192\n", encoding="utf-8")
            elif "dsv41_native_ops.py" in rel:
                (sandbox_dir / rel).write_text("MOE_TILE_N = 128\n", encoding="utf-8")
            else:
                (sandbox_dir / rel).write_text(
                    "pub const MAX_MIXED_STEP_TOKENS: usize = 3584;\n", encoding="utf-8"
                )
            return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Phase tune", "niche_key": "(plane=l1_kernel,focus=phase)", "patch_summary": "Tuned"}'

    # External fresh-context Judge rejects launch_gap worker so only collectives + moe_gemm compete.
    def _judge(worker_dir, assignment, patch_stats, worker_ev) -> JudgeVerdict:
        if assignment.phase_id == "launch_gap":
            return JudgeVerdict(
                passed=False,
                scope_ok=True,
                reasons=["Fresh judge flagged host staging bubble regression risk"],
            )
        return JudgeVerdict(passed=True, scope_ok=True)

    task = _make_task(project_root, source_repo, sha, fanout=3, fanout_max_fix_attempts=0)
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    loop = XEngineRSILoop(
        task,
        workspace=XEngineWorkspace(task),
        archive=archive,
        remote=_StubRemote(candidate_tps=110.0),
        proposer_factory=_TwoGoodProposer,
        judge_callback=_judge,
    )

    statuses = loop.run()
    assert statuses == [CandidateStatus.ACCEPTED]
    row = archive.list_candidates()[0]
    assert row["origin"] == "divide_conquer_single"
    ev_dir = Path(str(row["evidence_dir"]))
    dc_res = json.loads((ev_dir / "divide-conquer-results.json").read_text(encoding="utf-8"))
    assert dc_res["composed"] is False
    assert dc_res["selected_worker_ids"] == ["w01-collectives"]
    assert "combined_validation" in dc_res["composition_skipped"]

    events = [str(e["event_type"]) for e in archive.list_events(str(row["candidate_id"]))]
    assert "fanout_compose_fallback" in events
    archive.close()


def test_divide_and_conquer_plan_respects_amdahl_and_all_workers_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_repo = tmp_path / "src_xengine"
    sha = _init_mini_xengine_repo(source_repo)
    pm = build_step_phase_map(source_repo)
    assert pm is not None
    plan = build_divide_conquer_plan(
        pm,
        fanout=4,
        allowed_roots=(
            "worker/xengine_worker/p2p_probe.py",
            "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "crates/xe-scheduler/src/serving.rs",
            "worker/xengine_worker/runtime_loop.py",
            "worker/xengine_worker/env_config.py",
        ),
        max_changed_lines=240,
        min_cost_share=0.05,
    )
    # epilogue_norm is 3% (<5% Amdahl floor) and must be skipped with rationale.
    assert "epilogue_norm" in plan.skipped_phases
    assert "below Amdahl threshold" in plan.skipped_phases["epilogue_norm"]

    project_root = tmp_path / "project"
    project_root.mkdir()
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *a, **kw: None)

    class _NoOpProposer:
        def __init__(self, worker_task: XEngineRSITask) -> None:
            self.task = worker_task

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            return "no changes"

    task = _make_task(project_root, source_repo, sha, fanout=2, fanout_max_fix_attempts=0, propose_only=True)
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    loop = XEngineRSILoop(
        task,
        workspace=XEngineWorkspace(task),
        archive=archive,
        proposer_factory=_NoOpProposer,
    )
    statuses = loop.run()
    assert statuses == [CandidateStatus.LOCAL_REJECTED]
    row = archive.list_candidates()[0]
    ev_dir = Path(str(row["evidence_dir"]))
    assert (ev_dir / "divide-conquer-results.json").is_file()
    archive.close()

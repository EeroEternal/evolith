"""Deterministic Unit & Integration Tests for `P0-2` Explicit 3-Branch Tree Search.

Covers:
1. Continuous autonomous `EXPLORE -> SURGICAL_REPAIR -> EXPLORE -> AUTO_COMPOSE -> ACCEPTED`
   progression inside `XEngineRSILoop.run()` on a real git-backed `XEngineWorkspace`, verifying
   zero LLM proposer invocations during `AUTO_COMPOSE` and non-repeating `composition_key`.
2. Playbook Law-10 `Probe -> Stumble -> Surgical Fix` (`VRAM_BOUNDARY` OOM recovery) with
   pre-populated sandbox verification and strict Frozen Approved Incumbent comparison.
3. Negative controls: `[Evolith-Tree-01]` zero-op surgical repair rejection without GPU spend
   or infinite retry loops, and strict exclusion of parity/spec-pin failures from repair/compose.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, XEngineRSITask
from evolith.xengine.tree_search import (
    SurgicalRepairCategory,
    TreeBranchKind,
    classify_surgical_repair_reason,
    select_next_tree_branch,
)
from evolith.xengine.workspace import XEngineWorkspace

_GIT_ENV = {
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "Evolith Test",
    "GIT_AUTHOR_EMAIL": "test@evolith.local",
    "GIT_COMMITTER_NAME": "Evolith Test",
    "GIT_COMMITTER_EMAIL": "test@evolith.local",
}


def _init_git_xengine_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {
        "docs/benchmarks/phase3_vllm_greedy_reference.json": '{"cases": []}\n',
        "scripts/prepare_sm120_overlay.sh": "#!/usr/bin/env bash\nexit 0\n",
        "crates/xe-kv/src/ledger.rs": "pub struct Ledger;\n",
        "crates/xe-wire/src/lib.rs": "pub struct Wire;\n",
        "crates/xe-server/src/lib.rs": "pub struct Server;\n",
        "worker/xengine_worker/shm_bridge.py": "SHM_VERSION = 1\n",
        "worker/tests/test_shm_layout_parity.py": "def test_ok():\n    assert True\n",
        "worker/xengine_worker/runtime_loop.py": "HOST_STAGE_DEPTH = 2\n",
        "worker/xengine_worker/kv_dram_tier.py": "RING_MIB = 256\n",
        "crates/xe-scheduler/src/serving.rs": "pub const MAX_BATCH_TOKENS: usize = 2048;\n",
    }
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=_GIT_ENV, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, env=_GIT_ENV, check=True)
    subprocess.run(["git", "commit", "-qm", "initial baseline"], cwd=repo_dir, env=_GIT_ENV, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        env=_GIT_ENV,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _disable_subprocess_local_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *a, **kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *a, **kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *a, **kw: None)


class _ContentInspectingRemote:
    """Deterministic remote harness keyed on tar.gz contents to verify Frozen Incumbent anchoring."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.screen_calls = 0
        self.verify_calls = 0
        self.verify_baseline_hashes: list[str] = []

    def preflight(self) -> None:
        return None

    @staticmethod
    def _write_parity(path: Path, recompilations: int = 0) -> Path:
        path.write_text(
            json.dumps(
                {
                    "triton_recompilations": recompilations,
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
    def _write_bench(
        path: Path,
        tp: float,
        labels: tuple[str, ...],
        repeats: int,
        *,
        peak_vram_mib: float = 70000.0,
    ) -> Path:
        rows = [
            {
                "label": lbl,
                "repeat": rep,
                "output_throughput_tok_s": tp + rep * 0.05,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 20.0,
                "peak_vram_used_mib": peak_vram_mib,
            }
            for lbl in labels
            for rep in range(repeats)
        ]
        path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
        return path

    @staticmethod
    def _read_member(tar_gz: Path, rel_path: str) -> str:
        import tarfile

        with tarfile.open(tar_gz, mode="r:gz") as tf:
            member = tf.extractfile(rel_path)
            assert member is not None
            return member.read().decode("utf-8")

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        out = self.tmp / f"base-screen-{baseline_hash[:10]}.json"
        return self._write_bench(out, 100.0, ("in512_c1", "in512_c32"), 1)

    def screen(self, candidate_id: str, candidate_archive: Path, evidence_dir: Path) -> Path:
        self.screen_calls += 1
        kv_text = self._read_member(candidate_archive, "worker/xengine_worker/kv_dram_tier.py")
        if "RING_MIB = 512" in kv_text:
            raise RuntimeError("Remote screen failed: CUDA error: out of memory (tried to allocate 4.00 MiB)")
        self._write_parity(evidence_dir / "screen-parity.json", recompilations=0)
        return self._write_bench(
            evidence_dir / "screen-metrics.json", 103.0, ("in512_c1", "in512_c32"), 1
        )

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence_dir: Path,
    ) -> tuple[Path, Path, Path]:
        self.verify_calls += 1
        self.verify_baseline_hashes.append(
            hashlib.sha256(baseline_archive.read_bytes()).hexdigest()
        )
        rt_text = self._read_member(candidate_archive, "worker/xengine_worker/runtime_loop.py")
        sched_text = self._read_member(candidate_archive, "crates/xe-scheduler/src/serving.rs")
        kv_text = self._read_member(candidate_archive, "worker/xengine_worker/kv_dram_tier.py")

        gain = 0.0
        if "HOST_STAGE_DEPTH = 4" in rt_text:
            gain += 0.021
        elif "HOST_STAGE_DEPTH = 6" in rt_text:
            gain += 0.023
        if "MAX_BATCH_TOKENS: usize = 4096" in sched_text:
            gain += 0.024
        if "RING_MIB = 384" in kv_text:
            gain += 0.042

        labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")
        base = self._write_bench(evidence_dir / "baseline.json", 100.0, labels, 4)
        cand = self._write_bench(
            evidence_dir / "candidate.json", 100.0 * (1.0 + gain), labels, 4
        )
        parity = self._write_parity(evidence_dir / "parity.json", recompilations=0)
        return cand, base, parity


def test_tree_search_explore_repair_and_auto_compose_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_subprocess_local_gates(monkeypatch)
    source_repo = tmp_path / "xengine_src"
    sha = _init_git_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    proposer_calls: list[tuple[str, str]] = []

    class _ScriptedTreeProposer:
        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            rt_file = sandbox_dir / "worker/xengine_worker/runtime_loop.py"
            sched_file = sandbox_dir / "crates/xe-scheduler/src/serving.rs"
            call_idx = len(proposer_calls)
            proposer_calls.append((rt_file.read_text(encoding="utf-8").strip(), prompt))

            if call_idx == 0:
                # Gen 1 (EXPLORE): +2.10% near-miss on runtime_loop.py
                rt_file.write_text("HOST_STAGE_DEPTH = 4\n", encoding="utf-8")
                return (
                    'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Stage depth 4", '
                    '"niche_key": "(plane=l2_scheduler,focus=host_stage)", '
                    '"patch_summary": "HOST_STAGE_DEPTH=4"}'
                )
            if call_idx == 1:
                # Gen 2 (SURGICAL_REPAIR on g0001): sandbox MUST already have HOST_STAGE_DEPTH = 4!
                assert "HOST_STAGE_DEPTH = 4" in rt_file.read_text(encoding="utf-8")
                assert "SURGICAL REPAIR BRANCH" in prompt
                rt_file.write_text("HOST_STAGE_DEPTH = 6\n", encoding="utf-8")
                return (
                    'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Widen stage depth to 6", '
                    '"niche_key": "(plane=l2_scheduler,focus=host_stage)", '
                    '"patch_summary": "HOST_STAGE_DEPTH=6"}'
                )
            if call_idx == 2:
                # Gen 3 (EXPLORE after g0001 repair budget exhausted & host_stage hit 2 strikes):
                # +2.40% near-miss on orthogonal Rust scheduler file!
                assert "HOST_STAGE_DEPTH = 2" in rt_file.read_text(encoding="utf-8")
                assert "SURGICAL REPAIR BRANCH" not in prompt
                sched_file.write_text("pub const MAX_BATCH_TOKENS: usize = 4096;\n", encoding="utf-8")
                return (
                    'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Raise batch token budget", '
                    '"niche_key": "(plane=l2_scheduler,focus=rust_batch_budget)", '
                    '"patch_summary": "MAX_BATCH_TOKENS=4096"}'
                )
            raise AssertionError("Gen 4 AUTO_COMPOSE must NOT invoke the LLM proposer!")

    task = XEngineRSITask(
        project_root=project_root,
        source_repo=source_repo,
        baseline_sha=sha,
        campaign="none",
        max_generations=4,
        min_geomean_gain=0.03,
        min_paired_se_z=0.0,
        enable_tree_search=True,
        max_repairs_per_candidate=1,
        enable_second_order_distillation=False,
    )
    remote = _ContentInspectingRemote(tmp_path)
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(
            task,
            workspace=XEngineWorkspace(task),
            archive=archive,
            proposer=_ScriptedTreeProposer(),
            remote=remote,
        )
        statuses = loop.run()
        rows = archive.list_candidates()

        assert statuses == [
            CandidateStatus.VERIFY_REJECTED,  # g0001: +2.10% (explore)
            CandidateStatus.VERIFY_REJECTED,  # g0002: +2.30% (surgical_repair of g0001)
            CandidateStatus.VERIFY_REJECTED,  # g0003: +2.40% (explore on orthogonal Rust file)
            CandidateStatus.ACCEPTED,         # g0004: +4.70% (auto_compose of g0002 + g0003!)
        ]
        # Only 3 proposer calls for 4 generations: Gen 4 was 0-token AUTO_COMPOSE!
        assert len(proposer_calls) == 3

        assert rows[0]["origin"] == "proposer"
        assert rows[1]["origin"] == "surgical_repair"
        assert rows[1]["repair_of"] == rows[0]["candidate_id"]
        assert rows[2]["origin"] == "proposer"
        assert rows[3]["origin"] == "auto_compose"
        expected_comp_key = "+".join(
            sorted((str(rows[1]["candidate_id"]), str(rows[2]["candidate_id"])))
        )
        assert rows[3]["composition_key"] == expected_comp_key
        assert archive.current_parent() == rows[3]["candidate_id"]

        # Every single candidate compared against the EXACT SAME Frozen Approved Incumbent!
        assert len(set(remote.verify_baseline_hashes)) == 1
        for row in rows:
            assert row["parent_id"] is None
            ev_dir = Path(str(row["evidence_dir"]))
            assert (ev_dir / "tree-branch.json").is_file()


def test_surgical_repair_oom_recovery_preserves_frozen_incumbent_and_replays_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_subprocess_local_gates(monkeypatch)
    source_repo = tmp_path / "xengine_src"
    sha = _init_git_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    seen_pre_seed: list[str] = []

    class _OomThenSurgicalFixProposer:
        def __init__(self) -> None:
            self.calls = 0

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            self.calls += 1
            kv_file = sandbox_dir / "worker/xengine_worker/kv_dram_tier.py"
            seen_pre_seed.append(kv_file.read_text(encoding="utf-8").strip())
            if self.calls == 1:
                kv_file.write_text("RING_MIB = 512\n", encoding="utf-8")
                return (
                    'EVOLITH_PROPOSAL_JSON: {"hypothesis": "512 MiB DRAM staging ring", '
                    '"niche_key": "(plane=l2_scheduler,focus=kv_dram_ring)", '
                    '"patch_summary": "RING_MIB=512"}'
                )
            assert "SURGICAL REPAIR BRANCH" in prompt
            assert "out of memory" in prompt.lower()
            kv_file.write_text("RING_MIB = 384\n", encoding="utf-8")
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Shrink DRAM ring to 384 MiB to fit VRAM", '
                '"niche_key": "(plane=l2_scheduler,focus=kv_dram_ring)", '
                '"patch_summary": "RING_MIB=384"}'
            )

    task = XEngineRSITask(
        project_root=project_root,
        source_repo=source_repo,
        baseline_sha=sha,
        campaign="none",
        max_generations=2,
        min_geomean_gain=0.03,
        min_paired_se_z=0.0,
        enable_second_order_distillation=False,
    )
    ws = XEngineWorkspace(task)
    remote = _ContentInspectingRemote(tmp_path)
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(
            task,
            workspace=ws,
            archive=archive,
            proposer=_OomThenSurgicalFixProposer(),
            remote=remote,
        )
        statuses = loop.run()
        assert statuses == [CandidateStatus.SCREEN_REJECTED, CandidateStatus.ACCEPTED]
        assert seen_pre_seed == ["RING_MIB = 256", "RING_MIB = 512"]

        # Accepted cumulative patch stack replays cleanly on fresh upstream clone!
        replayed = ws.create_candidate("verify-replay", archive.accepted_patches())
        assert (replayed / "worker/xengine_worker/kv_dram_tier.py").read_text(
            encoding="utf-8"
        ) == "RING_MIB = 384\n"


def test_noop_surgical_repair_triggers_evolith_tree_01_without_gpu_spend_or_infinite_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_subprocess_local_gates(monkeypatch)
    source_repo = tmp_path / "xengine_src"
    sha = _init_git_xengine_repo(source_repo)
    project_root = tmp_path / "project"
    project_root.mkdir()

    class _LazyRepairProposer:
        def __init__(self) -> None:
            self.calls = 0

        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            self.calls += 1
            kv_file = sandbox_dir / "worker/xengine_worker/kv_dram_tier.py"
            rt_file = sandbox_dir / "worker/xengine_worker/runtime_loop.py"
            if self.calls == 1:
                kv_file.write_text("RING_MIB = 512\n", encoding="utf-8")
                return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "512M ring", "niche_key": "(plane=l2_scheduler,focus=ring)", "patch_summary": "512M"}'
            if self.calls == 2:
                # Buggy proposer leaves pre-seeded sandbox completely unchanged!
                assert "SURGICAL REPAIR BRANCH" in prompt
                return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "No-op retry", "niche_key": "(plane=l2_scheduler,focus=ring)", "patch_summary": "noop"}'
            # Gen 3 MUST have moved on to EXPLORE (not stuck repairing Gen 1 again)!
            assert "SURGICAL REPAIR BRANCH" not in prompt
            rt_file.write_text("HOST_STAGE_DEPTH = 4\n", encoding="utf-8")
            return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Fresh explore", "niche_key": "(plane=l2_scheduler,focus=stage)", "patch_summary": "stage=4"}'

    task = XEngineRSITask(
        project_root=project_root,
        source_repo=source_repo,
        baseline_sha=sha,
        campaign="none",
        max_generations=3,
        min_geomean_gain=0.03,
        min_paired_se_z=0.0,
        max_repairs_per_candidate=1,
        enable_second_order_distillation=False,
    )
    remote = _ContentInspectingRemote(tmp_path)
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(
            task,
            workspace=XEngineWorkspace(task),
            archive=archive,
            proposer=_LazyRepairProposer(),
            remote=remote,
        )
        statuses = loop.run()
        rows = archive.list_candidates()

        assert statuses == [
            CandidateStatus.SCREEN_REJECTED,
            CandidateStatus.LOCAL_REJECTED,
            CandidateStatus.VERIFY_REJECTED,
        ]
        # Gen 2 failed locally at `[Evolith-Tree-01]` with ZERO remote screen calls!
        assert remote.screen_calls == 2  # Gen 1 + Gen 3 only
        assert "[Evolith-Tree-01]" in str(rows[1]["failure_reason"])
        assert rows[1]["repair_of"] == rows[0]["candidate_id"]
        assert rows[2]["origin"] == "proposer"


def test_parity_and_spec_pin_failures_never_qualify_for_repair_or_compose(
    tmp_path: Path,
) -> None:
    assert (
        classify_surgical_repair_reason(
            CandidateStatus.VERIFY_REJECTED.value,
            "prime_squares_table single_match exact_token_match_rate=0.92 < 1.0",
            geomean_gain=0.08,
        )
        is None
    )
    assert (
        classify_surgical_repair_reason(
            CandidateStatus.VERIFY_REJECTED.value,
            "cross-mode max logit drift 14.2 exceeds 8.0",
            geomean_gain=0.05,
        )
        is None
    )
    assert (
        classify_surgical_repair_reason(
            CandidateStatus.LOCAL_REJECTED.value,
            "Red-Team gate rejected patch: Coordinator-pinned spec file modified",
            screen_gain=0.0,
        )
        is None
    )
    assert (
        classify_surgical_repair_reason(
            CandidateStatus.SCREEN_REJECTED.value,
            "screen parity reported triton_recompilations=3 (must be 0)",
            screen_gain=0.0,
        )
        == SurgicalRepairCategory.RECOMPILATION_OR_SPILL
    )

    repo_dir = tmp_path / "repo"
    _init_git_xengine_repo(repo_dir)
    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0001-badparity",
            1,
            None,
            b"diff --git a/worker/xengine_worker/runtime_loop.py b/worker/xengine_worker/runtime_loop.py\n"
            b"--- a/worker/xengine_worker/runtime_loop.py\n"
            b"+++ b/worker/xengine_worker/runtime_loop.py\n"
            b"@@ -1 +1 @@\n-HOST_STAGE_DEPTH = 2\n+HOST_STAGE_DEPTH = 8\n",
            "sha1",
            niche_key="(plane=l2_scheduler,focus=stage)",
            changed_lines=2,
            changed_files=("worker/xengine_worker/runtime_loop.py",),
        )
        archive.finish_candidate(
            "g0001-badparity",
            CandidateStatus.VERIFY_REJECTED,
            "",
            "prime_squares_table batched_match exact match is not 100%",
            geomean_gain=0.025,
        )
        plan = select_next_tree_branch(archive, repo_dir)
        assert plan.kind == TreeBranchKind.EXPLORE


@pytest.mark.parametrize("origin", ["evalith", "evalith_endurance"])
def test_independent_rejection_never_enters_tree_repair_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    _disable_subprocess_local_gates(monkeypatch)
    repo = tmp_path / "source"
    sha = _init_git_xengine_repo(repo)
    task = XEngineRSITask(
        project_root=tmp_path, source_repo=repo, baseline_sha=sha, campaign="none",
        enable_tree_search=True, max_generations=1, enable_second_order_distillation=False,
    )
    rel = "worker/xengine_worker/runtime_loop.py"
    patch = (
        f"diff --git a/{rel} b/{rel}\n--- a/{rel}\n+++ b/{rel}\n"
        "@@ -1 +1 @@\n-HOST_STAGE_DEPTH = 2\n+HOST_STAGE_DEPTH = 7\n"
    ).encode()
    prompts = []

    class Proposer:
        def propose(self, sandbox_dir: Path, prompt: str, evidence_dir: Path) -> str:
            prompts.append((prompt, (sandbox_dir / rel).read_text()))
            (sandbox_dir / rel).write_text("HOST_STAGE_DEPTH = 4\n")
            return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Stage depth 4", "niche_key": "stage"}'

    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        archive.start_candidate(
            "independent-01", 1, None, patch, "frozen", origin=origin,
            niche_key="depth", upstream_sha=sha[:7], changed_files=(rel,), changed_lines=2,
        )
        archive.finish_candidate(
            "independent-01", CandidateStatus.VERIFY_REJECTED, str(tmp_path / "history"),
            "PRIVATE_MARKER: TTFT regressed +12.00%", geomean_gain=0.02,
        )
        loop = XEngineRSILoop(
            task, archive=archive, workspace=XEngineWorkspace(task),
            proposer=Proposer(), remote=_ContentInspectingRemote(tmp_path),
        )
        loop.run()
        assert len(prompts) == 1
        prompt, source = prompts[0]
        assert "PRIVATE_MARKER" not in prompt
        assert "SURGICAL REPAIR BRANCH" not in prompt
        assert source == "HOST_STAGE_DEPTH = 2\n"
        row = archive.list_candidates()[-1]
        branch = json.loads((Path(str(row["evidence_dir"])) / "tree-branch.json").read_bytes())
        assert branch["kind"] == TreeBranchKind.EXPLORE.value
        assert "repair_target" not in branch

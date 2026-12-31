from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, XEngineRSITask


class FakeWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task
        self.received_patches: list[list[bytes]] = []

    def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
        self.received_patches.append(patches)
        path = self.task.candidates_dir / candidate_id
        path.mkdir(parents=True)
        layers = b"\n".join([b"frozen-baseline", *patches])
        (path / "source.txt").write_bytes(layers)
        return path

    def capture_patch(self, candidate_dir: Path) -> bytes:
        (candidate_dir / "source.txt").write_text(candidate_dir.name, encoding="utf-8")
        return f"patch-{candidate_dir.name}".encode()

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_dir / "source.txt").read_bytes())
        return destination


class FakeProposer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.prompts.append(prompt)
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Fuse decode norm", '
            '"niche_key": "(plane=l1_kernel,focus=norm)", "patch_summary": "Fused norm"}'
        )


class FakeRemote:
    def __init__(
        self,
        candidate_throughputs: list[float] | None = None,
        screen_throughput: float = 90.0,
        screen_recompilations: int = 0,
    ) -> None:
        self.candidate_throughputs = candidate_throughputs or [105.0]
        self.screen_throughput = screen_throughput
        self.screen_recompilations = screen_recompilations
        self.screen_calls = 0
        self.verify_calls = 0

    def preflight(self) -> None:
        return

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        path = baseline_archive.parent / "base-screen.json"
        return self._benchmark(path, 90.0, label="in512_c1")

    def screen(self, candidate_id: str, source: Path, evidence: Path) -> Path:
        self.screen_calls += 1
        self._parity(evidence / "screen-parity.json", self.screen_recompilations)
        return self._benchmark(
            evidence / "screen-metrics.json", self.screen_throughput, label="in512_c1"
        )

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence: Path,
    ) -> tuple[Path, Path, Path]:
        index = min(self.verify_calls, len(self.candidate_throughputs) - 1)
        self.verify_calls += 1
        throughput = self.candidate_throughputs[index]
        verify_labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")
        candidate = self._benchmark(
            evidence / "candidate.json", throughput, labels=verify_labels, repeats=4
        )
        baseline = self._benchmark(
            evidence / "baseline.json", 100.0, labels=verify_labels, repeats=4
        )
        parity = self._parity(evidence / "parity.json", 0)
        return candidate, baseline, parity

    @staticmethod
    def _parity(path: Path, recompilations: int) -> Path:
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
    def _benchmark(
        path: Path,
        throughput: float,
        label: str = "hidden",
        *,
        labels: tuple[str, ...] | None = None,
        repeats: int = 1,
    ) -> Path:
        tier_labels = labels or (label,)
        path.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": tier_label,
                            "repeat": rep,
                            "output_throughput_tok_s": throughput,
                            "median_ttft_ms": 100.0,
                            "mean_tpot_ms": 10.0,
                            "p99_itl_ms": 20.0,
                        }
                        for tier_label in tier_labels
                        for rep in range(repeats)
                    ]
                }
            ),
            encoding="utf-8",
        )
        return path


def make_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generations: int = 1,
    remote: FakeRemote | None = None,
) -> tuple[XEngineRSILoop, XEngineArchive, FakeProposer, FakeRemote]:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        max_generations=generations,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    proposer = FakeProposer()
    remote = remote or FakeRemote()
    loop = XEngineRSILoop(
        task,
        workspace=FakeWorkspace(task),
        archive=archive,
        proposer=proposer,
        remote=remote,
    )
    return loop, archive, proposer, remote


def test_accepted_patch_becomes_parent_and_prompt_includes_allowlist_and_4tuple_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop, archive, proposer, _ = make_loop(
        tmp_path,
        monkeypatch,
        generations=3,
        remote=FakeRemote([105.0, 95.0, 95.0]),
    )

    statuses = loop.run()

    assert statuses == [
        CandidateStatus.ACCEPTED,
        CandidateStatus.VERIFY_REJECTED,
        CandidateStatus.VERIFY_REJECTED,
    ]
    first_patch = archive.list_candidates()[0]["patch"]
    assert archive.accepted_patches() == [first_patch]
    assert "worker/xengine_worker/models/deepseek_v41_sm120.py" in proposer.prompts[0]
    assert "SM120 Hardware & Bottleneck Reflection Card" in proposer.prompts[0]
    assert proposer.prompts[1].startswith("Parent: g0001")
    assert "Fuse decode norm" in proposer.prompts[1]
    assert "geomean throughput gain" in proposer.prompts[2]


def test_screen_rejection_never_runs_expensive_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = FakeRemote(screen_throughput=75.0)
    loop, archive, _, _ = make_loop(tmp_path, monkeypatch, remote=remote)

    statuses = loop.run()

    assert statuses == [CandidateStatus.SCREEN_REJECTED]
    assert remote.screen_calls == 1
    assert remote.verify_calls == 0
    assert "screen in512_c1 throughput regressed" in str(
        archive.list_candidates()[0]["failure_reason"]
    )


def test_proposer_failure_is_recorded_in_archive_without_ghost_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop, archive, _, remote = make_loop(tmp_path, monkeypatch)

    class FailingProposer:
        def propose(self, *args: object) -> str:
            raise RuntimeError("kimi timed out")

    loop.proposer = FailingProposer()
    statuses = loop.run()

    assert statuses == [CandidateStatus.LOCAL_REJECTED]
    assert remote.screen_calls == 0
    rows = archive.list_candidates()
    assert len(rows) == 1
    assert rows[0]["status"] == CandidateStatus.LOCAL_REJECTED.value
    assert "kimi timed out" in str(rows[0]["failure_reason"])


def test_local_rejection_never_uses_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop, archive, _, remote = make_loop(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "evolith.xengine.loop.run_local_gates",
        lambda *args: (_ for _ in ()).throw(RuntimeError("cargo failed")),
    )

    statuses = loop.run()

    assert statuses == [CandidateStatus.LOCAL_REJECTED]
    assert remote.screen_calls == 0
    assert remote.verify_calls == 0


def test_preflight_failure_is_recorded_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BusyRemote(FakeRemote):
        def preflight(self) -> None:
            raise RuntimeError("GPU occupied")

    loop, archive, _, remote = make_loop(
        tmp_path, monkeypatch, generations=2, remote=BusyRemote()
    )

    statuses = loop.run()

    assert statuses == [CandidateStatus.FAILED]
    assert remote.screen_calls == 0
    assert len(archive.list_candidates()) == 1


@pytest.mark.parametrize("require_fa4", [False, True])
def test_resume_completes_interrupted_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, require_fa4: bool
) -> None:
    loop, archive, _, remote = make_loop(
        tmp_path, monkeypatch, remote=FakeRemote([106.0])
    )
    evidence = loop.task.state_dir / "evidence/g0003-resume"
    evidence.mkdir(parents=True)
    base_tar = evidence / "baseline.tar.gz"
    cand_tar = evidence / "candidate.tar.gz"
    base_tar.write_bytes(b"frozen-base")
    cand_tar.write_bytes(b"frozen-cand")
    cand_sha = hashlib.sha256(b"frozen-cand").hexdigest()
    archive.start_candidate(
        "g0003-resume",
        3,
        None,
        b"patch",
        cand_sha,
        changed_lines=10,
        hypothesis="Overlap shared experts",
        evidence_dir=str(evidence),
    )

    probes = []
    if require_fa4:
        from evolith.xengine.task import Fa4ExecutionSpec

        loop.task.fa4_execution = Fa4ExecutionSpec(entrypoint="xengine_worker.test:forward", keys=3)
        (evidence / "fa4-execution-old.json").write_text('{"passed": true}')

        def stale_response(archive_path, request):
            assert archive_path == cand_tar
            assert request["source_hash"] == cand_sha
            probes.append(request)
            return {"seed": "stale"}

        monkeypatch.setattr(remote, "run_fa4_probe", stale_response, raising=False)

    status = loop.resume("g0003-resume")

    if require_fa4:
        assert status == CandidateStatus.VERIFY_REJECTED
        assert len(probes) == 1
        assert not archive.accepted_patches()
        return

    assert status == CandidateStatus.ACCEPTED
    assert archive.current_parent() == "g0003-resume"
    assert remote.verify_calls == 1


def test_tampered_frozen_candidate_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TamperingRemote(FakeRemote):
        def verify(self, *args: object) -> tuple[Path, Path, Path]:
            candidate_archive = args[2]
            assert isinstance(candidate_archive, Path)
            candidate_archive.write_bytes(b"tampered")
            return super().verify(*args)  # type: ignore[arg-type]

    loop, archive, _, _ = make_loop(
        tmp_path, monkeypatch, remote=TamperingRemote()
    )

    statuses = loop.run()

    assert statuses == [CandidateStatus.FAILED]
    assert archive.accepted_patches() == []
    assert "source hash" in str(archive.list_candidates()[0]["failure_reason"])


def test_premise_two_strike_circuit_breaker_blocks_third_attempt_before_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = FakeRemote(candidate_throughputs=[100.5, 100.4, 108.0])
    loop, archive, proposer, _ = make_loop(
        tmp_path, monkeypatch, generations=3, remote=remote
    )

    statuses = loop.run()

    assert statuses == [
        CandidateStatus.VERIFY_REJECTED,
        CandidateStatus.VERIFY_REJECTED,
        CandidateStatus.LOCAL_REJECTED,
    ]
    # Attempt 3 is blocked locally by Premise 2-Strike without calling remote screen/verify!
    assert remote.screen_calls == 2
    assert remote.verify_calls == 2
    assert "BLOCKED `(plane=l1_kernel,focus=norm)`" in proposer.prompts[2]
    assert "Premise 2-strike circuit breaker tripped" in str(
        archive.list_candidates()[2]["failure_reason"]
    )


def test_redteam_gate_blocks_unsafe_stream_patch_in_loop_before_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = FakeRemote()
    loop, archive, _, _ = make_loop(tmp_path, monkeypatch, generations=1, remote=remote)

    class UnsafeWorkspace(FakeWorkspace):
        def capture_patch(self, candidate_dir: Path) -> bytes:
            return (
                b"diff --git a/worker/xengine_worker/runtime_loop.py b/worker/xengine_worker/runtime_loop.py\n"
                b"--- a/worker/xengine_worker/runtime_loop.py\n"
                b"+++ b/worker/xengine_worker/runtime_loop.py\n"
                b"@@ -1,1 +1,2 @@\n"
                b"+self.bg_stream = torch.cuda.Stream()\n"
            )

    loop.workspace = UnsafeWorkspace(loop.task)
    statuses = loop.run()

    assert statuses == [CandidateStatus.LOCAL_REJECTED]
    assert remote.screen_calls == 0
    row = archive.list_candidates()[0]
    assert "Red-Team gate rejected patch" in str(row["failure_reason"])
    assert (Path(str(row["evidence_dir"])) / "redteam-report.json").is_file()


def test_propose_only_campaign_freezes_candidate_and_resumes_with_campaign_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        campaign="t1-1",
        propose_only=True,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    proposer = FakeProposer()
    remote = FakeRemote(candidate_throughputs=[103.5])
    preflight_called = False

    def fail_if_called_in_propose_only() -> None:
        nonlocal preflight_called
        preflight_called = True
        raise AssertionError("remote.preflight() must not be called in propose_only mode")

    class LargeCampaignWorkspace(FakeWorkspace):
        def capture_patch(self, candidate_dir: Path) -> bytes:
            # 160-line patch: under default 120 free LOC a +3.5% gain drops to ~2.67% net
            # and is rejected, whereas under T1-1 campaign (180 free LOC) it passes!
            return ("\n".join(f"+line_{i}" for i in range(160))).encode("utf-8")

    monkeypatch.setattr(remote, "preflight", fail_if_called_in_propose_only)
    loop = XEngineRSILoop(
        task,
        workspace=LargeCampaignWorkspace(task),
        archive=archive,
        proposer=proposer,
        remote=remote,
    )

    statuses = loop.run()
    assert statuses == [CandidateStatus.PROPOSED]
    assert preflight_called is False
    assert remote.screen_calls == 0
    assert "[Active Campaign T1-1 Blueprint" in proposer.prompts[0]
    assert "Maximum changed lines (added + deleted): 320 LOC" in proposer.prompts[0]

    row = archive.list_candidates()[0]
    candidate_id = str(row["candidate_id"])
    evidence_dir = Path(str(row["evidence_dir"]))
    assert row["stage"] == "preflight"
    assert row["changed_lines"] == 160
    assert (evidence_dir / "campaign.json").is_file()
    assert (evidence_dir / "gate-contract.json").is_file()
    assert (evidence_dir / "dispatch-verification.json").is_file()
    assert (evidence_dir / "candidate.tar.gz").is_file()

    # Relaxing gate threshold on resume must be blocked by the pre-measurement gate contract!
    relaxed_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        min_geomean_gain=0.01,
    )
    relaxed_loop = XEngineRSILoop(
        relaxed_task,
        workspace=FakeWorkspace(relaxed_task),
        archive=archive,
        proposer=proposer,
        remote=FakeRemote(candidate_throughputs=[103.5]),
    )
    with pytest.raises(RuntimeError, match="gate contract"):
        relaxed_loop.resume(candidate_id)

    resume_task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "source")
    resume_remote = FakeRemote(candidate_throughputs=[103.5])
    resumed_loop = XEngineRSILoop(
        resume_task,
        workspace=FakeWorkspace(resume_task),
        archive=archive,
        proposer=proposer,
        remote=resume_remote,
    )
    final_status = resumed_loop.resume(candidate_id)
    assert final_status == CandidateStatus.ACCEPTED
    assert archive.current_parent() == candidate_id


def test_auto_campaign_rotates_from_t1_1_to_t1_2_after_two_strikes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        campaign="auto",
        max_generations=3,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")

    class CampaignAwareProposer:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            self.prompts.append(prompt)
            if "T1-1 Blueprint" in prompt:
                niche = "(plane=l2_scheduler,focus=dsv41_device_token_overlap)"
            else:
                niche = "(plane=l1_kernel,focus=sm120_dispatch_buckets)"
            return (
                f'EVOLITH_PROPOSAL_JSON: {{"hypothesis": "Campaign step", '
                f'"niche_key": "{niche}", "patch_summary": "Focused mutation"}}'
            )

    proposer = CampaignAwareProposer()
    remote = FakeRemote(candidate_throughputs=[100.5, 100.5, 105.0])
    loop = XEngineRSILoop(
        task,
        workspace=FakeWorkspace(task),
        archive=archive,
        proposer=proposer,
        remote=remote,
    )

    statuses = loop.run()
    assert statuses == [
        CandidateStatus.VERIFY_REJECTED,
        CandidateStatus.VERIFY_REJECTED,
        CandidateStatus.ACCEPTED,
    ]
    assert "T1-1 Blueprint" in proposer.prompts[0]
    assert "T1-1 Blueprint" in proposer.prompts[1]
    assert "T1-2 Blueprint" in proposer.prompts[2]


def test_loop_propagates_campaign_allowed_roots_to_openai_proposer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import httpx

    from evolith.xengine.proposer import OpenAICompatibleProposer
    from evolith.xengine.workspace import XEngineWorkspace

    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *args: None)

    src = tmp_path / "source"
    src.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=src, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=src, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=src, check=True)
    spec_file = src / "worker/xengine_worker/spec_decode.py"
    forbidden_file = src / "worker/xengine_worker/runtime_loop.py"
    spec_file.parent.mkdir(parents=True)
    spec_file.write_text("SPEC_WIDTH = 4\n", encoding="utf-8")
    forbidden_file.write_text("FORBIDDEN_IN_T2_3 = True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=src, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=src, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=src, check=True, capture_output=True, text=True
    ).stdout.strip()

    spec_file.write_text("SPEC_WIDTH = 6\n", encoding="utf-8")
    diff_text = subprocess.run(
        ["git", "diff"], cwd=src, check=True, capture_output=True, text=True
    ).stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=src, check=True)

    seen_user_msg: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_user_msg.append(body["messages"][1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                f"```diff\n{diff_text}```\n"
                                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Widen spec graph", '
                                '"niche_key": "(plane=l2_scheduler,focus=spec_decode_verify_graph)", '
                                '"patch_summary": "SPEC_WIDTH=6"}\n'
                            )
                        }
                    }
                ]
            },
        )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=src,
        baseline_sha=sha,
        campaign="t2-3",
        propose_only=True,
        proposer_backend="openai",
    )
    proposer = OpenAICompatibleProposer(task, transport=httpx.MockTransport(handler))
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        statuses = XEngineRSILoop(
            task,
            workspace=XEngineWorkspace(task),
            archive=archive,
            proposer=proposer,
        ).run()

    assert statuses == [CandidateStatus.PROPOSED]
    assert len(seen_user_msg) == 1
    assert "=== FILE: worker/xengine_worker/spec_decode.py ===" in seen_user_msg[0]
    assert "=== FILE: worker/xengine_worker/runtime_loop.py ===" not in seen_user_msg[0]


def test_loop_feeds_latest_candidate_screen_into_next_generation_reflection_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StalledSpecRemote(FakeRemote):
        task_cache: Path

        def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
            self.task_cache.mkdir(parents=True, exist_ok=True)
            path = self.task_cache / f"{baseline_hash[:16]}-screen-metrics.json"
            path.write_text(
                json.dumps(
                    {
                        "tiers": [
                            {
                                "label": "in512_c1",
                                "repeat": 0,
                                "output_throughput_tok_s": 100.0,
                                "median_ttft_ms": 100.0,
                                "mean_tpot_ms": 10.0,
                                "p99_itl_ms": 20.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return path

        def screen(self, candidate_id: str, source: Path, evidence: Path) -> Path:
            self.screen_calls += 1
            self._parity(evidence / "screen-parity.json", 0)
            path = evidence / "screen-metrics.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "tiers": [
                            {
                                "label": "in512_c1",
                                "repeat": 0,
                                "output_throughput_tok_s": 85.0,
                                "median_ttft_ms": 100.0,
                                "mean_tpot_ms": 11.7,
                                "p99_itl_ms": 22.0,
                                "mean_acceptance_length": 2.38,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return path

    remote = StalledSpecRemote()
    loop, archive, proposer, _ = make_loop(
        tmp_path, monkeypatch, generations=2, remote=remote
    )
    remote.task_cache = loop.task.baseline_cache_dir
    try:
        statuses = loop.run()
    finally:
        archive.close()

    assert statuses == [CandidateStatus.SCREEN_REJECTED, CandidateStatus.SCREEN_REJECTED]
    assert len(proposer.prompts) == 2
    assert "[Algorithmic-vs-Wall-Clock Divergence]" in proposer.prompts[1]
    assert "in512_c1(tau=2.38, speedup=0.85x)" in proposer.prompts[1]


def test_screen_infra_error_records_failed_zero_strikes_and_resumes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evolith.xengine.remote import RemoteInfraError

    class FlakyTransportRemote(FakeRemote):
        def __init__(self) -> None:
            super().__init__([108.0])
            self.fail_next_screen = True

        def screen(self, candidate_id: str, source: Path, evidence_dir: Path):
            if self.fail_next_screen:
                self.fail_next_screen = False
                raise RemoteInfraError("SSH transport failed: Connection reset by peer")
            return super().screen(candidate_id, source, evidence_dir)

    remote = FlakyTransportRemote()
    loop, archive, _, _ = make_loop(tmp_path, monkeypatch, generations=2, remote=remote)
    try:
        statuses = loop.run()
        # Transient SSH drop during `screen` records `FAILED` (0 strikes) and halts loop
        assert statuses == [CandidateStatus.FAILED]
        assert archive.blocked_niches(strike_limit=2, parent_id=None) == {}
        cid = str(archive.list_candidates()[0]["candidate_id"])

        row = archive.get_candidate(cid)
        path = Path(row["evidence_dir"]) / "frozen-run.json"
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["frozen_run_sha256"]
        assert json.loads(raw)["candidate_sha256"] == row["source_hash"]
        assert str(tmp_path) not in raw.decode()
        path.unlink()
        with pytest.raises(RuntimeError, match="missing"):
            loop.resume(cid)
        path.write_bytes(b"{}")
        with pytest.raises(RuntimeError, match="digest mismatch"):
            loop.resume(cid)
        path.write_bytes(raw)
        with monkeypatch.context() as changes:
            changes.setattr(loop.task, "model_id", "different-model")
            with pytest.raises(RuntimeError, match="configuration mismatch"):
                loop.resume(cid)

        with monkeypatch.context() as changes:
            changes.setattr(archive, "get_candidate", lambda _: {**row, "patch": b"different"})
            with pytest.raises(RuntimeError, match="patch_sha256 mismatch"):
                loop.resume(cid)

        # `resume()` recovers the post-freeze `FAILED` candidate to `ACCEPTED`!
        resumed_status = loop.resume(cid)
        assert resumed_status == CandidateStatus.ACCEPTED
        assert archive.current_parent() == cid

        # Attempting to resume an older candidate whose `parent_id` no longer matches `current_parent()` fails closed
        archive.start_candidate(
            "g0000-stale",
            0,
            None,
            b"patch",
            "sha",
            evidence_dir=str(loop.task.state_dir / "evidence/g0000-stale"),
        )
        with pytest.raises(RuntimeError, match="lineage parent moved"):
            loop.resume("g0000-stale")
    finally:
        archive.close()


def test_loop_blocks_monotonic_gate_relaxation_across_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    strict_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        repeats=4,
        min_geomean_gain=0.03,
        min_paired_se_z=2.0,
    )
    archive = XEngineArchive(strict_task.state_dir / "archive.sqlite3")
    try:
        loop1 = XEngineRSILoop(
            strict_task,
            workspace=FakeWorkspace(strict_task),
            archive=archive,
            proposer=FakeProposer(),
            remote=FakeRemote(candidate_throughputs=[106.0]),
        )
        assert loop1.run() == [CandidateStatus.ACCEPTED]
        assert archive.current_incumbent() is not None

        # Attempting a subsequent generation with relaxed thresholds must fail-stop monotonically
        relaxed_task = strict_task.model_copy(
            update={"min_geomean_gain": 0.01, "max_generations": 3}
        )
        loop2 = XEngineRSILoop(
            relaxed_task,
            workspace=FakeWorkspace(relaxed_task),
            archive=archive,
            proposer=FakeProposer(),
            remote=FakeRemote(candidate_throughputs=[106.0]),
        )
        statuses = loop2.run()
        assert statuses == [CandidateStatus.FAILED]
        latest = archive.list_candidates()[-1]
        assert "Monotonic gate contract violation" in str(latest["failure_reason"])

        # Even if a manual_override incumbent with relaxed thresholds exists, autonomous
        # evolution still checks against the strict historical incumbent envelope!
        archive.record_incumbent(
            upstream_sha="override-sha",
            patch_stack_hash="0" * 64,
            gate_contract_sha256="f" * 64,
            gate_contract_json='{"min_geomean_gain":0.005,"repeats":1,"min_paired_se_z":0.0}',
            event_kind="manual_override",
        )
        loop3 = XEngineRSILoop(
            relaxed_task,
            workspace=FakeWorkspace(relaxed_task),
            archive=archive,
            proposer=FakeProposer(),
            remote=FakeRemote(candidate_throughputs=[106.0]),
        )
        statuses3 = loop3.run()
        assert statuses3 == [CandidateStatus.FAILED]
        assert "Monotonic gate contract violation" in str(
            archive.list_candidates()[-1]["failure_reason"]
        )
    finally:
        archive.close()


def test_loop_fails_fast_on_unrecorded_upstream_sha_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        repeats=4,
        min_geomean_gain=0.03,
        min_paired_se_z=2.0,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    try:
        archive.start_candidate("g0001", 1, None, b"diff", "s1", upstream_sha="f2c23b1")
        archive.accept_candidate("g0001", "ev1", 0.05)

        loop = XEngineRSILoop(
            task,
            workspace=FakeWorkspace(task),
            archive=archive,
            proposer=FakeProposer(),
            remote=FakeRemote(candidate_throughputs=[106.0]),
        )
        monkeypatch.setattr(loop, "_upstream_sha", lambda: "8ad676f")
        with pytest.raises(RuntimeError, match="unrecorded baseline advance"):
            loop.run()

        # Once explicitly recorded via manual override, the loop proceeds cleanly
        archive.record_manual_override(
            previous_sha="f2c23b1",
            new_sha="8ad676f",
            reason="Curated rebase verified offline",
            active_gate_config={"min_geomean_gain": 0.03, "repeats": 4, "min_paired_se_z": 2.0},
        )
        assert loop.run() == [CandidateStatus.ACCEPTED]
    finally:
        archive.close()


def test_loop_prompt_excludes_inflight_placeholder_and_allows_third_gen_after_distinct_formal_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_redteam_gate", lambda *args, **kwargs: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *args, **kwargs: None)

    formal_calls = {"n": 0}

    def fake_formal(candidate_dir: Path, evidence_dir: Path, **kwargs: object) -> None:
        formal_calls["n"] += 1
        if formal_calls["n"] == 1:
            raise RuntimeError(
                "Formal verification REJECTED: Z3_FUSED_AR_3WAY_SOUNDNESS [VIOLATION] (Integrity): rows=65"
            )
        if formal_calls["n"] == 2:
            raise RuntimeError(
                "Formal verification REJECTED: Z3_DSPARK_BT_CACHE_HORIZON [VIOLATION] (CacheCoherence): col=1"
            )

    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", fake_formal)

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        campaign="t1-2",
        max_generations=3,
    )
    proposer = FakeProposer()
    remote = FakeRemote(candidate_throughputs=[108.0])
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    try:
        loop = XEngineRSILoop(
            task,
            workspace=FakeWorkspace(task),
            archive=archive,
            proposer=proposer,
            remote=remote,
        )
        statuses = loop.run()
        # Gen 1 & Gen 2 fail two distinct formal clauses; Gen 3 is NOT blocked by 2-strike and is accepted!
        assert statuses == [
            CandidateStatus.LOCAL_REJECTED,
            CandidateStatus.LOCAL_REJECTED,
            CandidateStatus.ACCEPTED,
        ]
        assert remote.screen_calls == 1
        assert remote.verify_calls == 1
        # None of the prompts should contain an unannotated in-flight self-placeholder row.
        for prompt in proposer.prompts:
            assert "legacy candidate" not in prompt
            assert "unannotated patch" not in prompt
        # Gen 2 & Gen 3 prompts still receive prior formal rejection feedback.
        assert "Z3_FUSED_AR_3WAY_SOUNDNESS" in proposer.prompts[1]
        assert "Z3_DSPARK_BT_CACHE_HORIZON" in proposer.prompts[2]
    finally:
        archive.close()




@pytest.mark.parametrize("aligned", [False, True])
def test_evokernels_baseline_before_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aligned: bool
) -> None:
    library = tmp_path / "library"
    monkeypatch.setenv("EVOLITH_EVOKERNELS_REPO", str(library))
    loop, archive, proposer, remote = make_loop(tmp_path, monkeypatch, generations=2)
    source = library / "src/evokernels/sm120/op.py"
    upstream = loop.task.upstream_dir / "worker/xengine_worker/kernels_sm120/op.py"
    source.parent.mkdir(parents=True)
    upstream.parent.mkdir(parents=True)
    source.write_text("stages = 2\n")
    upstream.write_text("stages = 2\n" if aligned else "stages = 4\n")
    statuses = loop.run()
    row = archive.list_candidates()[0]
    if aligned:
        assert "EvoKernels projection" in proposer.prompts[0]
        receipt = Path(str(row["evidence_dir"])) / "evokernels-baseline.json"
        parsed = json.loads(receipt.read_text())
        assert parsed["backend"] == "sm120"
        assert parsed["files"]["op.py"] == hashlib.sha256(
            source.read_bytes()
        ).hexdigest()
    else:
        assert statuses == [CandidateStatus.FAILED]
        assert "source drift" in str(row["failure_reason"])
        assert not proposer.prompts
        assert remote.screen_calls == 0


def test_evokernels_baseline_supports_non_sm120_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "library"
    monkeypatch.setenv("EVOLITH_EVOKERNELS_REPO", str(library))
    loop, archive, proposer, _ = make_loop(tmp_path, monkeypatch, generations=1)
    loop.task.hardware_profile = "bw1000-8xhcu-tp8"
    source = library / "src/evokernels/dcu/op.py"
    upstream = loop.task.upstream_dir / "worker/xengine_worker/kernels_dcu/op.py"
    source.parent.mkdir(parents=True)
    upstream.parent.mkdir(parents=True)
    source.write_text("from evokernels.dcu import helpers\nstages = 2\n")
    upstream.write_text("from xengine_worker.kernels_dcu import helpers\nstages = 2\n")
    loop.run()
    row = archive.list_candidates()[0]
    assert "DCU tree is the EvoKernels projection" in proposer.prompts[0]
    receipt = Path(str(row["evidence_dir"])) / "evokernels-baseline.json"
    parsed = json.loads(receipt.read_text())
    assert parsed["backend"] == "dcu"
    assert parsed["files"]["op.py"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_public_forecast_feedback_and_retry_without_changing_gates(tmp_path, monkeypatch):
    loop, archive, proposer, remote = make_loop(
        tmp_path, monkeypatch, generations=2, remote=FakeRemote(screen_throughput=75)
    )
    loop.task.screen_tiers = "in512_c1:1:8:512:64"
    original = proposer.propose

    def predict(*args, **kwargs):
        return original(*args, **kwargs)[:-1] + ', "expected_screen_gain": 0.05}'

    monkeypatch.setattr(proposer, "propose", predict)
    assert loop.run() == [CandidateStatus.SCREEN_REJECTED] * 2
    assert remote.verify_calls == 0
    first = archive.list_candidates()[0]
    plan = json.loads((Path(first["evidence_dir"]) / "research-plan.json").read_text())
    assert plan["expected_screen_gain"] == .05
    item = archive.research_history(plan["scope"])[0]
    assert item["error"] == pytest.approx(75 / 90 - 1 - .05)
    assert item["mechanism"] == "throughput"
    assert "actual minus forecast median -21.67%" in proposer.prompts[1]
    assert item["retry"] in proposer.prompts[1]


@pytest.mark.parametrize("fault", ["aggregate", "all_candidate_first", "missing_order", "missing_repeat", "wrong_repeat", "bool_repeat"])
def test_resume_rejects_invalid_cached_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from evolith.xengine.remote import XEngineRemoteRunner

    loop, archive, _, _ = make_loop(tmp_path, monkeypatch)
    runner = XEngineRemoteRunner(loop.task, executor=lambda *a, **kw: pytest.fail("unexpected GPU run"))
    loop.remote = runner
    cid = "g0001-cache"
    evidence = loop.task.state_dir / "evidence" / cid
    evidence.mkdir(parents=True)
    revision = "abcdef12" * 5
    (evidence / "baseline.tar.gz").write_bytes(b"base")
    (evidence / "candidate.tar.gz").write_bytes(b"candidate")
    archive.start_candidate(
        cid, 1, None, b"patch", hashlib.sha256(b"candidate").hexdigest(),
        upstream_sha=revision, evidence_dir=str(evidence),
    )
    FakeRemote._benchmark(evidence / "screen-metrics.json", 100, labels=("in512_c1", "in512_c32"))
    FakeRemote._parity(evidence / "screen-parity.json", 0)
    parity = FakeRemote._parity(evidence / "verify-parity.json", 0)
    parity.write_text(json.dumps(dict(
        json.loads(parity.read_bytes()), git_sha=revision, all_matched=True,
        batched_vs_single_exact_match=True, chunked_vs_unchunked_exact_match=True,
    )))
    repeats = loop.task.repeats
    orders = [["candidate", "baseline"] if i % 2 == 0 else ["baseline", "candidate"] for i in range(repeats)]
    (evidence / "verification-method.json").write_text(json.dumps({"round_orders": orders}))
    labels = tuple(spec.split(":")[0] for spec in loop.task.verify_tiers.split(";"))
    for role, reported in (("candidate", 200.0), ("baseline", 100.0)):
        FakeRemote._benchmark(
            evidence / f"{role}-metrics.json", reported, labels=labels, repeats=repeats,
        )
        for i in range(repeats):
            actual = 100.0 if fault == "aggregate" else reported
            path = FakeRemote._benchmark(evidence / f"{role}-r{i}.json", actual, labels=labels)
            receipt = dict(
                json.loads(path.read_bytes()), provenance={"git_commit": revision[:7]},
                repeat=i, round_order=orders[i],
            )
            if fault == "all_candidate_first":
                receipt["round_order"] = ["candidate", "baseline"]
            elif i == 1 and role == "baseline":
                if fault == "missing_order":
                    del receipt["round_order"]
                elif fault == "missing_repeat":
                    del receipt["repeat"]
                elif fault == "wrong_repeat":
                    receipt["repeat"] = 3
                elif fault == "bool_repeat":
                    receipt["repeat"] = True
            path.write_text(json.dumps(receipt))
    assert loop.resume(cid) == CandidateStatus.VERIFY_REJECTED
    decision = json.loads((evidence / "decision.json").read_bytes())
    assert any("Prov-02" in reason for reason in decision["reasons"])
    assert not decision["metric_delta"] and decision["geomean_gain"] == 0.0
    assert archive.current_parent(upstream_sha=revision) is None
    assert f"XENGINE_GIT_SHA={revision} " in runner.benchmark_script(
        "/src", "/metrics.json", "tier", 1, None
    )


def test_resume_rejects_substituted_noise_report_before_gpu_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evolith.xengine.gates import (
        evaluate_stock_noise_floor,
        load_benchmark,
        write_gate_contract,
    )

    loop, archive, _, remote = make_loop(tmp_path, monkeypatch)
    noise = tmp_path / "stock.json"
    loop.task.stock_noise_floor_path = noise
    loop.task.campaign = "none"
    cid = "frozen-calibration"
    evidence = loop.task.state_dir / "evidence" / cid
    evidence.mkdir(parents=True)
    (evidence / "baseline.tar.gz").write_bytes(b"base")
    (evidence / "candidate.tar.gz").write_bytes(b"candidate")
    labels = tuple(spec.split(":")[0] for spec in loop.task.verify_tiers.split(";"))

    def stock(tps: float):
        return load_benchmark(remote._benchmark(
            tmp_path / f"{tps}.json", tps, labels=labels, repeats=4,
        ))

    calibration = evaluate_stock_noise_floor(stock(1000), stock(1005))
    noise.write_text(calibration.model_dump_json())
    digest = write_gate_contract(loop.task, evidence)
    archive.start_candidate(
        cid, 1, None, b"patch", hashlib.sha256(b"candidate").hexdigest(),
        evidence_dir=str(evidence), gate_contract_sha256=digest,
    )
    noise.write_text(evaluate_stock_noise_floor(stock(1000), stock(1001)).model_dump_json())
    with pytest.raises(RuntimeError, match="do not match pre-measurement"):
        loop.resume(cid)
    assert remote.screen_calls == remote.verify_calls == 0
    noise.write_text(calibration.model_dump_json())
    assert loop.resume(cid) == CandidateStatus.ACCEPTED

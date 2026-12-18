from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    FactKind,
    InvalidationFingerprint,
)
from evolith.core.knowledge_packs import export_facts_to_knowledge_pack
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.memory_ring import load_memory_ring
from evolith.xengine.task import XEngineRSITask


class _StubWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task

    def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
        path = self.task.candidates_dir / candidate_id
        path.mkdir(parents=True)
        (path / "source.txt").write_bytes(b"baseline")
        return path

    def capture_patch(self, candidate_dir: Path) -> bytes:
        (candidate_dir / "source.txt").write_text(candidate_dir.name, encoding="utf-8")
        return f"patch-{candidate_dir.name}".encode()

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_dir / "source.txt").read_bytes())
        return destination


class _StubProposer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.prompts.append(prompt)
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Use PDL", '
            '"niche_key": "(plane=l1_kernel,focus=pdl)", "patch_summary": "PDL"}'
        )


def test_load_memory_ring_filters_capsules_by_allowed_roots_and_reserves_directive_headroom(
    tmp_path: Path,
) -> None:
    assert load_memory_ring(tmp_path) == ""

    fp = InvalidationFingerprint(gpu_arch="sm120")
    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.ALIGNMENT_SWEET_SPOT,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="b12x_moe.n64",
                scope_roots=("worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",),
                summary="Zero-pad I=288->320 for N64.",
                actionable_rule="Pad narrow MoE dim to % 128 == 64.",
                evidence_sha256="a" * 64,
                fingerprint=fp,
            ),
            DistilledFact(
                kind=FactKind.RESOURCE_CEILING,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="sched.mixed_cap",
                scope_roots=("crates/xe-scheduler/src",),
                summary="Clamp mixed_cap <= 3072.",
                actionable_rule="Keep max_mixed_step_tokens <= 3072.",
                evidence_sha256="b" * 64,
                fingerprint=fp,
            ),
        ],
        tmp_path / "knowledge_packs" / "nvidia_sm120",
    )
    (tmp_path / "memory").mkdir(parents=True)
    (tmp_path / "memory/directives.md").write_text(
        "# Directives\n\n## Active Directives\n- Combine g0021 and g0025.\n\n## Archived\n- Old directive.\n",
        encoding="utf-8",
    )
    (tmp_path / "memory/stepping-stones.md").write_text(
        "# Stones\n\n## 1. Accepted\n- g0018\n\n## 2. Near-Miss\n- g0025 (+2.88%)\n",
        encoding="utf-8",
    )

    # Scoped to crates/xe-scheduler/src -> includes sched.mixed_cap, excludes b12x_moe.n64
    sched_mem = load_memory_ring(
        tmp_path,
        allowed_roots=("crates/xe-scheduler/src/serving.rs",),
        hardware_arch="sm120",
    )
    assert "Clamp mixed_cap <= 3072" in sched_mem
    assert "Zero-pad I=288->320" not in sched_mem
    assert "Combine g0021 and g0025" in sched_mem
    assert "Old directive" not in sched_mem
    assert "g0025 (+2.88%)" in sched_mem

    # Scoped to kernels_sm120 -> includes b12x_moe.n64, excludes sched.mixed_cap
    moe_mem = load_memory_ring(
        tmp_path,
        allowed_roots=("worker/xengine_worker/kernels_sm120",),
        hardware_arch="sm120",
    )
    assert "Zero-pad I=288->320" in moe_mem
    assert "Clamp mixed_cap <= 3072" not in moe_mem


def test_xengine_loop_injects_knowledge_capsules_before_directives_and_dynamic_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    export_facts_to_knowledge_pack(
        [
            DistilledFact(
                kind=FactKind.RESOURCE_CEILING,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="shm_v5.ring_slots",
                scope_roots=("worker/xengine_worker/kernels_sm120",),
                summary="Keep 2-slot PXB ring.",
                actionable_rule="Never allocate 4-slot 320 MiB IPC ring.",
                evidence_sha256="c" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="sm120"),
            )
        ],
        tmp_path / "knowledge_packs" / "nvidia_sm120",
    )
    (tmp_path / "memory").mkdir(parents=True)
    (tmp_path / "memory/directives.md").write_text(
        "## Active Directives\n- Test single-stream PDL overlap.\n",
        encoding="utf-8",
    )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        campaign="t1-2",
        propose_only=True,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    proposer = _StubProposer()
    loop = XEngineRSILoop(
        task,
        workspace=_StubWorkspace(task),
        archive=archive,
        proposer=proposer,
        remote=object(),
    )
    loop.run()

    prompt = proposer.prompts[0]
    fact_pos = prompt.index("Keep 2-slot PXB ring.")
    dir_pos = prompt.index("Test single-stream PDL overlap.")
    lineage_pos = prompt.index("AIDE^2 Compressed Lineage Memory")
    assert fact_pos < dir_pos < lineage_pos


def test_cli_xengine_memory_command_renders_scoped_real_repo_memory() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["xengine-memory", "--campaign", "t1-3"])
    assert res.exit_code == 0
    assert "t1-3-chunked-prefill" in res.stdout
    assert "Full-Lifecycle Inference Optimization Laws" in res.stdout
    assert "Amdahl" in res.stdout
    assert "Active Human & Scout Directives" in res.stdout
    assert "FlashInfer Autotune" in res.stdout
    assert "SM120 MoE" not in res.stdout
    assert "Zero-padding TP=8 MoE" not in res.stdout
    assert "...[truncated]" not in res.stdout

    md_res = runner.invoke(
        app, ["xengine-memory", "--campaign", "t1-3", "--arch", "sm120", "--markdown"]
    )
    assert md_res.exit_code == 0
    assert "# Evolith Verified Knowledge Capsules" in md_res.stdout
    assert "FlashInfer Autotune" in md_res.stdout

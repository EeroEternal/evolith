"""Tests for bidirectional `zstep` <-> `XEngine` dual-engine sync and promotion."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from evolith.zstep.archive import ZStepArchive
from evolith.zstep.dual_engine_sync import (
    DUAL_ENGINE_SYNC_SCHEMA_VERSION,
    EXACT_PATH_MAP_Z2X,
    SyncDirection,
    check_dual_engine_drift,
    export_dual_engine_patches,
    map_engine_rel_path,
    promote_accepted_candidate_to_engines,
    sync_accepted_patch_to_worktree_branches,
    sync_git_revision_between_engines,
    transform_engine_text,
    transform_unified_patch,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")


def test_path_and_text_transforms_are_bijective() -> None:
    for z_path, x_path in EXACT_PATH_MAP_Z2X.items():
        assert map_engine_rel_path(z_path, SyncDirection.ZSTEP_TO_XENGINE) == x_path
        assert map_engine_rel_path(x_path, SyncDirection.XENGINE_TO_ZSTEP) == z_path

    samples = [
        'pub const ZSTEP_SHM_MAGIC: u64 = 0x5A53_5445_505F_5631; // "ZSTEP_V1"',
        "from zstep_worker.env_config import WorkerRuntimeConfig  # ZSTEP_BACKEND",
        "use zs_scheduler::ZsLedger; // extra_zs_args, exe_a, exe_b, ZS_BIN",
        "[ZStep-AST-01] ZstepTop2StepReport https://github.com/EeroEternal/zstep",
        "docs/benchmarks/phase2_zstep_qwen35_35b_a3b_tp8.json",
    ]
    for src in samples:
        x_txt = transform_engine_text(src, SyncDirection.ZSTEP_TO_XENGINE)
        if "exe_a" in src:
            assert "exe_a" in x_txt and "exe_b" in x_txt
        if "phase2_zstep_" in src:
            assert "phase2_zstep_qwen35_35b_a3b_tp8.json" in x_txt
        back = transform_engine_text(x_txt, SyncDirection.XENGINE_TO_ZSTEP)
        assert back == src


def test_export_and_promote_accepted_candidate_dual_engine(tmp_path: Path) -> None:
    z_repo = tmp_path / "zstep"
    x_repo = tmp_path / "XEngine"
    z_file = "worker/zstep_worker/env_config.py"
    x_file = "worker/xengine_worker/env_config.py"
    base_z = 'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 1\n'
    base_x = transform_engine_text(base_z, SyncDirection.ZSTEP_TO_XENGINE, rel_path=z_file)

    _init_git_repo(z_repo, {z_file: base_z})
    _init_git_repo(x_repo, {x_file: base_x})

    # Generate a real git diff in zstep (hermetic against user ~/.gitconfig diff prefix settings).
    (z_repo / z_file).write_text(
        'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 2\nEXTRA_KEY = "ZSTEP_FAST"\n',
        encoding="utf-8",
    )
    patch_text = _git(z_repo, "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "diff")
    _git(z_repo, "checkout", "--", z_file)

    # Verify export_dual_engine_patches receipt.
    ev_dir = tmp_path / "evidence" / "cand-001"
    bundle = export_dual_engine_patches("cand-001", patch_text.encode("utf-8"), ev_dir)
    assert bundle.schema_version == DUAL_ENGINE_SYNC_SCHEMA_VERSION
    assert bundle.changed_files_zstep == (z_file,)
    assert bundle.changed_files_xengine == (x_file,)
    assert (ev_dir / "candidate.zstep.patch").is_file()
    assert (ev_dir / "candidate.xengine.patch").is_file()
    manifest = json.loads((ev_dir / "dual-engine-sync-manifest.json").read_text(encoding="utf-8"))
    assert manifest["candidate_id"] == "cand-001"

    # Transform unified patch round-trips cleanly.
    x_patch = transform_unified_patch(patch_text, SyncDirection.ZSTEP_TO_XENGINE)
    assert f"a/{x_file}" in x_patch and "XENGINE_FAST" in x_patch
    assert transform_unified_patch(x_patch, SyncDirection.XENGINE_TO_ZSTEP) == patch_text

    # Archive fail-closed check: non-ACCEPTED candidate MUST be rejected.
    state_dir = tmp_path / "state"
    with ZStepArchive(state_dir) as archive:
        archive.start_candidate(
            "cand-001",
            generation=1,
            parent_id=None,
            patch=patch_text.encode("utf-8"),
            source_hash="abc123",
            changed_files=(z_file,),
        )
        with pytest.raises(ValueError, match=r"\[Evolith-Sync-01\]"):
            promote_accepted_candidate_to_engines(
                archive, "cand-001", z_repo, x_repo, dry_run=True
            )

        archive.accept_candidate("cand-001", str(ev_dir), geomean_gain=0.12)

        # Dry-run succeeds without mutating either repo.
        dry_report = promote_accepted_candidate_to_engines(
            archive, "cand-001", z_repo, x_repo, branch="feat/cand-001", dry_run=True
        )
        assert dry_report.dry_run is True
        assert (z_repo / z_file).read_text(encoding="utf-8") == base_z
        assert (x_repo / x_file).read_text(encoding="utf-8") == base_x

        # Apply promotion to both repos on target branch.
        report = promote_accepted_candidate_to_engines(
            archive, "cand-001", z_repo, x_repo, branch="feat/cand-001", dry_run=False
        )
        assert report.branch == "feat/cand-001"
        assert "ZSTEP_FAST" in (z_repo / z_file).read_text(encoding="utf-8")
        assert "XENGINE_FAST" in (x_repo / x_file).read_text(encoding="utf-8")


def test_sync_git_revision_and_drift_check(tmp_path: Path) -> None:
    z_repo = tmp_path / "zstep"
    x_repo = tmp_path / "XEngine"
    z_file = "worker/zstep_worker/kernels_ascend/op_dispatch.py"
    x_file = "worker/xengine_worker/kernels_ascend/op_dispatch.py"
    z_src = 'TAG = "ZSTEP_ASCEND"\n'
    x_src = 'TAG = "XENGINE_ASCEND"\n'

    _init_git_repo(z_repo, {z_file: z_src})
    _init_git_repo(x_repo, {x_file: x_src})

    drift_ok = check_dual_engine_drift(z_repo, x_repo)
    assert drift_ok.in_sync is True
    assert drift_ok.checked_files == 1

    # Commit an optimization in zstep -> drift detected.
    (z_repo / z_file).write_text('TAG = "ZSTEP_ASCEND"\nFAST = True\n', encoding="utf-8")
    _git(z_repo, "add", "-A")
    _git(z_repo, "commit", "-m", "perf: fast ascend path")

    drift_bad = check_dual_engine_drift(z_repo, x_repo)
    assert drift_bad.in_sync is False
    assert drift_bad.drifted_files == (f"{z_file} <-> {x_file}",)

    # Sync HEAD~1..HEAD from zstep -> XEngine and commit -> zero drift restored.
    sync_report = sync_git_revision_between_engines(
        z_repo, x_repo, "HEAD~1..HEAD", SyncDirection.ZSTEP_TO_XENGINE, dry_run=False
    )
    assert len(sync_report.entries) == 1
    assert sync_report.entries[0].action == "SYNC"
    _git(x_repo, "add", "-A")
    _git(x_repo, "commit", "-m", "sync: fast ascend path")

    drift_restored = check_dual_engine_drift(z_repo, x_repo)
    assert drift_restored.in_sync is True


def test_worktree_branch_sync_preserves_active_worktrees_and_is_atomic(tmp_path: Path) -> None:
    z_repo = tmp_path / "zstep"
    x_repo = tmp_path / "XEngine"
    z_file = "worker/zstep_worker/env_config.py"
    x_file = "worker/xengine_worker/env_config.py"
    base_z = 'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 1\n'
    base_x = transform_engine_text(base_z, SyncDirection.ZSTEP_TO_XENGINE, rel_path=z_file)

    _init_git_repo(z_repo, {z_file: base_z})
    _init_git_repo(x_repo, {x_file: base_x})
    z_main_before = _git(z_repo, "rev-parse", "main").strip()
    x_main_before = _git(x_repo, "rev-parse", "main").strip()

    # Build a clean patch against main.
    (z_repo / z_file).write_text(
        'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 9\nNEW_FLAG = "ZSTEP_AUTO"\n',
        encoding="utf-8",
    )
    patch_bytes = _git(
        z_repo, "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "diff"
    ).encode("utf-8")
    _git(z_repo, "checkout", "--", z_file)

    # Simulate an active user feature branch with uncommitted dirty edits in zstep.
    _git(z_repo, "checkout", "-b", "feat/user-wip")
    dirty_text = 'BACKEND_KEY = "ZSTEP_BACKEND"\nUSER_WIP = True\n'
    (z_repo / z_file).write_text(dirty_text, encoding="utf-8")

    ev_dir = tmp_path / "evidence" / "cand-002"
    result = sync_accepted_patch_to_worktree_branches(
        candidate_id="cand-002",
        zstep_patch=patch_bytes,
        zstep_repo=z_repo,
        xengine_repo=x_repo,
        evidence_dir=ev_dir,
    )
    assert result.synced is True
    assert result.branch_name == "evolith/accepted-cand-002"
    assert result.zstep_commit_sha and result.xengine_commit_sha
    assert (ev_dir / "dual-engine-branch-sync.json").is_file()

    # User's active branch, dirty edits, and both `main` branches are completely untouched.
    assert _git(z_repo, "branch", "--show-current").strip() == "feat/user-wip"
    assert (z_repo / z_file).read_text(encoding="utf-8") == dirty_text
    assert _git(z_repo, "rev-parse", "main").strip() == z_main_before
    assert _git(x_repo, "rev-parse", "main").strip() == x_main_before

    # New branches contain the exact transformed commits, and zero temp worktrees linger.
    z_branch_content = _git(z_repo, "show", f"{result.branch_name}:{z_file}")
    x_branch_content = _git(x_repo, "show", f"{result.branch_name}:{x_file}")
    assert 'NEW_FLAG = "ZSTEP_AUTO"' in z_branch_content
    assert 'NEW_FLAG = "XENGINE_AUTO"' in x_branch_content
    assert len(_git(z_repo, "worktree", "list", "--porcelain").split("worktree ")) == 2
    assert len(_git(x_repo, "worktree", "list", "--porcelain").split("worktree ")) == 2

    # Atomic fail-closed check: conflicting XEngine main rolls back cleanly with no half-created branch.
    (x_repo / x_file).write_text('COMPLETELY_DIFFERENT = 42\n', encoding="utf-8")
    _git(x_repo, "add", "-A")
    _git(x_repo, "commit", "-m", "conflict")

    ev_dir_fail = tmp_path / "evidence" / "cand-003"
    fail_res = sync_accepted_patch_to_worktree_branches(
        candidate_id="cand-003",
        zstep_patch=patch_bytes,
        zstep_repo=z_repo,
        xengine_repo=x_repo,
        evidence_dir=ev_dir_fail,
    )
    assert fail_res.synced is False
    assert "[Evolith-Sync-02]" in fail_res.error
    assert "evolith/accepted-cand-003" not in _git(z_repo, "branch", "--list")
    assert "evolith/accepted-cand-003" not in _git(x_repo, "branch", "--list")
    assert len(_git(z_repo, "worktree", "list", "--porcelain").split("worktree ")) == 2
    assert len(_git(x_repo, "worktree", "list", "--porcelain").split("worktree ")) == 2


def test_patch_export_and_worktree_sync_handle_noprefix_and_mnemonic_prefix(tmp_path: Path) -> None:
    """Regression test for hosts with `diff.noprefix=true` or `diff.mnemonicPrefix=true`."""
    z_file = "worker/zstep_worker/env_config.py"
    x_file = "worker/xengine_worker/env_config.py"
    base_z = 'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 1\n'
    base_x = transform_engine_text(base_z, SyncDirection.ZSTEP_TO_XENGINE, rel_path=z_file)

    for idx, git_diff_flags in enumerate(
        (
            ("-c", "diff.noprefix=true", "-c", "diff.mnemonicPrefix=false"),
            ("-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=true"),
        )
    ):
        case_dir = tmp_path / f"case_{idx}"
        z_repo = case_dir / "zstep"
        x_repo = case_dir / "XEngine"
        _init_git_repo(z_repo, {z_file: base_z})
        _init_git_repo(x_repo, {x_file: base_x})

        (z_repo / z_file).write_text(
            'BACKEND_KEY = "ZSTEP_BACKEND"\nDEFAULT_VAL = 7\nPREFIX_OK = "ZSTEP_YES"\n',
            encoding="utf-8",
        )
        patch_text = _git(z_repo, *git_diff_flags, "diff")
        _git(z_repo, "checkout", "--", z_file)

        ev_dir = case_dir / "evidence"
        bundle = export_dual_engine_patches(f"cand-pfx-{idx}", patch_text.encode("utf-8"), ev_dir)
        assert bundle.changed_files_zstep == (z_file,)
        assert bundle.changed_files_xengine == (x_file,)
        assert transform_unified_patch(
            transform_unified_patch(patch_text, SyncDirection.ZSTEP_TO_XENGINE),
            SyncDirection.XENGINE_TO_ZSTEP,
        ) == patch_text

        res = sync_accepted_patch_to_worktree_branches(
            candidate_id=f"cand-pfx-{idx}",
            zstep_patch=patch_text.encode("utf-8"),
            zstep_repo=z_repo,
            xengine_repo=x_repo,
            evidence_dir=ev_dir,
        )
        assert res.synced is True, res.error
        assert 'PREFIX_OK = "XENGINE_YES"' in _git(x_repo, "show", f"{res.branch_name}:{x_file}")


def test_task_default_enables_auto_sync_and_discovers_sibling_xengine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evolith.zstep.task import ZStepRSITask

    monkeypatch.delenv("EVOLITH_AUTO_SYNC_ENGINES", raising=False)
    monkeypatch.delenv("EVOLITH_XENGINE_REPO", raising=False)

    z_repo = tmp_path / "zstep"
    x_repo = tmp_path / "XEngine"
    _init_git_repo(z_repo, {"README.md": "# zstep\n"})

    # Enabled by default; returns None when no sibling XEngine/.git exists.
    t_no_sibling = ZStepRSITask(project_root=tmp_path, source_repo=z_repo)
    assert t_no_sibling.auto_sync_accepted_branches is True
    assert t_no_sibling.resolved_mirror_xengine_repo() is None

    # Auto-discovers sibling ../XEngine when it is a git repo.
    _init_git_repo(x_repo, {"README.md": "# XEngine\n"})
    assert t_no_sibling.resolved_mirror_xengine_repo() == x_repo.resolve()

    # Explicit opt-out via EVOLITH_AUTO_SYNC_ENGINES=0.
    monkeypatch.setenv("EVOLITH_AUTO_SYNC_ENGINES", "0")
    t_disabled = ZStepRSITask(project_root=tmp_path, source_repo=z_repo)
    assert t_disabled.auto_sync_accepted_branches is False




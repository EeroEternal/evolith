import hashlib
import subprocess
from pathlib import Path

import pytest

from evolith.xengine.archive import XEngineArchive
from evolith.xengine.promotion import archive_accepted_patch, export_patch, promote_patch


@pytest.mark.parametrize("prefix", ["--no-prefix", "--default-prefix"])
def test_native_promotion_preserves_checkout_and_existing_branch(tmp_path: Path, prefix: str):
    repo = tmp_path / "XEngine"
    repo.mkdir()

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(repo), *args])

    git("init", "-b", "main")
    source = repo / "source"
    source.write_text("original\n")
    git("add", "source")
    git("-c", "user.email=test@example.invalid", "-c", "user.name=Test", "commit", "-m", "base")
    base = git("rev-parse", "HEAD")
    source.write_text("accepted\n")
    patch = git("diff", prefix)
    source.write_text("local\n")
    evidence = tmp_path / "evidence"
    receipt = export_patch("test", patch, evidence)
    assert receipt.xengine_patch_sha256 == hashlib.sha256(patch).hexdigest()
    assert Path(receipt.xengine_patch_path).read_bytes() == patch
    assert receipt.changed_files_xengine == ("source",)
    assert not (evidence / "candidate.zstep.patch").exists()

    archive = XEngineArchive(tmp_path / "archive.sqlite")
    upstream = base.decode().strip()
    archive.start_candidate("test", 1, None, patch, "hash", upstream_sha=upstream)

    def promote(data: bytes, dry_run: bool = False):
        return promote_patch(
            archive=archive,
            candidate_id="test",
            patch=data,
            xengine_repo=repo,
            evidence_dir=evidence,
            dry_run=dry_run,
        )

    assert not promote(patch).synced
    archive.accept_candidate("test", str(evidence), 0.12)
    assert not promote(patch, True).error
    assert not git("branch", "--list", "evolith/*")
    assert not promote(b"broken").synced
    assert not git("branch", "--list", "evolith/*")
    def archive_branch(cid: str, data: bytes):
        return archive_accepted_patch(
            archive=archive,
            candidate_id=cid,
            patch=data,
            xengine_repo=repo,
            evidence_dir=evidence / cid,
        )

    refs = git("show-ref")
    objects = git("count-objects", "-v")
    store = tmp_path / "accepted-xengine.git"
    store.symlink_to(repo / ".git", target_is_directory=True)
    assert not archive_branch("test", patch).synced
    store.unlink()
    assert not archive_branch("test", b"broken").synced
    assert not store.exists()
    saved = archive_branch("test", patch)
    assert saved.synced, saved.error
    assert Path(saved.xengine_repo) == store
    assert archive_branch("test", patch).xengine_commit_sha == saved.xengine_commit_sha
    assert git("-C", str(store), "show", saved.branch_name + ":source") == b"accepted\n"
    assert git("show-ref") == refs
    assert git("count-objects", "-v") == objects
    assert source.read_text() == "local\n"
    assert git("worktree", "list", "--porcelain").count(b"worktree ") == 1

    result = promote(patch)
    assert result.synced, result.error
    assert promote(patch).xengine_commit_sha == result.xengine_commit_sha
    assert not promote(patch.replace(b"+accepted", b"+other")).synced
    assert git("show", result.branch_name + ":source") == b"accepted\n"
    assert git("rev-parse", "HEAD") == base
    assert source.read_text() == "local\n"
    assert git("worktree", "list", "--porcelain").count(b"worktree ") == 1
    child = patch.replace(b"-original", b"-accepted").replace(b"+accepted", b"+child")
    archive.start_candidate("child", 2, "test", child, "hash2", upstream_sha=upstream)
    archive.accept_candidate("child", str(evidence), 0.07)
    saved_child = archive_branch("child", child)
    assert saved_child.synced, saved_child.error
    assert git("-C", str(store), "show", saved_child.branch_name + ":source") == b"child\n"
    assert not git("branch", "--list", saved_child.branch_name)
    successor = promote_patch(
        archive=archive,
        candidate_id="child",
        patch=child,
        xengine_repo=repo,
        evidence_dir=tmp_path / "child",
    )
    assert successor.synced, successor.error
    assert git("show", successor.branch_name + ":source") == b"child\n"

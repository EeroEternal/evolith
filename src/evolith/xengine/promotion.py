"""Export native XEngine patches and create isolated, immutable accepted branches."""

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from evolith.xengine.archive import XEngineArchive
from evolith.xengine.evokernels import (
    export_kernel_patch,
    frozen_wheel,
    patch_touches_evokernels,
)
from evolith.xengine.frozen_run import FrozenRunError, verified_artifacts
from evolith.xengine.source_adapter import XEngineRevision
from evolith.xengine.task import CandidateStatus


class PatchReceipt(BaseModel):
    candidate_id: str
    xengine_patch_path: str
    xengine_patch_sha256: str
    changed_files_xengine: tuple[str, ...]


class AutoBranchSyncResult(BaseModel):
    candidate_id: str
    branch_name: str
    xengine_repo: str
    synced: bool
    xengine_commit_sha: str = ""
    error: str = ""


def export_patch(
    candidate_id: str,
    patch: bytes,
    evidence_dir: Path,
    *,
    source_root: Path | None = None,
) -> PatchReceipt:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path = evidence_dir / "candidate.xengine.patch"
    path.write_bytes(patch)
    receipt = PatchReceipt(
        candidate_id=candidate_id,
        xengine_patch_path=str(path),
        xengine_patch_sha256=hashlib.sha256(patch).hexdigest(),
        changed_files_xengine=_extract_patch_files(patch.decode()),
    )
    (evidence_dir / "xengine-manifest.json").write_text(receipt.model_dump_json(indent=2) + "\n")
    export_kernel_patch(patch, evidence_dir, candidate_id, source_root=source_root)
    return receipt


_GIT_DIFF_PREFIXES: tuple[str, ...] = ("a/", "b/", "i/", "w/", "c/", "o/", "1/", "2/")


def _split_diff_path_prefix(raw_path: str) -> tuple[str, str]:
    """Split a git diff header path into `(prefix, repo_rel_path)`.

    Handles default (`a/`/`b/`), `diff.mnemonicPrefix=true` (`i/`/`w/`/`c/`/`o/`),
    and `diff.noprefix=true` (empty prefix) headers while leaving `/dev/null` intact.
    """
    cleaned = raw_path.strip()
    if cleaned == "/dev/null":
        return ("", "/dev/null")
    for prefix in _GIT_DIFF_PREFIXES:
        if cleaned.startswith(prefix):
            return (prefix, cleaned[len(prefix) :])
    return ("", cleaned)


def _patch_uses_noprefix(patch_text: str) -> bool:
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line[len("diff --git ") :].split(" ", 1)
            if len(parts) == 2:
                left_pfx, _ = _split_diff_path_prefix(parts[0])
                right_pfx, _ = _split_diff_path_prefix(parts[1])
                return not left_pfx and not right_pfx
        if line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            pfx, _ = _split_diff_path_prefix(line[4:])
            return not pfx
    return False


def _extract_patch_files(patch_text: str) -> tuple[str, ...]:
    files: list[str] = []
    seen: set[str] = set()
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line[len("diff --git ") :].split(" ", 1)
            if len(parts) == 2:
                _, rel = _split_diff_path_prefix(parts[1])
                if rel and rel != "/dev/null" and rel not in seen:
                    seen.add(rel)
                    files.append(rel)
        elif line.startswith("+++ "):
            _, rel = _split_diff_path_prefix(line[4:])
            if rel and rel != "/dev/null" and rel not in seen:
                seen.add(rel)
                files.append(rel)
    return tuple(files)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _git_apply_patch(repo: Path, patch_bytes: bytes, *, check_only: bool) -> None:
    strip_flag = (
        "-p0" if _patch_uses_noprefix(patch_bytes.decode("utf-8", errors="replace")) else "-p1"
    )
    with tempfile.NamedTemporaryFile(suffix=".patch", delete=False) as tmp:
        tmp.write(patch_bytes)
        tmp_path = Path(tmp.name)
    try:
        cmd = ["git", "-C", str(repo), "apply", strip_flag, "--3way"]
        if check_only:
            cmd = ["git", "-C", str(repo), "apply", strip_flag, "--check"]
        cmd.append(str(tmp_path))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(
                f"[Evolith-Sync-02] `git apply` failed in `{repo}`: {proc.stderr.strip()} "
                "| patch does not apply cleanly to target engine checkout "
                "| Fix: align target repo base revision or resolve conflict manually."
            )
    finally:
        tmp_path.unlink(missing_ok=True)


def _sanitize_branch_suffix(candidate_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate_id.strip()).strip("-.")
    return cleaned or "candidate"


def _branch_exists(repo: Path, branch_name: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", f"refs/heads/{branch_name}"],
        capture_output=True,
    )
    return proc.returncode == 0


def accepted_repo(state_dir: Path) -> Path:
    return state_dir.resolve() / "accepted-xengine.git"


def _prepare_archive_repo(repo: Path, source: Path, base: str) -> str:
    revision = XEngineRevision.resolve(source, base)
    revision.require_isolated(repo)
    if repo.is_symlink():
        raise ValueError("Accepted branch storage cannot be a symbolic link")
    if not repo.exists():
        _git(repo.parent, "init", "--bare", str(repo))
    if (
        _git(repo, "rev-parse", "--is-bare-repository").strip() != "true"
        or Path(_git(repo, "rev-parse", "--absolute-git-dir").strip()).resolve() != repo
    ):
        raise ValueError("Expected a dedicated bare repository for accepted branches")
    revision.fetch_into(repo)
    return revision.commit


def archive_accepted_patch(
    *,
    candidate_id: str,
    patch: bytes,
    xengine_repo: Path,
    evidence_dir: Path,
    archive: XEngineArchive,
    branch_prefix: str = "evolith/accepted-",
) -> AutoBranchSyncResult:
    """Automatic RSI and Evalith intake can only create Evolith-owned refs."""
    return _materialize_branch(
        candidate_id=candidate_id,
        patch=patch,
        xengine_repo=xengine_repo,
        evidence_dir=evidence_dir,
        archive=archive,
        branch_prefix=branch_prefix,
        destination=accepted_repo(archive.db_path.parent),
        dry_run=False,
    )


def promote_patch(
    *,
    candidate_id: str,
    patch: bytes,
    xengine_repo: Path,
    evidence_dir: Path,
    archive: XEngineArchive,
    branch_prefix: str = "evolith/accepted-",
    dry_run: bool = False,
) -> AutoBranchSyncResult:
    """Explicit operator promotion into a local XEngine review branch."""
    return _materialize_branch(
        candidate_id=candidate_id,
        patch=patch,
        xengine_repo=xengine_repo,
        evidence_dir=evidence_dir,
        archive=archive,
        branch_prefix=branch_prefix,
        destination=None,
        dry_run=dry_run,
    )


def _materialize_branch(
    destination: Path | None,
    *,
    candidate_id: str,
    patch: bytes,
    xengine_repo: Path,
    evidence_dir: Path,
    branch_prefix: str = "evolith/accepted-",
    dry_run: bool = False,
    archive: XEngineArchive,
) -> AutoBranchSyncResult:
    source = xengine_repo.resolve()
    repo = destination or source
    branch = branch_prefix + _sanitize_branch_suffix(candidate_id)
    sha = ""
    error = ""
    try:
        if not (source / ".git").exists() or not branch.startswith("evolith/accepted-"):
            raise ValueError("Expected XEngine checkout and isolated evolith/accepted- branch")
        row = archive.get_candidate(candidate_id)
        if (
            row["status"] != CandidateStatus.ACCEPTED.value
            or row["patch"] != patch
            or not patch.strip()
        ):
            raise ValueError("Promotion requires the exact archived ACCEPTED patch")
        upstream = str(row.get("upstream_sha") or "")
        if not upstream:
            raise ValueError("Promotion requires an archived XEngine baseline revision")
        pinned = ""
        layers: list[bytes] = []
        seen: set[str] = set()
        while True:
            if row["candidate_id"] in seen:
                raise ValueError("Cycle in accepted lineage")
            seen.add(row["candidate_id"])
            if (
                row["status"] != CandidateStatus.ACCEPTED.value
                or row.get("upstream_sha") != upstream
            ):
                raise ValueError("Parent must be accepted against the same upstream")
            record = verified_artifacts(Path(row["evidence_dir"]), row)
            if record is not None:
                commit = str(record.get("upstream_commit") or "")
                if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) or not commit.startswith(upstream):
                    raise ValueError("Frozen lineage requires a matching full XEngine commit")
                if pinned and pinned != commit:
                    raise ValueError("Different full XEngine commits in accepted lineage")
                pinned = commit
            if row["patch"]:
                layers.append(bytes(row["patch"]))
            if not row.get("parent_id"):
                break
            row = archive.get_candidate(str(row["parent_id"]))
        base = pinned or upstream
        if destination is not None:
            base = _prepare_archive_repo(repo, source, base)
        else:
            base = XEngineRevision.resolve(source, base).commit
        with tempfile.TemporaryDirectory(prefix="evolith-xengine-") as tmp:
            wt = Path(tmp) / "candidate"
            _git(repo, "worktree", "add", "--detach", str(wt), base)
            try:
                for layer in reversed(layers):
                    _git_apply_patch(wt, layer, check_only=True)
                    _git_apply_patch(wt, layer, check_only=False)
                if any(patch_touches_evokernels(layer) for layer in layers):
                    for rel, data in frozen_wheel(wt).items():
                        (wt / rel).write_bytes(data)
                _git(wt, "add", "-A")
                if _branch_exists(repo, branch):
                    sha = _git(repo, "rev-parse", f"refs/heads/{branch}").strip()
                    if _git(repo, "show", "-s", "--format=%P", sha).strip() != base:
                        raise ValueError("Existing accepted branch has a different baseline")
                    if _git(wt, "write-tree") != _git(repo, "rev-parse", sha + "^{tree}"):
                        raise ValueError("Existing accepted branch has a different tree")
                elif not dry_run:
                    _git(
                        wt,
                        "-c",
                        "user.name=Evolith Coordinator",
                        "-c",
                        "user.email=evolith@local.invalid",
                        "commit",
                        "--no-gpg-sign",
                        "-m",
                        f"evolith: apply ACCEPTED candidate {candidate_id}",
                    )
                    sha = _git(wt, "rev-parse", "HEAD").strip()
                    _git(repo, "branch", branch, sha)
            finally:
                _git(repo, "worktree", "remove", "--force", str(wt))
    except (FrozenRunError, KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        error = str(getattr(exc, "stderr", None) or exc)
    result = AutoBranchSyncResult(
        candidate_id=candidate_id,
        branch_name=branch,
        xengine_repo=str(repo),
        synced=not error and not dry_run,
        xengine_commit_sha=sha if not error else "",
        error=error,
    )
    if not dry_run:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "xengine-branch-sync.json").write_text(
            result.model_dump_json(indent=2) + "\n"
        )
    return result

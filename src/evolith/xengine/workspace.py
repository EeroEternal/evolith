from __future__ import annotations

import gzip
import hashlib
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path, PurePosixPath

from evolith.models import EvolutionPlane
from evolith.xengine.evokernels import frozen_wheel
from evolith.xengine.source_adapter import XEngineRevision
from evolith.xengine.task import PatchStats, XEngineRSITask

_EXCLUDED_PARTS = {".git", "target", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def classify_plane(
    changed_files: list[str] | tuple[str, ...],
    *,
    kernel_backend_dir: str | None = None,
) -> EvolutionPlane:
    prefixes = ["worker/xengine_worker/kernels_"]
    if kernel_backend_dir:
        prefixes.append(kernel_backend_dir.rstrip("/"))
    for path in changed_files:
        if any(path.startswith(prefix) for prefix in prefixes):
            return EvolutionPlane.L1_KERNEL
    return EvolutionPlane.L2_SCHEDULER


class XEngineWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task
        self._revision: XEngineRevision | None = None
        self._sandbox_base_heads: dict[Path, str] = {}
        self._sandbox_lock = threading.Lock()

    def prepare_upstream(self) -> None:
        source = self.task.source_repo.resolve()
        if self._revision is None:
            self._revision = XEngineRevision.resolve(source, self.task.baseline_sha)
        for root in (self.task.upstream_dir, self.task.candidates_dir, self.task.state_dir):
            self._revision.require_isolated(root)
        upstream = self.task.upstream_dir
        if not upstream.exists():
            upstream.mkdir(parents=True)
            _run(["git", "init", "--quiet"], upstream)
        if (upstream / ".git").is_symlink() or not (upstream / ".git").is_dir():
            raise ValueError("Expected an independent upstream clone, not a linked worktree")
        current = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=upstream, capture_output=True
        )
        if current.stdout.decode().strip() != self._revision.commit:
            self._revision.fetch_into(upstream)
            _run(["git", "checkout", "--detach", self._revision.commit], upstream)

    def upstream_head_sha(self) -> str:
        self.prepare_upstream()
        return (
            _run(["git", "rev-parse", "--short=7", "HEAD"], self.task.upstream_dir)
            .stdout.decode("utf-8")
            .strip()
        )

    def create_candidate(self, candidate_id: str, accepted_patches: list[bytes]) -> Path:
        self.prepare_upstream()
        destination = self.task.candidates_dir / candidate_id
        if destination.exists():
            raise FileExistsError(destination)
        self.task.candidates_dir.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "git",
                "clone",
                "--no-hardlinks",
                str(self.task.upstream_dir),
                str(destination),
            ]
        )
        if self._revision is None or (
            _run(["git", "rev-parse", "HEAD"], destination).stdout.decode().strip()
            != self._revision.commit
        ):
            raise RuntimeError("Candidate checkout differs from the pinned XEngine revision")
        # Detach origin remote so candidate clones carry no path reference back into evolith
        subprocess.run(
            ["git", "remote", "remove", "origin"],
            cwd=destination,
            check=False,
            capture_output=True,
        )
        for idx, patch in enumerate(accepted_patches, start=1):
            self.apply_patch(destination, patch)
            _run(["git", "add", "-A"], destination)
            _run(
                [
                    "git",
                    "-c",
                    "user.name=Evolith Coordinator",
                    "-c",
                    "user.email=evolith@local.invalid",
                    "commit",
                    "--no-gpg-sign",
                    "-qm",
                    f"evolith accepted layer {idx}",
                ],
                destination,
            )
        return destination

    @staticmethod
    def apply_patch(target_dir: Path, patch: bytes) -> None:
        subprocess.run(
            ["git", "apply", "-"],
            cwd=target_dir,
            input=patch,
            check=True,
            capture_output=True,
        )

    @contextmanager
    def isolated_proposer_sandbox(self, candidate_dir: Path) -> Iterator[Path]:
        """
        Stages a temporary git clone outside `project_root` (under /tmp by default)
        for the untrusted coding agent so traversing parent directories (`../../..`)
        cannot expose Evolith's `task.py` (hidden `verify_tiers`) or `.evolith/` state.
        Only a validated allowlist patch is ever applied back to `candidate_dir`.
        """
        base_root = self.task.sandbox_root
        if base_root is not None:
            base_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="evolith-xengine-propose-",
            dir=str(base_root) if base_root is not None else None,
        ) as tmp_root:
            sandbox_dir = Path(tmp_root) / "xengine"
            shutil.copytree(
                candidate_dir,
                sandbox_dir,
                symlinks=True,
                ignore=shutil.ignore_patterns("target", "__pycache__", ".pytest_cache", ".ruff_cache"),
            )
            base_head = (
                _run(["git", "rev-parse", "HEAD"], sandbox_dir)
                .stdout.decode("utf-8")
                .strip()
            )
            resolved_sandbox = sandbox_dir.resolve()
            with self._sandbox_lock:
                self._sandbox_base_heads[resolved_sandbox] = base_head
            try:
                yield sandbox_dir
            finally:
                with self._sandbox_lock:
                    self._sandbox_base_heads.pop(resolved_sandbox, None)

    def _is_allowed(
        self,
        path: str,
        *,
        allowed_roots: tuple[str, ...] | None = None,
    ) -> bool:
        roots = allowed_roots if allowed_roots is not None else self.task.allowed_roots
        candidate = PurePosixPath(path)
        for root in roots:
            allowed = PurePosixPath(root)
            if candidate == allowed or allowed in candidate.parents:
                return True
        return False

    def capture_patch_stats(
        self,
        candidate_dir: Path,
        *,
        allowed_roots: tuple[str, ...] | None = None,
        max_changed_lines: int | None = None,
        kernel_backend_dir: str | None = None,
    ) -> PatchStats:
        with self._sandbox_lock:
            base_ref = self._sandbox_base_heads.get(candidate_dir.resolve(), "HEAD")
        if base_ref != "HEAD" and not re.fullmatch(r"[0-9a-f]{40}", base_ref):
            raise ValueError(f"Invalid sandbox base commit SHA: {base_ref!r}")
        changed = set(
            _run(["git", "diff", "--name-only", base_ref, "--"], candidate_dir)
            .stdout.decode()
            .splitlines()
        )
        untracked = set(
            _run(["git", "ls-files", "--others", "--exclude-standard"], candidate_dir)
            .stdout.decode()
            .splitlines()
        )
        all_files = tuple(sorted(changed | untracked))
        for path in all_files:
            if not self._is_allowed(path, allowed_roots=allowed_roots):
                raise ValueError(f"Candidate modifies forbidden path: {path}")
        if untracked:
            _run(["git", "add", "-N", "--", *sorted(untracked)], candidate_dir)

        numstat = _run(
            ["git", "diff", "--numstat", base_ref, "--"], candidate_dir
        ).stdout.decode()
        changed_lines = 0
        for line in numstat.splitlines():
            if not line.strip():
                continue
            added, deleted, _file_path = line.split("\t", 2)
            changed_lines += (0 if added == "-" else int(added)) + (
                0 if deleted == "-" else int(deleted)
            )
        loc_limit = max_changed_lines if max_changed_lines is not None else self.task.max_changed_lines
        if changed_lines > loc_limit:
            raise ValueError(
                f"Candidate has {changed_lines} changed lines; "
                f"limit is {loc_limit}"
            )

        patch = _run(
            [
                "git",
                "diff",
                "--no-ext-diff",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "--binary",
                "--full-index",
                base_ref,
                "--",
            ],
            candidate_dir,
        ).stdout
        if not patch.strip():
            raise ValueError("Candidate produced no source diff")
        return PatchStats(
            patch=patch,
            changed_lines=changed_lines,
            changed_files=all_files,
            plane=classify_plane(all_files, kernel_backend_dir=kernel_backend_dir),
        )

    def capture_patch(self, candidate_dir: Path) -> bytes:
        return self.capture_patch_stats(candidate_dir).patch

    @property
    def upstream_commit(self) -> str | None:
        return self._revision.commit if self._revision else None

    @staticmethod
    def archived_wheel(path: Path) -> dict[str, str] | None:
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not name.match("worker/third_party/evokernels-*.whl") or len(name.parts) != 3:
                    continue
                if not member.isfile() or (stream := archive.extractfile(member)) is None:
                    raise ValueError("invalid frozen EvoKernels wheel")
                with stream:
                    return {
                        "filename": name.name,
                        "sha256": hashlib.sha256(stream.read()).hexdigest(),
                    }
        return None

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        wheel_files = frozen_wheel(source_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            destination.open("wb") as raw_fh,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh,
            tarfile.open(mode="w", fileobj=gz_fh, format=tarfile.PAX_FORMAT) as archive,
        ):
            for path in sorted(source_dir.rglob("*")):
                relative = path.relative_to(source_dir)
                if _EXCLUDED_PARTS & set(relative.parts):
                    continue
                if path.is_symlink():
                    info = tarfile.TarInfo(name=relative.as_posix())
                    info.type = tarfile.SYMTYPE
                    info.linkname = str(path.readlink())
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o777
                    archive.addfile(info)
                    continue
                if not path.is_file():
                    continue
                stat = path.stat()
                info = tarfile.TarInfo(name=relative.as_posix())
                info.size = stat.st_size
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mode = 0o755 if (stat.st_mode & 0o111) else 0o644
                if info.name in wheel_files:
                    content = wheel_files[info.name]
                    info.size = len(content)
                    archive.addfile(info, BytesIO(content))
                else:
                    with path.open("rb") as src_fh:
                        archive.addfile(info, src_fh)
        return destination

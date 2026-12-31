"""Read-only resolution of XEngine source versions for isolated experiments."""

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class XEngineRevision:
    source: Path
    commit: str
    common_dir: Path

    @classmethod
    def resolve(cls, source: Path, revision: str) -> "XEngineRevision":
        source = source.resolve()
        if not (source / ".git").exists():
            raise ValueError(f"Expected an XEngine checkout at {source}")
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
            cwd=source,
            text=True,
            capture_output=True,
        )
        if result.returncode or "ambiguous" in result.stderr:
            raise ValueError(
                f"[Evolith-Source-01] Cannot resolve XEngine revision {revision!r} "
                "| a different baseline invalidates candidate comparisons "
                "| Fix: supply an unambiguous commit SHA or release tag in the source checkout."
            )
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], cwd=source, text=True
        ).strip()
        return cls(source, result.stdout.strip(), (source / common).resolve())

    def require_isolated(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved.is_relative_to(self.source) or resolved.is_relative_to(self.common_dir):
            raise ValueError(
                f"[Evolith-Workspace-01] {path} overlaps the XEngine source "
                "| RSI could modify the source checkout "
                "| Fix: keep experiment directories outside the source repository."
            )

    def fetch_into(self, repo: Path) -> None:
        self.require_isolated(repo)
        # Local v2 fetch can request a pinned ancestor even when the default v0
        # protocol would advertise only the current branch tip.
        subprocess.run(
            [
                "git", "-c", "protocol.version=2", "fetch", "--no-tags",
                "--no-write-fetch-head", str(self.source), self.commit,
            ],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

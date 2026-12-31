"""Read-only resolution of XEngine source versions for isolated experiments."""

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class XEngineRevision:
    source: Path
    commit: str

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
        return cls(source, result.stdout.strip())

    def fetch_into(self, repo: Path) -> None:
        if repo.resolve().is_relative_to(self.source):
            raise ValueError("XEngine experiment storage must be outside the source checkout")
        subprocess.run(
            ["git", "fetch", "--no-tags", "--no-write-fetch-head", str(self.source), self.commit],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

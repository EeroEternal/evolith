"""Engine-agnostic formal verification types & declarative target invariant manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FormalVerificationError(RuntimeError):
    pass


class FormalViolationError(FormalVerificationError):
    """Candidate broke a proved safety, conservation, or cross-language invariant (`REJECTED`)."""


class FormalInconclusiveError(FormalVerificationError):
    """Fail-closed modeling mismatch, parse failure, timeout, or missing Z3 (`INCONCLUSIVE`)."""


class ClauseResult(BaseModel):
    clause_id: str
    pillar: str
    method: str
    enforced: bool = True
    verdict: str = "PASS"
    passed: bool
    anchored_sites: list[str] = Field(default_factory=list)
    explored_states: int = 0
    detail: str | None = None
    counterexample: str | None = None


class MutantCalibrationRow(BaseModel):
    mutant_id: str
    mutation_kind: str = "real_source_edit"
    expected_clause: str
    model_verdict: str
    killed: bool
    violated_clauses: list[str] = Field(default_factory=list)
    witness: str | None = None


class HistoricalCandidateRow(BaseModel):
    candidate_id: str
    historical_note: str
    expected_pass: bool
    actual_pass: bool
    matched_expectation: bool
    violated_clauses: list[str] = Field(default_factory=list)
    witness: str | None = None


class FormalVerificationReport(BaseModel):
    passed: bool
    gate_verdict: Literal["CLOSED", "REJECTED", "INCONCLUSIVE", "NOT_APPLICABLE"] = "CLOSED"
    contract_sha256: str = ""
    target_tree_sha256: str = ""
    z3_version: str = ""
    weakest_link: str = ""
    z3_available: bool
    z3_binary: str | None = None
    clauses: list[ClauseResult] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class MutationCalibrationReport(BaseModel):
    passed: bool
    baseline_passed: bool
    total_mutants: int
    killed_mutants: int
    kill_rate: float
    rows: list[MutantCalibrationRow] = Field(default_factory=list)
    historical_checked: int = 0
    historical_matched: int = 0
    historical_rows: list[HistoricalCandidateRow] = Field(default_factory=list)


class TargetInvariantClauseSpec(BaseModel):
    """Declarative metadata for one formal clause registered on an inference target."""

    model_config = ConfigDict(frozen=True)

    clause_id: str
    pillar: str
    method: str
    enforced: bool = True
    watched_paths: tuple[str, ...] = ()
    description: str = ""


class TargetFormalManifest(BaseModel):
    """Engine-agnostic declarative catalog of formal verification clauses and watched files."""

    model_config = ConfigDict(frozen=True)

    target_engine: str
    contract_version: str
    clauses: tuple[TargetInvariantClauseSpec, ...]

    def enforced_clause_ids(self) -> tuple[str, ...]:
        return tuple(c.clause_id for c in self.clauses if c.enforced)

    def model_only_clause_ids(self) -> tuple[str, ...]:
        return tuple(c.clause_id for c in self.clauses if not c.enforced)

    def watched_paths(self, *, shm_rel_dir: str = "") -> tuple[str, ...]:
        seen: list[str] = []
        for clause in self.clauses:
            for raw in clause.watched_paths:
                resolved = raw.format(shm_rel_dir=shm_rel_dir) if "{shm_rel_dir}" in raw else raw
                if resolved and resolved not in seen:
                    seen.append(resolved)
        return tuple(seen)

    def compute_contract_sha256(self, **budgets: object) -> str:
        payload = json.dumps(
            {
                "contract_version": self.contract_version,
                "enforced_clause_catalog": list(self.enforced_clause_ids()),
                **budgets,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def tree_sha256(root: Path) -> str:
    """Deterministic SHA-256 over a directory tree (sorted relative paths + bytes)."""
    hasher = hashlib.sha256()
    if not root.is_dir():
        return hasher.hexdigest()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            hasher.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
            try:
                hasher.update(p.read_bytes() + b"\0")
            except OSError:
                hasher.update(b"<unreadable>\0")
    return hasher.hexdigest()

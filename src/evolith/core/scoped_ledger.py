"""Strictly isolated `(engine, model, hardware, tp_size)` experience ledger.

Prevents cross-hardware negative transfer (e.g., an Ascend 910C HCCL constraint or
PPU-ZW810E SAIL kernel failure leaking into RTX 6000D SM120 proposals) by partitioning
all recorded outcomes, failure bans, and recall queries by normalized 4-tuple scope.

Cross-scope knowledge reuse is strictly opt-in via ``query_transferable_mechanisms``
and only exposes explicitly tagged hardware-agnostic engineering mechanisms (never raw
hardware-specific bans).
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def _norm_token(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower()).strip("-")
    return cleaned or "unknown"


class ExperienceScopeKey(BaseModel, frozen=True):
    """Canonical 4-tuple isolation boundary: ``(engine, model, hardware, tp_size)``."""

    engine: str = Field(min_length=1)
    model: str = Field(min_length=1)
    hardware: str = Field(min_length=1)
    tp_size: int = Field(ge=1)

    def canonical_key(self) -> str:
        return (
            f"{_norm_token(self.engine)}|{_norm_token(self.model)}|"
            f"{_norm_token(self.hardware)}|tp{self.tp_size}"
        )


class ScopedExperienceEntry(BaseModel, frozen=True):
    """One append-only experience record bound to a single ``ExperienceScopeKey``."""

    entry_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    scope: ExperienceScopeKey
    candidate_id: str = Field(min_length=1)
    outcome: Literal["accepted", "rejected", "repaired", "inconclusive"]
    failure_category: str = ""
    summary: str = Field(min_length=1)
    symbols_or_files: tuple[str, ...] = ()
    metric_delta_pct: float | None = None
    transferable_mechanism: str = ""
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class ScopedExperienceLedger:
    """Append-only JSONL ledger partitioned strictly by ``(engine, model, hardware, tp_size)``."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, entry: ScopedExperienceEntry) -> ScopedExperienceEntry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
        return entry

    def record(
        self,
        scope: ExperienceScopeKey,
        *,
        candidate_id: str,
        outcome: Literal["accepted", "rejected", "repaired", "inconclusive"],
        summary: str,
        failure_category: str = "",
        symbols_or_files: tuple[str, ...] = (),
        metric_delta_pct: float | None = None,
        transferable_mechanism: str = "",
    ) -> ScopedExperienceEntry:
        return self.append(
            ScopedExperienceEntry(
                scope=scope,
                candidate_id=candidate_id,
                outcome=outcome,
                failure_category=failure_category,
                summary=summary,
                symbols_or_files=symbols_or_files,
                metric_delta_pct=metric_delta_pct,
                transferable_mechanism=transferable_mechanism,
            )
        )

    def _load_all(self) -> list[ScopedExperienceEntry]:
        if not self.path.exists():
            return []
        entries: list[ScopedExperienceEntry] = []
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                entries.append(ScopedExperienceEntry.model_validate(json.loads(line)))
            except (ValueError, TypeError):
                continue
        return entries

    def query(
        self,
        scope: ExperienceScopeKey,
        *,
        outcomes: tuple[str, ...] | None = None,
        limit: int = 12,
    ) -> list[ScopedExperienceEntry]:
        """Return only entries matching the exact ``(engine, model, hardware, tp_size)`` scope."""
        target = scope.canonical_key()
        allowed = set(outcomes) if outcomes is not None else None
        matched = [
            e
            for e in self._load_all()
            if e.scope.canonical_key() == target
            and (allowed is None or e.outcome in allowed)
        ]
        if limit <= 0:
            return []
        return matched[-limit:]

    def query_transferable_mechanisms(
        self,
        *,
        exclude_scope: ExperienceScopeKey | None = None,
        limit: int = 6,
    ) -> list[ScopedExperienceEntry]:
        """Opt-in cross-scope recall limited strictly to tagged hardware-agnostic mechanisms."""
        excluded = exclude_scope.canonical_key() if exclude_scope is not None else None
        matched = [
            e
            for e in self._load_all()
            if e.transferable_mechanism.strip()
            and e.outcome in {"accepted", "repaired"}
            and (excluded is None or e.scope.canonical_key() != excluded)
        ]
        if limit <= 0:
            return []
        return matched[-limit:]

    def scope_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self._load_all():
            key = entry.scope.canonical_key()
            counts[key] = counts.get(key, 0) + 1
        return counts

    def render_prompt_context(self, scope: ExperienceScopeKey, *, limit: int = 8) -> str:
        entries = self.query(scope, limit=limit)
        if not entries:
            return ""
        lines = [f"### Scoped Experience Ledger (`{scope.canonical_key()}`)"]
        for e in entries:
            delta = f" ({e.metric_delta_pct:+.2f}%)" if e.metric_delta_pct is not None else ""
            cat = f" [{e.failure_category}]" if e.failure_category else ""
            lines.append(f"- `{e.candidate_id}` **{e.outcome}**{cat}{delta}: {e.summary}")
        return "\n".join(lines)

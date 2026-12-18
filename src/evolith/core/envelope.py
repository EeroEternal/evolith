"""First-class Envelope Failure Log (`envelope_gaps`).

Implements Evolith's governing principle (`AGENTS.md`):
'Keep capability boundaries explicit. An unsupported bottleneck is a capability
gap, not a successful optimization.'

Whenever a measured bottleneck or candidate patch hits a pinned wire contract,
hardware resource ceiling, or hot-reload boundary, it is recorded in an
append-only `EnvelopeFailureLog` rather than silently hacked around.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field

from evolith.models import EvolutionPlane


class EnvelopeGapCategory(str, Enum):
    PINNED_CONTRACT_BOUNDARY = "pinned_contract_boundary"
    RESOURCE_BUDGET_CEILING = "resource_budget_ceiling"
    NATIVE_EXTENSION_RELOAD_LIMIT = "native_extension_reload_limit"
    TOPOLOGY_OR_COLLECTIVE_CHANGE = "topology_or_collective_change"
    UNSUPPORTED_BOTTLENECK_OP = "unsupported_bottleneck_op"
    FORMAL_MODEL_COVERAGE_GAP = "formal_model_coverage_gap"


class EnvelopeGap(BaseModel):
    """Append-only record of an optimization blocked by an explicit capability boundary."""

    gap_id: str = Field(default_factory=lambda: f"gap-{uuid.uuid4().hex[:12]}")
    candidate_id: str = ""
    target_engine: str = "xengine"
    plane: EvolutionPlane = EvolutionPlane.L1_KERNEL
    category: EnvelopeGapCategory
    blocked_by_boundary: str
    attempted_optimization: str
    observed_bottleneck_share: float | None = None
    required_rung: str = "restart_engine"
    files_involved: tuple[str, ...] = ()
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )


class EnvelopeFailureLog:
    """Append-only SQLite store for capability/envelope gaps."""

    def __init__(self, db_path: Path | str, *, conn: sqlite3.Connection | None = None) -> None:
        self._owns_conn = conn is None
        if conn is not None:
            self._conn = conn
        else:
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(db_path, timeout=30.0)
            self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS envelope_gaps (
                gap_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL DEFAULT '',
                target_engine TEXT NOT NULL DEFAULT 'xengine',
                plane TEXT NOT NULL DEFAULT 'l1_kernel',
                category TEXT NOT NULL,
                blocked_by_boundary TEXT NOT NULL,
                attempted_optimization TEXT NOT NULL,
                observed_bottleneck_share REAL,
                required_rung TEXT NOT NULL DEFAULT 'restart_engine',
                files_involved TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def record(self, gap: EnvelopeGap) -> EnvelopeGap:
        if gap.observed_bottleneck_share is not None and not (
            0.0 <= gap.observed_bottleneck_share <= 1.0
        ):
            raise ValueError("observed_bottleneck_share must lie in [0.0, 1.0]")
        self._conn.execute(
            """
            INSERT INTO envelope_gaps (
                gap_id, candidate_id, target_engine, plane, category,
                blocked_by_boundary, attempted_optimization, observed_bottleneck_share,
                required_rung, files_involved, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                gap.gap_id,
                gap.candidate_id,
                gap.target_engine,
                gap.plane.value,
                gap.category.value,
                gap.blocked_by_boundary,
                gap.attempted_optimization,
                gap.observed_bottleneck_share,
                gap.required_rung,
                ",".join(gap.files_involved),
                gap.created_at,
            ),
        )
        self._conn.commit()
        return gap

    def list_gaps(
        self,
        *,
        target_engine: str | None = None,
        category: EnvelopeGapCategory | None = None,
    ) -> list[EnvelopeGap]:
        clauses: list[str] = []
        params: list[object] = []
        if target_engine is not None:
            clauses.append("target_engine = ?")
            params.append(target_engine)
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM envelope_gaps {where} ORDER BY rowid ASC",
            params,
        ).fetchall()
        out: list[EnvelopeGap] = []
        for row in rows:
            files_raw = str(row["files_involved"] or "")
            files = tuple(f for f in files_raw.split(",") if f)
            out.append(
                EnvelopeGap(
                    gap_id=str(row["gap_id"]),
                    candidate_id=str(row["candidate_id"]),
                    target_engine=str(row["target_engine"]),
                    plane=EvolutionPlane(str(row["plane"])),
                    category=EnvelopeGapCategory(str(row["category"])),
                    blocked_by_boundary=str(row["blocked_by_boundary"]),
                    attempted_optimization=str(row["attempted_optimization"]),
                    observed_bottleneck_share=(
                        float(row["observed_bottleneck_share"])
                        if row["observed_bottleneck_share"] is not None
                        else None
                    ),
                    required_rung=str(row["required_rung"]),
                    files_involved=files,
                    created_at=str(row["created_at"]),
                )
            )
        return out

    def close(self) -> None:
        if self._owns_conn:
            self._conn.close()


_CATEGORY_HUMAN_GUIDANCE: dict[EnvelopeGapCategory, str] = {
    EnvelopeGapCategory.PINNED_CONTRACT_BOUNDARY: (
        "Review and extend reserved wire/contract fields under human supervision, then update "
        "SHA-256 `spec_pins` before opening a cross-plane campaign."
    ),
    EnvelopeGapCategory.RESOURCE_BUDGET_CEILING: (
        "Audit static HBM/IPC/SM ceilings via hardware scout probes; unlock via weight/KV offload "
        "or topology sharding rather than relaxing safety budgets."
    ),
    EnvelopeGapCategory.NATIVE_EXTENSION_RELOAD_LIMIT: (
        "Route native ABI / C++ extension changes through isolated cold-container rebuilds or "
        "`ExternCOpLoader` content-hashed `.so` hot-swap."
    ),
    EnvelopeGapCategory.TOPOLOGY_OR_COLLECTIVE_CHANGE: (
        "Add a dedicated `HardwareProfile` / disaggregated island topology preset and benchmark "
        "suite before enabling autonomous search."
    ),
    EnvelopeGapCategory.UNSUPPORTED_BOTTLENECK_OP: (
        "Build a trusted reference check, observation hook, and `CampaignSpec` `allowed_roots` "
        "entry for this operator family before enabling autonomous mutation."
    ),
    EnvelopeGapCategory.FORMAL_MODEL_COVERAGE_GAP: (
        "Extend static writer-census or Z3 SMT invariants to cover the new state transition "
        "before unpinning the surrounding control module."
    ),
}


class CapabilityUnlockRFC(BaseModel):
    """Structured human-reviewable RFC distilled from recurring `EnvelopeGap` boundary blocks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.capability_unlock_rfc.v1"] = (
        "evolith.capability_unlock_rfc.v1"
    )
    rfc_id: str
    target_engine: str
    plane: EvolutionPlane
    category: EnvelopeGapCategory
    blocked_by_boundary: str
    hit_count: int = Field(ge=1)
    blocked_candidate_ids: tuple[str, ...] = ()
    max_bottleneck_share: float = Field(ge=0.0, le=1.0)
    mean_bottleneck_share: float = Field(ge=0.0, le=1.0)
    required_rung: str
    involved_files: tuple[str, ...] = ()
    attempted_optimizations: tuple[str, ...] = ()
    recommended_human_action: str
    priority_score: float = Field(ge=0.0)


def synthesize_capability_unlock_rfcs(
    gaps: Sequence[EnvelopeGap],
    *,
    min_hits: int = 2,
    min_bottleneck_share: float = 0.08,
) -> list[CapabilityUnlockRFC]:
    """Cluster `EnvelopeGap` records into prioritized `CapabilityUnlockRFC` proposals.

    Filters out single one-off hits (`< min_hits`) and low-Amdahl distractions
    (`< min_bottleneck_share`) so human infrastructure engineering focuses strictly
    on high-leverage capability walls.
    """
    grouped: dict[tuple[str, EnvelopeGapCategory, str], list[EnvelopeGap]] = {}
    for g in gaps:
        norm_boundary = g.blocked_by_boundary.strip()
        if not norm_boundary:
            continue
        key = (g.target_engine.strip() or "xengine", g.category, norm_boundary)
        grouped.setdefault(key, []).append(g)

    rfcs: list[CapabilityUnlockRFC] = []
    for (engine, category, boundary), items in grouped.items():
        if len(items) < min_hits:
            continue
        shares = [
            float(i.observed_bottleneck_share)
            for i in items
            if i.observed_bottleneck_share is not None
        ]
        max_share = max(shares) if shares else 0.0
        mean_share = (sum(shares) / len(shares)) if shares else 0.0
        if max_share < min_bottleneck_share:
            continue

        cids = tuple(dict.fromkeys(i.candidate_id for i in items if i.candidate_id.strip()))
        files = tuple(sorted({f for i in items for f in i.files_involved if f.strip()}))
        attempts = tuple(
            dict.fromkeys(
                i.attempted_optimization.strip()
                for i in items
                if i.attempted_optimization.strip()
            )
        )[:5]
        id_digest = hashlib.sha256(
            f"{engine}|{category.value}|{boundary}".encode("utf-8")
        ).hexdigest()[:12]
        priority = round(max_share * (1.0 + 0.25 * min(len(items), 8)), 4)

        rfcs.append(
            CapabilityUnlockRFC(
                rfc_id=f"rfc-{id_digest}",
                target_engine=engine,
                plane=items[-1].plane,
                category=category,
                blocked_by_boundary=boundary,
                hit_count=len(items),
                blocked_candidate_ids=cids,
                max_bottleneck_share=round(max_share, 4),
                mean_bottleneck_share=round(mean_share, 4),
                required_rung=items[-1].required_rung,
                involved_files=files,
                attempted_optimizations=attempts,
                recommended_human_action=_CATEGORY_HUMAN_GUIDANCE[category],
                priority_score=priority,
            )
        )

    rfcs.sort(
        key=lambda r: (-r.priority_score, -r.hit_count, r.blocked_by_boundary),
    )
    return rfcs


def save_capability_unlock_rfcs(rfcs: Sequence[CapabilityUnlockRFC], path: Path) -> str:
    """Atomically persist `CapabilityUnlockRFC` list and return its canonical SHA-256."""
    payload = {
        "schema_version": "evolith.capability_unlock_rfc_bundle.v1",
        "count": len(rfcs),
        "rfcs": [r.model_dump(mode="json") for r in rfcs],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canonical).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return sha

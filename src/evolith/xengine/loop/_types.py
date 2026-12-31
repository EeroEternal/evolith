from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evolith.xengine.task import PatchStats, ProposalMetadata, XEngineRSITask


class ScreenRejectedError(RuntimeError):
    pass


class MonotonicGateViolation(RuntimeError):
    pass


def _parse_changed_files_field(raw_files: object) -> tuple[str, ...]:
    if isinstance(raw_files, str):
        try:
            parsed = json.loads(raw_files)
            return tuple(str(x) for x in parsed) if isinstance(parsed, list) else ()
        except ValueError:
            return ()
    if isinstance(raw_files, (list, tuple)):
        return tuple(str(x) for x in raw_files)
    return ()


@dataclass
class _GenerationTracker:
    """Mutable per-generation stage & evidence handle preserved across fail-stop exceptions."""

    active_task: XEngineRSITask
    stage: str = "propose"
    workload_obs: list[Any] = field(default_factory=list)
    patch_stats: PatchStats | None = None
    impact_plan: Any = None
    roi_est: Any = None


@dataclass(frozen=True)
class _ProposalOutcome:
    """Immutable receipt produced by proposal synthesis for downstream local/remote gates."""

    candidate_archive: Path
    source_hash: str
    patch_stats: PatchStats
    proposal_meta: ProposalMetadata
    effective_niche_key: str
    candidate_origin: str
    repair_of: str
    composition_key: str

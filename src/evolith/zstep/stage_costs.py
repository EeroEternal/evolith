"""Per-candidate experiment stage cost ledger (EeroEternal/evolith#51, P1 Evolith).

Records wall time for every pipeline stage of one candidate - proposal, build /
local gates, preflight, GPU smoke, hot prescreen, baseline screen, screen and
cold verification - into ``<evidence_dir>/stage-costs.json``, and derives the
efficiency metric the issue asks for: *valid verifications completed per GPU
hour*.

Model load, CUDA-graph capture and trace replay happen inside the remote
screen/verify runs. They are only reported when the remote side writes
``remote-stage-timings*.json`` into the evidence directory; otherwise they are
listed under ``unmeasured_substages`` as an explicit capability gap rather than
being estimated.

The ledger is observational bookkeeping: it never influences admission.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import time
from typing import Any

GPU_STAGES = frozenset(
    {
        "gpu_smoke",
        "tier0_prescreen",
        "hot_prescreen",
        "baseline_screen",
        "screen",
        "cold_verify",
    }
)
REMOTE_SUBSTAGES = ("load", "graph_capture", "replay")
VALID_VERIFICATION_STATUSES = frozenset({"accepted", "verify_rejected"})


class StageCostLedger:
    """Sequential stage timer; ``begin`` closes the previous stage."""

    def __init__(self, evidence_dir: Path, candidate_id: str, world_size: int) -> None:
        self.evidence_dir = evidence_dir
        self.candidate_id = candidate_id
        self.world_size = max(1, int(world_size))
        self._stages: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._t0 = time.monotonic()
        self._finished = False

    def begin(self, stage: str) -> None:
        now = time.monotonic()
        self._close(now)
        self._current = {"stage": stage, "start_s": round(now - self._t0, 6)}

    def _close(self, now: float) -> None:
        if self._current is None:
            return
        cur = self._current
        cur["wall_s"] = round(now - self._t0 - cur["start_s"], 6)
        cur["gpu_hours"] = (
            round(cur["wall_s"] / 3600.0 * self.world_size, 8)
            if cur["stage"] in GPU_STAGES
            else 0.0
        )
        self._stages.append(cur)
        self._current = None

    def _remote_substages(self) -> tuple[dict[str, float], list[str]]:
        found: dict[str, float] = {}
        for path in sorted(self.evidence_dir.glob("remote-stage-timings*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            for key in REMOTE_SUBSTAGES:
                val = payload.get(f"{key}_s")
                if isinstance(val, (int, float)) and val >= 0:
                    found[key] = found.get(key, 0.0) + float(val)
        missing = [k for k in REMOTE_SUBSTAGES if k not in found]
        return found, missing

    def finish(self, status: str, *, error: str = "") -> dict[str, Any]:
        """Close the open stage and persist ``stage-costs.json`` (idempotent)."""
        if self._finished:
            return self.snapshot(status, error=error)
        self._close(time.monotonic())
        self._finished = True
        snap = self.snapshot(status, error=error)
        try:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            (self.evidence_dir / "stage-costs.json").write_text(
                json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
        return snap

    def snapshot(self, status: str, *, error: str = "") -> dict[str, Any]:
        remote, missing = self._remote_substages()
        by_stage: dict[str, float] = {}
        for s in self._stages:
            by_stage[s["stage"]] = round(by_stage.get(s["stage"], 0.0) + s["wall_s"], 6)
        return {
            "schema_version": "evolith.stage_costs.v1",
            "candidate_id": self.candidate_id,
            "world_size": self.world_size,
            "status": str(status),
            "error": error[:500],
            "stages": list(self._stages),
            "wall_s_by_stage": by_stage,
            "total_wall_s": round(sum(s["wall_s"] for s in self._stages), 6),
            "total_gpu_hours": round(sum(s["gpu_hours"] for s in self._stages), 8),
            "remote_substages_s": remote,
            "unmeasured_substages": missing,
            "valid_verification": str(status) in VALID_VERIFICATION_STATUSES,
        }


def summarize_stage_costs(evidence_dirs: Iterable[Path]) -> dict[str, Any]:
    """Aggregate ledgers: stage shares, GPU hours and valid verifications per GPU hour."""
    ledgers = []
    for d in evidence_dirs:
        p = Path(d) / "stage-costs.json"
        if p.is_file():
            try:
                ledgers.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    wall: dict[str, float] = {}
    gpu_h = 0.0
    valid = 0
    statuses: dict[str, int] = {}
    unmeasured: dict[str, int] = {}
    for led in ledgers:
        for stage, secs in (led.get("wall_s_by_stage") or {}).items():
            wall[stage] = wall.get(stage, 0.0) + float(secs)
        gpu_h += float(led.get("total_gpu_hours") or 0.0)
        valid += int(bool(led.get("valid_verification")))
        st = str(led.get("status", ""))
        statuses[st] = statuses.get(st, 0) + 1
        for sub in led.get("unmeasured_substages") or ():
            unmeasured[str(sub)] = unmeasured.get(str(sub), 0) + 1
    total_wall = sum(wall.values())
    return {
        "candidates": len(ledgers),
        "statuses": dict(sorted(statuses.items())),
        "wall_s_by_stage": dict(sorted(wall.items())),
        "wall_share_by_stage": {
            k: round(v / total_wall, 4) for k, v in sorted(wall.items())
        }
        if total_wall > 0
        else {},
        "total_gpu_hours": round(gpu_h, 6),
        "valid_verifications": valid,
        "valid_verifications_per_gpu_hour": round(valid / gpu_h, 4) if gpu_h > 0 else None,
        "unmeasured_substage_counts": dict(sorted(unmeasured.items())),
    }

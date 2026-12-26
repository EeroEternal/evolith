"""Numeric-only feedback for XEngine proposals. No rollout or admission authority."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.shadow_calibration import is_valid_commit_sha
from evolith.xengine.task import XEngineRSITask

WINDOW = 8


def traffic_scope_key(task: XEngineRSITask, model: str, endpoint: str) -> str:
    hw = task.resolved_hardware_profile()
    scope = (
        endpoint.rstrip("/"),
        task.proposer_backend.strip().lower(),
        model,
        task.model_id,
        task.baseline_sha,
        hw.gpu_name,
        hw.gpu_arch,
        hw.tp_size,
        hw.pp_size,
        hw.dp_size,
        hw.ep_size,
        str(task.precision_track),
    )
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


class RequestCost(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    generation: int = Field(gt=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    propose_wall_s: float = Field(ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)
    outcome: Literal["succeeded", "failed"]

    @property
    def bucket(self) -> tuple[int, int]:
        # Inclusive powers of two keep adjacent lengths in the same cost band.
        return 1 << (self.prompt_tokens - 1).bit_length(), 1 << (
            self.completion_tokens - 1
        ).bit_length()

    @property
    def usable(self) -> bool:
        return min(self.prompt_tokens, self.completion_tokens, self.propose_wall_s) > 0


class TrafficDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: Literal["evolith.self_host_traffic.v1"] = "evolith.self_host_traffic.v1"
    advisory_only: Literal[True] = True
    generation: int
    observed: int
    usable: int
    failed: int
    window_sha256: str
    action: Literal["observe", "profile_request_band"]
    prompt_p50: int | None = None
    completion_p50: int | None = None
    ttft_p95_ms: float | None = None
    observed_wall_s: float | None = None
    band_upper_tokens: tuple[int, int] | None = None
    representative_tokens: tuple[int, int] | None = None
    wall_share: float | None = None
    previous_band_current_share: float | None = None

    def guidance(self) -> str:
        if self.action == "observe" or not self.representative_tokens or self.wall_share is None:
            return ""
        prompt, completion = self.representative_tokens
        trend = (
            f"The preceding window's costliest band now accounts for {self.previous_band_current_share:.1%}. "
            if self.previous_band_current_share is not None
            else ""
        )
        return (
            f"Self-hosted proposer traffic (last {self.usable} measured calls, {self.failed} failed proposals): "
            f"the highest-cost input/output length band accounted for {self.wall_share:.1%} "
            f"of observed request wall time. {trend}Prioritize profiling a {prompt}-input, "
            f"{completion}-output token workload. Use measured phase evidence to choose a "
            "supported XEngine optimization for that workload. Request lengths do not establish "
            "an operator bottleneck, concurrency, cache reuse or GPU time. Preserve all gates and tiers.\n"
        )


def _dominant(samples: Sequence[RequestCost]) -> tuple[int, int]:
    costs: dict[tuple[int, int], float] = defaultdict(float)
    for row in samples:
        costs[row.bucket] += row.propose_wall_s
    return min(costs, key=lambda b: (-costs[b], b))


def decide_traffic(history: Sequence[RequestCost], generation: int) -> TrafficDecision:
    """Use two disjoint windows strictly preceding the requested generation."""
    rows = [r for r in history if r.generation < generation][-2 * WINDOW :]
    current = rows[-WINDOW:]
    previous = rows[:-WINDOW]
    common = dict(
        generation=generation,
        observed=len(current),
        usable=sum(r.usable for r in current),
        failed=sum(r.outcome == "failed" for r in current),
        window_sha256=hashlib.sha256(
            json.dumps([r.model_dump() for r in rows], sort_keys=True).encode()
        ).hexdigest(),
    )
    if len(current) < WINDOW or not all(r.usable for r in current):
        return TrafficDecision.model_validate({**common, "action": "observe"})
    band = _dominant(current)
    total = sum(r.propose_wall_s for r in current)

    def share(key: tuple[int, int]) -> float:
        return sum(r.propose_wall_s for r in current if r.bucket == key) / total

    group = [r for r in current if r.bucket == band]
    if len(group) < 2:
        return TrafficDecision.model_validate({**common, "action": "observe"})
    # Select a recorded pair, preserving the correlation of prompt and completion lengths.
    pair = min(
        group,
        key=lambda a: sum(
            b.propose_wall_s
            * (
                abs(a.prompt_tokens - b.prompt_tokens) / band[0]
                + abs(a.completion_tokens - b.completion_tokens) / band[1]
            )
            for b in group
        ),
    )
    ttft = sorted(r.ttft_ms for r in current if r.ttft_ms is not None)
    return TrafficDecision.model_validate(
        {
            **common,
            "action": "profile_request_band",
            "prompt_p50": sorted(r.prompt_tokens for r in current)[(WINDOW - 1) // 2],
            "completion_p50": sorted(r.completion_tokens for r in current)[(WINDOW - 1) // 2],
            "ttft_p95_ms": ttft[ceil(WINDOW * 0.95) - 1] if len(ttft) == WINDOW else None,
            "observed_wall_s": round(total, 6),
            "band_upper_tokens": band,
            "representative_tokens": (pair.prompt_tokens, pair.completion_tokens),
            "wall_share": round(share(band), 6),
            "previous_band_current_share": round(share(_dominant(previous)), 6)
            if len(previous) == WINDOW and all(r.usable for r in previous)
            else None,
        }
    )


def replay_audit(path: Path) -> dict[str, object]:
    """Replay a sanitized audit in recorded order. Never import it into a live archive."""
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("schema_version") != "evolith.proposer_sessions_audit.v1":
        raise ValueError("Expected a proposer sessions audit v1")
    history: list[RequestCost] = []
    decisions = []
    scored = matched = 0
    scored_wall = matched_wall = 0.0
    last = 0
    identity = None
    for data in audit["sessions"]:
        if data["role"] not in ("builder", "surgical_repair"):
            continue
        row = RequestCost.model_validate(
            {k: data[k] for k in RequestCost.model_fields if k in data}
        )
        if row.generation <= last:
            raise ValueError("Expected one ordered primary proposal per generation")
        last = row.generation
        version = data["engine_commit_sha"]
        if (
            data.get("endpoint_verified") is not True
            or data.get("attestation_conflict") is not False
            or data.get("attestation_error") != ""
            or data.get("serving_engine") not in ("xengine", "nebula")
            or not is_valid_commit_sha(version)
        ):
            raise ValueError("Missing or conflicting archived self-host identity")
        key = (data["epoch"], data["serving_engine"], version)
        if key != identity:
            history.clear()
            identity = key
        decision = decide_traffic(history, row.generation)
        decisions.append(decision.model_dump(mode="json"))
        if decision.band_upper_tokens and row.usable:
            scored += 1
            scored_wall += row.propose_wall_s
            if row.bucket == decision.band_upper_tokens:
                matched += 1
                matched_wall += row.propose_wall_s
        history.append(row)
    if not history:
        raise ValueError("No primary proposer sessions")
    return {
        "source": "offline_audit_only",
        "next_request_coverage": {
            "scored": scored,
            "matched": matched,
            "wall_share": round(matched_wall / scored_wall, 6) if scored_wall else None,
        },
        "decisions": decisions,
        "next": decide_traffic(history, last + 1).model_dump(mode="json"),
    }

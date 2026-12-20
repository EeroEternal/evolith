"""Bounded, offline counter-experiments on public observations only."""

from __future__ import annotations

from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, model_validator

from evolith.xengine.replay_contract import Digest


class Observation(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class IncumbentRun(Observation):
    scope: Digest
    run_id: Digest
    output_tps: PositiveFloat = Field(le=1e15, ge=1e-12)


class AAPair(Observation):
    first: IncumbentRun
    second: IncumbentRun


class RankWindow(Observation):
    rank: NonNegativeInt
    aligned_enter_ns: NonNegativeInt
    aligned_exit_ns: NonNegativeInt


class Collective(Observation):
    world_size: int = Field(ge=2, le=4096)
    payload_bytes: int = Field(gt=0)
    clock_error_ns: NonNegativeInt
    alignment_sha256: Digest
    reference_sha256: Digest
    matched_reference_ns: int = Field(gt=0)
    ranks: tuple[RankWindow, ...] = Field(max_length=4096)

    @model_validator(mode="after")
    def complete(self):
        if sorted(r.rank for r in self.ranks) != list(range(self.world_size)):
            raise ValueError("Require exactly one observation per rank")
        if any(r.aligned_exit_ns <= r.aligned_enter_ns for r in self.ranks):
            raise ValueError("Invalid rank interval")
        if min(r.aligned_exit_ns for r in self.ranks) + 2 * self.clock_error_ns < max(
            r.aligned_enter_ns for r in self.ranks
        ):
            raise ValueError("Inconsistent collective clocks or different steps")
        return self

    def analyze(self) -> dict:
        last = max(r.aligned_enter_ns for r in self.ranks)
        spread = last - min(r.aligned_enter_ns for r in self.ranks)
        tail = max(r.aligned_exit_ns for r in self.ranks) - last
        excess = max(0, tail - self.matched_reference_ns)
        uncertainty = 2 * self.clock_error_ns
        if spread - uncertainty > excess + uncertainty:
            next_probe = "compare_pre_collective_rank_work"
        elif excess - uncertainty > spread + uncertainty:
            next_probe = "replay_matched_collective"
        else:
            next_probe = "unresolved"
        return dict(
            arrival_spread_ns=spread,
            post_arrival_ns=tail,
            post_arrival_excess_ns=excess,
            interval_error_ns=uncertainty,
            last_ranks=sorted(
                r.rank for r in self.ranks if last - r.aligned_enter_ns <= uncertainty
            ),
            next_probe=next_probe,
        )


class Speculation(Observation):
    draft_us: PositiveFloat = Field(le=1e12, ge=1e-9)
    verify_us: PositiveFloat = Field(le=1e12, ge=1e-9)
    ordinary_us_per_token: PositiveFloat = Field(le=1e12, ge=1e-9)
    max_emitted_tokens: int = Field(ge=1, le=65536)


class Diagnostics(Observation):
    scope: Digest
    origin: Literal["synthetic", "public_screen"]
    evidence_sha256: Digest
    aa: tuple[AAPair, ...] = Field(default=(), max_length=4096)
    collective: Collective | None = None
    sequential_speculation: Speculation | None = None

    @model_validator(mode="after")
    def matched(self):
        if not (self.aa or self.collective or self.sequential_speculation):
            raise ValueError("No evidence supplied")
        if self.aa:
            runs = [run for pair in self.aa for run in (pair.first, pair.second)]
            if len(self.aa) < 3 or len({r.run_id for r in runs}) != len(runs):
                raise ValueError("Need at least three independent incumbent pairs")
            if any(r.scope != self.scope for r in runs):
                raise ValueError("Mixed incumbent or workload scopes")
        return self

    def analyze(self) -> dict:
        result = dict(
            scope=self.scope,
            origin=self.origin,
            evidence_sha256=self.evidence_sha256,
            admission_authority=False,
        )
        if self.aa:
            deltas = [p.second.output_tps / p.first.output_tps - 1 for p in self.aa]
            result["aa"] = dict(
                pairs=len(deltas),
                median_signed_gain=median(deltas),
                max_abs_gain=max(map(abs, deltas)),
            )
        if self.collective:
            result["collective"] = self.collective.analyze()
        s = self.sequential_speculation
        if s:
            cost = (s.draft_us + s.verify_us) / s.max_emitted_tokens
            result["sequential_speculation"] = dict(
                ideal_us_per_token=cost,
                max_gain=s.ordinary_us_per_token / cost - 1,
                next_probe="defer"
                if cost >= s.ordinary_us_per_token
                else "replay_accepted_lengths",
            )
        return result

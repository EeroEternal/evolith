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
        entries = sorted(r.aligned_enter_ns for r in self.ranks)
        final_exit = max(r.aligned_exit_ns for r in self.ranks)
        isolated_gap = last - entries[-2]
        attribution = {
            "compare_pre_collective_rank_work": "arrival_skew",
            "replay_matched_collective": "post_arrival_excess",
            "unresolved": "unresolved",
        }[next_probe]
        # Advancing one rank can only move the last entry as far as the runner-up.
        # These bounds concern entry time, without assuming earlier completion.
        return dict(
            attribution=attribution,
            alignment_sha256=self.alignment_sha256,
            reference_sha256=self.reference_sha256,
            payload_bytes=self.payload_bytes,
            matched_reference_ns=self.matched_reference_ns,
            rank_offsets=[
                dict(rank=r.rank, arrival_lag_ns=r.aligned_enter_ns - entries[0],
                     until_last_arrival_ns=last - r.aligned_enter_ns,
                     exit_lag_from_last_entry_ns=r.aligned_exit_ns - last)
                for r in sorted(self.ranks, key=lambda r: r.rank)
            ],
            last_exit_ranks=sorted(
                r.rank for r in self.ranks if final_exit - r.aligned_exit_ns <= uncertainty
            ),
            single_rank_entry_cut_ns=[max(0, isolated_gap - uncertainty), isolated_gap + uncertainty],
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


def counter_experiments(observed: dict, target_gain: float, *, expected_gain: float | None = None,
                        fixed_work: dict | None = None) -> list[dict]:
    """Replay bounded counterfactuals without scheduling hardware or deciding admission."""
    results = []

    def record(test: str, outcome: str, action: str, **values: object) -> None:
        results.append(dict(test=test, outcome=outcome, next_probe=action, **values))

    if "aa" in observed:
        bound = observed["aa"]["max_abs_gain"]
        gain = target_gain if expected_gain is None else expected_gain
        inside = abs(gain) <= bound
        record("aa_resolution", "unresolved" if inside else "outside_observed_range",
               "repeat_paired_public_screen" if inside else "check_paired_screen",
               gain=gain, max_abs_gain=bound)
    if "collective" in observed:
        c = observed["collective"]
        uncertainty = c["interval_error_ns"]
        spread = c["arrival_spread_ns"]
        excess = c["post_arrival_excess_ns"]
        lower, upper = c["single_rank_entry_cut_ns"]
        ranks = c["last_ranks"]
        # Replay a single-rank advance against the runner-up, then separately
        # replace the post-entry tail with the matched reference.
        record("advance_last_rank", "isolated" if lower > 0 else "unresolved",
               "measure_pre_collective_work" if lower > 0 else "resolve_last_rank_group",
               ranks=ranks, entry_cut_ns=[lower, upper])
        record("replace_collective_tail", c["attribution"], c["next_probe"],
               excess_ns=[max(0, excess - uncertainty),
                          max(0, c["post_arrival_ns"] + uncertainty - c["matched_reference_ns"])],
               arrival_spread_ns=[max(0, spread - uncertainty), spread + uncertainty],
               last_exit_ranks=c["last_exit_ranks"])
    if "sequential_speculation" in observed:
        ceiling = observed["sequential_speculation"]["max_gain"]
        feasible = ceiling >= target_gain
        record("accept_all_drafts", "unresolved" if feasible else "below_target",
               "replay_accepted_lengths" if feasible else "revise_serial_costs",
               max_gain=ceiling, target_gain=target_gain)
    if fixed_work and "phase" in fixed_work:
        feasible = fixed_work["removable_upper_ms"] >= fixed_work["required_cut_ms"]
        record("remove_largest_serial_phase", "unresolved" if feasible else "below_target",
               fixed_work["next_probe"], phase=fixed_work["phase"],
               required_cut_ms=fixed_work["required_cut_ms"],
               removable_upper_ms=fixed_work["removable_upper_ms"])
    return results

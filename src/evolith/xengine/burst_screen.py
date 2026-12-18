"""Derive bounded idle-gap experiments from observed split prefill batches."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Offset = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]


class Burst(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    batch_id: str = Field(pattern=r"\S")
    arrivals_ns: list[Offset] = Field(min_length=1)
    prefill_steps: Positive

    @model_validator(mode="after")
    def ordered(self) -> Burst:
        if self.arrivals_ns[0] or any(a > b for a, b in pairwise(self.arrivals_ns)):
            raise ValueError("Use ordered offsets from the first request in each batch")
        return self

    @property
    def min_gap_us(self) -> int | None:
        if len(self.arrivals_ns) == 1:
            return None
        # At equality the receive timeout can expire before the next arrival.
        return max(b - a for a, b in pairwise(self.arrivals_ns)) // 1000 + 1


class Trace(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    experiment_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    max_wait_us: Positive
    single_request_budget_us: Offset
    followup_gap_us: Positive | None = None
    batches: list[Burst] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> Trace:
        if len({b.batch_id for b in self.batches}) != len(self.batches):
            raise ValueError("Duplicate batch_id")
        return self


def screen_bursts(path: Path) -> dict:
    raw = path.read_bytes()
    trace = Trace.model_validate_json(raw)
    limit = min(trace.single_request_budget_us, trace.max_wait_us)
    followup = trace.followup_gap_us
    evidence = []
    gaps = Counter({0: 0})
    for batch in sorted(trace.batches, key=lambda b: b.batch_id):
        n = len(batch.arrivals_ns)
        span = batch.arrivals_ns[-1]
        uniform_gap = batch.min_gap_us
        gap = uniform_gap
        if followup is not None and n > 1:
            gap = batch.arrivals_ns[1] // 1000 + 1
        if gap is None:
            reason = "singleton"
        elif batch.prefill_steps == 1:
            reason = "already_grouped"
        elif span >= trace.max_wait_us * 1000:
            reason = "wait_cap"
        elif followup is not None and uniform_gap is not None and uniform_gap > followup:
            reason = "followup_cap"
        elif gap > limit:
            reason = "single_request_budget"
        else:
            gaps[gap] += 1
            reason = "timing_feasible"
        evidence.append(
            dict(batch_id=batch.batch_id, requests=n, span_ns=span, min_gap_us=gap, reason=reason)
        )
    trials = []
    count = 0
    for gap, additional in sorted(gaps.items()):
        count += additional
        trials.append(dict(gap_us=gap, singleton_wait_us=gap, feasible_split_batches=count))
    report = dict(
        scope="arrival_timing_only",
        experiment_sha256=trace.experiment_sha256,
        input_sha256=sha256(raw).hexdigest(),
        max_wait_us=trace.max_wait_us,
        single_request_budget_us=trace.single_request_budget_us,
        batches=evidence,
        trials=trials,
    )
    if followup is not None:
        report["followup_gap_us"] = followup
        report["gap_scope"] = "first_request_only"
    return report

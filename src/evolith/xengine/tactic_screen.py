"""Screen exact GEMM shapes from matched trials without emitting a runtime policy."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"\S")]
Dimension = Annotated[int, Field(gt=0)]
Duration = Annotated[float, Field(gt=0)]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Trial(Evidence):
    tactic: Name
    mismatches: int = Field(ge=0)
    inputs_unchanged: bool
    durations_us: list[Duration] = Field(min_length=7)

    @property
    def valid(self) -> bool:
        return self.inputs_unchanged and self.mismatches == 0


class Shape(Evidence):
    mnk: tuple[Dimension, Dimension, Dimension]
    reference: Trial
    candidates: list[Trial] = Field(min_length=1)

    @model_validator(mode="after")
    def paired(self) -> Shape:
        if not self.reference.valid:
            raise ValueError("Reference failed its correctness or input preservation check")
        seen = {self.reference.tactic}
        for candidate in self.candidates:
            if candidate.tactic in seen:
                raise ValueError("Duplicate tactic for one shape")
            seen.add(candidate.tactic)
            if len(candidate.durations_us) != len(self.reference.durations_us):
                raise ValueError("Require one candidate duration for every reference round")
        return self


class Experiment(Evidence):
    experiment_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    shapes: list[Shape] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct(self) -> Experiment:
        if len({s.mnk for s in self.shapes}) != len(self.shapes):
            raise ValueError("Each shape must have exactly one set of paired rounds")
        return self


def _screen(shape: Shape) -> dict:
    reference = shape.reference.durations_us
    baseline = median(reference)
    eligible = []
    trials = []
    for candidate in sorted(shape.candidates, key=lambda t: t.tactic):
        elapsed = median(candidate.durations_us)
        wins = sum(a < b for a, b in zip(candidate.durations_us, reference, strict=True))
        if not candidate.valid:
            status = "invalid_output_or_input"
        elif wins * 7 < len(reference) * 6:
            status = "insufficient_wins"
        elif elapsed > 0.97 * baseline:
            status = "insufficient_median_reduction"
        else:
            status = "eligible"
            eligible.append((elapsed, candidate.tactic))
        trials.append(
            dict(tactic=candidate.tactic, median_us=elapsed, paired_wins=wins, status=status)
        )
    return {
        "mnk": shape.mnk,
        "reference": shape.reference.tactic,
        "reference_median_us": baseline,
        "rounds": len(reference),
        "proposal": min(eligible)[1] if eligible else None,
        "trials": trials,
    }


def screen_tactics(path: Path) -> dict:
    raw = path.read_bytes()
    data = Experiment.model_validate_json(raw)
    return {
        "schema": "gemm-tactic-screen-v1",
        "diagnostic_only": True,
        "experiment_sha256": data.experiment_sha256,
        "source_sha256": sha256(raw).hexdigest(),
        "shapes": [_screen(s) for s in sorted(data.shapes, key=lambda s: s.mnk)],
    }

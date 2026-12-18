"""Propose exact row partitions from one operator's measured decode samples."""

from __future__ import annotations

from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Width = Annotated[int, Field(ge=1, le=4096)]
Latency = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Sample(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    rows: Width
    reference_mismatches: int = Field(ge=0)
    repeat_mismatches: int = Field(ge=0)
    durations_us: list[Latency] = Field(min_length=3)


class Measurements(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    experiment_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    observed_rows: list[Width] = Field(min_length=1)
    samples: list[Sample] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_widths(self) -> Measurements:
        if len({s.rows for s in self.samples}) != len(self.samples):
            raise ValueError("Combine repeated observations and count all mismatches per width")
        return self


def propose_partitions(path: Path) -> dict:
    """Minimize summed median latency. Ties prefer fewer launches, then wider tiles."""
    raw = path.read_bytes()
    data = Measurements.model_validate_json(raw)
    eligible = {
        s.rows: median(s.durations_us)
        for s in data.samples
        if not s.reference_mismatches and not s.repeat_mismatches
    }
    best: dict[int, tuple[float, int, int]] = {0: (0.0, 0, 0)}
    for rows in range(1, max(data.observed_rows) + 1):
        choices = []
        for width, latency in eligible.items():
            prev = best.get(rows - width)
            if prev is not None and isfinite(prev[0] + latency):
                choices.append((prev[0] + latency, prev[1] + 1, -width))
        if choices:
            best[rows] = min(choices)
    plans = []
    for rows in sorted(set(data.observed_rows)):
        if rows not in best:
            plans.append({"rows": rows, "status": "no_exact_cover"})
            continue
        remaining = rows
        chunks = []
        while remaining:
            width = -best[remaining][2]
            chunks.append(width)
            remaining -= width
        plans.append(
            {"rows": rows, "status": "proposal", "chunks": chunks, "estimated_us": best[rows][0]}
        )
    return {
        "schema": "decode-partitions-v1",
        "diagnostic_only": True,
        "experiment_sha256": data.experiment_sha256,
        "source_sha256": sha256(raw).hexdigest(),
        "excluded_widths": sorted(s.rows for s in data.samples if s.rows not in eligible),
        "plans": plans,
    }

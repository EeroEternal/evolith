"""Screen exact GEMM shapes from matched trials without emitting a runtime policy."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"\S")]
Dimension = Annotated[int, Field(gt=0)]
Duration = Annotated[float, Field(gt=0)]
DtypeName = Literal["bf16", "fp16", "fp32", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"]
QuantFormat = Literal["none", "fp8_tensor", "fp8_block", "mxfp8", "nvfp4", "w4a8", "w8a8"]
EpilogueName = Literal["none", "bias", "silu", "gelu", "relu", "residual_add"]
LayoutName = Literal[
    "row_major_col_major",
    "row_major_row_major",
    "col_major_col_major",
    "packed_bmm",
]
GraphMode = Literal["eager", "cuda_graph_replay", "npu_graph_replay"]
_VALID_ALIGNMENTS: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64, 128, 256})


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
    input_dtype: DtypeName
    weight_dtype: DtypeName
    output_dtype: DtypeName
    accum_dtype: DtypeName
    quant_format: QuantFormat
    epilogue: EpilogueName
    layout: LayoutName
    graph_mode: GraphMode
    alignment_bytes: int = Field(ge=1)
    row_stride: Dimension | None = None
    out_stride: Dimension | None = None
    reference: Trial
    candidates: list[Trial] = Field(min_length=1)

    @property
    def identity(self) -> dict[str, object]:
        return {
            "mnk": list(self.mnk),
            "input_dtype": self.input_dtype,
            "weight_dtype": self.weight_dtype,
            "output_dtype": self.output_dtype,
            "accum_dtype": self.accum_dtype,
            "quant_format": self.quant_format,
            "epilogue": self.epilogue,
            "layout": self.layout,
            "graph_mode": self.graph_mode,
            "alignment_bytes": self.alignment_bytes,
            "row_stride": self.row_stride if self.row_stride is not None else self.mnk[2],
            "out_stride": self.out_stride if self.out_stride is not None else self.mnk[1],
        }

    @property
    def identity_key(self) -> tuple[object, ...]:
        eff_row = self.row_stride if self.row_stride is not None else self.mnk[2]
        eff_out = self.out_stride if self.out_stride is not None else self.mnk[1]
        return (
            self.mnk,
            self.input_dtype,
            self.weight_dtype,
            self.output_dtype,
            self.accum_dtype,
            self.quant_format,
            self.epilogue,
            self.layout,
            self.graph_mode,
            self.alignment_bytes,
            eff_row,
            eff_out,
        )

    @model_validator(mode="after")
    def paired(self) -> Shape:
        if self.alignment_bytes not in _VALID_ALIGNMENTS:
            raise ValueError(
                f"alignment_bytes must be a power of two in {sorted(_VALID_ALIGNMENTS)}"
            )
        if self.row_stride is not None and self.row_stride < self.mnk[2]:
            raise ValueError("row_stride must be >= K")
        if self.out_stride is not None and self.out_stride < self.mnk[1]:
            raise ValueError("out_stride must be >= N")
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
    hardware: Name
    source_rev: Name
    toolchain: Name
    shapes: list[Shape] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct(self) -> Experiment:
        if len({s.identity_key for s in self.shapes}) != len(self.shapes):
            raise ValueError("Each operator identity must have exactly one set of paired rounds")
        return self


def _identity_sha256(experiment: Experiment, shape: Shape) -> str:
    payload = {
        "hardware": experiment.hardware,
        "source_rev": experiment.source_rev,
        "toolchain": experiment.toolchain,
        **shape.identity,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _screen(experiment: Experiment, shape: Shape) -> dict:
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
        "identity": shape.identity,
        "identity_sha256": _identity_sha256(experiment, shape),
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
        "schema": "gemm-tactic-screen-v2",
        "diagnostic_only": True,
        "experiment_sha256": data.experiment_sha256,
        "hardware": data.hardware,
        "source_rev": data.source_rev,
        "toolchain": data.toolchain,
        "source_sha256": sha256(raw).hexdigest(),
        "shapes": [
            _screen(data, s) for s in sorted(data.shapes, key=lambda s: s.identity_key)
        ],
    }

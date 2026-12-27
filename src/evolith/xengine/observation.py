"""Unified `inference.observation.v1` schema, Nebula adapter, and idle-noise filter.

All observations are strictly read-only advisory signals for opportunity ranking
and workload targeting. They carry zero admission or rollout authority.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
RenderFingerprint = Annotated[str, Field(pattern=r"^[A-Za-z0-9:_\-./;=]{1,256}$")]
Count = Annotated[int, Field(ge=0, le=2**64 - 1)]
PositiveInt = Annotated[int, Field(gt=0, le=2**63 - 1)]
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]


class _StrictRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class ObservationIdentity(_StrictRecord):
    model: NonEmptyStr
    backend: NonEmptyStr | None = None
    device: NonEmptyStr | None = None
    world_size: PositiveInt | None = None
    engine_fingerprint: NonEmptyStr | None = None
    kernel_fingerprint: NonEmptyStr | None = None
    render_fingerprint: RenderFingerprint | None = None


class ObservationWindow(_StrictRecord):
    duration_ms: PositiveFloat
    busy_ms: NonNegFloat | None = None
    idle_ms: NonNegFloat | None = None
    draining_ms: NonNegFloat | None = None
    alignment_issue: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_window_bounds(self) -> ObservationWindow:
        tol = 1e-6
        if self.busy_ms is not None and self.busy_ms > self.duration_ms + tol:
            raise ValueError("busy_ms cannot exceed duration_ms")
        if self.idle_ms is not None and self.idle_ms > self.duration_ms + tol:
            raise ValueError("idle_ms cannot exceed duration_ms")
        if self.draining_ms is not None and self.draining_ms > self.duration_ms + tol:
            raise ValueError("draining_ms cannot exceed duration_ms")
        total = (self.busy_ms or 0.0) + (self.idle_ms or 0.0) + (self.draining_ms or 0.0)
        if total > self.duration_ms + tol:
            raise ValueError("busy_ms + idle_ms + draining_ms cannot exceed duration_ms")
        return self

    @property
    def busy_ratio(self) -> float | None:
        if self.busy_ms is not None:
            return min(1.0, max(0.0, self.busy_ms / self.duration_ms))
        if self.idle_ms is not None:
            draining = self.draining_ms or 0.0
            return min(
                1.0,
                max(0.0, (self.duration_ms - self.idle_ms - draining) / self.duration_ms),
            )
        return None

    @property
    def draining_ratio(self) -> float | None:
        if self.draining_ms is None:
            return None
        return min(1.0, max(0.0, self.draining_ms / self.duration_ms))


class ObservationWorkload(_StrictRecord):
    waiting_requests: Count | None = None
    queued_prefill_tokens: Count | None = None
    running_requests: Count | None = None
    decode_kv_tokens: Count | None = None
    var_decode_kv_tokens: NonNegFloat | None = None
    prefill_uncached_tokens: Count | None = None
    mixed_steps: Count | None = None


class ObservationSpeculative(_StrictRecord):
    draft_tokens: Count | None = None
    accepted_tokens: Count | None = None
    verification_steps: Count | None = None
    acceptance_by_position: list[Ratio] | None = None

    @model_validator(mode="after")
    def _validate_acceptance_counts(self) -> ObservationSpeculative:
        if (
            self.draft_tokens is not None
            and self.accepted_tokens is not None
            and self.accepted_tokens > self.draft_tokens
        ):
            raise ValueError("accepted_tokens cannot exceed draft_tokens")
        return self


class ObservationExecution(_StrictRecord):
    graph_padding_ratio: Ratio | None = None
    runtime_recompilations: Count | None = None
    kv_usage: Ratio | None = None


class ObservationService(_StrictRecord):
    goodput_qps: NonNegFloat | None = None
    p99_ttft_ms: NonNegFloat | None = None
    p99_tpot_ms: NonNegFloat | None = None
    p99_stream_gap_ms: NonNegFloat | None = None


class InferenceObservationV1(_StrictRecord):
    schema_version: Literal["inference.observation.v1"] = "inference.observation.v1"
    advisory_only: Literal[True] = True
    identity: ObservationIdentity
    window: ObservationWindow
    workload: ObservationWorkload = Field(default_factory=ObservationWorkload)
    speculative: ObservationSpeculative = Field(default_factory=ObservationSpeculative)
    execution: ObservationExecution = Field(default_factory=ObservationExecution)
    service: ObservationService = Field(default_factory=ObservationService)


class IdleFilterConfig(_StrictRecord):
    min_busy_ratio: Ratio = 0.15
    min_duration_ms: PositiveFloat = 10_000.0
    min_running_requests: Count = 1
    require_busy_ratio: bool = True
    max_draining_ratio: Ratio = 0.5


SignalReason = Literal[
    "actionable",
    "window_too_short",
    "draining_window",
    "missing_busy_ratio",
    "unaligned_window",
    "below_busy_ratio_threshold",
    "no_active_requests",
]


class ObservationSignalAssessment(_StrictRecord):
    actionable: bool
    busy_ratio: float | None
    reason: SignalReason
    detail: str


def assess_observation_signal(
    observation: InferenceObservationV1,
    config: IdleFilterConfig | None = None,
) -> ObservationSignalAssessment:
    """Reject idle, low-utilization, or unmeasured windows before launching experiments."""
    cfg = config or IdleFilterConfig()
    busy_ratio = observation.window.busy_ratio

    if observation.window.duration_ms < cfg.min_duration_ms:
        return ObservationSignalAssessment(
            actionable=False,
            busy_ratio=busy_ratio,
            reason="window_too_short",
            detail=(
                f"Observation window {observation.window.duration_ms:.1f} ms is shorter than "
                f"minimum {cfg.min_duration_ms:.1f} ms."
            ),
        )

    draining_ratio = observation.window.draining_ratio
    if draining_ratio is not None and draining_ratio > cfg.max_draining_ratio:
        return ObservationSignalAssessment(
            actionable=False,
            busy_ratio=busy_ratio,
            reason="draining_window",
            detail=(
                f"Window draining_ratio {draining_ratio:.3f} exceeds maximum "
                f"{cfg.max_draining_ratio:.3f}; refusing to treat a draining instance "
                "as a steady-state busy optimization target."
            ),
        )

    alignment_issue = observation.window.alignment_issue
    if busy_ratio is None:
        if cfg.require_busy_ratio:
            detail = (
                f"Window lacks aligned busy_ms/idle_ms ({alignment_issue}); "
                "refusing to mix unaligned counters with traces."
                if alignment_issue is not None
                else (
                    "Window lacks measured busy_ms/idle_ms; refusing to assume utilization "
                    "or fabricate zero idle noise."
                )
            )
            return ObservationSignalAssessment(
                actionable=False,
                busy_ratio=None,
                reason="missing_busy_ratio",
                detail=detail,
            )
        if alignment_issue is not None:
            return ObservationSignalAssessment(
                actionable=False,
                busy_ratio=None,
                reason="unaligned_window",
                detail=(
                    f"Observation window failed trace/counter alignment ({alignment_issue}); "
                    "refusing to treat an unaligned window as actionable."
                ),
            )
    elif alignment_issue is not None:
        return ObservationSignalAssessment(
            actionable=False,
            busy_ratio=busy_ratio,
            reason="unaligned_window",
            detail=(
                f"Observation window failed trace/counter alignment ({alignment_issue}); "
                "refusing to treat an unaligned window as actionable."
            ),
        )
    elif busy_ratio < cfg.min_busy_ratio:
        return ObservationSignalAssessment(
            actionable=False,
            busy_ratio=busy_ratio,
            reason="below_busy_ratio_threshold",
            detail=(
                f"Window busy_ratio {busy_ratio:.3f} is below threshold {cfg.min_busy_ratio:.3f}; "
                "suppressing optimization on idle/low-traffic noise."
            ),
        )

    running = observation.workload.running_requests
    waiting = observation.workload.waiting_requests
    if (
        running is not None
        and running < cfg.min_running_requests
        and (waiting is None or waiting == 0)
    ):
        return ObservationSignalAssessment(
            actionable=False,
            busy_ratio=busy_ratio,
            reason="no_active_requests",
            detail=(
                f"Observed running_requests={running} below minimum {cfg.min_running_requests} "
                "with no waiting backlog."
            ),
        )

    return ObservationSignalAssessment(
        actionable=True,
        busy_ratio=busy_ratio,
        reason="actionable",
        detail=(
            f"Window meets utilization and duration gates "
            f"(duration_ms={observation.window.duration_ms:.1f}, busy_ratio={busy_ratio})."
        ),
    )


def filter_actionable_observations(
    observations: Sequence[InferenceObservationV1],
    config: IdleFilterConfig | None = None,
) -> tuple[list[InferenceObservationV1], list[ObservationSignalAssessment]]:
    """Partition observations into actionable windows and rejected low-signal assessments."""
    actionable: list[InferenceObservationV1] = []
    rejected: list[ObservationSignalAssessment] = []
    for obs in observations:
        assessment = assess_observation_signal(obs, config=config)
        if assessment.actionable:
            actionable.append(obs)
        else:
            rejected.append(assessment)
    return actionable, rejected


class _NebulaSampleLike(Protocol):
    @property
    def uncached_len(self) -> int: ...

    @property
    def output_len(self) -> int: ...

    @property
    def ttft_us(self) -> int: ...

    @property
    def decode_us(self) -> int: ...


class _NebulaTraceLike(Protocol):
    @property
    def commit(self) -> str: ...

    @property
    def samples(self) -> Sequence[_NebulaSampleLike]: ...


class _NebulaWorkloadLike(Protocol):
    @property
    def queued_prefill_tokens(self) -> int | None: ...

    @property
    def decode_kv_tokens(self) -> int | None: ...

    @property
    def triton_recompilations(self) -> int | None: ...

    @property
    def render_fingerprint(self) -> str | None: ...

    @property
    def window_duration_ms(self) -> float | None: ...

    @property
    def busy_ms(self) -> float | None: ...

    @property
    def idle_ms(self) -> float | None: ...

    @property
    def draining_ms(self) -> float | None: ...


class _NebulaSnapshotLike(Protocol):
    @property
    def schema_id(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def running(self) -> int | None: ...

    @property
    def waiting(self) -> int | None: ...

    @property
    def kv_usage(self) -> float | None: ...

    @property
    def workload(self) -> _NebulaWorkloadLike | None: ...

    @property
    def trace(self) -> _NebulaTraceLike | None: ...


def _nearest_rank_p99(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.99) - 1))
    return float(ordered[idx])


def _extract_sample_metrics(
    samples: Sequence[_NebulaSampleLike] | Sequence[Mapping[str, Any]],
) -> tuple[int | None, float | None, float | None]:
    if not samples:
        return None, None, None
    uncached_total = 0
    ttft_ms_values: list[float] = []
    tpot_ms_values: list[float] = []
    for row in samples:
        if isinstance(row, Mapping):
            uncached_len = int(row["uncached_len"])
            output_len = int(row["output_len"])
            ttft_us = int(row["ttft_us"])
            decode_us = int(row["decode_us"])
        else:
            uncached_len = row.uncached_len
            output_len = row.output_len
            ttft_us = row.ttft_us
            decode_us = row.decode_us
        uncached_total += uncached_len
        ttft_ms_values.append(ttft_us / 1000.0)
        if output_len > 1:
            tpot_ms_values.append((decode_us / (output_len - 1)) / 1000.0)
    return (
        uncached_total,
        _nearest_rank_p99(ttft_ms_values),
        _nearest_rank_p99(tpot_ms_values),
    )


def observation_from_nebula_snapshot(
    snapshot: _NebulaSnapshotLike | Mapping[str, Any],
    *,
    window_duration_ms: float | None = None,
    backend: str | None = None,
    device: str | None = None,
    world_size: int | None = None,
    kernel_fingerprint: str | None = None,
    render_fingerprint: str | None = None,
    busy_ms: float | None = None,
    idle_ms: float | None = None,
    draining_ms: float | None = None,
) -> InferenceObservationV1:
    """Convert a `nebula.telemetry.v1` snapshot into `InferenceObservationV1`.

    Read-only adapter: strictly preserves `None` for any field absent in the
    Nebula snapshot and never fabricates zeroes for missing metrics.
    """
    queued_prefill_tokens: int | None = None
    decode_kv_tokens: int | None = None
    runtime_recompilations: int | None = None
    snap_render_fp: str | None = None
    snap_window_duration_ms: float | None = None
    snap_busy_ms: float | None = None
    snap_idle_ms: float | None = None
    snap_draining_ms: float | None = None
    if isinstance(snapshot, Mapping):
        schema_id = snapshot.get("schema")
        if schema_id != "nebula.telemetry.v1":
            raise ValueError(f"Expected nebula.telemetry.v1 snapshot, got {schema_id!r}")
        model_id = str(snapshot["model"])
        running = snapshot.get("running")
        waiting = snapshot.get("waiting")
        kv_usage = snapshot.get("kv_usage")
        raw_workload = snapshot.get("workload")
        if raw_workload is not None:
            if not isinstance(raw_workload, Mapping):
                raise ValueError("Invalid workload field in nebula.telemetry.v1 payload")
            queued_prefill_tokens = raw_workload.get("queued_prefill_tokens")
            decode_kv_tokens = raw_workload.get("decode_kv_tokens")
            runtime_recompilations = raw_workload.get("triton_recompilations")
            snap_render_fp = raw_workload.get("render_fingerprint")
            snap_window_duration_ms = raw_workload.get("window_duration_ms")
            snap_busy_ms = raw_workload.get("busy_ms")
            snap_idle_ms = raw_workload.get("idle_ms")
            snap_draining_ms = raw_workload.get("draining_ms")
        raw_trace = snapshot.get("trace")
        if raw_trace is not None and not isinstance(raw_trace, Mapping):
            raise ValueError("Invalid trace field in nebula.telemetry.v1 payload")
        engine_fp = str(raw_trace["commit"]) if raw_trace is not None else None
        raw_samples = raw_trace.get("samples", ()) if raw_trace is not None else ()
        prefill_uncached, p99_ttft_ms, p99_tpot_ms = _extract_sample_metrics(raw_samples)
    else:
        if snapshot.schema_id != "nebula.telemetry.v1":
            raise ValueError(f"Expected nebula.telemetry.v1 snapshot, got {snapshot.schema_id!r}")
        model_id = snapshot.model
        running = snapshot.running
        waiting = snapshot.waiting
        kv_usage = snapshot.kv_usage
        wl = snapshot.workload
        if wl is not None:
            queued_prefill_tokens = wl.queued_prefill_tokens
            decode_kv_tokens = wl.decode_kv_tokens
            runtime_recompilations = wl.triton_recompilations
            snap_render_fp = wl.render_fingerprint
            snap_window_duration_ms = wl.window_duration_ms
            snap_busy_ms = wl.busy_ms
            snap_idle_ms = wl.idle_ms
            snap_draining_ms = wl.draining_ms
        trace = snapshot.trace
        engine_fp = trace.commit if trace is not None else None
        prefill_uncached, p99_ttft_ms, p99_tpot_ms = _extract_sample_metrics(
            trace.samples if trace is not None else ()
        )

    resolved_duration_ms = (
        window_duration_ms
        if window_duration_ms is not None
        else (snap_window_duration_ms if snap_window_duration_ms is not None else 60_000.0)
    )
    resolved_busy_ms = snap_busy_ms if busy_ms is None else busy_ms
    resolved_idle_ms = snap_idle_ms if idle_ms is None else idle_ms
    resolved_draining_ms = snap_draining_ms if draining_ms is None else draining_ms
    resolved_render_fp = snap_render_fp if render_fingerprint is None else render_fingerprint

    return InferenceObservationV1(
        identity=ObservationIdentity(
            model=model_id,
            backend=backend,
            device=device,
            world_size=world_size,
            engine_fingerprint=engine_fp,
            kernel_fingerprint=kernel_fingerprint,
            render_fingerprint=resolved_render_fp,
        ),
        window=ObservationWindow(
            duration_ms=resolved_duration_ms,
            busy_ms=resolved_busy_ms,
            idle_ms=resolved_idle_ms,
            draining_ms=resolved_draining_ms,
        ),
        workload=ObservationWorkload(
            waiting_requests=waiting,
            queued_prefill_tokens=queued_prefill_tokens,
            running_requests=running,
            decode_kv_tokens=decode_kv_tokens,
            var_decode_kv_tokens=None,
            prefill_uncached_tokens=prefill_uncached,
            mixed_steps=None,
        ),
        speculative=ObservationSpeculative(
            draft_tokens=None,
            accepted_tokens=None,
            verification_steps=None,
            acceptance_by_position=None,
        ),
        execution=ObservationExecution(
            graph_padding_ratio=None,
            runtime_recompilations=runtime_recompilations,
            kv_usage=kv_usage,
        ),
        service=ObservationService(
            goodput_qps=None,
            p99_ttft_ms=p99_ttft_ms,
            p99_tpot_ms=p99_tpot_ms,
            p99_stream_gap_ms=None,
        ),
    )


def observation_from_nebula_window(
    *,
    model: str,
    window_duration_ms: float,
    engine_commit: str | None,
    running: int | None,
    waiting: int | None,
    kv_usage: float | None,
    samples: Sequence[_NebulaSampleLike],
    queued_prefill_tokens: int | None = None,
    decode_kv_tokens: int | None = None,
    runtime_recompilations: int | None = None,
    backend: str | None = None,
    device: str | None = None,
    world_size: int | None = None,
    kernel_fingerprint: str | None = None,
    render_fingerprint: str | None = None,
    busy_ms: float | None = None,
    idle_ms: float | None = None,
    draining_ms: float | None = None,
    alignment_issue: str | None = None,
) -> InferenceObservationV1:
    """Build `InferenceObservationV1` from an aggregated read-only Nebula window."""
    prefill_uncached, p99_ttft_ms, p99_tpot_ms = _extract_sample_metrics(samples)
    return InferenceObservationV1(
        identity=ObservationIdentity(
            model=model,
            backend=backend,
            device=device,
            world_size=world_size,
            engine_fingerprint=engine_commit,
            kernel_fingerprint=kernel_fingerprint,
            render_fingerprint=render_fingerprint,
        ),
        window=ObservationWindow(
            duration_ms=window_duration_ms,
            busy_ms=busy_ms,
            idle_ms=idle_ms,
            draining_ms=draining_ms,
            alignment_issue=alignment_issue,
        ),
        workload=ObservationWorkload(
            waiting_requests=waiting,
            queued_prefill_tokens=queued_prefill_tokens,
            running_requests=running,
            decode_kv_tokens=decode_kv_tokens,
            var_decode_kv_tokens=None,
            prefill_uncached_tokens=prefill_uncached,
            mixed_steps=None,
        ),
        speculative=ObservationSpeculative(
            draft_tokens=None,
            accepted_tokens=None,
            verification_steps=None,
            acceptance_by_position=None,
        ),
        execution=ObservationExecution(
            graph_padding_ratio=None,
            runtime_recompilations=runtime_recompilations,
            kv_usage=kv_usage,
        ),
        service=ObservationService(
            goodput_qps=None,
            p99_ttft_ms=p99_ttft_ms,
            p99_tpot_ms=p99_tpot_ms,
            p99_stream_gap_ms=None,
        ),
    )

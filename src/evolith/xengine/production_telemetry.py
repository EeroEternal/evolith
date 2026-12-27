"""Read-only Nebula minute snapshots for workload advice. No admission authority."""

from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from evolith.xengine.observation import (
    InferenceObservationV1,
    observation_from_nebula_snapshot,
    observation_from_nebula_window,
)
from evolith.xengine.shadow_calibration import ShadowRequestSample, is_valid_commit_sha

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0, le=2**64 - 1)]
Positive = Annotated[int, Field(gt=0, le=2**63 - 1)]
Ratio = Annotated[float, Field(ge=0, le=1)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
RenderFingerprint = Annotated[str, Field(pattern=r"^[A-Za-z0-9:_\-./;=]{1,256}$")]
MINUTE = 60000


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class Sample(Record):
    sequence: Count
    ts_ms: Positive
    cached_len: Count
    uncached_len: Positive
    output_len: Positive
    concurrency: Positive
    ttft_us: Count
    decode_us: Count

    def shadow(self) -> ShadowRequestSample:
        return ShadowRequestSample(
            self.cached_len, self.uncached_len, self.output_len, self.concurrency
        )


class Trace(Record):
    epoch: Digest
    commit: str = Field(pattern=r"^[0-9a-fA-F]{7,40}$")
    every: Positive
    samples: list[Sample] = Field(max_length=256)


class NebulaWorkload(Record):
    queued_prefill_tokens: Count | None = None
    decode_kv_tokens: Count | None = None
    engine_idle: bool | None = None
    triton_recompilations: Count | None = None
    render_fingerprint: RenderFingerprint | None = None
    window_duration_ms: PositiveFloat | None = None
    busy_ms: NonNegFloat | None = None
    idle_ms: NonNegFloat | None = None
    draining_ms: NonNegFloat | None = None

    @model_validator(mode="after")
    def _validate_window_deltas(self) -> NebulaWorkload:
        if self.window_duration_ms is None:
            return self
        tol = 1e-6
        if self.busy_ms is not None and self.busy_ms > self.window_duration_ms + tol:
            raise ValueError("busy_ms cannot exceed window_duration_ms")
        if self.idle_ms is not None and self.idle_ms > self.window_duration_ms + tol:
            raise ValueError("idle_ms cannot exceed window_duration_ms")
        if self.draining_ms is not None and self.draining_ms > self.window_duration_ms + tol:
            raise ValueError("draining_ms cannot exceed window_duration_ms")
        total = (self.busy_ms or 0.0) + (self.idle_ms or 0.0) + (self.draining_ms or 0.0)
        if total > self.window_duration_ms + tol:
            raise ValueError("busy_ms + idle_ms + draining_ms cannot exceed window_duration_ms")
        return self


class Snapshot(Record):
    schema_id: Literal["nebula.telemetry.v1"] = Field(alias="schema")
    ts_ms: Positive
    source: Digest
    model: Digest
    running: Count | None
    waiting: Count | None
    kv_usage: Ratio | None
    prefix_hit: Ratio | None
    preemptions: Count | None
    workload: NebulaWorkload | None = None
    trace: Trace | None


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class Report(Record):
    advisory_only: Literal[True] = True
    status: Literal["unavailable", "metrics_only", "observe", "profile"]
    source: Digest | None = None
    engine_commit: str | None = None
    epoch: Digest | None = None
    ts_ms: int | None = None
    running: int | None = None
    waiting: int | None = None
    kv_usage: float | None = None
    prefix_hit: float | None = None
    preemptions: int | None = None
    workload: NebulaWorkload | None = None
    samples: int = 0
    every: int | None = None
    ttft_p95_ms: float | None = None
    tpot_p95_ms: float | None = None
    representative: Sample | None = None

    def guidance(self) -> str:
        r = self.representative
        if self.status != "profile" or r is None:
            return ""
        return (
            f"Nebula production sample ({self.samples} distinct completions). "
            f"Profile a measured request near p95 elapsed time: {r.cached_len} cached, "
            f"{r.uncached_len} uncached, {r.output_len} generated tokens, "
            f"{r.concurrency} active sequences at retirement. "
            "Verify phase costs independently before selecting an optimization. Preserve all gates.\n"
        )


WINDOW_ALIGNMENT_TOL_MS = 1.0


def _read_window_with_snapshots(
    root: Path, model_uid: str, replica: int, commit: str, now_ms: int, minutes: int = 60
) -> tuple[Report, list[Sample], list[Snapshot]]:
    if not 1 <= minutes <= 1440 or not is_valid_commit_sha(commit) or replica < 0 or not model_uid:
        raise ValueError("Invalid telemetry selection")
    source = _digest(f"{model_uid}:{replica}")
    model = _digest(model_uid)
    latest: Snapshot | None = None
    matched_desc: list[Snapshot] = []
    unique: dict[int, Sample] = {}
    start = now_ms - minutes * MINUTE
    for offset in range(minutes):
        minute = now_ms // MINUTE - offset
        path = root / source / f"{minute % 1440:04}.json"
        try:
            with path.open("rb") as stream:
                raw = stream.read(131073)
        except FileNotFoundError:
            continue
        if len(raw) > 131072:
            raise ValueError("Oversized telemetry snapshot")
        snap = Snapshot.model_validate_json(raw)
        if snap.ts_ms // MINUTE != minute:
            continue
        if snap.ts_ms > now_ms or snap.source != source or snap.model != model:
            raise ValueError("Invalid snapshot clock or source")
        if latest is None:
            if now_ms - snap.ts_ms > 2 * MINUTE:
                break
            latest = snap
        trace = snap.trace
        if not trace or not latest.trace:
            if snap is latest:
                matched_desc.append(snap)
            break
        if (trace.epoch, trace.commit, trace.every) != (
            latest.trace.epoch,
            latest.trace.commit,
            latest.trace.every,
        ):
            break
        sha = trace.commit.lower()
        if not is_valid_commit_sha(sha) or not (
            sha.startswith(commit.lower()) or commit.lower().startswith(sha)
        ):
            raise ValueError("XEngine revision mismatch")
        for row in trace.samples:
            if row.ts_ms > snap.ts_ms + 5000:
                raise ValueError("Sample postdates collection")
            if start < row.ts_ms <= now_ms:
                if unique.setdefault(row.sequence, row) != row:
                    raise ValueError("Conflicting sample sequence")
        matched_desc.append(snap)
    if latest is None:
        return Report(status="unavailable"), [], []
    matched_snapshots = list(reversed(matched_desc))
    rows = sorted(unique.values(), key=lambda r: r.sequence)
    chosen = None
    ttft = tpot = None
    if len(rows) >= 8:
        idx = math.ceil(len(rows) * 0.95) - 1
        chosen = sorted(rows, key=lambda r: r.ttft_us + r.decode_us)[idx]
        ttft = sorted(r.ttft_us for r in rows)[idx] / 1000
        times = sorted(r.decode_us / (r.output_len - 1) for r in rows if r.output_len > 1)
        if times:
            tpot = times[math.ceil(len(times) * 0.95) - 1] / 1000
    return (
        Report(
            status="profile" if chosen else ("observe" if latest.trace else "metrics_only"),
            ts_ms=latest.ts_ms,
            source=latest.source,
            engine_commit=latest.trace.commit if latest.trace else None,
            epoch=latest.trace.epoch if latest.trace else None,
            running=latest.running,
            waiting=latest.waiting,
            kv_usage=latest.kv_usage,
            prefix_hit=latest.prefix_hit,
            preemptions=latest.preemptions,
            workload=latest.workload,
            samples=len(rows),
            every=latest.trace.every if latest.trace else None,
            ttft_p95_ms=ttft,
            tpot_p95_ms=tpot,
            representative=chosen,
        ),
        rows,
        matched_snapshots,
    )


def _sum_consistent_counter(
    values: list[float | None],
    field_name: str,
) -> tuple[float | None, str | None]:
    present = [v for v in values if v is not None]
    if not present:
        return None, None
    if len(present) != len(values):
        return None, f"inconsistent_window_counters:{field_name}_missing_in_subset"
    return sum(present), None


def _aggregate_aligned_window_counters(
    snapshots: list[Snapshot],
    samples: list[Sample],
    *,
    fallback_duration_ms: float,
    tol_ms: float = WINDOW_ALIGNMENT_TOL_MS,
) -> tuple[float, float | None, float | None, float | None, str | None]:
    """Sum continuous non-overlapping window counters across matched snapshots.

    Fails closed (returning `busy_ms=None, idle_ms=None, draining_ms=None` plus an
    explicit `alignment_issue` diagnostic) whenever any matched snapshot lacks
    counters, snapshots have gaps or overlaps, or trace samples fall outside the
    covered counter span.
    """
    if not snapshots:
        return fallback_duration_ms, None, None, None, None

    has_any_counter = any(
        s.workload is not None
        and (
            s.workload.window_duration_ms is not None
            or s.workload.busy_ms is not None
            or s.workload.idle_ms is not None
            or s.workload.draining_ms is not None
        )
        for s in snapshots
    )
    if not has_any_counter:
        return fallback_duration_ms, None, None, None, None

    durations: list[float] = []
    for snap in snapshots:
        wl = snap.workload
        if wl is None or wl.window_duration_ms is None:
            return (
                fallback_duration_ms,
                None,
                None,
                None,
                f"missing_window_counters:ts_ms={snap.ts_ms}",
            )
        durations.append(wl.window_duration_ms)

    for prev_snap, curr_snap, curr_dur in zip(
        snapshots[:-1], snapshots[1:], durations[1:], strict=True
    ):
        prev_end = float(prev_snap.ts_ms)
        curr_start = float(curr_snap.ts_ms) - curr_dur
        if prev_end > curr_start + tol_ms:
            return (
                fallback_duration_ms,
                None,
                None,
                None,
                (
                    f"overlapping_snapshot_windows:"
                    f"prev_ts_ms={prev_snap.ts_ms},curr_start_ms={curr_start:.1f}"
                ),
            )
        if curr_start > prev_end + tol_ms:
            return (
                fallback_duration_ms,
                None,
                None,
                None,
                (
                    f"missing_snapshot_gap:"
                    f"prev_ts_ms={prev_snap.ts_ms},curr_start_ms={curr_start:.1f}"
                ),
            )

    span_start = float(snapshots[0].ts_ms) - durations[0]
    span_end = float(snapshots[-1].ts_ms)
    for row in samples:
        row_ts = float(row.ts_ms)
        if row_ts < span_start - tol_ms or row_ts > span_end + tol_ms:
            return (
                fallback_duration_ms,
                None,
                None,
                None,
                (
                    f"trace_outside_counter_span:"
                    f"sample_ts_ms={row.ts_ms},span=[{span_start:.1f},{span_end:.1f}]"
                ),
            )

    total_busy, busy_err = _sum_consistent_counter(
        [s.workload.busy_ms if s.workload is not None else None for s in snapshots],
        "busy_ms",
    )
    if busy_err is not None:
        return fallback_duration_ms, None, None, None, busy_err

    total_idle, idle_err = _sum_consistent_counter(
        [s.workload.idle_ms if s.workload is not None else None for s in snapshots],
        "idle_ms",
    )
    if idle_err is not None:
        return fallback_duration_ms, None, None, None, idle_err

    total_draining, draining_err = _sum_consistent_counter(
        [s.workload.draining_ms if s.workload is not None else None for s in snapshots],
        "draining_ms",
    )
    if draining_err is not None:
        return fallback_duration_ms, None, None, None, draining_err

    if total_busy is None and total_idle is None:
        return (
            fallback_duration_ms,
            None,
            None,
            None,
            "missing_window_counters:busy_ms_and_idle_ms_absent",
        )

    total_duration = sum(durations)
    return total_duration, total_busy, total_idle, total_draining, None


def read_window(
    root: Path, model_uid: str, replica: int, commit: str, now_ms: int, minutes: int = 60
) -> tuple[Report, list[Sample]]:
    report, rows, _ = _read_window_with_snapshots(root, model_uid, replica, commit, now_ms, minutes)
    return report, rows


def snapshot_to_observation(
    snapshot: Snapshot,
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
    """Adapt a validated `nebula.telemetry.v1` snapshot into `inference.observation.v1`."""
    return observation_from_nebula_snapshot(
        snapshot,
        window_duration_ms=window_duration_ms,
        backend=backend,
        device=device,
        world_size=world_size,
        kernel_fingerprint=kernel_fingerprint,
        render_fingerprint=render_fingerprint,
        busy_ms=busy_ms,
        idle_ms=idle_ms,
        draining_ms=draining_ms,
    )


def read_observation_window(
    root: Path,
    model_uid: str,
    replica: int,
    commit: str,
    now_ms: int,
    minutes: int = 60,
    *,
    backend: str | None = None,
    device: str | None = None,
    world_size: int | None = None,
    kernel_fingerprint: str | None = None,
    render_fingerprint: str | None = None,
    busy_ms: float | None = None,
    idle_ms: float | None = None,
    draining_ms: float | None = None,
) -> InferenceObservationV1 | None:
    """Read a Nebula telemetry window and return an advisory `InferenceObservationV1`."""
    report, rows, matched_snapshots = _read_window_with_snapshots(
        root, model_uid, replica, commit, now_ms, minutes
    )
    if report.status == "unavailable":
        return None
    wl = report.workload
    caller_supplied_window_metrics = (
        busy_ms is not None or idle_ms is not None or draining_ms is not None
    )
    fallback_duration_ms = float(minutes * MINUTE)
    if caller_supplied_window_metrics:
        resolved_duration_ms = fallback_duration_ms
        resolved_busy_ms = busy_ms
        resolved_idle_ms = idle_ms
        resolved_draining_ms = draining_ms
        alignment_issue: str | None = None
    else:
        (
            resolved_duration_ms,
            resolved_busy_ms,
            resolved_idle_ms,
            resolved_draining_ms,
            alignment_issue,
        ) = _aggregate_aligned_window_counters(
            matched_snapshots,
            rows,
            fallback_duration_ms=fallback_duration_ms,
        )
    resolved_render_fp = (
        (wl.render_fingerprint if wl is not None else None)
        if render_fingerprint is None
        else render_fingerprint
    )
    return observation_from_nebula_window(
        model=_digest(model_uid),
        window_duration_ms=resolved_duration_ms,
        engine_commit=report.engine_commit,
        running=report.running,
        waiting=report.waiting,
        kv_usage=report.kv_usage,
        samples=rows,
        queued_prefill_tokens=wl.queued_prefill_tokens if wl is not None else None,
        decode_kv_tokens=wl.decode_kv_tokens if wl is not None else None,
        runtime_recompilations=wl.triton_recompilations if wl is not None else None,
        backend=backend,
        device=device,
        world_size=world_size,
        kernel_fingerprint=kernel_fingerprint,
        render_fingerprint=resolved_render_fp,
        busy_ms=resolved_busy_ms,
        idle_ms=resolved_idle_ms,
        draining_ms=resolved_draining_ms,
        alignment_issue=alignment_issue,
    )


def configured_report(model_id: str, upstream_sha: str) -> Report | None:
    root = os.getenv("EVOLITH_TELEMETRY_DIR")
    if not root:
        return None
    try:
        mapping = TypeAdapter(dict[str, str]).validate_json(
            os.getenv("EVOLITH_TELEMETRY_MODEL_MAP", "{}"), strict=True
        )
        return read_window(
            Path(root),
            mapping.get(model_id, model_id),
            int(os.getenv("EVOLITH_TELEMETRY_REPLICA", "0")),
            upstream_sha,
            time.time_ns() // 1000000,
        )[0]
    except (OSError, ValueError):
        return Report(status="unavailable")

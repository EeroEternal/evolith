"""Unit tests for `inference.observation.v1` schema, Nebula adapter, and idle-noise filter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evolith.xengine.observation import (
    IdleFilterConfig,
    InferenceObservationV1,
    ObservationExecution,
    ObservationIdentity,
    ObservationService,
    ObservationSpeculative,
    ObservationWindow,
    ObservationWorkload,
    assess_observation_signal,
    filter_actionable_observations,
    observation_from_nebula_snapshot,
)
from evolith.xengine.production_telemetry import (
    NebulaWorkload,
    Snapshot,
    read_observation_window,
    snapshot_to_observation,
)

FIXTURE = Path(__file__).parent / "fixtures/nebula-telemetry-v1.json"


def _make_obs(
    *,
    duration_ms: float = 60_000.0,
    busy_ms: float | None = 30_000.0,
    idle_ms: float | None = None,
    running_requests: int | None = 4,
    waiting_requests: int | None = 1,
) -> InferenceObservationV1:
    return InferenceObservationV1(
        identity=ObservationIdentity(
            model="qwen-next",
            backend="xengine",
            device="rtx-5090",
            world_size=8,
            engine_fingerprint="abcdef1234567890",
            kernel_fingerprint="kern-v1",
            render_fingerprint="render-v1",
        ),
        window=ObservationWindow(
            duration_ms=duration_ms,
            busy_ms=busy_ms,
            idle_ms=idle_ms,
        ),
        workload=ObservationWorkload(
            waiting_requests=waiting_requests,
            queued_prefill_tokens=4096,
            running_requests=running_requests,
            decode_kv_tokens=65536,
            var_decode_kv_tokens=1024.5,
            prefill_uncached_tokens=8192,
            mixed_steps=12,
        ),
        speculative=ObservationSpeculative(
            draft_tokens=100,
            accepted_tokens=72,
            verification_steps=25,
            acceptance_by_position=[0.9, 0.8, 0.7, 0.5],
        ),
        execution=ObservationExecution(
            graph_padding_ratio=0.12,
            runtime_recompilations=0,
            kv_usage=0.64,
        ),
        service=ObservationService(
            goodput_qps=18.5,
            p99_ttft_ms=42.0,
            p99_tpot_ms=6.5,
            p99_stream_gap_ms=11.0,
        ),
    )


def test_observation_v1_strict_validation_rejects_extra_nan_and_inconsistent_bounds() -> None:
    obs = _make_obs()
    assert obs.schema_version == "inference.observation.v1"
    assert obs.advisory_only is True
    assert obs.window.busy_ratio == pytest.approx(0.5)

    with pytest.raises(ValidationError):
        ObservationIdentity.model_validate({"model": "m", "extra_field": "forbidden"})

    with pytest.raises(ValidationError):
        ObservationService.model_validate({"goodput_qps": float("nan")})

    with pytest.raises(ValidationError):
        ObservationService.model_validate({"p99_ttft_ms": float("inf")})

    with pytest.raises(ValidationError):
        ObservationWindow(duration_ms=1000.0, busy_ms=700.0, idle_ms=400.0)

    with pytest.raises(ValidationError):
        ObservationSpeculative(draft_tokens=10, accepted_tokens=11)

    with pytest.raises(ValidationError):
        ObservationExecution(graph_padding_ratio=1.2)

    with pytest.raises(ValidationError):
        InferenceObservationV1.model_validate({**obs.model_dump(), "unexpected": 1})


def test_nebula_snapshot_adapter_preserves_none_and_never_fabricates_zeroes() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snap = Snapshot.model_validate(raw)

    obs_from_model = snapshot_to_observation(snap)
    obs_from_dict = observation_from_nebula_snapshot(raw)
    assert obs_from_model == obs_from_dict

    assert obs_from_model.identity.model == raw["model"]
    assert obs_from_model.identity.engine_fingerprint == "abcdef12"
    assert obs_from_model.identity.backend is None
    assert obs_from_model.identity.device is None
    assert obs_from_model.identity.world_size is None
    assert obs_from_model.identity.kernel_fingerprint is None
    assert obs_from_model.identity.render_fingerprint is None

    assert obs_from_model.window.duration_ms == 60_000.0
    assert obs_from_model.window.busy_ms is None
    assert obs_from_model.window.idle_ms is None
    assert obs_from_model.window.busy_ratio is None

    assert obs_from_model.workload.running_requests == 2
    assert obs_from_model.workload.waiting_requests == 3
    assert obs_from_model.workload.prefill_uncached_tokens == sum(32769 + i for i in range(8))
    assert obs_from_model.workload.queued_prefill_tokens is None
    assert obs_from_model.workload.decode_kv_tokens is None
    assert obs_from_model.workload.var_decode_kv_tokens is None
    assert obs_from_model.workload.mixed_steps is None

    assert obs_from_model.speculative.draft_tokens is None
    assert obs_from_model.speculative.accepted_tokens is None
    assert obs_from_model.speculative.verification_steps is None
    assert obs_from_model.speculative.acceptance_by_position is None

    assert obs_from_model.execution.kv_usage == 0.5
    assert obs_from_model.execution.graph_padding_ratio is None
    assert obs_from_model.execution.runtime_recompilations is None

    assert obs_from_model.service.goodput_qps is None
    assert obs_from_model.service.p99_ttft_ms == pytest.approx(8.0)
    assert obs_from_model.service.p99_tpot_ms == pytest.approx(0.1)
    assert obs_from_model.service.p99_stream_gap_ms is None


def test_nebula_metrics_only_snapshot_keeps_all_missing_fields_none() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["running"] = None
    raw["waiting"] = None
    raw["kv_usage"] = None
    raw["trace"] = None
    snap = Snapshot.model_validate(raw)

    obs = snapshot_to_observation(snap)
    assert obs.identity.engine_fingerprint is None
    assert obs.workload.running_requests is None
    assert obs.workload.waiting_requests is None
    assert obs.workload.prefill_uncached_tokens is None
    assert obs.execution.kv_usage is None
    assert obs.service.p99_ttft_ms is None
    assert obs.service.p99_tpot_ms is None
    assert obs.service.goodput_qps is None


def test_read_observation_window_integration(tmp_path: Path) -> None:
    raw = FIXTURE.read_text(encoding="utf-8")
    source_dir = tmp_path / json.loads(raw)["source"]
    source_dir.mkdir()
    (source_dir / "0001.json").write_text(raw, encoding="utf-8")

    obs = read_observation_window(
        tmp_path,
        "secret-model",
        0,
        "abcdef12",
        60010,
        minutes=5,
        backend="xengine",
        device="rtx-5090",
        world_size=8,
        busy_ms=150_000.0,
    )
    assert obs is not None
    assert obs.window.duration_ms == 300_000.0
    assert obs.window.busy_ratio == pytest.approx(0.5)
    assert obs.identity.backend == "xengine"
    assert obs.workload.running_requests == 2
    assert obs.service.p99_ttft_ms == pytest.approx(8.0)

    unavailable = read_observation_window(tmp_path, "secret-model", 0, "abcdef12", 300_001)
    assert unavailable is None


def test_idle_noise_filter_rejects_low_utilization_and_missing_busy_ratio() -> None:
    cfg = IdleFilterConfig(min_busy_ratio=0.20, min_duration_ms=10_000.0, min_running_requests=1)

    short_obs = _make_obs(duration_ms=5_000.0, busy_ms=4_500.0)
    assert assess_observation_signal(short_obs, cfg).reason == "window_too_short"

    missing_busy = _make_obs(busy_ms=None, idle_ms=None)
    assert assess_observation_signal(missing_busy, cfg).reason == "missing_busy_ratio"

    idle_obs = _make_obs(duration_ms=60_000.0, busy_ms=3_000.0)
    idle_res = assess_observation_signal(idle_obs, cfg)
    assert idle_res.actionable is False
    assert idle_res.reason == "below_busy_ratio_threshold"
    assert idle_res.busy_ratio == pytest.approx(0.05)

    zero_active = _make_obs(busy_ms=25_000.0, running_requests=0, waiting_requests=0)
    assert assess_observation_signal(zero_active, cfg).reason == "no_active_requests"

    idle_derived_busy = _make_obs(duration_ms=60_000.0, busy_ms=None, idle_ms=30_000.0)
    ok_res = assess_observation_signal(idle_derived_busy, cfg)
    assert ok_res.actionable is True
    assert ok_res.busy_ratio == pytest.approx(0.5)

    actionable, rejected = filter_actionable_observations(
        [short_obs, missing_busy, idle_obs, zero_active, idle_derived_busy],
        config=cfg,
    )
    assert actionable == [idle_derived_busy]
    assert len(rejected) == 4


def test_nebula_snapshot_propagates_additive_workload_and_rf1_fields() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["workload"] = {
        "queued_prefill_tokens": 16384,
        "decode_kv_tokens": 240000,
        "engine_idle": False,
        "triton_recompilations": 0,
        "render_fingerprint": "rf1:deadbeef01234567:qwen4",
    }
    snap = Snapshot.model_validate(raw)
    obs_from_model = snapshot_to_observation(snap)
    obs_from_dict = observation_from_nebula_snapshot(raw)
    assert obs_from_model == obs_from_dict
    assert obs_from_model.workload.queued_prefill_tokens == 16384
    assert obs_from_model.workload.decode_kv_tokens == 240000
    assert obs_from_model.execution.runtime_recompilations == 0
    assert obs_from_model.identity.render_fingerprint == "rf1:deadbeef01234567:qwen4"

    raw["workload"] = None
    null_snap = Snapshot.model_validate(raw)
    null_obs = snapshot_to_observation(null_snap)
    assert null_obs.workload.queued_prefill_tokens is None
    assert null_obs.workload.decode_kv_tokens is None
    assert null_obs.execution.runtime_recompilations is None
    assert null_obs.identity.render_fingerprint is None


def test_full_xengine_rf1_render_fingerprint_accepted_and_illegal_values_rejected() -> None:
    real_rf1 = (
        f"rf1:{'a' * 64}:xengine-rs/1.7.7;renderer=qwen4;tokenizer=tokenizers/0.21"
    )
    alt_rf1 = (
        f"rf1:{'f' * 64}:xengine-rs/1.8.0-rc1;renderer=deepseek_v4;tokenizer=tiktoken/0.8.0"
    )

    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for fp in (real_rf1, alt_rf1, None):
        raw["workload"] = {
            "queued_prefill_tokens": 2048,
            "decode_kv_tokens": 16384,
            "engine_idle": False,
            "triton_recompilations": 0,
            "render_fingerprint": fp,
        }
        snap = Snapshot.model_validate(raw)
        assert snap.workload is not None
        assert snap.workload.render_fingerprint == fp
        obs = snapshot_to_observation(snap)
        assert obs.identity.render_fingerprint == fp
        assert observation_from_nebula_snapshot(raw).identity.render_fingerprint == fp

    illegal_fps = [
        "",
        " ",
        "rf1:deadbeef with space",
        "rf1:deadbeef\t1",
        "rf1:deadbeef\n",
        "rf1:deadbeef\r",
        "rf1:deadbeef\x00",
        'rf1:deadbeef"quoted',
        "rf1:deadbeef'single",
        f"rf1:{'a' * 260}",
    ]
    for bad in illegal_fps:
        with pytest.raises(ValidationError):
            NebulaWorkload(render_fingerprint=bad)
        with pytest.raises(ValidationError):
            ObservationIdentity(model="qwen4", render_fingerprint=bad)


def test_continuous_window_busy_idle_draining_and_fail_closed_signals(
    tmp_path: Path,
) -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["running"] = 8
    raw["waiting"] = 2

    # 1. Missing / counter-reset deltas remain fail-closed even when running=8, engine_idle=False.
    raw_missing = {
        **raw,
        "workload": {
            "queued_prefill_tokens": 4096,
            "decode_kv_tokens": 32768,
            "engine_idle": False,
            "triton_recompilations": 0,
            "render_fingerprint": f"rf1:{'b' * 64}:xengine-rs/1.7.7;renderer=qwen4",
            "window_duration_ms": None,
            "busy_ms": None,
            "idle_ms": None,
            "draining_ms": None,
        },
    }
    missing_obs = snapshot_to_observation(Snapshot.model_validate(raw_missing))
    missing_res = assess_observation_signal(missing_obs)
    assert missing_res.actionable is False
    assert missing_res.reason == "missing_busy_ratio"
    assert missing_res.busy_ratio is None

    # 2. Continuous busy window from Nebula telemetry -> actionable=True.
    raw_busy = {
        **raw,
        "workload": {
            "queued_prefill_tokens": 4096,
            "decode_kv_tokens": 32768,
            "engine_idle": False,
            "triton_recompilations": 0,
            "window_duration_ms": 60_000.0,
            "busy_ms": 48_000.0,
            "idle_ms": 12_000.0,
            "draining_ms": 0.0,
        },
    }
    busy_snap = Snapshot.model_validate(raw_busy)
    busy_obs = snapshot_to_observation(busy_snap)
    assert busy_obs == observation_from_nebula_snapshot(raw_busy)
    assert busy_obs.window.duration_ms == pytest.approx(60_000.0)
    assert busy_obs.window.busy_ms == pytest.approx(48_000.0)
    assert busy_obs.window.idle_ms == pytest.approx(12_000.0)
    assert busy_obs.window.draining_ms == pytest.approx(0.0)
    busy_res = assess_observation_signal(busy_obs)
    assert busy_res.actionable is True
    assert busy_res.reason == "actionable"
    assert busy_res.busy_ratio == pytest.approx(0.8)

    # Also verify propagation through read_observation_window (and caller override precedence).
    source_dir = tmp_path / raw["source"]
    source_dir.mkdir()
    (source_dir / "0001.json").write_text(json.dumps(raw_busy), encoding="utf-8")
    win_obs = read_observation_window(tmp_path, "secret-model", 0, "abcdef12", 60010, minutes=5)
    assert win_obs is not None
    assert win_obs.window.duration_ms == pytest.approx(60_000.0)
    assert win_obs.window.busy_ms == pytest.approx(48_000.0)
    assert assess_observation_signal(win_obs).actionable is True

    override_obs = read_observation_window(
        tmp_path, "secret-model", 0, "abcdef12", 60010, minutes=5, busy_ms=150_000.0
    )
    assert override_obs is not None
    assert override_obs.window.duration_ms == pytest.approx(300_000.0)
    assert override_obs.window.busy_ratio == pytest.approx(0.5)

    # 3. Pure idle window -> below_busy_ratio_threshold.
    raw_idle = {
        **raw,
        "workload": {
            "engine_idle": True,
            "window_duration_ms": 60_000.0,
            "busy_ms": 0.0,
            "idle_ms": 60_000.0,
            "draining_ms": 0.0,
        },
    }
    idle_obs = snapshot_to_observation(Snapshot.model_validate(raw_idle))
    idle_res = assess_observation_signal(idle_obs)
    assert idle_res.actionable is False
    assert idle_res.reason == "below_busy_ratio_threshold"
    assert idle_res.busy_ratio == pytest.approx(0.0)

    # 4. Draining-dominated window -> draining_window (never treated as steady-state busy target).
    raw_draining = {
        **raw,
        "workload": {
            "engine_idle": False,
            "window_duration_ms": 60_000.0,
            "busy_ms": 18_000.0,
            "idle_ms": 2_000.0,
            "draining_ms": 40_000.0,
        },
    }
    draining_obs = snapshot_to_observation(Snapshot.model_validate(raw_draining))
    assert draining_obs.window.draining_ratio == pytest.approx(40_000.0 / 60_000.0)
    draining_res = assess_observation_signal(draining_obs)
    assert draining_res.actionable is False
    assert draining_res.reason == "draining_window"

    # Draining time is also excluded when deriving busy_ratio from idle_ms alone.
    derived_win = ObservationWindow(duration_ms=60_000.0, idle_ms=20_000.0, draining_ms=30_000.0)
    assert derived_win.busy_ratio == pytest.approx(10_000.0 / 60_000.0)

    # 5. Zero-interval, negative, non-finite, and overflowing window deltas are rejected.
    for bad_wl in (
        {"window_duration_ms": 0.0, "busy_ms": 0.0},
        {"window_duration_ms": -10.0, "busy_ms": 0.0},
        {"window_duration_ms": 60_000.0, "busy_ms": -1.0},
        {"window_duration_ms": 60_000.0, "idle_ms": float("nan")},
        {"window_duration_ms": 60_000.0, "draining_ms": float("inf")},
        {"window_duration_ms": 60_000.0, "busy_ms": 30_000.0, "idle_ms": 20_000.0, "draining_ms": 20_000.0},
    ):
        with pytest.raises(ValidationError):
            Snapshot.model_validate({**raw, "workload": bad_wl})
        with pytest.raises(ValidationError):
            observation_from_nebula_snapshot({**raw, "workload": bad_wl})


def _make_minute_snapshot(
    *,
    model_uid: str = "secret-model",
    replica: int = 0,
    ts_ms: int,
    epoch: str,
    commit: str = "abcdef12",
    workload: dict[str, object] | None,
    samples: list[dict[str, object]],
    running: int = 4,
    waiting: int = 1,
) -> dict[str, object]:
    import hashlib

    source = hashlib.sha256(f"{model_uid}:{replica}".encode()).hexdigest()
    model = hashlib.sha256(model_uid.encode()).hexdigest()
    return {
        "schema": "nebula.telemetry.v1",
        "ts_ms": ts_ms,
        "source": source,
        "model": model,
        "running": running,
        "waiting": waiting,
        "kv_usage": 0.5,
        "prefix_hit": 0.4,
        "preemptions": 0,
        "workload": workload,
        "trace": {
            "epoch": epoch,
            "commit": commit,
            "every": 1,
            "samples": samples,
        },
    }


def _sample(
    seq: int,
    ts_ms: int,
    *,
    uncached_len: int = 100,
    ttft_us: int = 10_000,
    decode_us: int = 9_000,
) -> dict[str, object]:
    return {
        "sequence": seq,
        "ts_ms": ts_ms,
        "cached_len": 0,
        "uncached_len": uncached_len,
        "output_len": 10,
        "concurrency": 2,
        "ttft_us": ttft_us,
        "decode_us": decode_us,
    }


def _write_snapshots(tmp_path: Path, snapshots: list[dict[str, object]]) -> None:
    for snap in snapshots:
        source_dir = tmp_path / str(snap["source"])
        source_dir.mkdir(exist_ok=True)
        ts_ms = snap["ts_ms"]
        assert isinstance(ts_ms, int)
        minute_idx = (ts_ms // 60_000) % 1440
        (source_dir / f"{minute_idx:04}.json").write_text(json.dumps(snap), encoding="utf-8")


def test_r21_multi_minute_window_aligns_traces_and_aggregates_counters(tmp_path: Path) -> None:
    epoch = "e" * 64
    snap1 = _make_minute_snapshot(
        ts_ms=60_000,
        epoch=epoch,
        workload={
            "window_duration_ms": 60_000.0,
            "busy_ms": 2_000.0,
            "idle_ms": 58_000.0,
            "draining_ms": 0.0,
        },
        samples=[_sample(1, 50_000, uncached_len=100, ttft_us=100_000)],
    )
    snap2 = _make_minute_snapshot(
        ts_ms=120_000,
        epoch=epoch,
        workload={
            "window_duration_ms": 60_000.0,
            "busy_ms": 60_000.0,
            "idle_ms": 0.0,
            "draining_ms": 0.0,
        },
        samples=[_sample(2, 110_000, uncached_len=200, ttft_us=1_000)],
    )
    _write_snapshots(tmp_path, [snap1, snap2])

    obs = read_observation_window(tmp_path, "secret-model", 0, "abcdef12", 120_000, minutes=2)
    assert obs is not None
    assert obs.workload.prefill_uncached_tokens == 300
    assert obs.service.p99_ttft_ms == pytest.approx(100.0)
    assert obs.window.duration_ms == pytest.approx(120_000.0)
    assert obs.window.busy_ms == pytest.approx(62_000.0)
    assert obs.window.idle_ms == pytest.approx(58_000.0)
    assert obs.window.draining_ms == pytest.approx(0.0)
    assert obs.window.busy_ratio == pytest.approx(62_000.0 / 120_000.0)
    assert obs.window.alignment_issue is None
    assessment = assess_observation_signal(obs)
    assert assessment.actionable is True
    assert assessment.busy_ratio == pytest.approx(62_000.0 / 120_000.0)


def test_r21_epoch_change_truncates_window_cleanly(tmp_path: Path) -> None:
    epoch_a = "a" * 64
    epoch_b = "b" * 64
    snap1 = _make_minute_snapshot(
        ts_ms=60_000,
        epoch=epoch_a,
        workload={"window_duration_ms": 60_000.0, "busy_ms": 60_000.0, "idle_ms": 0.0},
        samples=[_sample(1, 50_000, uncached_len=999, ttft_us=500_000)],
    )
    snap2 = _make_minute_snapshot(
        ts_ms=120_000,
        epoch=epoch_b,
        workload={"window_duration_ms": 60_000.0, "busy_ms": 20_000.0, "idle_ms": 40_000.0},
        samples=[_sample(1, 110_000, uncached_len=150, ttft_us=20_000)],
    )
    snap3 = _make_minute_snapshot(
        ts_ms=180_000,
        epoch=epoch_b,
        workload={"window_duration_ms": 60_000.0, "busy_ms": 40_000.0, "idle_ms": 20_000.0},
        samples=[_sample(2, 170_000, uncached_len=250, ttft_us=10_000)],
    )
    _write_snapshots(tmp_path, [snap1, snap2, snap3])

    obs = read_observation_window(tmp_path, "secret-model", 0, "abcdef12", 180_000, minutes=3)
    assert obs is not None
    assert obs.workload.prefill_uncached_tokens == 400
    assert obs.service.p99_ttft_ms == pytest.approx(20.0)
    assert obs.window.duration_ms == pytest.approx(120_000.0)
    assert obs.window.busy_ms == pytest.approx(60_000.0)
    assert obs.window.idle_ms == pytest.approx(60_000.0)
    assert obs.window.busy_ratio == pytest.approx(0.5)
    assert obs.window.alignment_issue is None
    assert assess_observation_signal(obs).actionable is True


def test_r21_missing_gap_overlap_reset_and_trace_span_fail_closed(tmp_path: Path) -> None:
    epoch = "c" * 64

    # 1. Missing middle minute gap (minute 1 and minute 3 present, minute 2 absent).
    gap_dir = tmp_path / "gap"
    gap_dir.mkdir()
    _write_snapshots(
        gap_dir,
        [
            _make_minute_snapshot(
                ts_ms=60_000,
                epoch=epoch,
                workload={"window_duration_ms": 60_000.0, "busy_ms": 30_000.0, "idle_ms": 30_000.0},
                samples=[_sample(1, 50_000, uncached_len=100)],
            ),
            _make_minute_snapshot(
                ts_ms=180_000,
                epoch=epoch,
                workload={"window_duration_ms": 60_000.0, "busy_ms": 50_000.0, "idle_ms": 10_000.0},
                samples=[_sample(2, 170_000, uncached_len=200)],
            ),
        ],
    )
    gap_obs = read_observation_window(gap_dir, "secret-model", 0, "abcdef12", 180_000, minutes=3)
    assert gap_obs is not None
    assert gap_obs.window.busy_ms is None
    assert gap_obs.window.idle_ms is None
    assert gap_obs.window.draining_ms is None
    assert gap_obs.window.busy_ratio is None
    assert gap_obs.window.alignment_issue is not None
    assert gap_obs.window.alignment_issue.startswith("missing_snapshot_gap:")
    gap_res = assess_observation_signal(gap_obs)
    assert gap_res.actionable is False
    assert gap_res.reason == "missing_busy_ratio"
    # Even with require_busy_ratio=False, unaligned windows still fail closed.
    gap_res_relaxed = assess_observation_signal(
        gap_obs, IdleFilterConfig(require_busy_ratio=False)
    )
    assert gap_res_relaxed.actionable is False
    assert gap_res_relaxed.reason == "unaligned_window"

    # 2. Overlapping window durations (snap2 covers 75s ending at 120s -> overlaps snap1 ending at 60s).
    overlap_dir = tmp_path / "overlap"
    overlap_dir.mkdir()
    _write_snapshots(
        overlap_dir,
        [
            _make_minute_snapshot(
                ts_ms=60_000,
                epoch=epoch,
                workload={"window_duration_ms": 60_000.0, "busy_ms": 30_000.0, "idle_ms": 30_000.0},
                samples=[_sample(1, 50_000)],
            ),
            _make_minute_snapshot(
                ts_ms=120_000,
                epoch=epoch,
                workload={"window_duration_ms": 75_000.0, "busy_ms": 60_000.0, "idle_ms": 15_000.0},
                samples=[_sample(2, 110_000)],
            ),
        ],
    )
    ov_obs = read_observation_window(overlap_dir, "secret-model", 0, "abcdef12", 120_000, minutes=2)
    assert ov_obs is not None
    assert ov_obs.window.busy_ms is None
    assert ov_obs.window.idle_ms is None
    assert ov_obs.window.alignment_issue is not None
    assert ov_obs.window.alignment_issue.startswith("overlapping_snapshot_windows:")
    assert assess_observation_signal(ov_obs).reason == "missing_busy_ratio"

    # 3. Counter reset (`None` deltas on one snapshot) -> never mix 1-minute counter with 2-minute traces.
    reset_dir = tmp_path / "reset"
    reset_dir.mkdir()
    _write_snapshots(
        reset_dir,
        [
            _make_minute_snapshot(
                ts_ms=60_000,
                epoch=epoch,
                workload={
                    "window_duration_ms": None,
                    "busy_ms": None,
                    "idle_ms": None,
                    "draining_ms": None,
                },
                samples=[_sample(1, 50_000, uncached_len=100)],
            ),
            _make_minute_snapshot(
                ts_ms=120_000,
                epoch=epoch,
                workload={"window_duration_ms": 60_000.0, "busy_ms": 55_000.0, "idle_ms": 5_000.0},
                samples=[_sample(2, 110_000, uncached_len=200)],
            ),
        ],
    )
    reset_obs = read_observation_window(
        reset_dir, "secret-model", 0, "abcdef12", 120_000, minutes=2
    )
    assert reset_obs is not None
    assert reset_obs.window.busy_ms is None
    assert reset_obs.window.idle_ms is None
    assert reset_obs.window.alignment_issue is not None
    assert reset_obs.window.alignment_issue.startswith("missing_window_counters:")
    assert assess_observation_signal(reset_obs).reason == "missing_busy_ratio"

    # 4. Trace sample predates covered counter span (e.g. ring buffer sample from minute 1 in minute 2 snapshot).
    span_dir = tmp_path / "span"
    span_dir.mkdir()
    _write_snapshots(
        span_dir,
        [
            _make_minute_snapshot(
                ts_ms=120_000,
                epoch=epoch,
                workload={"window_duration_ms": 60_000.0, "busy_ms": 55_000.0, "idle_ms": 5_000.0},
                samples=[_sample(1, 50_000, uncached_len=100), _sample(2, 110_000, uncached_len=200)],
            ),
        ],
    )
    span_obs = read_observation_window(span_dir, "secret-model", 0, "abcdef12", 120_000, minutes=2)
    assert span_obs is not None
    assert span_obs.window.busy_ms is None
    assert span_obs.window.idle_ms is None
    assert span_obs.window.alignment_issue is not None
    assert span_obs.window.alignment_issue.startswith("trace_outside_counter_span:")
    assert assess_observation_signal(span_obs).reason == "missing_busy_ratio"


def test_r21_multi_minute_draining_accumulation_rejects_draining_window(tmp_path: Path) -> None:
    epoch = "d" * 64
    # Minute 2 alone has draining_ratio = 20/60 = 0.33 (<= 0.5),
    # but across the 2-minute window draining_ratio = 70/120 = 0.583 (> 0.5).
    _write_snapshots(
        tmp_path,
        [
            _make_minute_snapshot(
                ts_ms=60_000,
                epoch=epoch,
                workload={
                    "window_duration_ms": 60_000.0,
                    "busy_ms": 10_000.0,
                    "idle_ms": 0.0,
                    "draining_ms": 50_000.0,
                },
                samples=[_sample(1, 50_000)],
            ),
            _make_minute_snapshot(
                ts_ms=120_000,
                epoch=epoch,
                workload={
                    "window_duration_ms": 60_000.0,
                    "busy_ms": 40_000.0,
                    "idle_ms": 0.0,
                    "draining_ms": 20_000.0,
                },
                samples=[_sample(2, 110_000)],
            ),
        ],
    )
    obs = read_observation_window(tmp_path, "secret-model", 0, "abcdef12", 120_000, minutes=2)
    assert obs is not None
    assert obs.window.duration_ms == pytest.approx(120_000.0)
    assert obs.window.busy_ms == pytest.approx(50_000.0)
    assert obs.window.draining_ms == pytest.approx(70_000.0)
    assert obs.window.draining_ratio == pytest.approx(70_000.0 / 120_000.0)
    assessment = assess_observation_signal(obs)
    assert assessment.actionable is False
    assert assessment.reason == "draining_window"

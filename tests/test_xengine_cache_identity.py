"""Unit tests for 3-layer cache and candidate identity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from evolith.xengine.cache_identity import (
    NON_SHAPE_CONFIG_KEYS,
    CandidateIdentity,
    ExecutionFingerprint,
    ExperimentIdentity,
    PerformanceFingerprint,
)
from evolith.xengine.wheel_pin import PIN, checked_wheel

WHEEL_SHA_A = "a" * 64
WHEEL_SHA_B = "b" * 64
CONFIG_SHA_A = "c" * 64
CONFIG_SHA_B = "d" * 64
RECEIPT_SHA_A = "e" * 64
GIT_SHA_A = "1" * 40


def _make_identity(
    *,
    wheel_sha256: str = WHEEL_SHA_A,
    render_fingerprint: str = "render-v1",
    batch_bucket: int | str = 16,
    ctx_bucket: int | str = 32768,
    spec_width: int = 3,
    config_hash: str = CONFIG_SHA_A,
    seed: int = 42,
) -> CandidateIdentity:
    return CandidateIdentity(
        execution=ExecutionFingerprint(
            model="Qwen3-Next",
            dtype="bf16",
            backend="sm120",
            abi="cuda12.8-sm120-cp312",
            wheel_sha256=wheel_sha256,
            dispatch_path="fused_moe_v2",
            topology="tp8-ep1-pp1",
            render_fingerprint=render_fingerprint,
        ),
        performance=PerformanceFingerprint(
            batch_bucket=batch_bucket,
            ctx_bucket=ctx_bucket,
            graph_mode="full_cudagraph",
            spec_width=spec_width,
            comm_backend="nccl",
            device_arch="sm120",
        ),
        experiment=ExperimentIdentity(
            git_sha=GIT_SHA_A,
            config_hash=config_hash,
            seed=seed,
            receipt_digest=RECEIPT_SHA_A,
        ),
    )


def test_non_shape_knobs_preserve_performance_fingerprint_cache_reuse() -> None:
    base_runtime_cfg = {
        "batch_bucket": 32,
        "ctx_bucket": 65536,
        "graph_mode": "full_cudagraph",
        "spec_width": 4,
        "comm_backend": "nccl",
        "device_arch": "sm120",
        "log_interval_s": 5,
        "telemetry_sample_rate": 0.01,
        "metrics_export_enabled": True,
        "trace_dir": "/var/log/trace-a",
    }
    tweaked_logging_cfg = {
        **base_runtime_cfg,
        "log_interval_s": 60,
        "telemetry_sample_rate": 0.5,
        "metrics_export_enabled": False,
        "trace_dir": "/var/log/trace-b",
        "log_level": "DEBUG",
    }
    assert {"log_interval_s", "telemetry_sample_rate", "metrics_export_enabled"} <= (
        NON_SHAPE_CONFIG_KEYS
    )

    perf_a = PerformanceFingerprint.from_runtime_config(base_runtime_cfg)
    perf_b = PerformanceFingerprint.from_runtime_config(tweaked_logging_cfg)
    assert perf_a == perf_b
    assert perf_a.digest() == perf_b.digest()

    cand_a = _make_identity(config_hash=CONFIG_SHA_A, seed=1)
    cand_b = CandidateIdentity(
        execution=cand_a.execution,
        performance=PerformanceFingerprint.from_runtime_config(
            {
                **cand_a.performance.model_dump(),
                "log_interval_s": 120,
                "telemetry_sample_rate": 1.0,
                "metrics_export_enabled": False,
            }
        ),
        experiment=ExperimentIdentity(
            git_sha=GIT_SHA_A,
            config_hash=CONFIG_SHA_B,
            seed=2,
            receipt_digest=RECEIPT_SHA_A,
        ),
    )
    assert cand_a.cache_key() == cand_b.cache_key()
    compat = cand_b.check_cache_compatibility(cand_a)
    assert compat.executable is True
    assert compat.performance_reusable is True
    assert compat.same_experiment is False
    assert compat.invalidated_execution_fields == []
    assert compat.changed_performance_fields == []


def test_wheel_sha_or_render_fingerprint_change_invalidates_execution_fingerprint() -> None:
    cached = _make_identity()

    new_wheel = _make_identity(wheel_sha256=WHEEL_SHA_B)
    wheel_compat = new_wheel.check_cache_compatibility(cached)
    assert new_wheel.execution.digest() != cached.execution.digest()
    assert wheel_compat.executable is False
    assert wheel_compat.performance_reusable is False
    assert wheel_compat.invalidated_execution_fields == ["wheel_sha256"]

    new_render = _make_identity(render_fingerprint="render-v2")
    render_compat = new_render.check_cache_compatibility(cached)
    assert new_render.execution.digest() != cached.execution.digest()
    assert render_compat.executable is False
    assert render_compat.performance_reusable is False
    assert render_compat.invalidated_execution_fields == ["render_fingerprint"]


def test_shape_change_preserves_execution_but_misses_performance_cache() -> None:
    cached = _make_identity(batch_bucket=16, spec_width=3)
    wider = _make_identity(batch_bucket=32, spec_width=5)

    compat = wider.check_cache_compatibility(cached)
    assert compat.executable is True
    assert compat.performance_reusable is False
    assert compat.invalidated_execution_fields == []
    assert compat.changed_performance_fields == ["batch_bucket", "spec_width"]
    assert wider.cache_key() != cached.cache_key()


def test_execution_fingerprint_from_checked_wheel(tmp_path: Path) -> None:
    wheel_dir = tmp_path / Path(PIN).parent
    wheel_dir.mkdir(parents=True)
    wheel_name = "evokernels-0.2.0-py3-none-any.whl"
    wheel_path = wheel_dir / wheel_name
    with ZipFile(wheel_path, "w") as archive:
        archive.writestr(
            "evokernels-0.2.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: evokernels\nVersion: 0.2.0\n",
        )
        archive.writestr("evokernels-0.2.0.dist-info/RECORD", "")
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    (tmp_path / PIN).write_text(f"{digest}  {wheel_name}\n", encoding="utf-8")

    checked = checked_wheel(tmp_path)
    assert checked is not None
    fp = ExecutionFingerprint.from_checked_wheel(
        model="Qwen3-Next",
        dtype="fp8",
        backend="sm120",
        abi="cuda12.8-sm120-cp312",
        wheel=checked,
        dispatch_path="cutlass_fp8",
        topology="tp8",
        render_fingerprint="render-abc",
    )
    assert fp.wheel_sha256 == digest


def test_identity_strict_validation_rejects_short_git_sha_and_invalid_buckets() -> None:
    with pytest.raises(ValidationError):
        ExperimentIdentity(
            git_sha="abcdef1",
            config_hash=CONFIG_SHA_A,
            seed=0,
            receipt_digest=RECEIPT_SHA_A,
        )

    with pytest.raises(ValidationError):
        PerformanceFingerprint(
            batch_bucket=0,
            ctx_bucket=1024,
            graph_mode="eager",
            spec_width=0,
            comm_backend="nccl",
            device_arch="sm120",
        )

    with pytest.raises(ValueError, match="Missing required performance fingerprint fields"):
        PerformanceFingerprint.from_runtime_config({"batch_bucket": 16})


def test_execution_fingerprint_accepts_full_xengine_rf1_and_rejects_illegal_values() -> None:
    real_rf1 = (
        f"rf1:{'a' * 64}:xengine-rs/1.7.7;renderer=qwen4;tokenizer=tokenizers/0.21"
    )
    alt_rf1 = (
        f"rf1:{'a' * 64}:xengine-rs/1.7.8;renderer=qwen4_chat;tokenizer=tokenizers/0.22"
    )
    cand_a = _make_identity(render_fingerprint=real_rf1)
    cand_b = _make_identity(render_fingerprint=alt_rf1)
    assert cand_a.execution.render_fingerprint == real_rf1
    compat = cand_b.check_cache_compatibility(cand_a)
    assert compat.executable is False
    assert compat.invalidated_execution_fields == ["render_fingerprint"]

    for bad in (
        "",
        " ",
        "rf1:abc def",
        "rf1:abc\n",
        "rf1:abc\r",
        "rf1:abc\x00",
        'rf1:abc"x',
        "rf1:abc'x",
        f"rf1:{'a' * 260}",
    ):
        with pytest.raises(ValidationError):
            _make_identity(render_fingerprint=bad)

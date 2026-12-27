"""3-layer cache and candidate identity separating safety, performance, and audit lineage.

Mirrors vLLM PR #71072 (`Autotune Cache Identity`):
1. `ExecutionFingerprint` — gates executability and safety (wheel SHA, ABI, render fingerprint).
2. `PerformanceFingerprint` — gates autotune/policy cache reuse across shape & backend buckets,
   explicitly excluding non-shape observability/logging knobs.
3. `ExperimentIdentity` — immutable audit lineage for reproducibility and receipts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evolith.xengine.wheel_pin import CheckedWheel

NonEmptyStr = Annotated[str, Field(min_length=1)]
RenderFingerprint = Annotated[str, Field(pattern=r"^[A-Za-z0-9:_\-./;=]{1,256}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
FullGitSha = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{40}$")]
NonNegInt = Annotated[int, Field(ge=0)]
BucketKey = int | str

# Observability and operational knobs that MUST NOT alter PerformanceFingerprint cache keys.
NON_SHAPE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "log_interval_s",
        "log_level",
        "telemetry_sample_rate",
        "telemetry_dir",
        "metrics_export_enabled",
        "metrics_port",
        "trace_dir",
        "trace_flush_interval_s",
        "stats_log_interval_ms",
        "prometheus_enabled",
    }
)

_REQUIRED_PERFORMANCE_KEYS: tuple[str, ...] = (
    "batch_bucket",
    "ctx_bucket",
    "graph_mode",
    "spec_width",
    "comm_backend",
    "device_arch",
)


def _canonical_digest(tag: str, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {"tag": tag, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_bucket_key(value: BucketKey, field_name: str) -> BucketKey:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{field_name} integer bucket must be positive")
        return value
    if not value.strip():
        raise ValueError(f"{field_name} string bucket must be non-empty")
    return value


class _StrictIdentity(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class ExecutionFingerprint(_StrictIdentity):
    """Layer 1: Executability & safety boundary. Any mismatch invalidates execution reuse."""

    model: NonEmptyStr
    dtype: NonEmptyStr
    backend: NonEmptyStr
    abi: NonEmptyStr
    wheel_sha256: Digest
    dispatch_path: NonEmptyStr
    topology: NonEmptyStr
    render_fingerprint: RenderFingerprint

    def digest(self) -> str:
        return _canonical_digest("evolith.execution_fingerprint.v1", self.model_dump(mode="json"))

    @classmethod
    def from_checked_wheel(
        cls,
        *,
        model: str,
        dtype: str,
        backend: str,
        abi: str,
        wheel: CheckedWheel,
        dispatch_path: str,
        topology: str,
        render_fingerprint: str,
    ) -> ExecutionFingerprint:
        return cls(
            model=model,
            dtype=dtype,
            backend=backend,
            abi=abi,
            wheel_sha256=hashlib.sha256(wheel.raw).hexdigest(),
            dispatch_path=dispatch_path,
            topology=topology,
            render_fingerprint=render_fingerprint,
        )


class PerformanceFingerprint(_StrictIdentity):
    """Layer 2: Performance-shaping cache key excluding non-shape logging/telemetry knobs."""

    batch_bucket: BucketKey
    ctx_bucket: BucketKey
    graph_mode: NonEmptyStr
    spec_width: NonNegInt
    comm_backend: NonEmptyStr
    device_arch: NonEmptyStr

    @field_validator("batch_bucket")
    @classmethod
    def _check_batch_bucket(cls, value: BucketKey) -> BucketKey:
        return _validate_bucket_key(value, "batch_bucket")

    @field_validator("ctx_bucket")
    @classmethod
    def _check_ctx_bucket(cls, value: BucketKey) -> BucketKey:
        return _validate_bucket_key(value, "ctx_bucket")

    def digest(self) -> str:
        return _canonical_digest(
            "evolith.performance_fingerprint.v1",
            self.model_dump(mode="json"),
        )

    @classmethod
    def from_runtime_config(cls, config: Mapping[str, Any]) -> PerformanceFingerprint:
        """Extract only performance-shaping fields, ignoring non-shape operational knobs."""
        missing = [key for key in _REQUIRED_PERFORMANCE_KEYS if key not in config]
        if missing:
            raise ValueError(f"Missing required performance fingerprint fields: {missing}")
        return cls(
            batch_bucket=config["batch_bucket"],
            ctx_bucket=config["ctx_bucket"],
            graph_mode=config["graph_mode"],
            spec_width=config["spec_width"],
            comm_backend=config["comm_backend"],
            device_arch=config["device_arch"],
        )


class ExperimentIdentity(_StrictIdentity):
    """Layer 3: Immutable audit lineage for experiment provenance and receipts."""

    git_sha: FullGitSha
    config_hash: Digest
    seed: NonNegInt
    receipt_digest: Digest

    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        payload["git_sha"] = payload["git_sha"].lower()
        return _canonical_digest("evolith.experiment_identity.v1", payload)


class CacheCompatibility(_StrictIdentity):
    executable: bool
    performance_reusable: bool
    same_experiment: bool
    invalidated_execution_fields: list[str]
    changed_performance_fields: list[str]


class CandidateIdentity(_StrictIdentity):
    """Complete 3-layer identity combining executability, cache reuse, and audit lineage."""

    execution: ExecutionFingerprint
    performance: PerformanceFingerprint
    experiment: ExperimentIdentity

    def cache_key(self) -> tuple[str, str]:
        return (self.execution.digest(), self.performance.digest())

    def check_cache_compatibility(self, cached: CandidateIdentity) -> CacheCompatibility:
        return compare_identities(
            current_execution=self.execution,
            current_performance=self.performance,
            cached_execution=cached.execution,
            cached_performance=cached.performance,
            current_experiment=self.experiment,
            cached_experiment=cached.experiment,
        )


def compare_identities(
    *,
    current_execution: ExecutionFingerprint,
    current_performance: PerformanceFingerprint,
    cached_execution: ExecutionFingerprint,
    cached_performance: PerformanceFingerprint,
    current_experiment: ExperimentIdentity | None = None,
    cached_experiment: ExperimentIdentity | None = None,
) -> CacheCompatibility:
    """Compare execution safety and performance cache compatibility between two identities."""
    exec_diff = [
        name
        for name in ExecutionFingerprint.model_fields
        if getattr(current_execution, name) != getattr(cached_execution, name)
    ]
    perf_diff = [
        name
        for name in PerformanceFingerprint.model_fields
        if getattr(current_performance, name) != getattr(cached_performance, name)
    ]
    executable = not exec_diff and current_execution.digest() == cached_execution.digest()
    performance_reusable = (
        executable
        and not perf_diff
        and current_performance.digest() == cached_performance.digest()
    )
    same_experiment = (
        current_experiment is not None
        and cached_experiment is not None
        and current_experiment.digest() == cached_experiment.digest()
    )
    return CacheCompatibility(
        executable=executable,
        performance_reusable=performance_reusable,
        same_experiment=same_experiment,
        invalidated_execution_fields=exec_diff,
        changed_performance_fields=perf_diff,
    )

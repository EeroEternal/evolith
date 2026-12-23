"""Shadow traffic quantile calibration, vLLM backport contract & self-hosting flywheel (INF-4).

Prevents Evolith from overfitting to static `in512/in1024` tiers by synthesizing
32K-128K Agent verification tiers directly from sanitized Nebula shadow traffic
shape distributions `(cached_len, uncached_len, output_len, concurrency)`, tracks
self-hosted proposer flywheel adoption (`>= 70%`), and enforces fail-closed
quality checks for `xengine -> evolith.lab (vLLM)` SM120 kernel backports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

_VERIFIED_SELF_HOSTED_ENGINES: frozenset[str] = frozenset({"xengine", "nebula"})
_EXTERNAL_API_HOST_SUFFIXES: tuple[str, ...] = (
    "openai.com",
    "deepseek.com",
    "anthropic.com",
    "googleapis.com",
    "moonshot.cn",
    "moonshot.ai",
    "openrouter.ai",
    "together.xyz",
    "fireworks.ai",
    "groq.com",
    "azure.com",
    "amazonaws.com",
)
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_OCI_SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$")
_OCI_SHA512_DIGEST_RE = re.compile(r"^sha512:[0-9a-fA-F]{128}$")
_INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?$")
_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "nil",
        "unset",
        "tbd",
        "todo",
        "dev",
        "dirty",
        "local",
        "localhost",
        "default",
        "latest",
        "placeholder",
        "test",
        "dummy",
    }
)


def is_valid_commit_sha(commit_sha: str) -> bool:
    """Return True iff `commit_sha` is a real 7..40-char hex git SHA (non-zero, non-placeholder)."""
    cleaned = commit_sha.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_VALUES:
        return False
    if not _GIT_SHA_RE.fullmatch(cleaned):
        return False
    return any(ch != "0" for ch in cleaned)


def is_valid_image_digest(image_digest: str) -> bool:
    """Return True iff `image_digest` is a real non-zero `sha256:<64hex>` or `sha512:<128hex>` OCI digest.

    Aligned with `EeroEternal/XEngine#130`: rejects registry hostnames, tags, paths, and all-zero digests.
    """
    cleaned = image_digest.strip()
    if not cleaned:
        return False
    if not (_OCI_SHA256_DIGEST_RE.fullmatch(cleaned) or _OCI_SHA512_DIGEST_RE.fullmatch(cleaned)):
        return False
    hex_part = cleaned.split(":", 1)[1]
    return any(ch != "0" for ch in hex_part)


def engine_versions_match(observed: str, expected: str) -> bool:
    """Compare two validated engine version IDs (git commit SHA or `sha256:`/`sha512:` OCI digest)."""
    obs = observed.strip().lower()
    exp = expected.strip().lower()
    if not obs or not exp:
        return False
    if is_valid_image_digest(obs) or is_valid_image_digest(exp):
        return is_valid_image_digest(obs) and is_valid_image_digest(exp) and obs == exp
    if is_valid_commit_sha(obs) and is_valid_commit_sha(exp):
        return obs == exp or obs.startswith(exp) or exp.startswith(obs)
    return False


def is_valid_engine_version(commit_sha: str, image_digest: str = "") -> bool:
    """Return True iff at least one of `commit_sha` or `image_digest` is strictly valid."""
    return is_valid_commit_sha(commit_sha) or is_valid_image_digest(image_digest)


def is_valid_instance_id(instance_id: str) -> bool:
    """Return True iff `instance_id` is a non-placeholder, non-host/IP opaque replica identifier."""
    cleaned = instance_id.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_VALUES:
        return False
    if "/" in cleaned or "\\" in cleaned or "://" in cleaned or "@" in cleaned:
        return False
    if _IPV4_RE.fullmatch(cleaned):
        return False
    return bool(_INSTANCE_ID_RE.fullmatch(cleaned))


def is_external_commercial_api_base(api_base: str) -> bool:
    """Return True when `api_base` targets a known external commercial LLM API host."""
    raw = api_base.strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in _EXTERNAL_API_HOST_SUFFIXES)


def _normalize_serving_engine(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    if "xengine" in cleaned or "zstep" in cleaned:
        return "xengine"
    if "nebula" in cleaned:
        return "nebula"
    return cleaned


class ProposerSessionAttestation(BaseModel):
    """Auditable serving-engine identity & inference telemetry for one proposer session (INF-4).

    Prevents unverified transport labels (such as `proposer_backend="openai"` pointing
    at an external API) from being miscounted as self-hosted `xengine / Nebula` sessions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposer_backend: str = ""
    api_base: str = ""
    serving_engine: str = ""
    engine_commit_sha: str = ""
    engine_image_digest: str = ""
    engine_instance_id: str = ""
    endpoint_verified: bool = False
    attestation_conflict: bool = False
    attestation_error: str = ""
    completion_tokens: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    propose_wall_s: float = Field(default=0.0, ge=0.0)
    decode_tok_s: float | None = Field(default=None, gt=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    candidate_id: str = ""
    generation: int | None = None
    session_role: str = "builder"
    session_outcome: str = "succeeded"
    legacy_candidate_fallback: bool = False

    @property
    def engine_version_id(self) -> str:
        if is_valid_commit_sha(self.engine_commit_sha):
            return self.engine_commit_sha.strip()
        if is_valid_image_digest(self.engine_image_digest):
            return self.engine_image_digest.strip()
        return ""

    @property
    def is_verified_self_hosted(self) -> bool:
        """True iff the session was verified against a live self-hosted XEngine/Nebula replica."""
        if not self.endpoint_verified or self.attestation_conflict:
            return False
        if self.serving_engine.strip().lower() not in _VERIFIED_SELF_HOSTED_ENGINES:
            return False
        if not is_valid_engine_version(self.engine_commit_sha, self.engine_image_digest):
            return False
        if not is_valid_instance_id(self.engine_instance_id):
            return False
        if not self.api_base.strip() or is_external_commercial_api_base(self.api_base):
            return False
        return True


def _extract_positive_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if fval > 0.0:
            return fval
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            if fval > 0.0:
                return fval
        except ValueError:
            return None
    return None


def _extract_nonneg_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if fval >= 0.0:
            return fval
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            if fval >= 0.0:
                return fval
        except ValueError:
            return None
    return None


def _reconcile_distinct(
    values: Sequence[str],
    *,
    normalizer: Any = None,
) -> tuple[str, bool]:
    """Return `(canonical_value, has_conflict)` across multiple candidate metadata sources."""
    seen: list[str] = []
    seen_norm: set[str] = set()
    for raw in values:
        clean = str(raw or "").strip()
        if not clean:
            continue
        norm = normalizer(clean) if normalizer is not None else clean.lower()
        if not norm:
            continue
        if norm not in seen_norm:
            seen_norm.add(norm)
            seen.append(clean)
    if not seen:
        return "", False
    if len(seen) > 1:
        return seen[0], True
    return seen[0], False


def _commits_compatible(a: str, b: str) -> bool:
    al = a.strip().lower()
    bl = b.strip().lower()
    if al == bl:
        return True
    if is_valid_commit_sha(al) and is_valid_commit_sha(bl):
        return al.startswith(bl) or bl.startswith(al)
    return False


def _reconcile_commits(values: Sequence[str]) -> tuple[str, bool]:
    cleaned = [str(v or "").strip() for v in values if str(v or "").strip()]
    if not cleaned:
        return "", False
    canonical = cleaned[0]
    for other in cleaned[1:]:
        if not _commits_compatible(canonical, other):
            return canonical, True
        if len(other) > len(canonical):
            canonical = other
    return canonical, False


def extract_proposer_attestation_from_http(
    *,
    proposer_backend: str,
    api_base: str,
    headers: Mapping[str, str],
    response_body: Mapping[str, Any] | None = None,
    probe_payload: Mapping[str, Any] | None = None,
    propose_wall_s: float = 0.0,
) -> ProposerSessionAttestation:
    """Build a fail-closed `ProposerSessionAttestation` aligned with `EeroEternal/XEngine#129`.

    Rules:
      1. Rejects empty/placeholder commit SHAs (e.g. `unknown`), malformed OCI digests,
         and missing/placeholder/host-leaking `instance_id`.
      2. Rejects conflicting identity claims across headers, response body, or `/version`.
      3. Never backfills an inference response's missing inline identity from a separate
         `probe_payload` (`GET /version` / `GET /health`), because under load balancing an
         independent probe can hit a different replica than the completion request.
      4. Standalone `/version` probes (`response_body is None`) may attest from `probe_payload`
         plus response headers (still checking conflicts and strict validity).
    """
    lower_headers = {str(k).strip().lower(): str(v).strip() for k, v in headers.items()}
    is_inference_response = response_body is not None
    body: Mapping[str, Any] = response_body if isinstance(response_body, Mapping) else {}
    probe: Mapping[str, Any] = probe_payload if isinstance(probe_payload, Mapping) else {}

    inline_meta_sources: list[Mapping[str, Any]] = []
    for key in ("xengine_meta", "engine_meta", "nebula_meta"):
        sub = body.get(key)
        if isinstance(sub, Mapping):
            inline_meta_sources.append(sub)

    def _collect_from_sources(sources: Sequence[Mapping[str, Any]], *keys: str) -> list[str]:
        found: list[str] = []
        for src in sources:
            for key in keys:
                val = src.get(key)
                if isinstance(val, str) and val.strip():
                    found.append(val.strip())
        return found

    header_engines = [
        lower_headers[k]
        for k in ("x-evolith-engine", "x-xengine-engine", "x-nebula-engine")
        if lower_headers.get(k)
    ]
    if not header_engines and lower_headers.get("server"):
        norm_srv = _normalize_serving_engine(lower_headers["server"])
        if norm_srv in _VERIFIED_SELF_HOSTED_ENGINES:
            header_engines.append(norm_srv)
    header_commits = [
        lower_headers[k]
        for k in (
            "x-xengine-commit",
            "x-xengine-git-sha",
            "x-nebula-backend-commit",
            "x-engine-commit-sha",
        )
        if lower_headers.get(k)
    ]
    header_digests = [
        lower_headers[k]
        for k in ("x-xengine-image-digest", "x-engine-image-digest")
        if lower_headers.get(k)
    ]
    header_instances = [
        lower_headers[k]
        for k in ("x-xengine-instance-id", "x-nebula-replica-id", "x-engine-instance-id")
        if lower_headers.get(k)
    ]
    header_version_status = lower_headers.get("x-xengine-version-status", "").strip().lower()

    body_engines = _collect_from_sources(inline_meta_sources, "engine", "engine_type", "serving_engine")
    body_commits = _collect_from_sources(
        inline_meta_sources, "commit_sha", "git_sha", "xengine_commit_sha", "engine_commit_sha"
    )
    body_digests = _collect_from_sources(inline_meta_sources, "image_digest", "engine_image_digest")
    body_instances = _collect_from_sources(inline_meta_sources, "instance_id", "replica_id")
    body_version_statuses = [
        v.lower() for v in _collect_from_sources(inline_meta_sources, "version_status")
    ]

    probe_sources: list[Mapping[str, Any]] = [probe] if probe else []
    probe_engines = _collect_from_sources(probe_sources, "engine", "engine_type", "serving_engine")
    probe_commits = _collect_from_sources(
        probe_sources, "commit_sha", "git_sha", "xengine_commit_sha", "engine_commit_sha"
    )
    probe_digests = _collect_from_sources(probe_sources, "image_digest", "engine_image_digest")
    probe_instances = _collect_from_sources(probe_sources, "instance_id", "replica_id")
    probe_version_statuses = [
        v.lower() for v in _collect_from_sources(probe_sources, "version_status")
    ]
    probe_verifiable_raw = probe.get("verifiable") if probe else None
    if isinstance(probe_verifiable_raw, bool):
        probe_version_statuses.append("verified" if probe_verifiable_raw else "unverifiable")

    errors: list[str] = []
    conflict = False

    def _check_version_statuses(statuses: Sequence[str], label: str) -> bool:
        nonlocal conflict
        clean_st = [s for s in statuses if s]
        if not clean_st:
            return True
        distinct = set(clean_st)
        if len(distinct) > 1:
            conflict = True
            errors.append(f"conflicting version_status in {label}: {sorted(distinct)}")
            return False
        only = next(iter(distinct))
        if only != "verified":
            errors.append(f"{label} reported version_status={only!r}")
            return False
        return True

    version_status_ok = True
    if is_inference_response:
        # Inference responses MUST carry their own inline identity (headers or body meta);
        # an independent probe cannot backfill a missing replica identity.
        version_status_ok = _check_version_statuses(
            [header_version_status, *body_version_statuses], "response"
        )
        raw_eng, eng_conflict = _reconcile_distinct(
            [*header_engines, *body_engines], normalizer=_normalize_serving_engine
        )
        serving_engine = _normalize_serving_engine(raw_eng)
        commit_sha, sha_conflict = _reconcile_commits([*header_commits, *body_commits])
        image_digest, dig_conflict = _reconcile_distinct([*header_digests, *body_digests])
        instance_id, inst_conflict = _reconcile_distinct([*header_instances, *body_instances])

        if eng_conflict:
            conflict = True
            errors.append("conflicting serving_engine in response headers/body")
        if sha_conflict:
            conflict = True
            errors.append("conflicting commit_sha in response headers/body")
        if dig_conflict:
            conflict = True
            errors.append("conflicting image_digest in response headers/body")
        if inst_conflict:
            conflict = True
            errors.append("conflicting instance_id in response headers/body")

        # Cross-check independent probe if provided: any mismatch indicates load-balancer replica split.
        if probe_sources:
            p_eng, _ = _reconcile_distinct(probe_engines, normalizer=_normalize_serving_engine)
            p_eng_norm = _normalize_serving_engine(p_eng)
            p_sha, _ = _reconcile_commits(probe_commits)
            p_dig, _ = _reconcile_distinct(probe_digests)
            p_inst, _ = _reconcile_distinct(probe_instances)
            if serving_engine and p_eng_norm and serving_engine != p_eng_norm:
                conflict = True
                errors.append(f"probe engine `{p_eng_norm}` conflicts with inline `{serving_engine}`")
            if commit_sha and p_sha and not _commits_compatible(commit_sha, p_sha):
                conflict = True
                errors.append(f"probe commit `{p_sha}` conflicts with inline `{commit_sha}`")
            if image_digest and p_dig and image_digest.lower() != p_dig.lower():
                conflict = True
                errors.append("probe image_digest conflicts with inline image_digest")
            if instance_id and p_inst and instance_id != p_inst:
                conflict = True
                errors.append(f"probe instance_id `{p_inst}` conflicts with inline `{instance_id}`")
            if probe_version_statuses and not _check_version_statuses(
                probe_version_statuses, "probe"
            ):
                version_status_ok = False
    else:
        version_status_ok = _check_version_statuses(
            [header_version_status, *probe_version_statuses], "probe"
        )
        raw_eng, eng_conflict = _reconcile_distinct(
            [*header_engines, *probe_engines], normalizer=_normalize_serving_engine
        )
        serving_engine = _normalize_serving_engine(raw_eng)
        commit_sha, sha_conflict = _reconcile_commits([*header_commits, *probe_commits])
        image_digest, dig_conflict = _reconcile_distinct([*header_digests, *probe_digests])
        instance_id, inst_conflict = _reconcile_distinct([*header_instances, *probe_instances])
        if eng_conflict:
            conflict = True
            errors.append("conflicting serving_engine in probe headers/body")
        if sha_conflict:
            conflict = True
            errors.append("conflicting commit_sha in probe headers/body")
        if dig_conflict:
            conflict = True
            errors.append("conflicting image_digest in probe headers/body")
        if inst_conflict:
            conflict = True
            errors.append("conflicting instance_id in probe headers/body")

    raw_usage = body.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    comp_raw = usage.get("completion_tokens", 0)
    prompt_raw = usage.get("prompt_tokens", 0)
    completion_tokens = (
        int(comp_raw) if isinstance(comp_raw, int) and not isinstance(comp_raw, bool) and comp_raw >= 0 else 0
    )
    prompt_tokens = (
        int(prompt_raw) if isinstance(prompt_raw, int) and not isinstance(prompt_raw, bool) and prompt_raw >= 0 else 0
    )

    raw_timings = body.get("timings")
    timings: Mapping[str, Any] = raw_timings if isinstance(raw_timings, Mapping) else {}
    ttft_ms = _extract_nonneg_float(
        timings.get("ttft_ms")
        if "ttft_ms" in timings
        else lower_headers.get("x-ttft-ms")
    )
    decode_tok_s = _extract_positive_float(
        timings.get("decode_tok_s")
        if "decode_tok_s" in timings
        else lower_headers.get("x-decode-tok-s")
    )
    wall_s = max(0.0, float(propose_wall_s))
    if decode_tok_s is None and completion_tokens > 0 and wall_s > 0.0:
        decode_tok_s = round(float(completion_tokens) / wall_s, 4)

    external = is_external_commercial_api_base(api_base)
    has_valid_version = is_valid_engine_version(commit_sha, image_digest)
    has_valid_instance = is_valid_instance_id(instance_id)
    if not external and serving_engine in _VERIFIED_SELF_HOSTED_ENGINES:
        if not has_valid_version:
            errors.append("missing or invalid commit_sha/image_digest")
        if not has_valid_instance:
            errors.append("missing or invalid instance_id")

    verified = (
        version_status_ok
        and not conflict
        and not external
        and bool(api_base.strip())
        and serving_engine in _VERIFIED_SELF_HOSTED_ENGINES
        and has_valid_version
        and has_valid_instance
    )
    if external and not serving_engine:
        serving_engine = f"external_{proposer_backend.strip().lower() or 'api'}"

    return ProposerSessionAttestation(
        proposer_backend=proposer_backend.strip().lower(),
        api_base=api_base.strip(),
        serving_engine=serving_engine,
        engine_commit_sha=commit_sha.strip(),
        engine_image_digest=image_digest.strip(),
        engine_instance_id=instance_id.strip(),
        endpoint_verified=verified,
        attestation_conflict=conflict,
        attestation_error="; ".join(errors),
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        propose_wall_s=round(wall_s, 6),
        decode_tok_s=decode_tok_s,
        ttft_ms=ttft_ms,
    )


@dataclass(frozen=True)
class ShadowRequestSample:
    """Sanitized numeric shape telemetry from one Nebula shadow request (zero prompt text/PII)."""

    cached_len: int
    uncached_len: int
    output_len: int
    concurrency: int

    def __post_init__(self) -> None:
        if self.cached_len < 0 or self.uncached_len <= 0 or self.output_len <= 0 or self.concurrency <= 0:
            raise ValueError(
                "ShadowRequestSample requires cached_len >= 0 and positive uncached_len, output_len, concurrency"
            )

    @property
    def total_input_len(self) -> int:
        return self.cached_len + self.uncached_len


@dataclass(frozen=True)
class ShadowDistributionSummary:
    """Quantile summary of sanitized shadow traffic shapes."""

    sample_count: int
    input_len_p50: int
    input_len_p90: int
    input_len_p95: int
    output_len_p50: int
    output_len_p95: int
    concurrency_p50: int
    concurrency_p95: int
    cache_hit_ratio_p50: float


def _quantile_int(values: Sequence[int], q: float, *, low: int, high: int) -> int:
    val = int(round(float(np.quantile(np.asarray(values, dtype=np.float64), q))))
    return max(low, min(high, val))


def synthesize_agent_verify_tiers(
    samples: Sequence[ShadowRequestSample],
    *,
    min_ctx: int = 32768,
    max_ctx: int = 131072,
    min_samples: int = 8,
) -> tuple[str, ShadowDistributionSummary]:
    """Generate dynamic `32K-128K` Agent `verify_tiers` from sanitized shadow traffic (INF-4)."""
    if len(samples) < min_samples:
        raise ValueError(
            f"[Evolith-INF4-01] Need at least {min_samples} shadow traffic samples, got {len(samples)} | "
            "too few samples produces noisy quantile tiers | "
            "Fix: collect more sanitized Nebula shadow request shape samples."
        )
    if min_ctx <= 0 or max_ctx < min_ctx:
        raise ValueError("Require 0 < min_ctx <= max_ctx")

    inputs = [s.total_input_len for s in samples]
    outputs = [s.output_len for s in samples]
    concs = [s.concurrency for s in samples]
    hit_ratios = [s.cached_len / float(s.total_input_len) for s in samples]

    in_p50 = _quantile_int(inputs, 0.50, low=min_ctx, high=max_ctx)
    in_p90 = _quantile_int(inputs, 0.90, low=min_ctx, high=max_ctx)
    in_p95 = _quantile_int(inputs, 0.95, low=min_ctx, high=max_ctx)
    out_p50 = _quantile_int(outputs, 0.50, low=64, high=4096)
    out_p95 = _quantile_int(outputs, 0.95, low=64, high=4096)
    c_p50 = _quantile_int(concs, 0.50, low=1, high=128)
    c_p95 = _quantile_int(concs, 0.95, low=1, high=128)
    c_p90 = _quantile_int(concs, 0.90, low=1, high=128)
    hit_p50 = float(np.quantile(np.asarray(hit_ratios, dtype=np.float64), 0.50))

    tiers = (
        f"agent_p50:{c_p50}:{max(c_p50 * 2, 4)}:{in_p50}:{out_p50};"
        f"agent_p90:{c_p90}:{max(c_p90 * 2, 4)}:{in_p90}:{out_p50};"
        f"agent_p95:{c_p95}:{max(c_p95 * 2, 4)}:{in_p95}:{out_p95}"
    )
    summary = ShadowDistributionSummary(
        sample_count=len(samples),
        input_len_p50=in_p50,
        input_len_p90=in_p90,
        input_len_p95=in_p95,
        output_len_p50=out_p50,
        output_len_p95=out_p95,
        concurrency_p50=c_p50,
        concurrency_p95=c_p95,
        cache_hit_ratio_p50=hit_p50,
    )
    return tiers, summary


@dataclass(frozen=True)
class SelfHostingFlywheelReport:
    """Tracks progress toward `> 70%` verified self-hosted `xengine / Nebula` proposer sessions (INF-4)."""

    total_sessions: int
    self_hosted_sessions: int
    self_hosted_ratio: float
    target_ratio: float
    meets_target: bool
    unverified_openai_sessions: int = 0
    legacy_unknown_sessions: int = 0
    failed_sessions: int = 0
    attested_engine_versions: tuple[str, ...] = ()


def evaluate_self_hosting_flywheel(
    sessions: Sequence[ProposerSessionAttestation],
    *,
    target_ratio: float = 0.70,
) -> SelfHostingFlywheelReport:
    """Measure the fraction of evolution sessions verified against self-hosted `xengine / Nebula`.

    Fail-closed by type: rejects bare backend strings (e.g. `"openai"`) so external APIs
    can never be miscounted as self-hosted sessions. Historical unmigrated candidate records
    (`legacy_candidate_fallback=True`) remain in the denominator as unverified unless they
    carry full attested identity, and are counted separately in `legacy_unknown_sessions`.
    """
    total = len(sessions)
    if total == 0:
        return SelfHostingFlywheelReport(
            total_sessions=0,
            self_hosted_sessions=0,
            self_hosted_ratio=0.0,
            target_ratio=target_ratio,
            meets_target=False,
            unverified_openai_sessions=0,
            legacy_unknown_sessions=0,
            failed_sessions=0,
            attested_engine_versions=(),
        )
    for idx, item in enumerate(sessions):
        if not isinstance(item, ProposerSessionAttestation):
            raise TypeError(
                f"[Evolith-INF4-02] Session #{idx} is `{type(item).__name__}`, expected `ProposerSessionAttestation` | "
                "bare backend labels like 'openai' cannot distinguish external APIs from self-hosted XEngine/Nebula | "
                "Fix: pass attested `ProposerSessionAttestation` records captured from live serving responses."
            )

    self_hosted = sum(1 for s in sessions if s.is_verified_self_hosted)
    unverified_openai = sum(
        1
        for s in sessions
        if s.proposer_backend.strip().lower() == "openai" and not s.is_verified_self_hosted
    )
    legacy_unknown = sum(
        1 for s in sessions if s.legacy_candidate_fallback and not s.is_verified_self_hosted
    )
    failed = sum(1 for s in sessions if s.session_outcome.strip().lower() != "succeeded")
    versions = tuple(
        sorted(
            {
                f"{s.serving_engine.strip().lower()}@{s.engine_version_id}"
                for s in sessions
                if s.is_verified_self_hosted
            }
        )
    )
    ratio = float(self_hosted) / float(total)
    return SelfHostingFlywheelReport(
        total_sessions=total,
        self_hosted_sessions=self_hosted,
        self_hosted_ratio=ratio,
        target_ratio=target_ratio,
        meets_target=ratio >= target_ratio,
        unverified_openai_sessions=unverified_openai,
        legacy_unknown_sessions=legacy_unknown,
        failed_sessions=failed,
        attested_engine_versions=versions,
    )


def build_vllm_backport_manifest(
    *,
    kernel_name: str,
    source_relpath: str,
    verified_speedup_pct: float,
    gpu_arch: str = "sm120",
    parity_exact_match: float = 1.0,
) -> dict[str, object]:
    """Build a fail-closed `xengine -> evolith.lab (vLLM)` SM120 kernel backport manifest (INF-4)."""
    if parity_exact_match != 1.0:
        raise ValueError(
            f"[Evolith-INF4-01] Refusing vLLM backport for `{kernel_name}`: "
            f"parity_exact_match={parity_exact_match} != 1.0 | "
            "only 100% lossless verified kernels may backport to evolith.lab | "
            "Fix: resolve greedy parity drift before exporting backport manifest."
        )
    if verified_speedup_pct <= 0.0:
        raise ValueError(
            f"[Evolith-INF4-01] Refusing vLLM backport for `{kernel_name}`: "
            f"verified_speedup_pct={verified_speedup_pct} <= 0 | "
            "backports must demonstrate positive measured gain | "
            "Fix: verify positive end-to-end gain against incumbent first."
        )
    return {
        "schema": "evolith.vllm_backport.v1",
        "kernel_name": kernel_name,
        "source_relpath": source_relpath,
        "target_track": "evolith.lab/vllm",
        "gpu_arch": gpu_arch,
        "verified_speedup_pct": round(float(verified_speedup_pct), 4),
        "parity_exact_match": 1.0,
    }

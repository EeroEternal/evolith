"""Ring-0 Forced-Replay paired drift & probabilistic verification audit.

Inspired by SpecPilot's `specpilot_force.py` token-forcing audit and `T1-S`
temperature-sampling probability-integral check: every candidate token stream
is evaluated against the stock/target reference model at forced prefix
positions so speculative decoding, compressed weights, or fused kernels cannot
silently diverge from the target model distribution.

Fail-closed invariants:
1. Non-empty replay set with at least `spec.min_replayed_tokens` replayed tokens.
2. Zero unapproved verify-root / first-token mismatches (`root_mismatches <= max_root_mismatches`).
3. Zero unexplained large-margin mismatches (`logit_gap > spec.large_margin_gap_threshold`).
4. Overall mismatch rate stays within `baseline_mismatch_noise_floor + max_mismatch_rate_delta`
   (default +0.5 percentage points above the stock-vs-stock BF16/FP8 tie noise floor).
5. When $T > 0$ `T1-S` statistics are present, KS statistic and p-value must pass
   `max_t1s_ks_statistic` and `min_t1s_p_value`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ForcedReplayDivergence(BaseModel):
    """Single forced-prefix token mismatch recorded against the target reference."""

    position: int = Field(ge=0)
    own_token: int
    ref_token: int
    logit_gap: float = Field(ge=0.0)


class ForcedReplayRequestAudit(BaseModel):
    """Per-request forced-replay audit record."""

    request_id: str
    ref_len: int = Field(ge=1)
    exact_matches: int = Field(ge=0)
    divergences: tuple[ForcedReplayDivergence, ...] = ()
    root_mismatch_count: int = Field(default=0, ge=0)
    truncated_cuts: int = Field(default=0, ge=0)
    sampling_temperature: float = Field(default=0.0, ge=0.0)
    t1s_ks_statistic: float | None = Field(default=None, ge=0.0, le=1.0)
    t1s_p_value: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_counts(self) -> ForcedReplayRequestAudit:
        if self.exact_matches > self.ref_len:
            raise ValueError(
                f"exact_matches ({self.exact_matches}) cannot exceed ref_len ({self.ref_len})"
            )
        if self.exact_matches + len(self.divergences) > self.ref_len:
            raise ValueError(
                f"exact_matches ({self.exact_matches}) + len(divergences) ({len(self.divergences)}) "
                f"cannot exceed ref_len ({self.ref_len})"
            )
        return self


class ForcedReplayGateSpec(BaseModel):
    """Trusted immutable thresholds for Ring-0 ForcedReplay verification."""

    baseline_mismatch_noise_floor: float = Field(default=0.0, ge=0.0, le=1.0)
    max_mismatch_rate_delta: float = Field(default=0.005, ge=0.0, le=1.0)
    large_margin_gap_threshold: float = Field(default=1.0, gt=0.0)
    max_large_margin_mismatches: int = Field(default=0, ge=0)
    max_root_mismatches: int = Field(default=0, ge=0)
    min_replayed_tokens: int = Field(default=64, ge=1)
    min_t1s_p_value: float = Field(default=0.01, ge=0.0, le=1.0)
    max_t1s_ks_statistic: float = Field(default=0.05, ge=0.0, le=1.0)


class ForcedReplayVerdict(BaseModel):
    """Fail-closed admission verdict from Ring-0 ForcedReplay audit."""

    promotable: bool
    total_requests: int = Field(ge=0)
    total_replayed_tokens: int = Field(ge=0)
    total_mismatches: int = Field(ge=0)
    mismatch_rate: float = Field(ge=0.0, le=1.0)
    allowed_mismatch_rate: float = Field(ge=0.0)
    large_margin_mismatches: int = Field(ge=0)
    max_observed_gap: float = Field(ge=0.0)
    root_mismatches: int = Field(ge=0)
    min_observed_t1s_p_value: float | None = None
    max_observed_t1s_ks: float | None = None
    reasons: tuple[str, ...] = ()


def load_forced_replay_audits(path: Path) -> list[ForcedReplayRequestAudit]:
    """Load forced-replay request audits from `.jsonl` or `.json` files."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix.lower() == ".jsonl":
        audits: list[ForcedReplayRequestAudit] = []
        for idx, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {idx} in {path.name} is not a JSON object")
            audits.append(ForcedReplayRequestAudit.model_validate(obj))
        return audits

    payload = json.loads(raw_text)
    if isinstance(payload, dict):
        rows = payload.get("requests")
        if not isinstance(rows, list):
            raise ValueError(f"{path.name} JSON object must contain a `requests` list")
    elif isinstance(payload, list):
        rows = payload
    else:
        raise ValueError(f"{path.name} must contain a JSON list or `{{\"requests\": [...]}}`")
    return [ForcedReplayRequestAudit.model_validate(item) for item in rows]


def evaluate_forced_replay_audit(
    audits: Sequence[ForcedReplayRequestAudit],
    spec: ForcedReplayGateSpec | None = None,
) -> ForcedReplayVerdict:
    """Evaluate forced-replay request audits against Ring-0 drift invariants (fail-closed)."""
    gate = spec or ForcedReplayGateSpec()
    allowed_rate = min(1.0, gate.baseline_mismatch_noise_floor + gate.max_mismatch_rate_delta)
    reasons: list[str] = []

    if not audits:
        return ForcedReplayVerdict(
            promotable=False,
            total_requests=0,
            total_replayed_tokens=0,
            total_mismatches=0,
            mismatch_rate=1.0,
            allowed_mismatch_rate=round(allowed_rate, 6),
            large_margin_mismatches=0,
            max_observed_gap=0.0,
            root_mismatches=0,
            reasons=("forced-replay audit contains zero requests (fail-closed)",),
        )

    total_tokens = 0
    total_mismatches = 0
    large_margin_ct = 0
    max_gap = 0.0
    root_mismatch_ct = 0
    t1s_p_values: list[float] = []
    t1s_ks_values: list[float] = []

    for req in audits:
        total_tokens += req.ref_len
        req_mismatches = max(len(req.divergences), req.ref_len - req.exact_matches)
        total_mismatches += req_mismatches
        root_mismatch_ct += req.root_mismatch_count
        for div in req.divergences:
            if not math.isfinite(div.logit_gap):
                reasons.append(
                    f"request `{req.request_id}` position {div.position} reported non-finite logit_gap"
                )
                continue
            if div.logit_gap > max_gap:
                max_gap = div.logit_gap
            if div.logit_gap > gate.large_margin_gap_threshold:
                large_margin_ct += 1
        if req.t1s_p_value is not None:
            if not math.isfinite(req.t1s_p_value):
                reasons.append(f"request `{req.request_id}` reported non-finite t1s_p_value")
            else:
                t1s_p_values.append(req.t1s_p_value)
        if req.t1s_ks_statistic is not None:
            if not math.isfinite(req.t1s_ks_statistic):
                reasons.append(f"request `{req.request_id}` reported non-finite t1s_ks_statistic")
            else:
                t1s_ks_values.append(req.t1s_ks_statistic)

    mismatch_rate = total_mismatches / total_tokens if total_tokens > 0 else 1.0

    if total_tokens < gate.min_replayed_tokens:
        reasons.append(
            f"insufficient forced-replay coverage: {total_tokens} tokens < min_replayed_tokens={gate.min_replayed_tokens}"
        )
    if root_mismatch_ct > gate.max_root_mismatches:
        reasons.append(
            f"verify-root mismatches={root_mismatch_ct} exceeds max_root_mismatches={gate.max_root_mismatches}"
        )
    if large_margin_ct > gate.max_large_margin_mismatches:
        reasons.append(
            f"large-margin mismatches (gap>{gate.large_margin_gap_threshold:.2f})={large_margin_ct} "
            f"exceeds max_large_margin_mismatches={gate.max_large_margin_mismatches} (max_gap={max_gap:.3f})"
        )
    if mismatch_rate > allowed_rate + 1e-12:
        reasons.append(
            f"mismatch_rate={mismatch_rate:.4%} exceeds allowed ceiling {allowed_rate:.4%} "
            f"(noise_floor={gate.baseline_mismatch_noise_floor:.4%} + delta={gate.max_mismatch_rate_delta:.4%})"
        )

    min_p = min(t1s_p_values) if t1s_p_values else None
    max_ks = max(t1s_ks_values) if t1s_ks_values else None
    if min_p is not None and min_p < gate.min_t1s_p_value:
        reasons.append(
            f"T1-S p-value={min_p:.4g} below min_t1s_p_value={gate.min_t1s_p_value:.4g}"
        )
    if max_ks is not None and max_ks > gate.max_t1s_ks_statistic:
        reasons.append(
            f"T1-S KS statistic={max_ks:.4f} exceeds max_t1s_ks_statistic={gate.max_t1s_ks_statistic:.4f}"
        )

    return ForcedReplayVerdict(
        promotable=not reasons,
        total_requests=len(audits),
        total_replayed_tokens=total_tokens,
        total_mismatches=total_mismatches,
        mismatch_rate=round(mismatch_rate, 6),
        allowed_mismatch_rate=round(allowed_rate, 6),
        large_margin_mismatches=large_margin_ct,
        max_observed_gap=round(max_gap, 4),
        root_mismatches=root_mismatch_ct,
        min_observed_t1s_p_value=round(min_p, 6) if min_p is not None else None,
        max_observed_t1s_ks=round(max_ks, 6) if max_ks is not None else None,
        reasons=tuple(reasons),
    )


def validate_forced_replay_spec_monotonicity(
    previous_spec: Mapping[str, Any] | None,
    next_spec: Mapping[str, Any] | None,
) -> list[str]:
    """Ensure a locked `ForcedReplayGateSpec` never relaxes across incumbent evolution."""
    violations: list[str] = []
    if previous_spec is None:
        return violations
    if next_spec is None:
        violations.append("gate removed locked `forced_replay_spec`")
        return violations

    upper_bounded = (
        "baseline_mismatch_noise_floor",
        "max_mismatch_rate_delta",
        "large_margin_gap_threshold",
        "max_large_margin_mismatches",
        "max_root_mismatches",
        "max_t1s_ks_statistic",
    )
    for key in upper_bounded:
        if key in previous_spec and key in next_spec:
            prev_v = float(previous_spec[key])
            next_v = float(next_spec[key])
            if next_v > prev_v:
                violations.append(
                    f"gate relaxed `forced_replay_spec.{key}` from {prev_v} to {next_v}"
                )

    lower_bounded = ("min_replayed_tokens", "min_t1s_p_value")
    for key in lower_bounded:
        if key in previous_spec and key in next_spec:
            prev_v = float(previous_spec[key])
            next_v = float(next_spec[key])
            if next_v < prev_v:
                violations.append(
                    f"gate relaxed `forced_replay_spec.{key}` from {prev_v} to {next_v}"
                )

    return violations

"""Controlled Self-Hosted XEngine Rollout & Rollback Controller (RSI Closed Loop).

Closes the gap between an accepted XEngine optimization (`evolith/accepted-<id>`)
and the live self-hosted XEngine/Nebula instance serving Evolith's coding Agent,
while enforcing `AGENTS.md` safety boundaries:
  1. Strictly opt-in (`enabled=False` by default): never modifies any running service
     without explicit user authorization.
  2. Fail-closed admission: accepts only archived `ACCEPTED` candidates with a valid
     isolated `evolith/accepted-*` branch and non-empty target commit SHA.
  3. Mandatory canary gating: verifies serving engine attestation (`xengine`/`nebula`
     + target commit SHA), 100% greedy canary parity vs incumbent, and bounded latency
     before switching traffic.
  4. Automatic verified rollback: any deploy, canary, or post-switch verification
     failure immediately triggers rollback to the previous commit SHA and writes an
     auditable `self-host-rollout-receipt.json` receipt.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    engine_versions_match,
    extract_proposer_attestation_from_http,
    is_external_commercial_api_base,
    is_valid_engine_version,
)
from evolith.xengine.task import CandidateStatus

RolloutStatus = Literal[
    "skipped_disabled",
    "rolled_out",
    "rolled_back",
    "rollback_failed",
    "recovered",
    "blocked_fail_closed",
]


class SelfHostRolloutHaltedError(RuntimeError):
    """Raised when an unresolved `rollback_failed` halt blocks further evolution on an endpoint."""


class SelfHostRolloutConfig(BaseModel):
    """Immutable rollout gate contract for upgrading the Agent-serving XEngine instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    canary_prompts: tuple[str, ...] = (
        "Compute 17 + 25 and reply with only the integer.",
        "Return the exact string EVOLITH_CANARY_OK with no extra text.",
    )
    max_latency_regression_ratio: float = Field(default=1.05, ge=0.5, le=2.0)
    require_canary_greedy_parity: Literal[True] = True
    require_engine_sha_match: Literal[True] = True
    require_verified_self_hosted: Literal[True] = True
    rollback_on_failure: Literal[True] = True


class CanaryProbeResult(BaseModel):
    """Result of probing a live XEngine/Nebula serving endpoint with greedy canary prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool
    api_base: str = ""
    attestation: ProposerSessionAttestation | None = None
    outputs: tuple[str, ...] = ()
    mean_latency_s: float = Field(default=0.0, ge=0.0)
    decode_tok_s: float | None = Field(default=None, gt=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    error: str = ""


class SelfHostRolloutReceipt(BaseModel):
    """Auditable receipt written after every controlled self-host rollout attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.self_host_rollout.v1"] = "evolith.self_host_rollout.v1"
    candidate_id: str
    branch_name: str
    target_commit_sha: str
    previous_commit_sha: str = ""
    previous_api_base: str = ""
    candidate_api_base: str = ""
    active_api_base: str = ""
    active_commit_sha: str = ""
    status: RolloutStatus
    canary_parity_rate: float | None = None
    post_switch_parity_rate: float | None = None
    rollback_parity_rate: float | None = None
    canary_speedup_ratio: float | None = None
    canary_baseline: CanaryProbeResult | None = None
    canary_candidate: CanaryProbeResult | None = None
    canary_post_switch: CanaryProbeResult | None = None
    canary_rollback: CanaryProbeResult | None = None
    rollback_executed: bool = False
    rollback_verified: bool = False
    reasons: tuple[str, ...] = ()


class SelfHostEngineDriver(Protocol):
    """Protocol for deploying, canary-probing, switching, and rolling back self-hosted XEngine."""

    def current_attestation(self) -> ProposerSessionAttestation: ...

    def deploy_candidate(
        self,
        *,
        branch_name: str,
        commit_sha: str,
        candidate_id: str,
    ) -> str: ...

    def probe_canary(
        self,
        api_base: str,
        prompts: Sequence[str],
    ) -> CanaryProbeResult: ...

    def switch_traffic(
        self,
        *,
        target_api_base: str,
        commit_sha: str,
        candidate_id: str,
    ) -> str: ...

    def rollback(
        self,
        *,
        previous_commit_sha: str,
        previous_api_base: str,
        reason: str,
    ) -> CanaryProbeResult: ...


def _commit_sha_matches(observed: str, expected: str) -> bool:
    return engine_versions_match(observed, expected)


def _baseline_identities_consistent(
    current_att: ProposerSessionAttestation,
    probe_att: ProposerSessionAttestation,
) -> tuple[bool, str]:
    """Verify `current_attestation()` and baseline `probe_canary()` agree on engine & version."""
    cur_eng = current_att.serving_engine.strip().lower()
    prb_eng = probe_att.serving_engine.strip().lower()
    if cur_eng != prb_eng:
        return (
            False,
            f"baseline engine mismatch between current_attestation `{cur_eng}` and canary `{prb_eng}`",
        )
    if not engine_versions_match(probe_att.engine_version_id, current_att.engine_version_id):
        return (
            False,
            f"baseline version mismatch between current_attestation `{current_att.engine_version_id}` "
            f"and canary `{probe_att.engine_version_id}`",
        )
    if (
        current_att.engine_commit_sha.strip()
        and probe_att.engine_commit_sha.strip()
        and not engine_versions_match(probe_att.engine_commit_sha, current_att.engine_commit_sha)
    ):
        return (
            False,
            f"baseline commit_sha mismatch `{current_att.engine_commit_sha}` vs `{probe_att.engine_commit_sha}`",
        )
    if (
        current_att.engine_image_digest.strip()
        and probe_att.engine_image_digest.strip()
        and not engine_versions_match(probe_att.engine_image_digest, current_att.engine_image_digest)
    ):
        return (
            False,
            f"baseline image_digest mismatch `{current_att.engine_image_digest}` vs `{probe_att.engine_image_digest}`",
        )
    return True, ""


def _compute_canary_parity(
    baseline_outputs: Sequence[str],
    candidate_outputs: Sequence[str],
) -> float:
    if not baseline_outputs or len(baseline_outputs) != len(candidate_outputs):
        return 0.0
    matches = sum(1 for a, b in zip(baseline_outputs, candidate_outputs, strict=True) if a == b)
    return round(float(matches) / float(len(baseline_outputs)), 6)


def _check_canary_latency_gate(
    baseline_probe: CanaryProbeResult,
    probe: CanaryProbeResult,
    *,
    max_latency_regression_ratio: float,
    rule_id: str,
    label: str,
) -> tuple[float | None, str | None]:
    if (
        baseline_probe.decode_tok_s is not None
        and probe.decode_tok_s is not None
        and baseline_probe.decode_tok_s > 0.0
        and probe.decode_tok_s > 0.0
    ):
        speedup = round(probe.decode_tok_s / baseline_probe.decode_tok_s, 4)
        latency_ratio = baseline_probe.decode_tok_s / probe.decode_tok_s
        if latency_ratio > max_latency_regression_ratio:
            return (
                speedup,
                f"[{rule_id}] {label} canary throughput regressed "
                f"({probe.decode_tok_s:.2f} vs {baseline_probe.decode_tok_s:.2f} tok/s, "
                f"slowdown={latency_ratio:.3f}x > limit {max_latency_regression_ratio:.3f}x)",
            )
        return speedup, None
    if baseline_probe.mean_latency_s > 0.0 and probe.mean_latency_s > 0.0:
        speedup = round(baseline_probe.mean_latency_s / probe.mean_latency_s, 4)
        latency_ratio = probe.mean_latency_s / baseline_probe.mean_latency_s
        if latency_ratio > max_latency_regression_ratio:
            return (
                speedup,
                f"[{rule_id}] {label} canary latency regressed {latency_ratio:.3f}x > "
                f"limit {max_latency_regression_ratio:.3f}x",
            )
        return speedup, None
    return None, None


def _persist_receipt(evidence_dir: Path | None, receipt: SelfHostRolloutReceipt) -> None:
    if evidence_dir is None:
        return
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "self-host-rollout-receipt.json").write_text(
        receipt.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def execute_controlled_self_host_rollout(
    *,
    candidate_id: str,
    candidate_status: CandidateStatus,
    branch_name: str,
    target_commit_sha: str,
    driver: SelfHostEngineDriver,
    config: SelfHostRolloutConfig,
    evidence_dir: Path | None = None,
) -> SelfHostRolloutReceipt:
    """Safely upgrade the Agent-serving XEngine to an accepted winner with canary + rollback."""
    if not config.enabled:
        receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            status="skipped_disabled",
            reasons=("Self-host rollout is disabled by default; set enable_self_host_rollout=True to authorize.",),
        )
        _persist_receipt(evidence_dir, receipt)
        return receipt

    block_reasons: list[str] = []
    if candidate_status != CandidateStatus.ACCEPTED:
        block_reasons.append(
            f"[Evolith-Rollout-01] Refusing rollout for non-ACCEPTED candidate `{candidate_id}` "
            f"(status={candidate_status.value})"
        )
    if not branch_name.startswith("evolith/accepted-"):
        block_reasons.append(
            f"[Evolith-Rollout-02] Refusing rollout from non-isolated branch `{branch_name}`; "
            "expected `evolith/accepted-*`"
        )
    if not is_valid_engine_version(target_commit_sha, target_commit_sha):
        block_reasons.append(
            f"[Evolith-Rollout-03] Refusing rollout for `{candidate_id}` without valid target commit SHA or OCI digest "
            f"(got {target_commit_sha!r})"
        )
    if not config.canary_prompts:
        block_reasons.append("[Evolith-Rollout-04] At least one canary prompt is required")
    if block_reasons:
        receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            status="blocked_fail_closed",
            reasons=tuple(block_reasons),
        )
        _persist_receipt(evidence_dir, receipt)
        return receipt

    prev_att = driver.current_attestation()
    prev_sha = prev_att.engine_version_id
    prev_api_base = prev_att.api_base
    if not prev_att.is_verified_self_hosted:
        receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            previous_commit_sha=prev_sha,
            previous_api_base=prev_api_base,
            active_api_base=prev_api_base,
            active_commit_sha=prev_sha,
            status="blocked_fail_closed",
            reasons=(
                "[Evolith-Rollout-05] Incumbent serving engine lacks verified self-hosted XEngine/Nebula attestation "
                "| cannot safely manage rollout/rollback against an unverified or external endpoint",
            ),
        )
        _persist_receipt(evidence_dir, receipt)
        return receipt

    baseline_probe = driver.probe_canary(prev_api_base, config.canary_prompts)
    if (
        not baseline_probe.ok
        or baseline_probe.attestation is None
        or not baseline_probe.attestation.is_verified_self_hosted
    ):
        receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            previous_commit_sha=prev_sha,
            previous_api_base=prev_api_base,
            active_api_base=prev_api_base,
            active_commit_sha=prev_sha,
            status="blocked_fail_closed",
            canary_baseline=baseline_probe,
            reasons=(
                f"[Evolith-Rollout-06] Incumbent baseline canary failed before deploy: {baseline_probe.error or 'unverified endpoint'}",
            ),
        )
        _persist_receipt(evidence_dir, receipt)
        return receipt

    consistent_ok, consistent_err = _baseline_identities_consistent(
        prev_att, baseline_probe.attestation
    )
    if not consistent_ok:
        receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            previous_commit_sha=prev_sha,
            previous_api_base=prev_api_base,
            active_api_base="",
            active_commit_sha="",
            status="blocked_fail_closed",
            canary_baseline=baseline_probe,
            reasons=(
                f"[Evolith-Rollout-06b] Refusing deploy due to inconsistent incumbent baseline identity: {consistent_err}",
            ),
        )
        _persist_receipt(evidence_dir, receipt)
        return receipt

    def _rollback_and_build(
        reasons: list[str],
        *,
        candidate_api_base: str = "",
        cand_probe: CanaryProbeResult | None = None,
        post_probe: CanaryProbeResult | None = None,
        parity: float | None = None,
        post_parity: float | None = None,
        speedup: float | None = None,
    ) -> SelfHostRolloutReceipt:
        reason_text = "; ".join(reasons)
        rb_probe: CanaryProbeResult | None = None
        rb_parity: float | None = None
        rb_verified = False
        try:
            rb_probe = driver.rollback(
                previous_commit_sha=prev_sha,
                previous_api_base=prev_api_base,
                reason=reason_text,
            )
            if rb_probe.ok and len(rb_probe.outputs) != len(baseline_probe.outputs):
                rb_probe = driver.probe_canary(prev_api_base, config.canary_prompts)
            if not rb_probe.ok:
                reasons.append(
                    f"[Evolith-Rollout-RB] Rollback probe failed: {rb_probe.error or 'not ok'}"
                )
            elif rb_probe.attestation is None or not rb_probe.attestation.is_verified_self_hosted:
                reasons.append(
                    "[Evolith-Rollout-RB] Rollback endpoint failed self-hosted engine attestation"
                )
            elif not _commit_sha_matches(rb_probe.attestation.engine_version_id, prev_sha):
                reasons.append(
                    f"[Evolith-Rollout-RB] Rollback attested `{rb_probe.attestation.engine_version_id}` "
                    f"instead of incumbent `{prev_sha}`"
                )
            else:
                rb_parity = _compute_canary_parity(baseline_probe.outputs, rb_probe.outputs)
                if rb_parity < 1.0:
                    reasons.append(
                        f"[Evolith-Rollout-RB] Rollback canary greedy parity {rb_parity:.4f} < 1.0"
                    )
                else:
                    rb_verified = True
        except Exception as rb_exc:
            reasons.append(f"[Evolith-Rollout-RB] Rollback driver raised: {rb_exc}")

        final_status: RolloutStatus = "rolled_back" if rb_verified else "rollback_failed"
        rb_receipt = SelfHostRolloutReceipt(
            candidate_id=candidate_id,
            branch_name=branch_name,
            target_commit_sha=target_commit_sha,
            previous_commit_sha=prev_sha,
            previous_api_base=prev_api_base,
            candidate_api_base=candidate_api_base,
            active_api_base=prev_api_base if rb_verified else "",
            active_commit_sha=prev_sha if rb_verified else "",
            status=final_status,
            canary_parity_rate=parity,
            post_switch_parity_rate=post_parity,
            rollback_parity_rate=rb_parity,
            canary_speedup_ratio=speedup,
            canary_baseline=baseline_probe,
            canary_candidate=cand_probe,
            canary_post_switch=post_probe,
            canary_rollback=rb_probe,
            rollback_executed=True,
            rollback_verified=rb_verified,
            reasons=tuple(reasons),
        )
        _persist_receipt(evidence_dir, rb_receipt)
        return rb_receipt

    try:
        candidate_api_base = driver.deploy_candidate(
            branch_name=branch_name,
            commit_sha=target_commit_sha,
            candidate_id=candidate_id,
        )
    except Exception as exc:
        return _rollback_and_build([f"[Evolith-Rollout-07] Candidate deploy failed: {exc}"])

    try:
        cand_probe = driver.probe_canary(candidate_api_base, config.canary_prompts)
    except Exception as exc:
        return _rollback_and_build(
            [f"[Evolith-Rollout-08] Candidate canary probe raised: {exc}"],
            candidate_api_base=candidate_api_base,
        )

    failures: list[str] = []
    if not cand_probe.ok:
        failures.append(f"[Evolith-Rollout-09] Candidate canary probe failed: {cand_probe.error or 'not ok'}")
    if cand_probe.attestation is None or not cand_probe.attestation.is_verified_self_hosted:
        failures.append(
            "[Evolith-Rollout-10] Candidate endpoint did not attest a verified self-hosted XEngine/Nebula instance"
        )
    elif not _commit_sha_matches(
        cand_probe.attestation.engine_version_id, target_commit_sha
    ):
        failures.append(
            f"[Evolith-Rollout-11] Candidate endpoint attested `{cand_probe.attestation.engine_version_id}` "
            f"instead of expected winner `{target_commit_sha}`"
        )

    parity = _compute_canary_parity(baseline_probe.outputs, cand_probe.outputs)
    if parity < 1.0:
        failures.append(
            f"[Evolith-Rollout-12] Candidate canary greedy parity {parity:.4f} < 1.0"
        )

    speedup, lat_err = _check_canary_latency_gate(
        baseline_probe,
        cand_probe,
        max_latency_regression_ratio=config.max_latency_regression_ratio,
        rule_id="Evolith-Rollout-13",
        label="Candidate",
    )
    if lat_err:
        failures.append(lat_err)

    if failures:
        return _rollback_and_build(
            failures,
            candidate_api_base=candidate_api_base,
            cand_probe=cand_probe,
            parity=parity,
            speedup=speedup,
        )

    try:
        live_api_base = driver.switch_traffic(
            target_api_base=candidate_api_base,
            commit_sha=target_commit_sha,
            candidate_id=candidate_id,
        )
        post_probe = driver.probe_canary(live_api_base, config.canary_prompts)
    except Exception as exc:
        return _rollback_and_build(
            [f"[Evolith-Rollout-14] Traffic switch or post-switch probe failed: {exc}"],
            candidate_api_base=candidate_api_base,
            cand_probe=cand_probe,
            parity=parity,
            speedup=speedup,
        )

    post_failures: list[str] = []
    if not post_probe.ok:
        post_failures.append(
            f"[Evolith-Rollout-15] Post-switch live canary probe failed: {post_probe.error or 'not ok'}"
        )
    if post_probe.attestation is None or not post_probe.attestation.is_verified_self_hosted:
        post_failures.append(
            "[Evolith-Rollout-15] Post-switch live endpoint failed self-hosted engine attestation"
        )
    elif not _commit_sha_matches(
        post_probe.attestation.engine_version_id, target_commit_sha
    ):
        post_failures.append(
            f"[Evolith-Rollout-15] Post-switch live endpoint attested `{post_probe.attestation.engine_version_id}` "
            f"instead of expected winner `{target_commit_sha}`"
        )

    post_parity = _compute_canary_parity(baseline_probe.outputs, post_probe.outputs)
    if post_parity < 1.0:
        post_failures.append(
            f"[Evolith-Rollout-16] Post-switch live canary greedy parity {post_parity:.4f} < 1.0"
        )

    _, post_lat_err = _check_canary_latency_gate(
        baseline_probe,
        post_probe,
        max_latency_regression_ratio=config.max_latency_regression_ratio,
        rule_id="Evolith-Rollout-17",
        label="Post-switch live",
    )
    if post_lat_err:
        post_failures.append(post_lat_err)

    if post_failures:
        return _rollback_and_build(
            post_failures,
            candidate_api_base=candidate_api_base,
            cand_probe=cand_probe,
            post_probe=post_probe,
            parity=parity,
            post_parity=post_parity,
            speedup=speedup,
        )

    assert post_probe.attestation is not None
    receipt = SelfHostRolloutReceipt(
        candidate_id=candidate_id,
        branch_name=branch_name,
        target_commit_sha=target_commit_sha,
        previous_commit_sha=prev_sha,
        previous_api_base=prev_api_base,
        candidate_api_base=candidate_api_base,
        active_api_base=live_api_base,
        active_commit_sha=post_probe.attestation.engine_version_id,
        status="rolled_out",
        canary_parity_rate=parity,
        post_switch_parity_rate=post_parity,
        canary_speedup_ratio=speedup,
        canary_baseline=baseline_probe,
        canary_candidate=cand_probe,
        canary_post_switch=post_probe,
        rollback_executed=False,
        rollback_verified=False,
        reasons=(),
    )
    _persist_receipt(evidence_dir, receipt)
    return receipt


def verify_and_record_rollout_recovery(
    *,
    driver: SelfHostEngineDriver,
    expected_commit_sha: str,
    expected_api_base: str,
    expected_outputs: Sequence[str],
    config: SelfHostRolloutConfig | None = None,
    candidate_id: str = "recovery",
    evidence_dir: Path | None = None,
) -> SelfHostRolloutReceipt:
    """Verify an endpoint has been restored to a known version & exact outputs after `rollback_failed`.

    Returns `status="recovered"` ONLY when both `current_attestation()` and full `probe_canary()`
    attest the expected self-hosted engine version and 100% greedy output parity; otherwise returns
    `status="rollback_failed"` with empty active fields so evolution remains halted.
    """
    cfg = config or SelfHostRolloutConfig(enabled=True)
    base = expected_api_base.rstrip("/")
    reasons: list[str] = []
    probe: CanaryProbeResult | None = None
    parity: float | None = None
    verified = False
    try:
        cur_att = driver.current_attestation()
        if not cur_att.is_verified_self_hosted:
            reasons.append("[Evolith-Recovery-01] Endpoint current_attestation is not verified self-hosted")
        elif not engine_versions_match(cur_att.engine_version_id, expected_commit_sha):
            reasons.append(
                f"[Evolith-Recovery-02] Endpoint current_attestation `{cur_att.engine_version_id}` "
                f"!= expected `{expected_commit_sha}`"
            )
        probe = driver.probe_canary(base, cfg.canary_prompts)
        if not probe.ok or probe.attestation is None or not probe.attestation.is_verified_self_hosted:
            reasons.append(
                f"[Evolith-Recovery-03] Recovery canary probe failed: {probe.error or 'unverified endpoint'}"
            )
        elif not engine_versions_match(probe.attestation.engine_version_id, expected_commit_sha):
            reasons.append(
                f"[Evolith-Recovery-04] Recovery canary attested `{probe.attestation.engine_version_id}` "
                f"!= expected `{expected_commit_sha}`"
            )
        else:
            ok_cons, err_cons = _baseline_identities_consistent(cur_att, probe.attestation)
            if not ok_cons:
                reasons.append(f"[Evolith-Recovery-05] {err_cons}")
            parity = _compute_canary_parity(expected_outputs, probe.outputs)
            if parity < 1.0:
                reasons.append(
                    f"[Evolith-Recovery-06] Recovery canary greedy parity {parity:.4f} < 1.0"
                )
        verified = not reasons
    except Exception as exc:
        reasons.append(f"[Evolith-Recovery-07] Recovery verification raised: {exc}")

    receipt = SelfHostRolloutReceipt(
        candidate_id=candidate_id,
        branch_name="",
        target_commit_sha=expected_commit_sha,
        previous_commit_sha=expected_commit_sha,
        previous_api_base=base,
        active_api_base=base if verified else "",
        active_commit_sha=(
            probe.attestation.engine_version_id
            if (verified and probe is not None and probe.attestation is not None)
            else ""
        ),
        status="recovered" if verified else "rollback_failed",
        rollback_parity_rate=parity,
        canary_rollback=probe,
        rollback_executed=True,
        rollback_verified=verified,
        reasons=tuple(reasons),
    )
    _persist_receipt(evidence_dir, receipt)
    return receipt


class HttpCanaryCommandDriver:
    """Concrete `SelfHostEngineDriver` using HTTP greedy canaries + shell lifecycle hooks."""

    def __init__(
        self,
        *,
        production_api_base: str,
        model: str,
        deploy_cmd: Sequence[str],
        switch_cmd: Sequence[str],
        rollback_cmd: Sequence[str],
        api_key: str = "",
        timeout_sec: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        candidate_repo: Path | None = None,
    ) -> None:
        self.production_api_base = production_api_base.rstrip("/")
        self.model = model
        self.deploy_cmd = tuple(deploy_cmd)
        self.switch_cmd = tuple(switch_cmd)
        self.rollback_cmd = tuple(rollback_cmd)
        self.api_key = api_key
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.transport = transport
        self.candidate_repo = candidate_repo
        self._last_canary_prompts: tuple[str, ...] = SelfHostRolloutConfig().canary_prompts

    def for_candidate_repo(self, repo: Path) -> HttpCanaryCommandDriver:
        actual = repo.resolve()
        if self.candidate_repo is not None and self.candidate_repo.resolve() != actual:
            raise ValueError("Configured rollout repository differs from the accepted repository")
        bound = copy(self)
        bound.candidate_repo = actual
        return bound

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _probe_version(self, client: httpx.Client, api_base: str) -> tuple[dict[str, str], dict[str, Any]]:
        if is_external_commercial_api_base(api_base):
            return {}, {}
        parsed = urlparse(api_base)
        if not parsed.scheme or not parsed.netloc:
            return {}, {}
        origin = f"{parsed.scheme}://{parsed.netloc}"
        auth_headers = {k: v for k, v in self._headers().items() if k.lower() == "authorization"}
        for url in (f"{origin}/version", f"{origin}/health"):
            try:
                resp = client.get(url, headers=auth_headers, timeout=min(5.0, self.timeout_sec))
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        return dict(resp.headers), data
            except Exception:
                continue
        return {}, {}

    def current_attestation(self) -> ProposerSessionAttestation:
        with httpx.Client(timeout=self.timeout_sec, transport=self.transport) as client:
            hdrs, probe = self._probe_version(client, self.production_api_base)
        return extract_proposer_attestation_from_http(
            proposer_backend="xengine",
            api_base=self.production_api_base,
            headers=hdrs,
            probe_payload=probe,
        )

    def probe_canary(
        self,
        api_base: str,
        prompts: Sequence[str],
    ) -> CanaryProbeResult:
        base = api_base.rstrip("/")
        if prompts:
            self._last_canary_prompts = tuple(prompts)
        outputs: list[str] = []
        latencies: list[float] = []
        tok_rates: list[float] = []
        ttfts: list[float] = []
        last_att: ProposerSessionAttestation | None = None
        observed_versions: set[str] = set()
        try:
            with httpx.Client(timeout=self.timeout_sec, transport=self.transport) as client:
                for prompt in prompts:
                    t0 = time.monotonic()
                    resp = client.post(
                        f"{base}/chat/completions",
                        headers=self._headers(),
                        json={
                            "model": self.model,
                            "temperature": 0.0,
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    resp.raise_for_status()
                    wall_s = max(1e-6, time.monotonic() - t0)
                    body = resp.json()
                    choices = body.get("choices") if isinstance(body, dict) else None
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                        raise RuntimeError("Canary response missing choices[0]")
                    text = str((choices[0].get("message") or {}).get("content") or "")
                    outputs.append(text)
                    latencies.append(wall_s)
                    # Per XEngine#129: require inline headers/body attestation on every completion
                    # response rather than backfilling from a separate /version probe.
                    att = extract_proposer_attestation_from_http(
                        proposer_backend="xengine",
                        api_base=base,
                        headers=resp.headers,
                        response_body=body,
                        propose_wall_s=wall_s,
                    )
                    last_att = att
                    if not att.is_verified_self_hosted:
                        return CanaryProbeResult(
                            ok=False,
                            api_base=base,
                            attestation=att,
                            outputs=tuple(outputs),
                            error=(
                                f"Unverified canary inference response: "
                                f"{att.attestation_error or 'missing inline engine/version/instance_id'}"
                            ),
                        )
                    observed_versions.add(att.engine_version_id)
                    if len(observed_versions) > 1:
                        return CanaryProbeResult(
                            ok=False,
                            api_base=base,
                            attestation=att.model_copy(
                                update={
                                    "endpoint_verified": False,
                                    "attestation_conflict": True,
                                    "attestation_error": f"Mixed versions during canary probe: {sorted(observed_versions)}",
                                }
                            ),
                            outputs=tuple(outputs),
                            error=f"Mixed serving versions during canary probe: {sorted(observed_versions)}",
                        )
                    if att.decode_tok_s is not None:
                        tok_rates.append(att.decode_tok_s)
                    if att.ttft_ms is not None:
                        ttfts.append(att.ttft_ms)
        except Exception as exc:
            return CanaryProbeResult(
                ok=False,
                api_base=base,
                attestation=last_att,
                outputs=tuple(outputs),
                error=str(exc),
            )
        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        mean_tok_s = round(sum(tok_rates) / len(tok_rates), 4) if tok_rates else None
        mean_ttft = round(sum(ttfts) / len(ttfts), 4) if ttfts else None
        return CanaryProbeResult(
            ok=True,
            api_base=base,
            attestation=last_att,
            outputs=tuple(outputs),
            mean_latency_s=round(mean_lat, 6),
            decode_tok_s=mean_tok_s,
            ttft_ms=mean_ttft,
        )

    def _run_hook(self, cmd: Sequence[str], extra_env: dict[str, str]) -> str:
        env = dict(os.environ)
        env.update(extra_env)
        if self.candidate_repo is not None:
            env["EVOLITH_ROLLOUT_REPO"] = str(self.candidate_repo)
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            env=env,
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:400]
            raise RuntimeError(f"Rollout hook exited {proc.returncode}: {detail}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return lines[-1] if lines else self.production_api_base

    def deploy_candidate(
        self,
        *,
        branch_name: str,
        commit_sha: str,
        candidate_id: str,
    ) -> str:
        return self._run_hook(
            self.deploy_cmd,
            {
                "EVOLITH_ROLLOUT_CANDIDATE_ID": candidate_id,
                "EVOLITH_ROLLOUT_BRANCH": branch_name,
                "EVOLITH_ROLLOUT_COMMIT_SHA": commit_sha,
                "EVOLITH_ROLLOUT_API_BASE": self.production_api_base,
            },
        ).rstrip("/")

    def switch_traffic(
        self,
        *,
        target_api_base: str,
        commit_sha: str,
        candidate_id: str,
    ) -> str:
        out = self._run_hook(
            self.switch_cmd,
            {
                "EVOLITH_ROLLOUT_CANDIDATE_ID": candidate_id,
                "EVOLITH_ROLLOUT_COMMIT_SHA": commit_sha,
                "EVOLITH_ROLLOUT_TARGET_API_BASE": target_api_base,
                "EVOLITH_ROLLOUT_API_BASE": self.production_api_base,
            },
        )
        live_base = (out or self.production_api_base).rstrip("/")
        self.production_api_base = live_base
        return live_base

    def rollback(
        self,
        *,
        previous_commit_sha: str,
        previous_api_base: str,
        reason: str,
    ) -> CanaryProbeResult:
        self._run_hook(
            self.rollback_cmd,
            {
                "EVOLITH_ROLLOUT_PREVIOUS_SHA": previous_commit_sha,
                "EVOLITH_ROLLOUT_PREVIOUS_API_BASE": previous_api_base,
                "EVOLITH_ROLLOUT_REASON": reason[:400],
            },
        )
        self.production_api_base = previous_api_base.rstrip("/")
        return self.probe_canary(previous_api_base, self._last_canary_prompts)

"""Trusted admission verdict: did an approved piecewise policy really execute on XEngine?

Consumes a cross-rank merged ``xengine.exec_audit.merged.v2`` report (see xengine
``worker/xengine_worker/exec_audit.py::merge_rank_audit_reports``) and decides
whether it is *evidence* that a policy executed on real requests on every
participating rank (EeroEternal/evolith#51, P0 joint item).

This module is trusted infrastructure, not an agent-editable reward. Every
negative control below fails closed to ``unverified`` / not promotable:

* ``zero_target_requests`` - the policy was loaded but no serving-stage step
  ever resolved a target operator (only registration / warmup / capture or no
  records at all).
* ``missing_participating_rank`` - the merge did not cover ranks
  ``0..world_size-1`` (or the report is a legacy rank-0-only merge).
* ``baseline_audit_only`` - no applied policy, ranks disagree on the policy, or
  every serving resolution fell back to / restated the incumbent default.

Additional fail-closed checks: executed backend differs from the resolved
backend (policy decided A but B ran), cross-rank divergence on a target op, and
regimes that were expected to hit a specific backend but did not.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from evolith.core.patch_safety import scan_banned_runtime_env

MERGED_AUDIT_SCHEMAS = frozenset({"xengine.exec_audit.merged.v2"})
SERVING_STAGE = "serving"

NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS = "zero_target_requests"
NEGATIVE_CONTROL_MISSING_RANK = "missing_participating_rank"
NEGATIVE_CONTROL_BASELINE_ONLY = "baseline_audit_only"
NEGATIVE_CONTROL_BANNED_ENV = "banned_simulation_env"


class ExpectedRegimeHit(BaseModel):
    """A pre-declared regime that must execute a specific backend on serving steps."""

    op_name: str
    regime: str
    expected_backend: str
    expect_rule_match: bool = True


class PolicyExecutionVerdict(BaseModel):
    verdict: Literal["verified", "unverified"]
    promotable: bool
    policy_id: str = ""
    world_size: int = 0
    ranks_merged: list[int] = Field(default_factory=list)
    negative_controls_triggered: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    serving_policy_calls_by_op: dict[str, int] = Field(default_factory=dict)
    serving_policy_calls_by_rank: dict[str, int] = Field(default_factory=dict)
    regime_backends: dict[str, list[str]] = Field(default_factory=dict)
    non_serving_stage_calls: dict[str, int] = Field(default_factory=dict)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def evaluate_policy_execution_evidence(
    merged_audit: Mapping[str, Any],
    *,
    expected_world_size: int,
    target_ops: Iterable[str],
    expected_policy_id: str = "",
    expected_regimes: Sequence[ExpectedRegimeHit] = (),
) -> PolicyExecutionVerdict:
    """Classify a merged exec-audit as verified policy execution or not (fail-closed)."""
    targets = {str(op) for op in target_ops if str(op)}
    reasons: list[str] = []
    controls: list[str] = []

    def _control(name: str, reason: str) -> None:
        if name not in controls:
            controls.append(name)
        reasons.append(reason)

    schema = str(merged_audit.get("schema_version", ""))
    if schema not in MERGED_AUDIT_SCHEMAS:
        _control(
            NEGATIVE_CONTROL_MISSING_RANK,
            f"audit schema {schema!r} is not a cross-rank merged report "
            f"(expected one of {sorted(MERGED_AUDIT_SCHEMAS)}); rank coverage unprovable",
        )
    if not targets:
        reasons.append("no target operators declared; nothing can be verified")

    world_size = _as_int(merged_audit.get("world_size"))
    ranks = sorted({_as_int(r, -1) for r in (merged_audit.get("ranks_merged") or ())})
    if expected_world_size <= 0:
        reasons.append("expected_world_size must be positive")
    if world_size != expected_world_size:
        _control(
            NEGATIVE_CONTROL_MISSING_RANK,
            f"audit world_size={world_size} != expected_world_size={expected_world_size}",
        )
    missing = sorted(set(range(max(expected_world_size, 0))) - set(ranks))
    if missing or merged_audit.get("rank_coverage_complete") is not True:
        _control(
            NEGATIVE_CONTROL_MISSING_RANK,
            f"rank coverage incomplete: ranks_merged={ranks} missing={missing}",
        )

    runtime_env_raw = merged_audit.get("runtime_env")
    if isinstance(runtime_env_raw, Mapping):
        banned_hits = scan_banned_runtime_env(runtime_env_raw, reject_any_presence=False)
        if banned_hits:
            _control(
                NEGATIVE_CONTROL_BANNED_ENV,
                f"[Evolith-Env-01] banned simulation env var(s) active in runtime_env: {banned_hits}",
            )
    rank_envs = merged_audit.get("runtime_env_by_rank")
    if isinstance(rank_envs, Mapping):
        for rk, env_map in sorted(rank_envs.items(), key=lambda kv: str(kv[0])):
            if isinstance(env_map, Mapping):
                rk_hits = scan_banned_runtime_env(env_map, reject_any_presence=False)
                if rk_hits:
                    _control(
                        NEGATIVE_CONTROL_BANNED_ENV,
                        f"[Evolith-Env-01] rank {rk} active banned simulation env var(s): {rk_hits}",
                    )

    policy = merged_audit.get("policy_audit")
    policy_map = policy if isinstance(policy, Mapping) else {}
    policy_id = str(policy_map.get("policy_id") or "")
    if not policy_map or not bool(policy_map.get("applied")):
        _control(
            NEGATIVE_CONTROL_BASELINE_ONLY,
            "no applied policy in audit (baseline-only or safe fallback: "
            f"{policy_map.get('fallback_reason') or 'policy_audit missing'})",
        )
    if merged_audit.get("policy_audit_consistent") is not True:
        _control(NEGATIVE_CONTROL_BASELINE_ONLY, "policy_audit differs across ranks")
    if expected_policy_id and policy_id != expected_policy_id:
        _control(
            NEGATIVE_CONTROL_BASELINE_ONLY,
            f"policy_id {policy_id!r} != expected {expected_policy_id!r}",
        )

    calls_by_op: dict[str, int] = {}
    calls_by_rank: dict[str, int] = {}
    regime_backends: dict[str, set[str]] = {}
    regime_matched: dict[str, bool] = {}
    non_serving: dict[str, int] = {}
    policy_specific_calls = 0
    resolutions = [
        r for r in (merged_audit.get("policy_resolutions") or ()) if isinstance(r, Mapping)
    ]
    for res in resolutions:
        op = str(res.get("op_name", ""))
        if op not in targets:
            continue
        stage = str(res.get("stage", ""))
        calls = _as_int(res.get("calls"))
        if stage != SERVING_STAGE:
            non_serving[stage or "unknown"] = non_serving.get(stage or "unknown", 0) + calls
            continue
        if calls <= 0:
            continue
        calls_by_op[op] = calls_by_op.get(op, 0) + calls
        for rk, c in (res.get("calls_by_rank") or {}).items():
            calls_by_rank[str(rk)] = calls_by_rank.get(str(rk), 0) + _as_int(c)
        resolved = str(res.get("resolved_backend", ""))
        default = str(res.get("default_backend", ""))
        executed = str(res.get("executed_backend", ""))
        matched = bool(res.get("rule_matched"))
        rkey = f"{op}|{res.get('regime', '')}"
        regime_backends.setdefault(rkey, set()).add(executed)
        regime_matched[rkey] = regime_matched.get(rkey, False) or matched
        if executed != resolved:
            reasons.append(
                f"{op} regime {res.get('regime')!r}: policy resolved {resolved!r} "
                f"but executed {executed!r} on ranks {res.get('ranks')}"
            )
        if matched and resolved and resolved != default and executed == resolved:
            policy_specific_calls += calls

    if not calls_by_op:
        _control(
            NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS,
            "no serving-stage policy resolutions for target ops "
            f"{sorted(targets)} (non-serving stages: {non_serving or 'none'})",
        )
    elif policy_specific_calls == 0:
        _control(
            NEGATIVE_CONTROL_BASELINE_ONLY,
            "every serving resolution fell back to or restated the incumbent default backend",
        )
    for op in sorted(targets - set(calls_by_op)):
        if calls_by_op:
            reasons.append(f"target op {op!r} has no serving-stage resolutions")
    if calls_by_op and expected_world_size > 0:
        silent = sorted(
            r for r in range(expected_world_size) if calls_by_rank.get(str(r), 0) <= 0
        )
        if silent:
            _control(
                NEGATIVE_CONTROL_MISSING_RANK,
                f"ranks {silent} recorded no serving-stage policy resolutions",
            )

    for div in merged_audit.get("dispatch_divergence") or ():
        if isinstance(div, Mapping) and str(div.get("op_name", "")) in targets:
            if str(div.get("stage", "")) == SERVING_STAGE:
                reasons.append(
                    f"cross-rank divergence on target op {div.get('op_name')!r}: "
                    f"{div.get('executed_by_rank')}"
                )

    for exp in expected_regimes:
        rkey = f"{exp.op_name}|{exp.regime}"
        got = regime_backends.get(rkey)
        if not got:
            reasons.append(f"expected regime {rkey!r} produced no serving-stage resolution")
            continue
        if got != {exp.expected_backend}:
            reasons.append(
                f"regime {rkey!r} executed {sorted(got)} but expected only "
                f"{exp.expected_backend!r}"
            )
        if regime_matched.get(rkey, False) != exp.expect_rule_match:
            reasons.append(
                f"regime {rkey!r} rule_matched={regime_matched.get(rkey, False)} "
                f"but expected {exp.expect_rule_match}"
            )

    verified = not reasons and not controls
    return PolicyExecutionVerdict(
        verdict="verified" if verified else "unverified",
        promotable=verified,
        policy_id=policy_id,
        world_size=world_size,
        ranks_merged=ranks,
        negative_controls_triggered=controls,
        reasons=reasons,
        serving_policy_calls_by_op=dict(sorted(calls_by_op.items())),
        serving_policy_calls_by_rank=dict(sorted(calls_by_rank.items(), key=lambda kv: int(kv[0]))),
        regime_backends={k: sorted(v) for k, v in sorted(regime_backends.items())},
        non_serving_stage_calls=dict(sorted(non_serving.items())),
    )

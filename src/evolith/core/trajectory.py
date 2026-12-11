"""Standardized `(State, Action, Receipt, Parent)` trajectory protocol (`evolith.trajectory.v1`).

Binds every Evolith optimization trial to its Evalith Receipt v1 verdict under a single
`candidate_id` / `run_id`, enabling both immediate Harness self-evolution (failure recall
& bandit scheduling) and one-click export to SFT / DPO / GRPO post-training datasets.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evolith.core.evalith_receipt import (
    EvalithLogprobDriftResult,
    EvalithReceiptV1,
    EvalithTelemetryAnomaly,
    EvalithVerdictStatus,
    EvalithVerdictV1,
)
from evolith.core.knowledge import scan_privacy_leaks


class TrajectoryState(BaseModel):
    """Observation context presented to the optimizer/harness before proposing a patch."""

    hardware: str
    tp_size: int = Field(ge=1)
    model: str
    engine: str
    suite_id: str
    upstream_sha: str = ""
    plane: str = "L1_KERNEL"
    bottleneck_summary: str = ""
    target_files: list[str] = Field(default_factory=list)
    file_contexts: dict[str, str] = Field(default_factory=dict)
    incumbent_run_id: str | None = None
    competitor_run_id: str | None = None


class TrajectoryAction(BaseModel):
    """Proposed diagnosis, reasoning chain, and concrete unified diff patch."""

    hypothesis: str = ""
    reasoning_trace: str = ""
    patch_diff: str = ""
    changed_files: list[str] = Field(default_factory=list)
    changed_lines: int = 0
    patch_sha256: str = ""


class TrajectoryFeedback(BaseModel):
    """Verifiable reward and full Evalith adjudication receipt for the proposed action."""

    verdict_status: Literal["ACCEPTED", "REJECTED", "INCONCLUSIVE"]
    scalar_reward: float
    gates_passed: bool
    failed_gate_ids: list[str] = Field(default_factory=list)
    logprob_drift: EvalithLogprobDriftResult | None = None
    telemetry_anomalies: list[EvalithTelemetryAnomaly] = Field(default_factory=list)
    weighted_tps_gain_pct: float | None = None
    geomean_gain: float = 0.0
    max_itl_p99_ms: float = 0.0
    worst_itl_p99_delta_pct: float | None = None
    failure_summary: str = ""
    reasons: list[str] = Field(default_factory=list)
    receipt: EvalithReceiptV1
    verdict: EvalithVerdictV1


class TrajectoryRecordV1(BaseModel):
    """Frozen `(State, Action, Receipt, Parent)` record for Harness evolution & RLVR."""

    schema_version: Literal["evolith.trajectory.v1"] = "evolith.trajectory.v1"
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    run_id: str
    candidate_id: str
    parent_candidate_id: str | None = None
    repair_of_failure: str = ""
    state: TrajectoryState
    action: TrajectoryAction
    feedback: TrajectoryFeedback


def compute_trajectory_reward(
    receipt: EvalithReceiptV1,
    verdict: EvalithVerdictV1,
) -> float:
    """Compute a bounded, fail-stop Hierarchical Verifiable Reward in [-1.0, 2.5]."""
    if not receipt.gates.passed:
        return -0.5
    if receipt.logprob_drift is not None and not receipt.logprob_drift.passed:
        return -0.5
    if verdict.telemetry_anomalies:
        return -0.25
    if verdict.status == EvalithVerdictStatus.REJECTED:
        return -0.2
    if verdict.status == EvalithVerdictStatus.INCONCLUSIVE:
        return 0.0

    # ACCEPTED: base +0.5 for clearing all fail-stop gates + smooth TPS gain term - ITL stall penalty.
    gain_pct = verdict.weighted_tps_gain_pct
    if gain_pct is None:
        gain_pct = verdict.geomean_gain * 100.0
    gain_bonus = min(2.0, max(0.0, gain_pct / 10.0))

    itl_deltas = [
        d.vs_incumbent_itl_p99_pct
        for d in verdict.deltas
        if d.vs_incumbent_itl_p99_pct is not None and d.candidate_itl_p99_ms >= 50.0
    ]
    worst_itl_delta = max(itl_deltas) if itl_deltas else 0.0
    itl_penalty = min(0.3, max(0.0, (worst_itl_delta - 10.0) / 100.0))
    return round(0.5 + gain_bonus - itl_penalty, 4)


def build_trajectory_record(
    *,
    candidate_id: str,
    receipt: EvalithReceiptV1,
    verdict: EvalithVerdictV1,
    patch_bytes: bytes = b"",
    changed_files: list[str] | None = None,
    changed_lines: int = 0,
    hypothesis: str = "",
    reasoning_trace: str = "",
    bottleneck_summary: str = "",
    file_contexts: dict[str, str] | None = None,
    upstream_sha: str = "",
    plane: str = "L1_KERNEL",
    incumbent_run_id: str | None = None,
    competitor_run_id: str | None = None,
    parent_candidate_id: str | None = None,
    repair_of_failure: str = "",
) -> TrajectoryRecordV1:
    """Assemble a complete `TrajectoryRecordV1` linking State, Action, Receipt, and Parent."""
    fp = receipt.fingerprint
    patch_diff = patch_bytes.decode("utf-8", errors="replace") if patch_bytes else ""
    patch_sha = hashlib.sha256(patch_bytes).hexdigest() if patch_bytes else ""
    files = list(changed_files or [])
    max_itl = max((sc.itl_p99_ms for sc in receipt.scenarios), default=0.0)
    itl_deltas = [
        d.vs_incumbent_itl_p99_pct
        for d in verdict.deltas
        if d.vs_incumbent_itl_p99_pct is not None
    ]
    worst_itl_delta = max(itl_deltas) if itl_deltas else None
    reward = compute_trajectory_reward(receipt, verdict)

    return TrajectoryRecordV1(
        run_id=receipt.run_id,
        candidate_id=candidate_id,
        parent_candidate_id=parent_candidate_id,
        repair_of_failure=repair_of_failure,
        state=TrajectoryState(
            hardware=fp.hardware,
            tp_size=fp.tp_size,
            model=fp.model,
            engine=fp.engine,
            suite_id=receipt.suite_id,
            upstream_sha=upstream_sha or fp.version,
            plane=plane,
            bottleneck_summary=bottleneck_summary,
            target_files=files,
            file_contexts=dict(file_contexts or {}),
            incumbent_run_id=incumbent_run_id,
            competitor_run_id=competitor_run_id,
        ),
        action=TrajectoryAction(
            hypothesis=hypothesis,
            reasoning_trace=reasoning_trace,
            patch_diff=patch_diff,
            changed_files=files,
            changed_lines=changed_lines,
            patch_sha256=patch_sha,
        ),
        feedback=TrajectoryFeedback(
            verdict_status=verdict.status.value,
            scalar_reward=reward,
            gates_passed=verdict.gates_passed,
            failed_gate_ids=list(receipt.gates.failed_case_ids),
            logprob_drift=receipt.logprob_drift,
            telemetry_anomalies=list(verdict.telemetry_anomalies),
            weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
            geomean_gain=verdict.geomean_gain,
            max_itl_p99_ms=round(max_itl, 2),
            worst_itl_p99_delta_pct=worst_itl_delta,
            failure_summary=verdict.failure_summary(),
            reasons=list(verdict.reasons),
            receipt=receipt,
            verdict=verdict,
        ),
    )


def save_trajectory_record(
    record: TrajectoryRecordV1,
    evidence_dir: Path,
    *,
    ledger_path: Path | None = None,
    enforce_privacy: bool = True,
) -> Path:
    """Persist `trajectory.v1.json` in `evidence_dir` and optionally append to JSONL ledger."""
    payload = record.model_dump_json(indent=2) + "\n"
    if enforce_privacy:
        leaks = scan_privacy_leaks(payload, f"trajectory:{record.candidate_id}")
        if leaks:
            raise ValueError(
                "[Evolith-Traj-Priv-01] Unsanitized trajectory rejected | "
                f"violations: {'; '.join(leaks)} | "
                "Fix: remove private IPs, credentials, or host paths from bottleneck/reasoning context."
            )

    evidence_dir.mkdir(parents=True, exist_ok=True)
    out_path = evidence_dir / "trajectory.v1.json"
    out_path.write_text(payload, encoding="utf-8")

    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
    return out_path


def load_trajectories(source: Path) -> list[TrajectoryRecordV1]:
    """Load `TrajectoryRecordV1` entries from a `.jsonl` ledger, single `.json`, or directory."""
    records: list[TrajectoryRecordV1] = []
    if source.is_dir():
        for fpath in sorted(source.rglob("trajectory.v1.json")):
            records.append(TrajectoryRecordV1.model_validate_json(fpath.read_text(encoding="utf-8")))
        return records

    raw = source.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("{") and "\n" in raw and not raw.endswith("}\n"):
        # Handle pretty-printed single JSON file vs JSONL
        try:
            records.append(TrajectoryRecordV1.model_validate_json(raw))
            return records
        except ValueError:
            pass
    for line in raw.splitlines():
        s = line.strip()
        if s:
            records.append(TrajectoryRecordV1.model_validate_json(s))
    return records


def _format_state_prompt(record: TrajectoryRecordV1) -> str:
    st = record.state
    lines = [
        f"Engine: {st.engine} ({st.upstream_sha}) | Model: {st.model} | Hardware: {st.hardware} (TP={st.tp_size})",
        f"Suite: {st.suite_id} | Plane: {st.plane}",
    ]
    if st.bottleneck_summary:
        lines.extend(["", "### Bottleneck Analysis", st.bottleneck_summary.strip()])
    if st.target_files:
        lines.append(f"\nTarget Files: {', '.join(st.target_files)}")
    if st.file_contexts:
        lines.append("\n### Relevant Source Context")
        for rel, snippet in sorted(st.file_contexts.items()):
            lines.append(f"#### `{rel}`\n```\n{snippet.strip()}\n```")
    lines.append(
        "\nPropose a grounded hypothesis and unified diff patch that improves throughput "
        "while preserving 100% Evalith correctness/APC/logprob gates and tail ITL p99."
    )
    return "\n".join(lines)


def _format_action_completion(record: TrajectoryRecordV1) -> str:
    act = record.action
    parts: list[str] = []
    if act.hypothesis:
        parts.append(f"### Hypothesis\n{act.hypothesis.strip()}")
    if act.reasoning_trace:
        parts.append(f"### Diagnosis\n{act.reasoning_trace.strip()}")
    if act.patch_diff:
        parts.append(f"### Patch\n```diff\n{act.patch_diff.strip()}\n```")
    return "\n\n".join(parts)


def export_sft_dataset(records: list[TrajectoryRecordV1], out_path: Path) -> int:
    """Export ACCEPTED trajectories (including multi-turn repairs) as OpenAI-messages JSONL."""
    by_id = {r.candidate_id: r for r in records}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            if rec.feedback.verdict_status != "ACCEPTED" or not rec.action.patch_diff.strip():
                continue
            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are Evolith, a measurement-first LLM inference kernel and serving "
                        "optimizer evaluated by the independent Evalith verifier."
                    ),
                }
            ]
            parent = by_id.get(rec.parent_candidate_id) if rec.parent_candidate_id else None
            if parent is not None and parent.feedback.verdict_status == "REJECTED":
                messages.append({"role": "user", "content": _format_state_prompt(parent)})
                messages.append({"role": "assistant", "content": _format_action_completion(parent)})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Evalith REJECTED the previous patch.\n"
                            f"Failure summary: {parent.feedback.failure_summary or rec.repair_of_failure}\n"
                            "Diagnose the root cause and provide a corrected unified diff."
                        ),
                    }
                )
                messages.append({"role": "assistant", "content": _format_action_completion(rec)})
            else:
                messages.append({"role": "user", "content": _format_state_prompt(rec)})
                messages.append({"role": "assistant", "content": _format_action_completion(rec)})

            row = {
                "messages": messages,
                "metadata": {
                    "candidate_id": rec.candidate_id,
                    "run_id": rec.run_id,
                    "parent_candidate_id": rec.parent_candidate_id,
                    "hardware": rec.state.hardware,
                    "tp_size": rec.state.tp_size,
                    "scalar_reward": rec.feedback.scalar_reward,
                    "weighted_tps_gain_pct": rec.feedback.weighted_tps_gain_pct,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_dpo_dataset(records: list[TrajectoryRecordV1], out_path: Path) -> int:
    """Export preference pairs (`chosen`=ACCEPTED vs `rejected`=REJECTED) as JSONL."""
    by_id = {r.candidate_id: r for r in records}
    by_regime: dict[tuple[str, int, str, str], list[TrajectoryRecordV1]] = {}
    for rec in records:
        if not rec.action.patch_diff.strip():
            continue
        key = (rec.state.hardware, rec.state.tp_size, rec.state.model, rec.state.suite_id)
        by_regime.setdefault(key, []).append(rec)

    pairs: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()

    # Priority 1: direct repair edges (rejected parent -> accepted child)
    for rec in records:
        if (
            rec.feedback.verdict_status == "ACCEPTED"
            and rec.action.patch_diff.strip()
            and rec.parent_candidate_id
        ):
            parent = by_id.get(rec.parent_candidate_id)
            if (
                parent is not None
                and parent.feedback.verdict_status == "REJECTED"
                and parent.action.patch_diff.strip()
            ):
                pair_key = (rec.candidate_id, parent.candidate_id)
                seen_pairs.add(pair_key)
                pairs.append(
                    {
                        "prompt": _format_state_prompt(rec),
                        "chosen": _format_action_completion(rec),
                        "rejected": _format_action_completion(parent),
                        "metadata": {
                            "pair_type": "direct_repair",
                            "chosen_candidate_id": rec.candidate_id,
                            "rejected_candidate_id": parent.candidate_id,
                            "chosen_reward": rec.feedback.scalar_reward,
                            "rejected_reward": parent.feedback.scalar_reward,
                            "rejected_reason": parent.feedback.failure_summary,
                        },
                    }
                )

    # Priority 2: same-regime accepted vs rejected trials
    for regime_recs in by_regime.values():
        accepted = [r for r in regime_recs if r.feedback.verdict_status == "ACCEPTED"]
        rejected = [r for r in regime_recs if r.feedback.verdict_status == "REJECTED"]
        for acc in accepted:
            for rej in rejected:
                pair_key = (acc.candidate_id, rej.candidate_id)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                pairs.append(
                    {
                        "prompt": _format_state_prompt(acc),
                        "chosen": _format_action_completion(acc),
                        "rejected": _format_action_completion(rej),
                        "metadata": {
                            "pair_type": "same_regime",
                            "chosen_candidate_id": acc.candidate_id,
                            "rejected_candidate_id": rej.candidate_id,
                            "chosen_reward": acc.feedback.scalar_reward,
                            "rejected_reward": rej.feedback.scalar_reward,
                            "rejected_reason": rej.feedback.failure_summary,
                        },
                    }
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(pairs)


def export_grpo_dataset(records: list[TrajectoryRecordV1], out_path: Path) -> int:
    """Export trajectories with structured verifiable reward ground-truth for GRPO/RLVR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            row = {
                "prompt": _format_state_prompt(rec),
                "completion": _format_action_completion(rec),
                "reward": rec.feedback.scalar_reward,
                "ground_truth": {
                    "candidate_id": rec.candidate_id,
                    "run_id": rec.run_id,
                    "parent_candidate_id": rec.parent_candidate_id,
                    "hardware": rec.state.hardware,
                    "tp_size": rec.state.tp_size,
                    "model": rec.state.model,
                    "suite_id": rec.state.suite_id,
                    "verdict_status": rec.feedback.verdict_status,
                    "gates_passed": rec.feedback.gates_passed,
                    "failed_gate_ids": rec.feedback.failed_gate_ids,
                    "weighted_tps_gain_pct": rec.feedback.weighted_tps_gain_pct,
                    "max_itl_p99_ms": rec.feedback.max_itl_p99_ms,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def summarize_recent_failures_for_harness(
    records: list[TrajectoryRecordV1],
    *,
    hardware: str | None = None,
    tp_size: int | None = None,
    limit: int = 5,
) -> str:
    """Distill recent rejected trajectories into compact negative-memory bullets for the Harness."""
    rejected: list[TrajectoryRecordV1] = []
    for rec in records:
        if rec.feedback.verdict_status != "REJECTED":
            continue
        if hardware is not None and rec.state.hardware != hardware:
            continue
        if tp_size is not None and rec.state.tp_size != tp_size:
            continue
        rejected.append(rec)

    recent = rejected[-max(1, limit) :]
    if not recent:
        return "No recent rejected trajectories for this hardware/TP regime."

    lines = ["### Recent Evalith-Rejected Trajectories (Do Not Repeat)"]
    for rec in reversed(recent):
        files = ", ".join(rec.action.changed_files) or "unknown"
        hyp = rec.action.hypothesis or "(no hypothesis)"
        reason = rec.feedback.failure_summary or "rejected"
        lines.append(
            f"- `{rec.candidate_id}` (`{rec.state.hardware}` `TP={rec.state.tp_size}`, "
            f"reward={rec.feedback.scalar_reward:+.2f}, files=`{files}`): "
            f"{hyp} -> **FAILED**: {reason}"
        )
    return "\n".join(lines) + "\n"

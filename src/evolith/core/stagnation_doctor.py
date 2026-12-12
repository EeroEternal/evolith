"""Stagnation Doctor & systematic baseline-drift diagnosis for autonomous RSI loops.

Monitors consecutive non-improving trials, detects systematic thermal/allocator baseline
drift (tightly clustered rejections below an optimistic outlier incumbent), identifies
saturated launch knobs or repeated dead-code/failure loops, and emits structured recovery
directives for the next proposal round.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import statistics
from typing import Any, Literal

from pydantic import BaseModel


class StagnationDiagnosis(BaseModel):
    """Structured recovery prescription emitted when an evolution loop stalls."""

    stagnated: bool = False
    no_gain_streak: int = 0
    root_cause_category: Literal[
        "healthy",
        "baseline_drift",
        "dead_code_loop",
        "param_saturated",
        "repeated_failure_cluster",
        "search_stagnation",
    ] = "healthy"
    recalibrate_accepted_baseline: bool = False
    banned_knobs: tuple[str, ...] = ()
    repeated_files: tuple[str, ...] = ()
    recommended_subtrack: str = ""
    next_round_directive: str = ""
    evidence_summary: str = ""

    def render_directive_markdown(self) -> str:
        if not self.stagnated:
            return ""
        lines = [
            f"### Stagnation Doctor Intervention (`{self.root_cause_category}`, streak={self.no_gain_streak})",
            f"- **Evidence**: {self.evidence_summary}",
            f"- **Directive**: {self.next_round_directive}",
        ]
        if self.recalibrate_accepted_baseline:
            lines.append(
                "- **Action**: Re-measure the current accepted incumbent baseline before rejecting further candidates."
            )
        if self.banned_knobs:
            lines.append(f"- **Avoid saturated knobs**: {', '.join(self.banned_knobs)}")
        if self.repeated_files:
            lines.append(f"- **Repeatedly stalled files**: {', '.join(self.repeated_files)}")
        if self.recommended_subtrack:
            lines.append(f"- **Recommended subtrack**: `{self.recommended_subtrack}`")
        return "\n".join(lines)


def detect_systematic_baseline_drift(
    history: Sequence[Mapping[str, Any]],
    accepted_val: float | None,
    *,
    direction: Literal["max", "min"] = "max",
    window: int = 6,
    min_rejected_samples: int = 4,
    min_drop_pct: float = 0.5,
    max_drop_pct: float = 5.8,
    max_cluster_spread_pct: float = 2.2,
) -> bool:
    """Return True if >=4 recent rejected runs cluster tightly (-5.8%..-0.5%) below baseline."""
    if not isinstance(accepted_val, (int, float)) or isinstance(accepted_val, bool):
        return False
    ref = float(accepted_val)
    if ref <= 0.0:
        return False

    recent = list(history)[-max(1, int(window)) :]
    measured_vals: list[float] = []
    for entry in recent:
        verdict = str(entry.get("verdict") or entry.get("status") or "").strip().lower()
        if verdict not in {"reject", "rejected", "verify_rejected", "screen_rejected"}:
            continue
        raw = entry.get("measured_primary")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0.0:
            measured_vals.append(float(raw))

    if len(measured_vals) < min_rejected_samples:
        return False

    rel_deltas = [
        ((ref / v) - 1.0) * 100.0 if direction == "min" else ((v / ref) - 1.0) * 100.0
        for v in measured_vals
    ]
    if not all(-max_drop_pct <= d <= -min_drop_pct for d in rel_deltas):
        return False
    mean_v = statistics.mean(measured_vals)
    spread_pct = ((max(measured_vals) - min(measured_vals)) / max(1e-6, mean_v)) * 100.0
    return spread_pct <= max_cluster_spread_pct


class StagnationDoctor:
    """Deterministic stagnation diagnoser for Evolith RSI loops."""

    def __init__(
        self,
        *,
        streak_threshold: int = 3,
        subtrack_rotation: Sequence[str] = (
            "kernel_epilogue_prologue_fusion",
            "decode_graph_overhead_reduction",
            "kv_prefix_and_scheduler_overlap",
            "collective_and_quantization_pipeline",
        ),
    ) -> None:
        self.streak_threshold = max(2, int(streak_threshold))
        self.subtrack_rotation = tuple(subtrack_rotation)

    @staticmethod
    def compute_no_gain_streak(history: Sequence[Mapping[str, Any]]) -> int:
        streak = 0
        for entry in reversed(history):
            status = str(entry.get("verdict") or entry.get("status") or "").strip().lower()
            if status in {"accept", "accepted"}:
                break
            streak += 1
        return streak

    def diagnose(
        self,
        history: Sequence[Mapping[str, Any]],
        *,
        accepted_val: float | None = None,
        direction: Literal["max", "min"] = "max",
    ) -> StagnationDiagnosis:
        streak = self.compute_no_gain_streak(history)
        if streak < self.streak_threshold:
            return StagnationDiagnosis(
                stagnated=False,
                no_gain_streak=streak,
                root_cause_category="healthy",
                evidence_summary=f"No-gain streak {streak} < threshold {self.streak_threshold}.",
            )

        recent = list(history)[-max(self.streak_threshold, 6) :]
        drift_suspected = detect_systematic_baseline_drift(
            history, accepted_val, direction=direction
        )

        file_counts: Counter[str] = Counter()
        knob_counts: Counter[str] = Counter()
        dead_edit_hits = 0
        failure_tags: Counter[str] = Counter()

        for entry in recent:
            for f in entry.get("changed_files") or ():
                if str(f).strip():
                    file_counts[str(f).strip()] += 1
            overrides = entry.get("launch_overrides")
            if isinstance(overrides, Mapping):
                for k in overrides:
                    knob_counts[str(k)] += 1
            reason = str(entry.get("reason") or entry.get("metric_delta") or "").lower()
            if "dead_edit" in reason or "dead_symbol" in reason or "0 runtime/graph calls" in reason:
                dead_edit_hits += 1
            if "logprob" in reason or "parity" in reason or "bit_exact" in reason:
                failure_tags["correctness_or_parity"] += 1
            elif "oom" in reason or "memory" in reason:
                failure_tags["oom_memory"] += 1
            elif "itl" in reason or "ttft" in reason or "tpot" in reason or "regress" in reason:
                failure_tags["latency_or_tps_regression"] += 1
            elif "compile" in reason or "syntax" in reason or "guard" in reason:
                failure_tags["local_guard_or_compile"] += 1

        repeated_files = tuple(f for f, c in file_counts.most_common(3) if c >= 2)
        banned_knobs = tuple(k for k, c in knob_counts.most_common(4) if c >= 2)
        subtrack = self.subtrack_rotation[len(history) % len(self.subtrack_rotation)]

        if drift_suspected:
            return StagnationDiagnosis(
                stagnated=True,
                no_gain_streak=streak,
                root_cause_category="baseline_drift",
                recalibrate_accepted_baseline=True,
                banned_knobs=banned_knobs,
                repeated_files=repeated_files,
                recommended_subtrack=subtrack,
                next_round_directive=(
                    "Recent rejected measurements cluster tightly below the recorded incumbent. "
                    "Recalibrate the accepted baseline on the current host before discarding new ideas."
                ),
                evidence_summary=(
                    f"{streak} consecutive non-improving rounds with systematic baseline drift detected."
                ),
            )

        if dead_edit_hits >= 2:
            return StagnationDiagnosis(
                stagnated=True,
                no_gain_streak=streak,
                root_cause_category="dead_code_loop",
                banned_knobs=banned_knobs,
                repeated_files=repeated_files,
                recommended_subtrack=subtrack,
                next_round_directive=(
                    "Multiple recent trials modified dead/unexecuted symbols. Inspect live hotpath "
                    "profiles and target only methods with non-zero runtime/graph call counts."
                ),
                evidence_summary=f"{dead_edit_hits} dead-symbol rejections in the last {len(recent)} rounds.",
            )

        if banned_knobs and not repeated_files:
            return StagnationDiagnosis(
                stagnated=True,
                no_gain_streak=streak,
                root_cause_category="param_saturated",
                banned_knobs=banned_knobs,
                repeated_files=repeated_files,
                recommended_subtrack=subtrack,
                next_round_directive=(
                    f"Launch flags {list(banned_knobs)} are saturated without gain. Stop flag sweeps "
                    "and synthesize a focused in-engine kernel, graph, or scheduler patch (<=2 files)."
                ),
                evidence_summary=f"Repeated rejected launch overrides: {dict(knob_counts)}.",
            )

        if failure_tags:
            top_tag, top_count = failure_tags.most_common(1)[0]
            if top_count >= 2:
                return StagnationDiagnosis(
                    stagnated=True,
                    no_gain_streak=streak,
                    root_cause_category="repeated_failure_cluster",
                    banned_knobs=banned_knobs,
                    repeated_files=repeated_files,
                    recommended_subtrack=subtrack,
                    next_round_directive=(
                        f"Repeated `{top_tag}` failures ({top_count}/{len(recent)} rounds). "
                        "Isolate a single variable per trial and switch optimization subtrack."
                    ),
                    evidence_summary=f"Dominant failure cluster: {top_tag} ({top_count}x).",
                )

        return StagnationDiagnosis(
            stagnated=True,
            no_gain_streak=streak,
            root_cause_category="search_stagnation",
            banned_knobs=banned_knobs,
            repeated_files=repeated_files,
            recommended_subtrack=subtrack,
            next_round_directive=(
                f"Observed {streak} consecutive non-improving trials. Rotate away from repeated "
                f"files {list(repeated_files)} toward `{subtrack}` with a minimal single-hypothesis patch."
            ),
            evidence_summary=f"{streak} consecutive non-improving rounds; rotating subtrack to {subtrack}.",
        )

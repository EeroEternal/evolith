"""Evening Gate Promoter — monotonic-hardening meta-evolution (Issue #7 AV-4).

Scans historical candidate outcomes from the append-only archive, clusters
recurring expensive remote Screen/Verify failures, and validates candidate `<1s`
local static guards under a strict monotonic-hardening contract:
  1. Must catch >= 1 historical remote failure (non-vacuous).
  2. Must pass 100% of historical accepted candidates (zero false positives).
  3. Never modifies or weakens final Verify admission gates (`AGENTS.md`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable


@dataclass(frozen=True)
class HistoricalPatchSample:
    candidate_id: str
    status: str  # "accepted" | "screen_failed" | "verify_failed" | "local_rejected"
    failure_reason: str
    patch_text: str


@dataclass(frozen=True)
class FailureCluster:
    signature: str
    count: int
    candidate_ids: tuple[str, ...]
    sample_reason: str


@dataclass(frozen=True)
class GatePromotionVerdict:
    rule_id: str
    promoted: bool
    failures_caught: tuple[str, ...]
    accepted_false_positives: tuple[str, ...]
    reason: str


_FAILURE_SIGNATURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cuda_oom", re.compile(r"OutOfMemoryError|CUDA out of memory|OOM", re.IGNORECASE)),
    ("int32_index", re.compile(r"Expected a long tensor for index|index_copy_.*int32", re.IGNORECASE)),
    ("where_scalar_out", re.compile(r"where\(\): argument 'other'.*not int|scalar.*out=", re.IGNORECASE)),
    ("triton_recomp", re.compile(r"triton_recompilations\s*[>=]\s*[1-9]|recompilation", re.IGNORECASE)),
    ("parity_drift", re.compile(r"exact_token_match_rate|greedy.*mismatch|logit_drift", re.IGNORECASE)),
    ("kv_leak", re.compile(r"idle_kv_cache_usage|LedgerViolation|KV.*leak", re.IGNORECASE)),
    ("rust_panic", re.compile(r"panicked at|unwrap\(\)", re.IGNORECASE)),
)


def classify_failure_signature(failure_reason: str) -> str:
    text = failure_reason.strip()
    for name, pattern in _FAILURE_SIGNATURES:
        if pattern.search(text):
            return name
    return "other_remote_failure"


def cluster_remote_failures(
    samples: list[HistoricalPatchSample],
    *,
    min_count: int = 1,
) -> list[FailureCluster]:
    """Group historical remote Screen/Verify failures by normalized failure signature."""
    grouped: dict[str, list[HistoricalPatchSample]] = {}
    for s in samples:
        if s.status not in {"screen_failed", "verify_failed"}:
            continue
        sig = classify_failure_signature(s.failure_reason)
        grouped.setdefault(sig, []).append(s)

    clusters: list[FailureCluster] = []
    for sig, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(items) < min_count:
            continue
        clusters.append(
            FailureCluster(
                signature=sig,
                count=len(items),
                candidate_ids=tuple(i.candidate_id for i in items),
                sample_reason=items[0].failure_reason,
            )
        )
    return clusters


def evaluate_monotonic_guard_promotion(
    rule_id: str,
    guard_fn: Callable[[str], bool],
    samples: list[HistoricalPatchSample],
) -> GatePromotionVerdict:
    """Validate whether a candidate `<1s` static guard (`guard_fn(patch_text) -> blocked`)
    satisfies monotonic hardening against archived history.

    Returns `promoted=True` iff the guard blocks >= 1 historical remote failure AND
    produces ZERO false positives on all historical `accepted` candidates.
    """
    caught: list[str] = []
    false_positives: list[str] = []

    for s in samples:
        blocked = bool(guard_fn(s.patch_text))
        if s.status == "accepted" and blocked:
            false_positives.append(s.candidate_id)
        elif s.status in {"screen_failed", "verify_failed"} and blocked:
            caught.append(s.candidate_id)

    if false_positives:
        return GatePromotionVerdict(
            rule_id=rule_id,
            promoted=False,
            failures_caught=tuple(caught),
            accepted_false_positives=tuple(false_positives),
            reason=(
                f"[AV-4-REJECT] Guard `{rule_id}` false-positived on {len(false_positives)} "
                f"accepted incumbent(s): {false_positives}"
            ),
        )
    if not caught:
        return GatePromotionVerdict(
            rule_id=rule_id,
            promoted=False,
            failures_caught=(),
            accepted_false_positives=(),
            reason=f"[AV-4-REJECT] Guard `{rule_id}` caught 0 historical remote failures (vacuous guard)",
        )
    return GatePromotionVerdict(
        rule_id=rule_id,
        promoted=True,
        failures_caught=tuple(caught),
        accepted_false_positives=(),
        reason=(
            f"[AV-4-PROMOTE] Guard `{rule_id}` caught {len(caught)} historical remote failure(s) "
            "with 0 false positives on accepted incumbents"
        ),
    )

"""Explicit 3-Branch Tree Search for Autonomous RSI (`P0-2`).

Upgrades parent/candidate scheduling from linear greedy restarts to a bounded
three-branch search policy anchored strictly to the Frozen Approved Incumbent:
1. ``AUTO_COMPOSE``: Combines unattempted closure-orthogonal near-miss stepping
   stones (`+1.5%..+2.99%`, 100% greedy parity) with zero LLM proposer cost.
2. ``SURGICAL_REPAIR``: Pre-populates an isolated proposer sandbox with a
   promising candidate that hit a single repairable boundary (VRAM ceiling,
   Triton recompilation/register spill, single-tier/regime regression, or
   complexity/near-miss threshold), bounded by ``max_repairs_per_candidate``,
   while still evaluating final speedup against the Frozen Approved Incumbent.
3. ``EXPLORE``: Opens a fresh bottleneck/campaign exploration branch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from enum import Enum
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict

from evolith.core.surface import TargetSurface, default_xengine_surface
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.composer import select_and_compose_best_stepping_stone_pair
from evolith.xengine.task import CandidateStatus, PatchStats
from evolith.xengine.workspace import classify_plane

_NON_REPAIRABLE_TOKENS: tuple[str, ...] = (
    "exact_token_match_rate",
    "exact match is not 100%",
    "violated cross-mode invariance",
    "logit drift",
    "mismatch",
    "coordinator-pinned spec file",
    "outside allowed_roots",
    "forbidden path",
    "no source diff",
    "syntaxerror",
    "premise 2-strike",
    "[evolith-tree-01]",
)

_VRAM_TOKENS: tuple[str, ...] = (
    "out of memory",
    "cuda_oom",
    "exceeds max_vram_used_mib",
    "peak vram",
)

_RECOMPILATION_OR_SPILL_TOKENS: tuple[str, ...] = (
    "triton_recompilations",
    "triton recompilations",
    "register spill gate failed",
)

_PTX_OR_BOUNDARY_WITNESS_TOKENS: tuple[str, ...] = (
    "[evolith-ptx-",
    "[evolith-canary-01]",
    "[evolith-canary-02]",
    "[evolith-tl-04]",
    "[evolith-tl-05]",
    "[evolith-tl-06]",
    "[evolith-drift-",
    "[evolith-cert-",
    "[evolith-surf-",
    "ptx_64bit_global_offset_safety",
    "ptx_mbarrier_elect_sync_discipline",
)


class TreeBranchKind(str, Enum):
    AUTO_COMPOSE = "auto_compose"
    SURGICAL_REPAIR = "surgical_repair"
    EXPLORE = "explore"


class SurgicalRepairCategory(str, Enum):
    VRAM_BOUNDARY = "vram_boundary"
    RECOMPILATION_OR_SPILL = "recompilation_or_spill"
    PTX_OR_BOUNDARY_WITNESS = "ptx_or_boundary_witness"
    NEAR_MISS_GAIN = "near_miss_gain"
    REGIME_OR_TIER_REGRESSION = "regime_or_tier_regression"
    COMPLEXITY_PENALTY = "complexity_penalty"


class SurgicalRepairTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    generation: int
    niche_key: str
    category: SurgicalRepairCategory
    status: str
    screen_gain: float
    geomean_gain: float
    changed_lines: int
    changed_files: tuple[str, ...]
    hypothesis: str
    metric_delta: str
    failure_reason: str
    patch_bytes: bytes
    repairs_already_used: int = 0


class AutoComposeTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    composition_key: str
    left_id: str
    right_id: str
    left_gain: float
    right_gain: float
    additive_gain_estimate: float
    combined_loc: int
    changed_files: tuple[str, ...]
    hypothesis: str
    composed_patch: bytes


class TreeBranchPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: TreeBranchKind
    rationale: str
    compose_target: AutoComposeTarget | None = None
    repair_target: SurgicalRepairTarget | None = None

    def to_evidence_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "kind": self.kind.value,
            "rationale": self.rationale,
        }
        if self.compose_target is not None:
            ct = self.compose_target
            payload["compose_target"] = {
                "composition_key": ct.composition_key,
                "left_id": ct.left_id,
                "right_id": ct.right_id,
                "left_gain": round(ct.left_gain, 6),
                "right_gain": round(ct.right_gain, 6),
                "additive_gain_estimate": round(ct.additive_gain_estimate, 6),
                "combined_loc": ct.combined_loc,
                "changed_files": list(ct.changed_files),
                "hypothesis": ct.hypothesis,
                "composed_patch_sha256": hashlib.sha256(ct.composed_patch).hexdigest(),
            }
        if self.repair_target is not None:
            rt = self.repair_target
            payload["repair_target"] = {
                "candidate_id": rt.candidate_id,
                "generation": rt.generation,
                "niche_key": rt.niche_key,
                "category": rt.category.value,
                "status": rt.status,
                "screen_gain": round(rt.screen_gain, 6),
                "geomean_gain": round(rt.geomean_gain, 6),
                "changed_lines": rt.changed_lines,
                "changed_files": list(rt.changed_files),
                "hypothesis": rt.hypothesis,
                "metric_delta": rt.metric_delta,
                "failure_reason": rt.failure_reason,
                "repairs_already_used": rt.repairs_already_used,
                "seed_patch_sha256": hashlib.sha256(rt.patch_bytes).hexdigest(),
            }
        return payload


def _path_is_allowed(path: str, allowed_roots: tuple[str, ...]) -> bool:
    cand = PurePosixPath(path)
    for root in allowed_roots:
        allowed = PurePosixPath(root)
        if cand == allowed or allowed in cand.parents:
            return True
    return False


def _extract_changed_files_from_row(row: dict[str, object], patch_bytes: bytes) -> tuple[str, ...]:
    raw = row.get("changed_files")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                return tuple(sorted({str(x) for x in parsed if str(x).strip()}))
        except ValueError:
            pass
    files: set[str] = set()
    for line in patch_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith("+++ b/"):
            files.add(line[6:].strip())
    return tuple(sorted(files))


def compute_patch_stats_from_diff(
    patch_bytes: bytes,
    *,
    allowed_roots: tuple[str, ...],
    max_changed_lines: int,
    kernel_backend_dir: str | None = None,
) -> PatchStats:
    """Compute validated `PatchStats` directly from a unified git diff."""
    if not patch_bytes.strip():
        raise ValueError("Composed patch produced no source diff")
    files: set[str] = set()
    changed_lines = 0
    for line in patch_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith("+++ b/"):
            files.add(line[6:].strip())
        elif line.startswith("+") and not line.startswith("+++"):
            changed_lines += 1
        elif line.startswith("-") and not line.startswith("---"):
            changed_lines += 1
    sorted_files = tuple(sorted(files))
    for path in sorted_files:
        if not _path_is_allowed(path, allowed_roots):
            raise ValueError(f"Candidate modifies forbidden path: {path}")
    if changed_lines > max_changed_lines:
        raise ValueError(
            f"Candidate has {changed_lines} changed lines; limit is {max_changed_lines}"
        )
    return PatchStats(
        patch=patch_bytes,
        changed_lines=changed_lines,
        changed_files=sorted_files,
        plane=classify_plane(sorted_files, kernel_backend_dir=kernel_backend_dir),
    )


def compute_working_tree_digest(root: Path, *, allowed_roots: tuple[str, ...]) -> str:
    """Compute a deterministic SHA256 over all files inside `allowed_roots` under `root`."""
    hasher = hashlib.sha256()
    seen: set[str] = set()
    for rel in sorted(allowed_roots):
        target = root / rel
        if target.is_file():
            candidates = [target]
        elif target.is_dir():
            candidates = sorted(p for p in target.rglob("*") if p.is_file())
        else:
            continue
        for file_path in candidates:
            rel_posix = file_path.relative_to(root).as_posix()
            if rel_posix in seen or "__pycache__" in file_path.parts:
                continue
            seen.add(rel_posix)
            data = file_path.read_bytes()
            hasher.update(rel_posix.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(len(data).to_bytes(8, "big"))
            hasher.update(data)
    return hasher.hexdigest()


def classify_surgical_repair_reason(
    status: str,
    failure_reason: str,
    *,
    screen_gain: float = 0.0,
    geomean_gain: float = 0.0,
) -> SurgicalRepairCategory | None:
    """Return a `SurgicalRepairCategory` if the failure represents a bounded single-issue stumble."""
    allowed_statuses = {
        CandidateStatus.SCREEN_REJECTED.value,
        CandidateStatus.VERIFY_REJECTED.value,
        CandidateStatus.LOCAL_REJECTED.value,
    }
    if status not in allowed_statuses:
        return None
    low = failure_reason.lower().strip()
    if not low:
        return None
    if any(tok in low for tok in _PTX_OR_BOUNDARY_WITNESS_TOKENS):
        return SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS
    if any(tok in low for tok in _NON_REPAIRABLE_TOKENS):
        return None
    if any(tok in low for tok in _VRAM_TOKENS):
        return SurgicalRepairCategory.VRAM_BOUNDARY
    if any(tok in low for tok in _RECOMPILATION_OR_SPILL_TOKENS):
        return SurgicalRepairCategory.RECOMPILATION_OR_SPILL

    if status not in {
        CandidateStatus.SCREEN_REJECTED.value,
        CandidateStatus.VERIFY_REJECTED.value,
    }:
        return None
    best_gain = max(geomean_gain, screen_gain)
    if best_gain < 0.01:
        return None
    if "occam's razor complexity gate failed" in low:
        return SurgicalRepairCategory.COMPLEXITY_PENALTY
    if (
        "regressed" in low
        or "exceeds max_p99_itl_ms" in low
        or "exceeds max_ttft_ms" in low
        or "_guard=" in low
    ):
        return SurgicalRepairCategory.REGIME_OR_TIER_REGRESSION
    if (
        "below required minimum" in low
        or "paired round mean gain" in low
        or "below min_" in low
    ):
        return SurgicalRepairCategory.NEAR_MISS_GAIN
    return None


def find_surgical_repair_target(
    archive: XEngineArchive,
    *,
    upstream_sha: str = "",
    parent_id: str | None = None,
    blocked_niches: Collection[str] = (),
    max_repairs_per_candidate: int = 1,
    allowed_roots_filter: tuple[str, ...] | None = None,
    exclude_candidate_id: str | None = None,
) -> SurgicalRepairTarget | None:
    """Select the highest-priority un-exhausted candidate eligible for Surgical Repair."""
    if max_repairs_per_candidate <= 0:
        return None
    blocked_set = set(blocked_niches)
    repair_counts = archive.repair_attempt_counts(
        upstream_sha=upstream_sha,
        parent_id=parent_id,
        exclude_candidate_id=exclude_candidate_id,
    )
    ranked: list[tuple[float, int, SurgicalRepairTarget]] = []
    for row in archive.tree_candidates():
        cid = str(row.get("candidate_id") or "")
        if not cid or (exclude_candidate_id and cid == exclude_candidate_id):
            continue
        row_up = str(row.get("upstream_sha") or "")
        if upstream_sha and row_up and row_up != upstream_sha:
            continue
        if (row.get("parent_id") or None) != parent_id:
            continue
        origin = str(row.get("origin") or "proposer")
        if origin == TreeBranchKind.SURGICAL_REPAIR.value:
            continue
        used_repairs = repair_counts.get(cid, 0)
        if used_repairs >= max_repairs_per_candidate:
            continue
        niche = str(row.get("niche_key") or "").strip()
        if niche in blocked_set:
            continue
        raw_patch = row.get("patch")
        if not isinstance(raw_patch, (bytes, bytearray)) or not raw_patch:
            continue
        patch_bytes = bytes(raw_patch)
        files = _extract_changed_files_from_row(row, patch_bytes)
        if not files:
            continue
        if allowed_roots_filter is not None and not all(
            _path_is_allowed(f, allowed_roots_filter) for f in files
        ):
            continue
        status = str(row.get("status") or "")
        reason = str(row.get("failure_reason") or "")
        screen_gain = float(row.get("screen_gain") or 0.0)
        geomean_gain = float(row.get("geomean_gain") or 0.0)
        category = classify_surgical_repair_reason(
            status,
            reason,
            screen_gain=screen_gain,
            geomean_gain=geomean_gain,
        )
        if category is None:
            continue
        priority_gain = max(geomean_gain, screen_gain)
        if priority_gain <= 0.0 and category in {
            SurgicalRepairCategory.VRAM_BOUNDARY,
            SurgicalRepairCategory.RECOMPILATION_OR_SPILL,
            SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS,
        }:
            priority_gain = 0.015
        generation = int(row.get("generation") or 0)
        ranked.append(
            (
                priority_gain,
                generation,
                SurgicalRepairTarget(
                    candidate_id=cid,
                    generation=generation,
                    niche_key=niche or "(plane=auto,target=deepseek_v41)",
                    category=category,
                    status=status,
                    screen_gain=screen_gain,
                    geomean_gain=geomean_gain,
                    changed_lines=int(row.get("changed_lines") or 0),
                    changed_files=files,
                    hypothesis=str(row.get("hypothesis") or ""),
                    metric_delta=str(row.get("metric_delta") or ""),
                    failure_reason=reason,
                    patch_bytes=patch_bytes,
                    repairs_already_used=used_repairs,
                ),
            )
        )
    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return ranked[0][2]


def select_next_tree_branch(
    archive: XEngineArchive,
    base_dir: Path,
    *,
    upstream_sha: str = "",
    parent_id: str | None = None,
    blocked_niches: Collection[str] = (),
    max_changed_lines: int = 300,
    max_repairs_per_candidate: int = 1,
    compose_min_gain: float = 0.015,
    compose_max_gain: float = 0.0299,
    allowed_roots_filter: tuple[str, ...] | None = None,
    exclude_candidate_id: str | None = None,
    surface: TargetSurface | None = None,
) -> TreeBranchPlan:
    """Deterministically select the next RSI tree-search branch (`Auto-Compose` -> `Surgical Repair` -> `Explore`)."""
    active_surface = surface or default_xengine_surface()
    attempted_keys = archive.attempted_composition_keys(
        upstream_sha=upstream_sha,
        parent_id=parent_id,
    )
    composed = select_and_compose_best_stepping_stone_pair(
        archive,
        base_dir,
        upstream_sha=upstream_sha,
        parent_id=parent_id,
        min_gain=compose_min_gain,
        max_gain=compose_max_gain,
        max_combined_loc=max_changed_lines,
        attempted_keys=attempted_keys,
        surface=active_surface,
    )
    if composed is not None:
        all_files = tuple(sorted({*composed.pair.left_files, *composed.pair.right_files}))
        if allowed_roots_filter is None or all(
            _path_is_allowed(f, allowed_roots_filter) for f in all_files
        ):
            return TreeBranchPlan(
                kind=TreeBranchKind.AUTO_COMPOSE,
                rationale=(
                    f"selected closure-orthogonal stepping-stone composition `{composed.composition_key}` "
                    f"(estimated gain +{composed.pair.additive_gain_estimate * 100:.2f}%)"
                ),
                compose_target=AutoComposeTarget(
                    composition_key=composed.composition_key,
                    left_id=composed.pair.left_id,
                    right_id=composed.pair.right_id,
                    left_gain=composed.pair.left_gain,
                    right_gain=composed.pair.right_gain,
                    additive_gain_estimate=composed.pair.additive_gain_estimate,
                    combined_loc=composed.pair.combined_loc,
                    changed_files=all_files,
                    hypothesis=composed.hypothesis,
                    composed_patch=composed.composed_patch,
                ),
            )

    repair_target = find_surgical_repair_target(
        archive,
        upstream_sha=upstream_sha,
        parent_id=parent_id,
        blocked_niches=blocked_niches,
        max_repairs_per_candidate=max_repairs_per_candidate,
        allowed_roots_filter=allowed_roots_filter,
        exclude_candidate_id=exclude_candidate_id,
    )
    if repair_target is not None:
        return TreeBranchPlan(
            kind=TreeBranchKind.SURGICAL_REPAIR,
            rationale=(
                f"selected surgical repair on `{repair_target.candidate_id}` "
                f"(category={repair_target.category.value}, "
                f"gain={max(repair_target.geomean_gain, repair_target.screen_gain):+.2%})"
            ),
            repair_target=repair_target,
        )

    return TreeBranchPlan(
        kind=TreeBranchKind.EXPLORE,
        rationale="no unattempted orthogonal pair or eligible surgical-repair target; opening fresh exploration branch",
    )


_CATEGORY_PLAYBOOK_ADVICE: dict[SurgicalRepairCategory, str] = {
    SurgicalRepairCategory.VRAM_BOUNDARY: (
        "Shrink transient ring/staging buffer capacity, page pool reservation, or workspace alignment "
        "so peak VRAM fits strictly under budget while keeping the fast path intact."
    ),
    SurgicalRepairCategory.RECOMPILATION_OR_SPILL: (
        "Eliminate dynamic tensor shape/stride specialization (`TRITON_RECOMPILATIONS == 0`) or lower "
        "`num_stages` / `num_warps` / live accumulator registers so ptxas local-memory spills drop to zero."
    ),
    SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS: (
        "Fix the exact PTX/canary/numerical witness cited above in place using minimal-cycle hardware idioms: "
        "widen 32-bit row/stride multiplications to 64-bit (`int64_t` / `tl.int64`) before global pointer addition; "
        "add exact tail/head bounds predicates (`row < M_valid && col < D_valid`); guard `-inf` online max updates; "
        "and repair synchronization using Lachesis's zero/minimal-cost hierarchy — `tcgen05.fence::{before,after}_thread_sync` "
        "(0-cycle NOP), `fence.acquire.cta` (+1 cycle, avoiding `.cluster`/`.gpu` `CCTL.IVALL` L1 flushes that slow L1 tables 2.6x-4.0x) "
        "or `fence.sc.cta` (+6-8 cycles when bulk store reads are pending), `fence.proxy.async.shared::cta` after `wait_group.read`, "
        "`elect.sync` (never `%laneid == 0`) for single-lane TMA tensor stores, all-lane `[FULL]` mbarrier re-acquire hoisted "
        "outside `elect.sync` (`E-reacquire`) with a single total-byte `expect_tx` per phase (`D-TXP`), FP32 deterministic "
        "tree reductions without cross-CTA FP `atomic_add`, and global writes confined strictly to declared output buffers."
    ),
    SurgicalRepairCategory.REGIME_OR_TIER_REGRESSION: (
        "Guard the new kernel/scheduler path behind an explicit batch-size or token-count dispatch threshold "
        "so low-concurrency / secondary regimes fall back cleanly with zero regression."
    ),
    SurgicalRepairCategory.COMPLEXITY_PENALTY: (
        "Prune redundant helpers, dead branches, or verbose scaffolding so total diff LOC vs Frozen Incumbent "
        "fits within `complexity_free_lines` without losing throughput."
    ),
    SurgicalRepairCategory.NEAR_MISS_GAIN: (
        "Preserve the existing positive-gain mechanism already present in the working tree and tighten the "
        "remaining host/launch/synchronization overhead on the same hot path to clear the acceptance bar."
    ),
}


def build_surgical_repair_prompt_section(target: SurgicalRepairTarget) -> str:
    """Render the Playbook Law-10 Surgical Repair brief for `_prompt(...)`."""
    diff_preview = target.patch_bytes.decode("utf-8", errors="replace")
    if len(diff_preview) > 3000:
        diff_preview = diff_preview[:3000] + "\n# ... [seed diff preview truncated] ..."
    advice = _CATEGORY_PLAYBOOK_ADVICE[target.category]
    files_str = ", ".join(target.changed_files)
    return (
        "\n=== SURGICAL REPAIR BRANCH (Playbook Law 10: Probe -> Stumble -> Surgical Fix) ===\n"
        f"- Repair Target Candidate: `{target.candidate_id}` (gen={target.generation}, status={target.status}, category={target.category.value})\n"
        f"- Original Hypothesis: {target.hypothesis}\n"
        f"- Pre-Seeded Files ({target.changed_lines} LOC vs Frozen Incumbent): {files_str}\n"
        f"- Measured Telemetry / Delta: {target.metric_delta or 'unmeasured (failed at boundary)'}\n"
        f"- Exact Single-Boundary Failure to Fix: {target.failure_reason}\n"
        f"- Surgical Action Required: {advice}\n"
        "- IMPORTANT: Your workspace ALREADY has the candidate diff below pre-applied on top of the Frozen Approved Incumbent. "
        "Modify the existing pre-seeded code in place with a focused surgical edit (you MUST change at least one allowlisted file; "
        "do NOT leave the workspace unchanged and do NOT rewrite from scratch). Final verification still compares against the Frozen Approved Incumbent.\n"
        f"```diff\n{diff_preview.rstrip()}\n```\n"
    )

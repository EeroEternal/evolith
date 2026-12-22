"""Orthogonal Stepping-Stone Composer, Scout Probe Guard & Evening Gate Analyzer.

Implements Phase-3 autonomous evolution capabilities for Evolith × xengine:
1. ``find_orthogonal_stepping_stone_pairs`` & ``compose_patch_pair`` (`AV-2a`):
   Discovers near-miss positive candidates (`+1.5% ~ +2.99%` Verify gain, zero parity
   drift) under the same `(upstream_sha, parent_id)` with disjoint `changed_files`,
   and cleanly composes their unified git diffs in an isolated worktree.
2. ``extract_and_validate_scout_probe`` (`AV-2b`):
   Extracts an optional Stage-1 read-only microbenchmark script (`EVOLITH_SCOUT_PROBE`)
   from proposer output and AST-audits it before running ~35s `xengine-probe`.
3. ``cluster_remote_failures`` & ``validate_monotonic_gate`` (`AV-4`):
   Clusters recurring remote failures for Evening Gate promotion and enforces the
   strict monotonic hardening rule (100% catch on targeted failures ∧ 0% false
   positives on all historical `accepted` patches).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from evolith.core.source_graph import check_composition
from evolith.core.surface import (
    TargetSurface,
    are_patches_closure_orthogonal,
    default_xengine_surface,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.task import CandidateStatus

_PARITY_OR_CRASH_TOKENS: tuple[str, ...] = (
    "exact match is not 100%",
    "violated cross-mode invariance",
    "logit drift",
    "triton recompilations",
    "cuda error",
    "runtimeerror",
    "panicked at",
    "leak",
)

_FORBIDDEN_PROBE_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "requests",
        "httpx",
        "paramiko",
        "pty",
    }
)
_FORBIDDEN_PROBE_CALLS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnv",
        "spawnve",
        "execv",
        "execve",
        "execl",
        "rmtree",
    }
)
_FORBIDDEN_PROBE_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)


@dataclass(frozen=True)
class SteppingStonePair:
    left_id: str
    right_id: str
    parent_id: str | None
    upstream_sha: str
    left_gain: float
    right_gain: float
    additive_gain_estimate: float
    combined_loc: int
    left_files: tuple[str, ...]
    right_files: tuple[str, ...]
    left_hypothesis: str
    right_hypothesis: str


@dataclass(frozen=True)
class FailureCluster:
    category: str
    count: int
    candidate_ids: tuple[str, ...]
    sample_reason: str


def _parse_changed_files(raw: object, patch_bytes: bytes) -> tuple[str, ...]:
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                return tuple(sorted({str(x) for x in parsed if str(x).strip()}))
        except ValueError:
            pass
    files: set[str] = set()
    for line in patch_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith(("+++ b/", "--- a/")):
            files.add(line[6:].strip())
    return tuple(sorted(files))


def _has_parity_or_crash_failure(reason: str) -> bool:
    low = reason.lower()
    return any(tok in low for tok in _PARITY_OR_CRASH_TOKENS)


@dataclass(frozen=True)
class _EligibleSteppingStone:
    candidate_id: str
    upstream_sha: str
    files: tuple[str, ...]
    gain: float
    patch_text: str
    changed_lines: int
    hypothesis: str


def find_orthogonal_stepping_stone_pairs(
    archive: XEngineArchive,
    *,
    upstream_sha: str = "",
    parent_id: str | None = None,
    min_gain: float = 0.015,
    max_gain: float = 0.0299,
    surface: TargetSurface | None = None,
    enforce_resource_closure: bool = True,
) -> list[SteppingStonePair]:
    """Return ranked orthogonal near-miss positive candidate pairs from `archive`."""
    active_surface = surface or default_xengine_surface()
    eligible: list[_EligibleSteppingStone] = []
    for row in archive.tree_candidates():
        if str(row.get("status")) != CandidateStatus.VERIFY_REJECTED.value:
            continue
        row_up = str(row.get("upstream_sha") or "")
        if upstream_sha and row_up and row_up != upstream_sha:
            continue
        row_parent = row.get("parent_id") or None
        if row_parent != parent_id:
            continue
        gain = float(row.get("geomean_gain") or 0.0)
        if not (min_gain <= gain <= max_gain):
            continue
        reason = str(row.get("failure_reason") or "")
        if _has_parity_or_crash_failure(reason):
            continue
        patch_bytes = bytes(row.get("patch") or b"")
        if not patch_bytes:
            continue
        files = _parse_changed_files(row.get("changed_files"), patch_bytes)
        if not files:
            continue
        eligible.append(
            _EligibleSteppingStone(
                candidate_id=str(row["candidate_id"]),
                upstream_sha=row_up,
                files=files,
                gain=gain,
                patch_text=patch_bytes.decode("utf-8", errors="replace"),
                changed_lines=int(row.get("changed_lines") or 0),
                hypothesis=str(row.get("hypothesis") or ""),
            )
        )

    pairs: list[SteppingStonePair] = []
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            a = eligible[i]
            b = eligible[j]
            if not set(a.files).isdisjoint(b.files):
                continue
            if enforce_resource_closure:
                ok_orth, _why = are_patches_closure_orthogonal(
                    active_surface,
                    left_files=a.files,
                    right_files=b.files,
                    left_patch_text=a.patch_text,
                    right_patch_text=b.patch_text,
                )
                if not ok_orth:
                    continue
            est = (1.0 + a.gain) * (1.0 + b.gain) - 1.0
            pairs.append(
                SteppingStonePair(
                    left_id=a.candidate_id,
                    right_id=b.candidate_id,
                    parent_id=parent_id,
                    upstream_sha=upstream_sha or a.upstream_sha,
                    left_gain=a.gain,
                    right_gain=b.gain,
                    additive_gain_estimate=est,
                    combined_loc=a.changed_lines + b.changed_lines,
                    left_files=a.files,
                    right_files=b.files,
                    left_hypothesis=a.hypothesis,
                    right_hypothesis=b.hypothesis,
                )
            )
    pairs.sort(key=lambda p: p.additive_gain_estimate, reverse=True)
    return pairs


def compose_patch_sequence(
    base_dir: Path,
    labeled_patches: list[tuple[str, bytes]],
) -> bytes:
    """Apply an ordered sequence of 2+ unified diffs in an isolated temporary git tree."""
    if not labeled_patches:
        raise ValueError("Cannot compose an empty patch sequence")
    git_env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "evolith",
        "GIT_AUTHOR_EMAIL": "evolith@local",
        "GIT_COMMITTER_NAME": "evolith",
        "GIT_COMMITTER_EMAIL": "evolith@local",
    }
    with tempfile.TemporaryDirectory(prefix="evolith_compose_") as td:
        work = Path(td) / "tree"
        shutil.copytree(
            base_dir,
            work,
            ignore=shutil.ignore_patterns(".git", "target", "__pycache__", ".pytest_cache"),
        )
        subprocess.run(["git", "init", "-q"], cwd=work, env=git_env, check=True)
        subprocess.run(["git", "add", "-A"], cwd=work, env=git_env, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=work, env=git_env, check=True)

        for label, p_bytes in labeled_patches:
            chk = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=p_bytes,
                cwd=work,
                env=git_env,
                capture_output=True,
                check=False,
            )
            if chk.returncode != 0:
                err = chk.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"Patch composition conflict on {label} patch: {err}")
            subprocess.run(["git", "apply", "-"], input=p_bytes, cwd=work, env=git_env, check=True)

        if len(labeled_patches) > 1:
            check_composition(
                base_dir, work, [_parse_changed_files(None, patch) for _, patch in labeled_patches]
            )
        subprocess.run(["git", "add", "-N", "."], cwd=work, env=git_env, check=True)
        diff_res = subprocess.run(
            [
                "git",
                "diff",
                "--no-ext-diff",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "--binary",
                "--full-index",
                "HEAD",
            ],
            cwd=work,
            env=git_env,
            capture_output=True,
            check=True,
        )
        if not diff_res.stdout.strip():
            raise ValueError("Composed patch produced an empty diff")
        return diff_res.stdout


def compose_patch_pair(base_dir: Path, patch_a: bytes, patch_b: bytes) -> bytes:
    """Apply two unified diffs in an isolated temporary git tree and return the combined diff."""
    return compose_patch_sequence(base_dir, [("left", patch_a), ("right", patch_b)])


@dataclass(frozen=True)
class ComposedSteppingStoneCandidate:
    """Ready-to-verify orthogonal stepping-stone pair composed in an isolated worktree (AV-3)."""

    pair: SteppingStonePair
    composed_patch: bytes
    composition_key: str
    hypothesis: str


def select_and_compose_best_stepping_stone_pair(
    archive: XEngineArchive,
    base_dir: Path,
    *,
    upstream_sha: str | None = None,
    parent_id: str | None = None,
    min_gain: float = 0.015,
    max_gain: float = 0.0299,
    max_combined_loc: int = 300,
    attempted_keys: set[str] | None = None,
    surface: TargetSurface | None = None,
) -> ComposedSteppingStoneCandidate | None:
    """Select the highest-gain unattempted orthogonal stepping-stone pair and compose it cleanly.

    Skips pairs already in `attempted_keys` or pairs whose git diffs conflict on `base_dir`,
    returning the first cleanly composed candidate ready for full cold Verify.
    """
    skip = attempted_keys or set()
    pairs = find_orthogonal_stepping_stone_pairs(
        archive,
        upstream_sha=upstream_sha or "",
        parent_id=parent_id,
        min_gain=min_gain,
        max_gain=max_gain,
        surface=surface,
    )
    if not pairs:
        return None

    patch_by_id: dict[str, bytes] = {}
    for row in archive.tree_candidates():
        cid = str(row.get("candidate_id") or "")
        raw_patch = row.get("patch")
        if cid and isinstance(raw_patch, (bytes, bytearray)) and raw_patch:
            patch_by_id[cid] = bytes(raw_patch)

    for pair in pairs:
        if pair.combined_loc > max_combined_loc:
            continue
        comp_key = "+".join(sorted((pair.left_id, pair.right_id)))
        if comp_key in skip:
            continue
        left_patch = patch_by_id.get(pair.left_id)
        right_patch = patch_by_id.get(pair.right_id)
        if not left_patch or not right_patch:
            continue
        try:
            combined = compose_patch_pair(base_dir, left_patch, right_patch)
        except ValueError:
            continue
        hypothesis = (
            f"Orthogonal stepping-stone composition ({pair.left_id} +{pair.left_gain * 100:.2f}% "
            f"+ {pair.right_id} +{pair.right_gain * 100:.2f}%, est +{pair.additive_gain_estimate * 100:.2f}%)"
        )
        return ComposedSteppingStoneCandidate(
            pair=pair,
            composed_patch=combined,
            composition_key=comp_key,
            hypothesis=hypothesis,
        )
    return None


@dataclass(frozen=True)
class PatchCandidateItem:
    """Lightweight descriptor of a locally-verified worker patch for N-way composition."""

    item_id: str
    changed_files: tuple[str, ...]
    changed_lines: int
    patch_bytes: bytes
    priority_score: float = 0.0


def select_orthogonal_patch_subset(
    items: list[PatchCandidateItem],
    *,
    max_changed_lines: int,
    surface: TargetSurface | None = None,
    enforce_resource_closure: bool = True,
) -> tuple[list[PatchCandidateItem], dict[str, str]]:
    """Greedily select the highest-priority pairwise closure-orthogonal subset within LOC budget."""
    active_surface = surface or default_xengine_surface()
    ordered = sorted(items, key=lambda x: x.priority_score, reverse=True)
    selected: list[PatchCandidateItem] = []
    skipped: dict[str, str] = {}
    used_loc = 0

    for cand in ordered:
        if used_loc + cand.changed_lines > max_changed_lines:
            skipped[cand.item_id] = (
                f"exceeds combined LOC budget ({used_loc + cand.changed_lines} > {max_changed_lines})"
            )
            continue
        cand_files = set(cand.changed_files)
        cand_text = cand.patch_bytes.decode("utf-8", errors="replace")
        conflict_reason: str | None = None
        for prev in selected:
            prev_files = set(prev.changed_files)
            if not cand_files.isdisjoint(prev_files):
                overlap = sorted(cand_files & prev_files)
                conflict_reason = f"overlapping changed files with {prev.item_id}: {', '.join(overlap)}"
                break
            if enforce_resource_closure:
                ok_orth, why = are_patches_closure_orthogonal(
                    active_surface,
                    left_files=prev.changed_files,
                    right_files=cand.changed_files,
                    left_patch_text=prev.patch_bytes.decode("utf-8", errors="replace"),
                    right_patch_text=cand_text,
                )
                if not ok_orth:
                    conflict_reason = f"closure conflict with {prev.item_id}: {why}"
                    break
        if conflict_reason is not None:
            skipped[cand.item_id] = conflict_reason
            continue
        selected.append(cand)
        used_loc += cand.changed_lines
    return selected, skipped


_SCOUT_BLOCK_RE = re.compile(
    r"EVOLITH_SCOUT_PROBE_BEGIN\s*\n(.*?)\nEVOLITH_SCOUT_PROBE_END",
    re.S,
)


def extract_and_validate_scout_probe(proposer_output: str) -> str | None:
    """Extract and AST-audit an optional read-only GPU microbenchmark script."""
    m = _SCOUT_BLOCK_RE.search(proposer_output)
    if m is None:
        return None
    raw_body = m.group(1).strip()
    # Strip optional markdown ```python fences inside block
    if raw_body.startswith("```"):
        lines = raw_body.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw_body = "\n".join(lines).strip()

    if not raw_body:
        raise ValueError("Empty EVOLITH_SCOUT_PROBE script body")
    if "--output" not in raw_body and "sys.argv" not in raw_body:
        raise ValueError("Scout probe script must accept `--output <json_path>`")

    try:
        tree = ast.parse(raw_body, filename="scout_probe.py")
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in scout probe script: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in _FORBIDDEN_PROBE_MODULES:
                    raise ValueError(f"Forbidden module `{alias.name}` in scout probe")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".", 1)[0]
            if root_mod in _FORBIDDEN_PROBE_MODULES:
                raise ValueError(f"Forbidden module `{node.module}` in scout probe")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_PROBE_CALLS:
                raise ValueError(f"Forbidden call `{node.attr}` in scout probe")
            if node.attr.startswith("__") and node.attr not in ("__name__", "__main__", "__init__"):
                raise ValueError(f"Forbidden dunder attribute `{node.attr}` in scout probe")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_PROBE_BUILTINS:
                raise ValueError(
                    f"[Evolith-AV2-01] Forbidden builtin `{node.func.id}` in scout probe | "
                    "dynamic code execution or reflection bypasses the read-only AST sandbox | "
                    "Fix: use explicit static imports and direct tensor/timing calls only."
                )
    return raw_body + "\n"


@dataclass(frozen=True)
class ScoutProbeOutcome:
    """Auditable outcome of a Stage-1 read-only Scout GPU probe (AV-2)."""

    status: Literal["skipped", "ok", "rejected", "error"]
    telemetry: str | None
    reason: str
    probe_script_sha256: str | None = None
    report_path: Path | None = None


def execute_stage1_scout_probe(
    *,
    candidate_id: str,
    proposer_output: str,
    baseline_archive: Path,
    evidence_dir: Path,
    run_probe_fn: Callable[[str, Path, Path, Path], object],
    max_telemetry_chars: int = 6000,
) -> ScoutProbeOutcome:
    """Extract, AST-audit, execute, and validate a Stage-1 read-only Scout GPU probe (AV-2).

    Never raises on proposer probe-script errors or remote probe failures; always writes
    `evidence_dir/scout-probe-report.json` so Stage-2 Builder receives either validated
    JSON measurements or a bounded diagnostic fallback.
    """
    evidence_dir.mkdir(parents=True, exist_ok=True)
    report_path = evidence_dir / "scout-probe-report.json"

    def _persist(outcome: ScoutProbeOutcome) -> ScoutProbeOutcome:
        payload = {
            "candidate_id": candidate_id,
            "status": outcome.status,
            "reason": outcome.reason,
            "probe_script_sha256": outcome.probe_script_sha256,
            "telemetry_chars": len(outcome.telemetry) if outcome.telemetry else 0,
        }
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return outcome

    try:
        scout_script = extract_and_validate_scout_probe(proposer_output)
    except ValueError as exc:
        reason = str(exc)
        return _persist(
            ScoutProbeOutcome(
                status="rejected",
                telemetry=f'{{"scout_probe_status": "rejected", "reason": {json.dumps(reason)}}}',
                reason=reason,
                report_path=report_path,
            )
        )

    if scout_script is None:
        return _persist(
            ScoutProbeOutcome(
                status="skipped",
                telemetry=None,
                reason="Proposer did not emit an EVOLITH_SCOUT_PROBE block",
                report_path=report_path,
            )
        )

    script_sha = hashlib.sha256(scout_script.encode("utf-8")).hexdigest()
    scout_py = evidence_dir / "scout_probe.py"
    scout_json = evidence_dir / "scout-probe.json"
    scout_py.write_text(scout_script, encoding="utf-8")

    try:
        run_probe_fn(f"{candidate_id}-scout", baseline_archive, scout_py, scout_json)
    except Exception as exc:
        reason = f"Remote scout probe execution failed: {exc}"
        return _persist(
            ScoutProbeOutcome(
                status="error",
                telemetry=f'{{"scout_probe_status": "error", "reason": {json.dumps(reason)}}}',
                reason=reason,
                probe_script_sha256=script_sha,
                report_path=report_path,
            )
        )

    if not scout_json.exists():
        reason = "Remote scout probe completed without writing --output JSON"
        return _persist(
            ScoutProbeOutcome(
                status="error",
                telemetry=f'{{"scout_probe_status": "error", "reason": {json.dumps(reason)}}}',
                reason=reason,
                probe_script_sha256=script_sha,
                report_path=report_path,
            )
        )

    raw_text = scout_json.read_text(encoding="utf-8", errors="replace").strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        reason = f"Remote scout probe wrote invalid JSON: {exc}"
        return _persist(
            ScoutProbeOutcome(
                status="error",
                telemetry=f'{{"scout_probe_status": "error", "reason": {json.dumps(reason)}}}',
                reason=reason,
                probe_script_sha256=script_sha,
                report_path=report_path,
            )
        )

    formatted = json.dumps(parsed, indent=2, sort_keys=True)
    if len(formatted) > max_telemetry_chars:
        formatted = formatted[:max_telemetry_chars] + "\n... [truncated]"
    return _persist(
        ScoutProbeOutcome(
            status="ok",
            telemetry=formatted,
            reason="Stage-1 scout probe completed with valid JSON telemetry",
            probe_script_sha256=script_sha,
            report_path=report_path,
        )
    )


def cluster_remote_failures(archive: XEngineArchive) -> list[FailureCluster]:
    """Cluster historical remote Screen/Verify failures into recurring root-cause buckets."""
    buckets: dict[str, list[tuple[str, str]]] = {}
    for row in archive.list_candidates():
        st = str(row.get("status") or "")
        if st not in (
            CandidateStatus.SCREEN_REJECTED.value,
            CandidateStatus.VERIFY_REJECTED.value,
            CandidateStatus.LOCAL_REJECTED.value,
        ):
            continue
        cid = str(row.get("candidate_id") or "")
        reason = str(row.get("failure_reason") or "").strip()
        if not reason:
            continue
        low = reason.lower()
        if "out of memory" in low or "oom" in low or "pxb_ring" in low:
            cat = "hbm_oom_or_ring_budget"
        elif "triton recompilations" in low:
            cat = "triton_jit_recompilation"
        elif "exact match" in low or "invariance" in low or "logit drift" in low:
            cat = "greedy_parity_or_invariance_drift"
        elif "swa pool" in low or "swa_pool" in low:
            cat = "swa_pool_desync"
        elif "divisibility" in low or "eff_blocks" in low or "fused_ar" in low:
            cat = "fused_allreduce_guard_mismatch"
        elif "geomean" in low or "throughput" in low:
            cat = "insufficient_throughput_gain"
        else:
            cat = "other_runtime_rejection"
        buckets.setdefault(cat, []).append((cid, reason))

    counts = Counter({k: len(v) for k, v in buckets.items()})
    return [
        FailureCluster(
            category=cat,
            count=cnt,
            candidate_ids=tuple(cid for cid, _ in buckets[cat]),
            sample_reason=buckets[cat][-1][1],
        )
        for cat, cnt in counts.most_common()
    ]


def validate_monotonic_gate(
    archive: XEngineArchive,
    base_dir: Path,
    gate_fn: Callable[[Path], bool],
    *,
    must_reject_ids: tuple[str, ...],
) -> tuple[bool, str]:
    """
    Verify monotonic Evening Gate discipline (`AGENTS.md`):
    1. `gate_fn(tree)` MUST return `True` on `base_dir` and 100% of historical `accepted` trees;
    2. `gate_fn(tree)` MUST return `False` on 100% of `must_reject_ids`.
    """
    if not gate_fn(base_dir):
        return False, "Gate rejected clean baseline tree"

    by_id = {str(r["candidate_id"]): r for r in archive.list_candidates()}
    git_env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }

    def _apply_and_check(patch_bytes: bytes) -> bool | None:
        with tempfile.TemporaryDirectory(prefix="evolith_monogate_") as td:
            work = Path(td) / "tree"
            shutil.copytree(
                base_dir,
                work,
                ignore=shutil.ignore_patterns(".git", "target", "__pycache__", ".pytest_cache"),
            )
            chk = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=patch_bytes,
                cwd=work,
                env=git_env,
                capture_output=True,
                check=False,
            )
            if chk.returncode != 0:
                return None
            subprocess.run(["git", "apply", "-"], input=patch_bytes, cwd=work, env=git_env, check=True)
            return bool(gate_fn(work))

    for row in archive.list_candidates():
        if str(row.get("status")) != CandidateStatus.ACCEPTED.value:
            continue
        pbytes = bytes(row.get("patch") or b"")
        if not pbytes:
            continue
        verdict = _apply_and_check(pbytes)
        if verdict is False:
            return False, f"False positive: gate rejected historical accepted candidate {row['candidate_id']}"

    for bad_id in must_reject_ids:
        if bad_id not in by_id:
            return False, f"Unknown target failure candidate {bad_id}"
        pbytes = bytes(by_id[bad_id].get("patch") or b"")
        verdict = _apply_and_check(pbytes)
        if verdict is not False:
            return False, f"False negative: gate failed to reject targeted bad candidate {bad_id}"

    return True, "Monotonic gate verified (0% accepted false-positives, 100% targeted kills)"


# ---------------------------------------------------------------------------
# Four-Arm Orthogonal Ablation Planner & Anti-Masking Gate (Issue #52 / #51)
# ---------------------------------------------------------------------------


class AblationArmSpec(BaseModel):
    """One arm inside a controlled Baseline / A / B / A+B serial ablation study."""

    arm_id: Literal["baseline", "arm_a", "arm_b", "arm_ab"]
    label: str
    source_ids: tuple[str, ...] = ()
    changed_files: tuple[str, ...] = ()
    changed_lines: int = 0
    patch_path: str | None = None
    patch_sha256: str = ""


class FourArmAblationPlan(BaseModel):
    """Frozen 4-arm ablation manifest ensuring A and B are measured independently alongside A+B."""

    upstream_sha: str = ""
    parent_id: str | None = None
    left_id: str
    right_id: str
    closure_orthogonal: bool = True
    orthogonality_detail: str = ""
    arms: tuple[AblationArmSpec, ...] = ()
    serial_execution_order: tuple[str, ...] = ("baseline", "arm_a", "arm_b", "arm_ab")


class AblationArmMeasurement(BaseModel):
    """Measured end-to-end result for one ablation arm relative to the frozen baseline."""

    arm_id: Literal["arm_a", "arm_b", "arm_ab"]
    geomean_gain_vs_baseline: float
    parity_ok: bool = True
    tail_latency_ok: bool = True
    hbm_ok: bool = True
    metric_delta: str = ""

    @property
    def safety_passed(self) -> bool:
        return self.parity_ok and self.tail_latency_ok and self.hbm_ok


class FourArmAblationVerdict(BaseModel):
    """Anti-masking promotion verdict across Baseline / A / B / A+B."""

    recommended_arm: Literal["arm_ab", "arm_a", "arm_b", "baseline"]
    promote_combined: bool
    masked_regression_detected: bool
    interaction_delta: float = 0.0
    reasons: list[str] = Field(default_factory=list)


def _count_diff_changed_lines(patch_bytes: bytes) -> int:
    count = 0
    for line in patch_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def build_four_arm_ablation_plan(
    base_dir: Path,
    *,
    left_id: str,
    left_patch: bytes,
    right_id: str,
    right_patch: bytes,
    left_files: tuple[str, ...] | None = None,
    right_files: tuple[str, ...] | None = None,
    output_dir: Path | None = None,
    upstream_sha: str = "",
    parent_id: str | None = None,
    surface: TargetSurface | None = None,
    enforce_resource_closure: bool = True,
) -> FourArmAblationPlan:
    """Build and optionally persist a Baseline / A / B / A+B orthogonal ablation bundle."""
    l_files = left_files if left_files is not None else _parse_changed_files(None, left_patch)
    r_files = right_files if right_files is not None else _parse_changed_files(None, right_patch)
    if not l_files or not r_files:
        raise ValueError("Both left and right patches must modify at least one file")

    active_surface = surface or default_xengine_surface()
    if enforce_resource_closure:
        ok_orth, detail = are_patches_closure_orthogonal(
            active_surface,
            left_files=l_files,
            right_files=r_files,
            left_patch_text=left_patch.decode("utf-8", errors="replace"),
            right_patch_text=right_patch.decode("utf-8", errors="replace"),
        )
        if not ok_orth:
            raise ValueError(f"Four-arm ablation rejected non-orthogonal pair: {detail}")
    else:
        overlap = sorted(set(l_files) & set(r_files))
        if overlap:
            raise ValueError(f"Overlapping files in ablation pair: {overlap}")
        detail = "File-disjoint pair (resource closure check disabled)"

    combined_patch = compose_patch_pair(base_dir, left_patch, right_patch)
    ab_files = tuple(sorted(set(l_files) | set(r_files)))

    arm_a_path: str | None = None
    arm_b_path: str | None = None
    arm_ab_path: str | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pa = output_dir / "arm_a.patch"
        pb = output_dir / "arm_b.patch"
        pab = output_dir / "arm_ab.patch"
        pa.write_bytes(left_patch)
        pb.write_bytes(right_patch)
        pab.write_bytes(combined_patch)
        arm_a_path = str(pa)
        arm_b_path = str(pb)
        arm_ab_path = str(pab)

    plan = FourArmAblationPlan(
        upstream_sha=upstream_sha,
        parent_id=parent_id,
        left_id=left_id,
        right_id=right_id,
        closure_orthogonal=True,
        orthogonality_detail=detail,
        arms=(
            AblationArmSpec(
                arm_id="baseline",
                label="Frozen Approved Incumbent (Baseline)",
            ),
            AblationArmSpec(
                arm_id="arm_a",
                label=f"Arm A ({left_id})",
                source_ids=(left_id,),
                changed_files=l_files,
                changed_lines=_count_diff_changed_lines(left_patch),
                patch_path=arm_a_path,
                patch_sha256=hashlib.sha256(left_patch).hexdigest(),
            ),
            AblationArmSpec(
                arm_id="arm_b",
                label=f"Arm B ({right_id})",
                source_ids=(right_id,),
                changed_files=r_files,
                changed_lines=_count_diff_changed_lines(right_patch),
                patch_path=arm_b_path,
                patch_sha256=hashlib.sha256(right_patch).hexdigest(),
            ),
            AblationArmSpec(
                arm_id="arm_ab",
                label=f"Arm A+B ({left_id} + {right_id})",
                source_ids=(left_id, right_id),
                changed_files=ab_files,
                changed_lines=_count_diff_changed_lines(combined_patch),
                patch_path=arm_ab_path,
                patch_sha256=hashlib.sha256(combined_patch).hexdigest(),
            ),
        ),
    )
    if output_dir is not None:
        (output_dir / "four-arm-ablation-plan.json").write_text(
            plan.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
    return plan


def evaluate_four_arm_ablation(
    arm_a: AblationArmMeasurement,
    arm_b: AblationArmMeasurement,
    arm_ab: AblationArmMeasurement,
    *,
    min_geomean_gain: float = 0.03,
    max_arm_regression: float = 0.005,
    min_composition_margin: float = 0.003,
) -> FourArmAblationVerdict:
    """Evaluate Baseline / A / B / A+B measurements and block masked-regression compositions.

    Prevents a positive branch (`A = +6%`) from masking a regressive or unsafe peer (`B = -2%`)
    inside `A+B = +3.9%`. Combined promotion requires:
      1. `arm_ab` passes all safety gates and meets `min_geomean_gain`;
      2. Neither `arm_a` nor `arm_b` fails safety gates or regresses beyond `-max_arm_regression`;
      3. `arm_ab` strictly beats `max(arm_a, arm_b) + min_composition_margin` (justifying
         combined complexity under Occam's razor).
    """
    reasons: list[str] = []
    expected_additive = (
        (1.0 + arm_a.geomean_gain_vs_baseline) * (1.0 + arm_b.geomean_gain_vs_baseline) - 1.0
    )
    interaction_delta = round(arm_ab.geomean_gain_vs_baseline - expected_additive, 6)

    single_eligible: list[AblationArmMeasurement] = [
        m
        for m in (arm_a, arm_b)
        if m.safety_passed and m.geomean_gain_vs_baseline >= min_geomean_gain
    ]
    best_single = (
        max(single_eligible, key=lambda m: m.geomean_gain_vs_baseline)
        if single_eligible
        else None
    )

    masked = False
    if not arm_a.safety_passed:
        masked = True
        reasons.append(
            f"Arm A failed safety gates (parity={arm_a.parity_ok}, tail={arm_a.tail_latency_ok}, hbm={arm_a.hbm_ok})"
        )
    elif arm_a.geomean_gain_vs_baseline < -max_arm_regression:
        masked = True
        reasons.append(
            f"Arm A regressed standalone ({arm_a.geomean_gain_vs_baseline:+.2%} < {-max_arm_regression:+.2%}); "
            "rejecting A+B to prevent masking regression"
        )

    if not arm_b.safety_passed:
        masked = True
        reasons.append(
            f"Arm B failed safety gates (parity={arm_b.parity_ok}, tail={arm_b.tail_latency_ok}, hbm={arm_b.hbm_ok})"
        )
    elif arm_b.geomean_gain_vs_baseline < -max_arm_regression:
        masked = True
        reasons.append(
            f"Arm B regressed standalone ({arm_b.geomean_gain_vs_baseline:+.2%} < {-max_arm_regression:+.2%}); "
            "rejecting A+B to prevent masking regression"
        )

    best_single_raw = max(arm_a.geomean_gain_vs_baseline, arm_b.geomean_gain_vs_baseline)
    if not arm_ab.safety_passed:
        reasons.append(
            f"Arm A+B failed safety gates (parity={arm_ab.parity_ok}, tail={arm_ab.tail_latency_ok}, hbm={arm_ab.hbm_ok})"
        )
    elif arm_ab.geomean_gain_vs_baseline < min_geomean_gain:
        reasons.append(
            f"Arm A+B geomean gain {arm_ab.geomean_gain_vs_baseline:+.2%} below gate {min_geomean_gain:+.2%}"
        )
    elif arm_ab.geomean_gain_vs_baseline < best_single_raw + min_composition_margin:
        masked = True
        reasons.append(
            f"Arm A+B ({arm_ab.geomean_gain_vs_baseline:+.2%}) does not beat best single arm "
            f"({best_single_raw:+.2%}) by >= {min_composition_margin:+.2%} (interaction={interaction_delta:+.2%}); "
            "prefer simpler single arm"
        )

    if not masked and arm_ab.safety_passed and arm_ab.geomean_gain_vs_baseline >= min_geomean_gain:
        reasons.append(
            f"Arm A+B ({arm_ab.geomean_gain_vs_baseline:+.2%}) beats both A ({arm_a.geomean_gain_vs_baseline:+.2%}) "
            f"and B ({arm_b.geomean_gain_vs_baseline:+.2%}) with zero masked regression (interaction={interaction_delta:+.2%})"
        )
        return FourArmAblationVerdict(
            recommended_arm="arm_ab",
            promote_combined=True,
            masked_regression_detected=False,
            interaction_delta=interaction_delta,
            reasons=reasons,
        )

    if best_single is not None:
        reasons.append(
            f"Falling back to best standalone arm `{best_single.arm_id}` ({best_single.geomean_gain_vs_baseline:+.2%})"
        )
        return FourArmAblationVerdict(
            recommended_arm=best_single.arm_id,
            promote_combined=False,
            masked_regression_detected=masked,
            interaction_delta=interaction_delta,
            reasons=reasons,
        )

    reasons.append("No arm cleared safety and geomean gain gates; retaining frozen baseline")
    return FourArmAblationVerdict(
        recommended_arm="baseline",
        promote_combined=False,
        masked_regression_detected=masked,
        interaction_delta=interaction_delta,
        reasons=reasons,
    )

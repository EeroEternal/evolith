"""Evening Gate Promoter — monotonic-hardening meta-evolution (Issue #7 AV-4 & Issue #73).

Scans historical candidate outcomes from the append-only archive, clusters
recurring expensive remote Screen/Verify failures, and validates candidate `<10ms`
declarative local static guards (`DeclarativeGuardSpec`) under a strict four-gate
monotonic-hardening contract:
  1. Self-test closure: blocks `positive_bad_snippet` and passes `negative_good_snippet`.
  2. Non-vacuous empirical catch: blocks >= 1 historical remote failure (`saved_gpu_hours`).
  3. Zero false positives across 100% of historical `accepted` candidates, positive
     near-miss stepping stones (`>= +1.5%`), and clean upstream source trees.
  4. Bounded latency: `< 10 ms` mean evaluation time per historical patch.

Never executes model-generated Python (`exec`/`eval`) and never modifies or weakens
Ring-0 Verify admission gates (`AGENTS.md`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    DistilledGuardRegistry,
    GuardCategory,
    evaluate_guard_on_patch,
    evaluate_guard_on_source_tree,
    load_distilled_guards,
    save_distilled_guards,
    strip_comments_preserving_lines,
    verify_guard_mutant_suite,
    verify_guard_self_test,
)
from evolith.xengine.task import CandidateStatus

if TYPE_CHECKING:
    from evolith.xengine.archive import XEngineArchive


@dataclass(frozen=True)
class HistoricalPatchSample:
    candidate_id: str
    status: str  # "accepted" | "screen_failed" | "verify_failed" | "local_rejected"
    failure_reason: str
    patch_text: str
    geomean_gain: float = 0.0
    gpu_hours: float = 0.0
    changed_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class FailureCluster:
    signature: str
    count: int
    candidate_ids: tuple[str, ...]
    sample_reason: str
    wasted_gpu_hours: float = 0.0


@dataclass(frozen=True)
class GatePromotionVerdict:
    rule_id: str
    promoted: bool
    failures_caught: tuple[str, ...]
    accepted_false_positives: tuple[str, ...]
    reason: str


class DeclarativePromotionVerdict(BaseModel):
    """Auditable 4-gate promotion verdict for one `DeclarativeGuardSpec`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    promoted: bool
    self_test_passed: bool
    mutant_check_passed: bool = True
    failures_caught: tuple[str, ...] = ()
    accepted_false_positives: tuple[str, ...] = ()
    near_miss_false_positives: tuple[str, ...] = ()
    baseline_false_positives: tuple[str, ...] = ()
    saved_gpu_hours: float = 0.0
    mean_eval_ms: float = 0.0
    reason: str


class EveningPromotionReport(BaseModel):
    """Summary receipt written after an Evening Gate Promotion pass."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.evening_gate_promotion.v1"] = (
        "evolith.evening_gate_promotion.v1"
    )
    archive_samples: int
    remote_failure_clusters: int
    evaluated_rules: int
    promoted_rule_ids: tuple[str, ...] = ()
    rejected_rule_ids: tuple[str, ...] = ()
    superseded_fact_subjects: tuple[str, ...] = ()
    total_active_guards: int = 0
    total_saved_gpu_hours: float = 0.0
    registry_sha256: str = ""
    verdicts: tuple[DeclarativePromotionVerdict, ...] = ()

_FAILURE_SIGNATURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cuda_oom", re.compile(r"OutOfMemoryError|CUDA out of memory|\bOOM\b", re.IGNORECASE)),
    ("int32_index", re.compile(r"Expected a long tensor for index|index_copy_.*int32", re.IGNORECASE)),
    ("where_scalar_out", re.compile(r"where\(\): argument 'other'.*not int|scalar.*out=", re.IGNORECASE)),
    (
        "green_ctx_coop_split",
        re.compile(
            r"COOPERATIVE_LAUNCH_TOO_LARGE|DSLCudaRuntimeError|green_split_",
            re.IGNORECASE,
        ),
    ),
    ("triton_recomp", re.compile(r"triton_recompilations\s*[>=]\s*[1-9]|recompilation", re.IGNORECASE)),
    ("parity_drift", re.compile(r"exact_token_match_rate|greedy.*mismatch|logit_drift", re.IGNORECASE)),
    ("kv_leak", re.compile(r"idle_kv_cache_usage|LedgerViolation|KV.*leak", re.IGNORECASE)),
    ("rust_panic", re.compile(r"panicked at|unwrap\(\)", re.IGNORECASE)),
)

_INFRA_OUTAGE_RE = re.compile(
    r"ssh:|Connection refused|Connection timed out|No route to host|RemotePreflightError",
    re.IGNORECASE,
)


def classify_failure_signature(failure_reason: str) -> str:
    text = failure_reason.strip()
    for name, pattern in _FAILURE_SIGNATURES:
        if pattern.search(text):
            return name
    return "other_remote_failure"


def extract_historical_samples_from_archive(archive: XEngineArchive) -> list[HistoricalPatchSample]:
    """Convert append-only `XEngineArchive` rows into `HistoricalPatchSample` records."""
    out: list[HistoricalPatchSample] = []
    for row in archive.list_candidates():
        cid = str(row.get("candidate_id") or "").strip()
        raw_patch = bytes(row.get("patch") or b"")
        if not cid or not raw_patch:
            continue
        raw_status = str(row.get("status") or "").strip()
        reason = str(row.get("failure_reason") or "").strip()
        if raw_status == CandidateStatus.ACCEPTED.value:
            norm_status = "accepted"
        elif raw_status == CandidateStatus.SCREEN_REJECTED.value:
            norm_status = "screen_failed"
        elif raw_status == CandidateStatus.VERIFY_REJECTED.value:
            norm_status = "verify_failed"
        elif raw_status == CandidateStatus.LOCAL_REJECTED.value:
            norm_status = "local_rejected"
        elif raw_status == CandidateStatus.FAILED.value and reason and not _INFRA_OUTAGE_RE.search(reason):
            norm_status = "screen_failed"
        else:
            continue

        files_raw = row.get("changed_files")
        changed_files: tuple[str, ...] = ()
        if isinstance(files_raw, str) and files_raw.strip():
            try:
                parsed_files = json.loads(files_raw)
                if isinstance(parsed_files, list):
                    changed_files = tuple(str(x) for x in parsed_files if str(x).strip())
            except ValueError:
                changed_files = tuple(x.strip() for x in files_raw.split(",") if x.strip())
        elif isinstance(files_raw, (list, tuple)):
            changed_files = tuple(str(x) for x in files_raw if str(x).strip())

        out.append(
            HistoricalPatchSample(
                candidate_id=cid,
                status=norm_status,
                failure_reason=reason,
                patch_text=raw_patch.decode("utf-8", errors="replace"),
                geomean_gain=float(row.get("geomean_gain") or 0.0),
                gpu_hours=max(0.0, float(row.get("gpu_hours") or 0.0)),
                changed_files=changed_files,
            )
        )
    return out


def cluster_remote_failures(
    samples: Sequence[HistoricalPatchSample],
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
        wasted = round(sum(max(0.0, i.gpu_hours) for i in items), 6)
        clusters.append(
            FailureCluster(
                signature=sig,
                count=len(items),
                candidate_ids=tuple(i.candidate_id for i in items),
                sample_reason=items[0].failure_reason,
                wasted_gpu_hours=wasted,
            )
        )
    return clusters


def evaluate_monotonic_guard_promotion(
    rule_id: str,
    guard_fn: Callable[[str], bool],
    samples: Sequence[HistoricalPatchSample],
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


def _normalize_sample_patch(sample: HistoricalPatchSample, fallback_file: str) -> str:
    if "+++ b/" in sample.patch_text:
        return sample.patch_text
    target_file = sample.changed_files[0] if sample.changed_files else fallback_file
    raw_lines = sample.patch_text.splitlines()
    body = "\n".join(line if line.startswith(("+", "-", " ")) else f"+{line}" for line in raw_lines)
    return (
        f"diff --git a/{target_file} b/{target_file}\n"
        f"--- a/{target_file}\n"
        f"+++ b/{target_file}\n"
        f"@@ -1,1 +1,{max(1, len(raw_lines))} @@\n"
        f"{body}\n"
    )


def evaluate_declarative_guard_promotion(
    spec: DeclarativeGuardSpec,
    samples: Sequence[HistoricalPatchSample],
    *,
    upstream_dir: Path | None = None,
    near_miss_min_gain: float = 0.015,
    max_per_sample_ms: float = 10.0,
    min_failures_caught: int = 1,
    required_source_failure_ids: Collection[str] | None = None,
) -> DeclarativePromotionVerdict:
    """Validate a zero-exec `DeclarativeGuardSpec` against all 5 Ring-1 promotion gates (including Bug Mutant kill)."""
    ok_self, self_msg = verify_guard_self_test(spec)
    if not ok_self:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=False,
            mutant_check_passed=False,
            reason=self_msg,
        )

    mutant_res = verify_guard_mutant_suite(spec)
    if not mutant_res.passed:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            mutant_check_passed=False,
            reason=mutant_res.detail,
        )

    caught: list[str] = []
    accepted_fps: list[str] = []
    near_miss_fps: list[str] = []
    saved_gpu_h = 0.0

    t0 = time.perf_counter()
    for s in samples:
        norm_patch = _normalize_sample_patch(s, spec.positive_bad_file)
        hits = evaluate_guard_on_patch(spec, norm_patch)
        if not hits:
            continue
        if s.status == "accepted":
            accepted_fps.append(s.candidate_id)
        elif s.status == "verify_failed" and s.geomean_gain >= near_miss_min_gain:
            near_miss_fps.append(s.candidate_id)
        elif s.status in {"screen_failed", "verify_failed"}:
            caught.append(s.candidate_id)
            saved_gpu_h += max(0.0, s.gpu_hours)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    denom = max(1, len(samples))
    mean_ms = round(elapsed_ms / float(denom), 4)

    baseline_fps: list[str] = []
    if upstream_dir is not None and upstream_dir.is_dir():
        base_hits = evaluate_guard_on_source_tree(spec, upstream_dir)
        baseline_fps = sorted({h.file_path for h in base_hits})

    if accepted_fps:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            failures_caught=tuple(caught),
            accepted_false_positives=tuple(accepted_fps),
            near_miss_false_positives=tuple(near_miss_fps),
            baseline_false_positives=tuple(baseline_fps),
            saved_gpu_hours=round(saved_gpu_h, 6),
            mean_eval_ms=mean_ms,
            reason=(
                f"[AV-4-REJECT] Guard `{spec.rule_id}` false-positived on {len(accepted_fps)} "
                f"accepted incumbent(s): {accepted_fps}"
            ),
        )
    if near_miss_fps:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            failures_caught=tuple(caught),
            near_miss_false_positives=tuple(near_miss_fps),
            baseline_false_positives=tuple(baseline_fps),
            saved_gpu_hours=round(saved_gpu_h, 6),
            mean_eval_ms=mean_ms,
            reason=(
                f"[AV-4-REJECT] Guard `{spec.rule_id}` false-positived on positive near-miss "
                f"stepping stone(s) (>={near_miss_min_gain:+.1%}): {near_miss_fps}"
            ),
        )
    if baseline_fps:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            failures_caught=tuple(caught),
            baseline_false_positives=tuple(baseline_fps),
            saved_gpu_hours=round(saved_gpu_h, 6),
            mean_eval_ms=mean_ms,
            reason=(
                f"[AV-4-REJECT] Guard `{spec.rule_id}` false-positived on clean baseline file(s): "
                f"{baseline_fps}"
            ),
        )
    required_catches = max(1, int(min_failures_caught))
    if required_source_failure_ids is not None:
        source_set = {cid.strip() for cid in required_source_failure_ids if cid.strip()}
        scoped_caught = source_set.intersection(caught)
        if len(scoped_caught) < required_catches:
            return DeclarativePromotionVerdict(
                rule_id=spec.rule_id,
                promoted=False,
                self_test_passed=True,
                failures_caught=tuple(caught),
                saved_gpu_hours=round(saved_gpu_h, 6),
                mean_eval_ms=mean_ms,
                reason=(
                    f"[AV-4-REJECT] Guard `{spec.rule_id}` caught {len(scoped_caught)} failure(s) "
                    f"within its source cluster (total={len(caught)}), below required minimum "
                    f"{required_catches}"
                ),
            )
    elif len(caught) < required_catches:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            failures_caught=tuple(caught),
            saved_gpu_hours=round(saved_gpu_h, 6),
            mean_eval_ms=mean_ms,
            reason=(
                f"[AV-4-REJECT] Guard `{spec.rule_id}` caught {len(caught)} historical remote failure(s), "
                f"below required minimum {required_catches}"
            ),
        )
    if mean_ms > max_per_sample_ms:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            failures_caught=tuple(caught),
            saved_gpu_hours=round(saved_gpu_h, 6),
            mean_eval_ms=mean_ms,
            reason=(
                f"[AV-4-REJECT] Guard `{spec.rule_id}` mean eval latency {mean_ms:.2f} ms > "
                f"budget {max_per_sample_ms:.2f} ms"
            ),
        )

    return DeclarativePromotionVerdict(
        rule_id=spec.rule_id,
        promoted=True,
        self_test_passed=True,
        failures_caught=tuple(caught),
        saved_gpu_hours=round(saved_gpu_h, 6),
        mean_eval_ms=mean_ms,
        reason=(
            f"[AV-4-PROMOTE] Guard `{spec.rule_id}` caught {len(caught)} historical remote failure(s) "
            f"(saved {saved_gpu_h:.2f} GPU-h) with 0 false positives ({mean_ms:.3f} ms/sample)"
        ),
    )


def synthesize_builtin_candidate_guards(
    clusters: Sequence[FailureCluster],
) -> list[DeclarativeGuardSpec]:
    """Synthesize deterministic candidate `DeclarativeGuardSpec` rules for recurring failure clusters."""
    by_sig = {c.signature: c for c in clusters}
    proposals: list[DeclarativeGuardSpec] = []

    if "green_ctx_coop_split" in by_sig:
        c = by_sig["green_ctx_coop_split"]
        proposals.append(
            DeclarativeGuardSpec(
                rule_id="DG-SM120-GREEN-COOP-01",
                category="execution_context",
                gpu_arch="sm120",
                file_globs=("worker/xengine_worker/**/*.py",),
                scope="added_lines",
                matcher_kind="stripped_regex",
                forbidden_pattern=r"\b(?:cuGreenCtxCreate|cuDevSmResourceSplitByCount|green_split_\d+_\d+)\b",
                unless_accompanied_by=r"\bdisable_persistent_coop_moe\b",
                violated_invariant="SM-partitioned CUDA Green Context on full-chip cooperative persistent stream",
                why_it_fails=(
                    "156-SM/170-SM persistent cooperative kernels (`tp_moe_dynamic_launch`) fail with "
                    "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720) on reduced-SM Green Contexts"
                ),
                canonical_fix="Use single-stream CUDA PDL overlap on the full-SM primary context instead of SM partitioning",
                positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
                positive_bad_snippet="ctx = cuGreenCtxCreate(sm_resource, flags=0)",
                negative_good_snippet="stream = torch.cuda.Stream(priority=-1)",
                source_failure_ids=c.candidate_ids,
                supersedes_fact_subjects=(
                    "scout_unsupported.exp3_green_ctx_sm_split.pxb4k_green_split_8_148",
                    "scout_unsupported.exp3_green_ctx_sm_split.pxb4k_green_split_16_140",
                    "scout_unsupported.exp3_green_ctx_sm_split.pxb4k_green_split_24_132",
                ),
                saved_gpu_hours_estimate=c.wasted_gpu_hours,
            )
        )

    if "triton_recomp" in by_sig:
        c = by_sig["triton_recomp"]
        proposals.append(
            DeclarativeGuardSpec(
                rule_id="DG-SM120-UNALIGNED-BT-01",
                category="indices_offsets",
                gpu_arch="sm120",
                file_globs=("worker/xengine_worker/**/*.py",),
                scope="added_lines",
                matcher_kind="stripped_regex",
                forbidden_pattern=r"\bself\.comp_bt_gpu\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*:",
                unless_accompanied_by=r"%\s*4\s*==\s*0|_tbo_comp_bt_gpu",
                violated_invariant="Unaligned row slice into int32 `self.comp_bt_gpu[start:end]`",
                why_it_fails=(
                    "4-byte rows sliced at `start % 4 != 0` break 16-byte pointer alignment and trigger "
                    "runtime Triton JIT recompilations (`TRITON_RECOMPILATIONS > 0`)"
                ),
                canonical_fix="Use pre-allocated 16-byte-aligned `self._tbo_comp_bt_gpu[u][:u_reqs]` or enforce `start % 4 == 0`",
                positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
                positive_bad_snippet="sub_bt = self.comp_bt_gpu[r_start:r_end]",
                negative_good_snippet="sub_bt = self._tbo_comp_bt_gpu[u][:u_reqs]",
                source_failure_ids=c.candidate_ids,
                supersedes_fact_subjects=("unaligned_comp_bt_gpu_slice",),
                saved_gpu_hours_estimate=c.wasted_gpu_hours,
            )
        )

    if "int32_index" in by_sig:
        c = by_sig["int32_index"]
        proposals.append(
            DeclarativeGuardSpec(
                rule_id="DG-PYTORCH-INT64-IDX-01",
                category="indices_offsets",
                file_globs=("worker/xengine_worker/**/*.py",),
                scope="added_lines",
                matcher_kind="stripped_regex",
                forbidden_pattern=r"\.(?:index_copy_|index_select|index_add_)\s*\([^#\n]*\b(?:slot_ids_gpu|out_tokens_gpu|comp_bt_gpu)\b",
                unless_accompanied_by=r"\.(?:to\s*\(\s*(?:dtype\s*=\s*)?torch\.(?:int64|long)|long\s*\(\s*\))",
                violated_invariant="PyTorch index operation called with uncast int32 GPU index tensor",
                why_it_fails="CUDA `index_copy_`/`index_select`/`index_add_` require `torch.int64` indices and abort at runtime",
                canonical_fix="Cast the index tensor explicitly with `.to(torch.int64)` before indexing",
                positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
                positive_bad_snippet="self.buf.index_copy_(0, self.slot_ids_gpu[:n], src)",
                negative_good_snippet="self.buf.index_copy_(0, self.slot_ids_gpu[:n].to(torch.int64), src)",
                source_failure_ids=c.candidate_ids,
                saved_gpu_hours_estimate=c.wasted_gpu_hours,
            )
        )

    if "where_scalar_out" in by_sig:
        c = by_sig["where_scalar_out"]
        proposals.append(
            DeclarativeGuardSpec(
                rule_id="DG-PYTORCH-WHERE-OUT-01",
                category="value_ranges",
                file_globs=("worker/xengine_worker/**/*.py",),
                scope="added_lines",
                matcher_kind="stripped_regex",
                forbidden_pattern=r"\btorch\.where\s*\([^;\n]*,\s*-?\d+(?:\.\d+)?\s*,\s*out\s*=",
                violated_invariant="`torch.where(..., scalar, out=...)` called with a Python numeric literal",
                why_it_fails="PyTorch's `where(..., out=)` C++ overload requires Tensor operands and raises TypeError on scalars",
                canonical_fix="Pass a pre-allocated zero/constant GPU Tensor operand when using `out=`",
                positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
                positive_bad_snippet="torch.where(mask, x, 0, out=buf)",
                negative_good_snippet="torch.where(mask, x, self.zero_scalar_gpu, out=buf)",
                source_failure_ids=c.candidate_ids,
                saved_gpu_hours_estimate=c.wasted_gpu_hours,
            )
        )

    return proposals


_BUILTIN_COVERED_SIGNATURES: frozenset[str] = frozenset(
    {"green_ctx_coop_split", "triton_recomp", "int32_index", "where_scalar_out"}
)
_SIGNATURE_TO_CATEGORY: dict[str, GuardCategory] = {
    "cuda_oom": "value_ranges",
    "parity_drift": "overwrite_war",
    "kv_leak": "async_lifetime",
    "rust_panic": "indices_offsets",
    "other_remote_failure": "execution_context",
}
_COMMON_DIFF_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "return",
        "import",
        "assert",
        "continue",
        "lambda",
        "global",
        "nonlocal",
        "finally",
        "except",
        "default",
        "struct",
        "public",
        "private",
        "static",
        "extern",
        "inline",
        "const",
        "torch",
        "tensor",
        "shape",
        "dtype",
        "device",
        "range",
        "float",
        "bytes",
        "tuple",
        "print",
        "super",
        "value",
        "result",
        "output",
        "input",
        "index",
        "count",
        "batch",
        "state",
        "cache",
        "model",
        "layer",
        "token",
        "tokens",
        "stream",
        "hidden",
    }
)
_ANCHOR_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{5,48})\s*\(")
_ATTR_ANCHOR_RE = re.compile(r"\b(self\.[A-Za-z_][A-Za-z0-9_]{4,48})\b")


AnchorKey = tuple[Literal["call", "attr"], str]


def _extract_added_code_by_file(patch_text: str, fallback_file: str) -> dict[str, list[str]]:
    raw_by_file: dict[str, list[str]] = {}
    cur_file = fallback_file
    for raw in patch_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            continue
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        if raw.startswith("+"):
            raw_by_file.setdefault(cur_file, []).append(raw[1:])

    by_file: dict[str, list[str]] = {}
    for fpath, raw_lines in raw_by_file.items():
        stripped_lines = strip_comments_preserving_lines(
            "\n".join(raw_lines),
            is_python=fpath.endswith(".py"),
        )
        cleaned = [ln.strip() for ln in stripped_lines if ln.strip()]
        if cleaned:
            by_file[fpath] = cleaned
    return by_file


def _extract_candidate_anchors(added_lines: Sequence[str]) -> dict[AnchorKey, str]:
    """Return `{(anchor_kind, token): sample_code_line}` preserving call vs attr semantics."""
    anchors: dict[AnchorKey, str] = {}
    anchor_patterns: tuple[tuple[Literal["call", "attr"], re.Pattern[str]], ...] = (
        ("call", _ANCHOR_TOKEN_RE),
        ("attr", _ATTR_ANCHOR_RE),
    )
    for line in added_lines:
        for kind, pat in anchor_patterns:
            for match in pat.finditer(line):
                tok = match.group(1)
                low = tok.lower()
                if low in _COMMON_DIFF_IDENTIFIERS:
                    continue
                anchors.setdefault((kind, tok), line)
    return anchors


def _infer_file_glob(rel_path: str) -> str:
    clean = rel_path.strip().lstrip("./")
    if clean.endswith(".py"):
        if clean.startswith("worker/xengine_worker/"):
            return "worker/xengine_worker/**/*.py"
        return "**/*.py"
    if clean.endswith(".rs"):
        if clean.startswith("crates/"):
            return "crates/**/*.rs"
        return "**/*.rs"
    if clean.endswith((".cu", ".cuh", ".cpp", ".h")):
        return f"**/*{Path(clean).suffix}"
    return clean or "**/*.py"


DynamicGuardSynthesizer = Callable[
    [FailureCluster, Sequence[HistoricalPatchSample]],
    Sequence[DeclarativeGuardSpec],
]


def synthesize_dynamic_candidate_guards(
    clusters: Sequence[FailureCluster],
    samples: Sequence[HistoricalPatchSample],
    *,
    gpu_arch: str | None = None,
    min_cluster_size: int = 2,
    synthesizer: DynamicGuardSynthesizer | None = None,
) -> list[DeclarativeGuardSpec]:
    """Synthesize zero-exec `DeclarativeGuardSpec` proposals for novel recurring failure clusters.

    Combines:
      1. Optional caller-supplied `synthesizer` callback (e.g. LLM-proposed pure-data specs).
      2. Deterministic diff-anchor extraction over clusters with `>= min_cluster_size` failures
         not already covered by builtin templates, filtering out any anchor present in historical
         `accepted` patches.
    Every proposal must still pass the full 5-gate `evaluate_declarative_guard_promotion()` check.
    """
    sample_by_id = {s.candidate_id: s for s in samples}
    accepted_anchors: set[AnchorKey] = set()
    for s in samples:
        if s.status != "accepted":
            continue
        fallback = s.changed_files[0] if s.changed_files else "worker/xengine_worker/models/unknown.py"
        for lines in _extract_added_code_by_file(s.patch_text, fallback).values():
            accepted_anchors.update(_extract_candidate_anchors(lines).keys())

    proposals: list[DeclarativeGuardSpec] = []
    seen_ids: set[str] = set()

    for cluster in clusters:
        cluster_samples = sorted(
            (sample_by_id[cid] for cid in cluster.candidate_ids if cid in sample_by_id),
            key=lambda item: item.candidate_id,
        )
        if synthesizer is not None and cluster_samples:
            for spec in synthesizer(cluster, cluster_samples):
                if spec.rule_id not in seen_ids:
                    proposals.append(spec.model_copy(update={"source_failure_ids": cluster.candidate_ids}))
                    seen_ids.add(spec.rule_id)

        if cluster.signature in _BUILTIN_COVERED_SIGNATURES:
            continue
        if len(cluster_samples) < max(1, int(min_cluster_size)):
            continue

        # Find anchors common across ALL failing samples in the cluster that never appeared in accepted patches.
        common_anchors: set[AnchorKey] | None = None
        anchor_example: dict[AnchorKey, tuple[str, str]] = {}
        for s in cluster_samples:
            fallback = (
                s.changed_files[0]
                if s.changed_files
                else "worker/xengine_worker/models/deepseek_v41_sm120.py"
            )
            file_map = _extract_added_code_by_file(s.patch_text, fallback)
            sample_anchors: dict[AnchorKey, tuple[str, str]] = {}
            for fpath in sorted(file_map):
                for key, code_line in _extract_candidate_anchors(file_map[fpath]).items():
                    sample_anchors.setdefault(key, (fpath, code_line))
            if common_anchors is None:
                common_anchors = set(sample_anchors.keys())
            else:
                common_anchors &= set(sample_anchors.keys())
            for key, pair in sample_anchors.items():
                anchor_example.setdefault(key, pair)

        if not common_anchors:
            continue
        eligible = sorted(
            (key for key in common_anchors if key not in accepted_anchors),
            key=lambda k: (0 if k[0] == "call" else 1, -len(k[1]), k[1]),
        )
        if not eligible:
            continue

        chosen_kind, chosen_tok = eligible[0]
        bad_file, bad_line = anchor_example[(chosen_kind, chosen_tok)]
        sig_tag = re.sub(r"[^A-Z0-9]+", "-", cluster.signature.upper()).strip("-")[:18] or "NOVEL"
        digest = (
            hashlib.sha256(
                f"{cluster.signature}:{chosen_kind}:{chosen_tok}:{bad_file}".encode()
            )
            .hexdigest()[:6]
            .upper()
        )
        rule_id = f"DG-DYN-{sig_tag}-{digest}"[:48]
        if rule_id in seen_ids:
            continue

        pattern = (
            rf"\b{re.escape(chosen_tok)}\s*\("
            if chosen_kind == "call"
            else rf"\b{re.escape(chosen_tok)}\b"
        )
        good_snippet = (
            "result = safe_baseline_step()" if bad_file.endswith(".py") else "let result = safe_baseline_step();"
        )
        reason_snippet = cluster.sample_reason[:180] or cluster.signature
        try:
            spec = DeclarativeGuardSpec(
                rule_id=rule_id,
                category=_SIGNATURE_TO_CATEGORY.get(cluster.signature, "execution_context"),
                gpu_arch=gpu_arch,
                file_globs=(_infer_file_glob(bad_file),),
                scope="added_lines",
                matcher_kind="stripped_regex",
                forbidden_pattern=pattern,
                violated_invariant=f"Recurring `{cluster.signature}` failure anchor `{chosen_tok}`",
                why_it_fails=f"Caused {cluster.count} remote failure(s): {reason_snippet}",
                canonical_fix=f"Remove or replace `{chosen_tok}` with a verified incumbent-safe path",
                positive_bad_file=bad_file,
                positive_bad_snippet=bad_line[:240],
                negative_good_snippet=good_snippet,
                source_failure_ids=tuple(s.candidate_id for s in cluster_samples),
                saved_gpu_hours_estimate=cluster.wasted_gpu_hours,
            )
        except ValueError:
            continue
        proposals.append(spec)
        seen_ids.add(rule_id)

    return proposals


def run_evening_gate_promotion(
    archive: XEngineArchive,
    *,
    registry_path: Path,
    report_path: Path | None = None,
    upstream_dir: Path | None = None,
    extra_candidates: Sequence[DeclarativeGuardSpec] = (),
    near_miss_min_gain: float = 0.015,
    enable_dynamic_synthesis: bool = True,
    dynamic_synthesizer: DynamicGuardSynthesizer | None = None,
    dynamic_min_cluster_size: int = 2,
    gpu_arch: str | None = None,
) -> EveningPromotionReport:
    """Cluster remote archive failures, validate declarative guards, and atomically persist winners."""
    samples = extract_historical_samples_from_archive(archive)
    clusters = cluster_remote_failures(samples)
    existing = load_distilled_guards(registry_path)
    existing_ids = {g.rule_id for g in existing.guards}

    synthesized = synthesize_builtin_candidate_guards(clusters)
    dynamic_synthesized = (
        synthesize_dynamic_candidate_guards(
            clusters,
            samples,
            gpu_arch=gpu_arch,
            min_cluster_size=dynamic_min_cluster_size,
            synthesizer=dynamic_synthesizer,
        )
        if enable_dynamic_synthesis
        else []
    )
    dynamic_sources = {s.rule_id: frozenset(s.source_failure_ids) for s in dynamic_synthesized}
    candidate_pool: list[DeclarativeGuardSpec] = []
    seen_pool: set[str] = set(existing_ids)
    for spec in (*extra_candidates, *synthesized, *dynamic_synthesized):
        if spec.rule_id not in seen_pool:
            candidate_pool.append(spec)
            seen_pool.add(spec.rule_id)

    verdicts: list[DeclarativePromotionVerdict] = []
    newly_promoted: list[DeclarativeGuardSpec] = []
    promoted_ids: list[str] = []
    rejected_ids: list[str] = []

    for spec in candidate_pool:
        scoped_sources = dynamic_sources.get(spec.rule_id)
        min_catches = max(1, int(dynamic_min_cluster_size)) if scoped_sources is not None else 1
        verdict = evaluate_declarative_guard_promotion(
            spec,
            samples,
            upstream_dir=upstream_dir,
            near_miss_min_gain=near_miss_min_gain,
            min_failures_caught=min_catches,
            required_source_failure_ids=scoped_sources,
        )
        verdicts.append(verdict)
        if verdict.promoted:
            updated_spec = spec.model_copy(
                update={
                    "source_failure_ids": tuple(
                        cid for cid in verdict.failures_caught
                        if scoped_sources is None or cid in scoped_sources
                    ),
                    "saved_gpu_hours_estimate": verdict.saved_gpu_hours,
                }
            )
            newly_promoted.append(updated_spec)
            promoted_ids.append(spec.rule_id)
        else:
            rejected_ids.append(spec.rule_id)

    merged_registry = DistilledGuardRegistry(
        guards=(*existing.guards, *newly_promoted)
    )
    reg_sha = save_distilled_guards(merged_registry, registry_path) if merged_registry.guards else ""
    total_saved = round(
        sum(g.saved_gpu_hours_estimate for g in merged_registry.guards),
        6,
    )

    superseded_subjects = tuple(
        sorted(
            {
                subj
                for g in merged_registry.guards
                for subj in g.supersedes_fact_subjects
                if subj.strip()
            }
        )
    )
    report = EveningPromotionReport(
        archive_samples=len(samples),
        remote_failure_clusters=len(clusters),
        evaluated_rules=len(verdicts),
        promoted_rule_ids=tuple(promoted_ids),
        rejected_rule_ids=tuple(rejected_ids),
        superseded_fact_subjects=superseded_subjects,
        total_active_guards=len(merged_registry.guards),
        total_saved_gpu_hours=total_saved,
        registry_sha256=reg_sha,
        verdicts=tuple(verdicts),
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report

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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    DistilledGuardRegistry,
    evaluate_guard_on_patch,
    evaluate_guard_on_source_tree,
    load_distilled_guards,
    save_distilled_guards,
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
) -> DeclarativePromotionVerdict:
    """Validate a zero-exec `DeclarativeGuardSpec` against all 4 Ring-1 promotion gates."""
    ok_self, self_msg = verify_guard_self_test(spec)
    if not ok_self:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=False,
            reason=self_msg,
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
    if not caught:
        return DeclarativePromotionVerdict(
            rule_id=spec.rule_id,
            promoted=False,
            self_test_passed=True,
            mean_eval_ms=mean_ms,
            reason=f"[AV-4-REJECT] Guard `{spec.rule_id}` caught 0 historical remote failures (vacuous guard)",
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


def run_evening_gate_promotion(
    archive: XEngineArchive,
    *,
    registry_path: Path,
    report_path: Path | None = None,
    upstream_dir: Path | None = None,
    extra_candidates: Sequence[DeclarativeGuardSpec] = (),
    near_miss_min_gain: float = 0.015,
) -> EveningPromotionReport:
    """Cluster remote archive failures, validate declarative guards, and atomically persist winners."""
    samples = extract_historical_samples_from_archive(archive)
    clusters = cluster_remote_failures(samples)
    existing = load_distilled_guards(registry_path)
    existing_ids = {g.rule_id for g in existing.guards}

    synthesized = synthesize_builtin_candidate_guards(clusters)
    candidate_pool: list[DeclarativeGuardSpec] = []
    seen_pool: set[str] = set(existing_ids)
    for spec in (*extra_candidates, *synthesized):
        if spec.rule_id not in seen_pool:
            candidate_pool.append(spec)
            seen_pool.add(spec.rule_id)

    verdicts: list[DeclarativePromotionVerdict] = []
    newly_promoted: list[DeclarativeGuardSpec] = []
    promoted_ids: list[str] = []
    rejected_ids: list[str] = []

    for spec in candidate_pool:
        verdict = evaluate_declarative_guard_promotion(
            spec,
            samples,
            upstream_dir=upstream_dir,
            near_miss_min_gain=near_miss_min_gain,
        )
        verdicts.append(verdict)
        if verdict.promoted:
            updated_spec = spec.model_copy(
                update={
                    "source_failure_ids": verdict.failures_caught,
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

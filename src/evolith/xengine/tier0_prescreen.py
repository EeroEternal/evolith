"""Tier-0 Resident Workbench Pre-Screen Bridge & Agreement Circuit Breaker (`TKCC-2` & `P0-1`).

Connects `evolith.workbench` (`WorkbenchGpuDaemon` via `HotScreenClientProtocol`) to
`XEngineRSILoop` so pure `worker/xengine_worker/` Python/kernel mutations are screened in
`< 5s` on resident 475 GiB weights before committing to 75-minute cold 8xGPU loads.

Governing invariants (`AGENTS.md`):
1. `cold_verify_required: Literal[True] = True` is immutable — Tier-0 NEVER approves
   a candidate for promotion; every survivor MUST clear full cold 3-round `Verify`.
2. `HotScreenAgreementLedger` continuously audits `(hot_winner, cold_winner,
   correctness_agreed)` against `HotScreenAgreementSpec`; any correctness disagreement
   or drop below `min_winner_agreement` trips a fail-closed circuit breaker that
   disables Tier-0 pruning and falls back to 100% cold screening.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.hot_screen_rpc import HotScreenClientProtocol
from evolith.core.surface import (
    BlastRadiusPlan,
    TargetSurface,
    analyze_changeset_blast_radius,
    default_xengine_surface,
)
from evolith.xengine.stall_gate import (
    HotScreenAgreementSpec,
    evaluate_hot_screen_agreement,
)
from evolith.xengine.task import PatchStats

DEFAULT_HOT_SCREEN_AGREEMENT_SPEC = HotScreenAgreementSpec(
    min_paired_candidates=5,
    min_winner_agreement=0.80,
    max_correctness_disagreements=0,
)


class Tier0MiniStackSpec(BaseModel):
    """Representative multi-layer slice for fast GPU pre-screen (Dense + MoE + MLA + SWA + Engram)."""

    representative_layers: tuple[int, ...] = (0, 1, 2, 14, 24, 39)
    min_speedup_ratio: float = Field(default=1.005, gt=0.0)
    require_cuda_graph_capture: bool = True
    require_zero_triton_recompilations: bool = True
    require_exact_greedy_match: bool = True
    cold_verify_required: Literal[True] = True


class Tier0Eligibility(BaseModel):
    plan: BlastRadiusPlan | None = None
    eligible: bool
    mode: Literal["persistent_worker_python_only", "cold_container_required"]
    reason: str
    touched_rust_files: tuple[str, ...] = ()
    touched_worker_files: tuple[str, ...] = ()


class Tier0MiniStackMetrics(BaseModel):
    cuda_graph_captured: bool
    triton_recompilations: int = Field(ge=0)
    greedy_exact_match_rate: float = Field(ge=0.0, le=1.0)
    baseline_step_ms: float = Field(gt=0.0)
    candidate_step_ms: float = Field(gt=0.0)
    peak_vram_mib: float | None = Field(default=None, gt=0.0)


class Tier0MiniStackDecision(BaseModel):
    passed_prescreen: bool
    speedup_ratio: float
    proceed_to_cold_verify: bool
    cold_verify_required: Literal[True] = True
    reasons: list[str] = Field(default_factory=list)


class HotScreenAgreementEntry(BaseModel):
    """One paired hot-vs-cold outcome recorded after cold verification completes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    hot_screen_winner: bool
    cold_validation_winner: bool
    correctness_agreed: bool


class HotScreenAgreementStatus(BaseModel):
    """Current audit status of the resident Tier-0 pre-screen tier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["keep", "drop", "insufficient_evidence"]
    circuit_broken: bool
    paired_count: int
    reasons: tuple[str, ...] = ()


class HotScreenAgreementLedger:
    """Append-only JSONL ledger enforcing `HotScreenAgreementSpec` fail-closed fallback."""

    def __init__(
        self,
        ledger_path: Path,
        spec: HotScreenAgreementSpec = DEFAULT_HOT_SCREEN_AGREEMENT_SPEC,
    ) -> None:
        self.ledger_path = ledger_path
        self.spec = spec

    def load_entries(self) -> list[HotScreenAgreementEntry]:
        if not self.ledger_path.is_file():
            return []
        entries: list[HotScreenAgreementEntry] = []
        for raw in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line:
                entries.append(HotScreenAgreementEntry.model_validate_json(line))
        return entries

    def record(self, entry: HotScreenAgreementEntry) -> HotScreenAgreementStatus:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
        return self.status()

    def status(self) -> HotScreenAgreementStatus:
        entries = self.load_entries()
        pairs = [
            (e.hot_screen_winner, e.cold_validation_winner, e.correctness_agreed)
            for e in entries
        ]
        verdict, reasons = evaluate_hot_screen_agreement(pairs, self.spec)
        return HotScreenAgreementStatus(
            verdict=verdict,
            circuit_broken=(verdict == "drop"),
            paired_count=len(pairs),
            reasons=tuple(reasons),
        )


def evaluate_tier0_eligibility(
    patch_stats: PatchStats,
    *,
    surface: TargetSurface | None = None,
    baseline_root: Path | None = None,
    source_root: Path | None = None,
) -> Tier0Eligibility:
    """Classify whether a candidate patch can safely use persistent-worker Tier-0 pre-screen.

    Only pure `worker/xengine_worker/` Python/kernel patches that ALSO pass
    `BlastRadiusPlan.can_hot_apply_in_workbench` are eligible. Any Rust (`crates/`),
    Cargo, build-script, or RUNG >= 5 scheduler/pinned mutation requires cold containers.
    """
    changed = tuple(sorted(set(patch_stats.changed_files)))
    if not changed:
        return Tier0Eligibility(
            eligible=False,
            mode="cold_container_required",
            reason="Empty changed_files; refusing persistent-worker fast path",
        )
    rust_files = tuple(
        f for f in changed if f.startswith("crates/") or f.endswith((".rs", "Cargo.toml"))
    )
    worker_files = tuple(f for f in changed if f.startswith("worker/xengine_worker/"))
    other_files = tuple(f for f in changed if f not in rust_files and f not in worker_files)

    if rust_files or other_files:
        return Tier0Eligibility(
            eligible=False,
            mode="cold_container_required",
            reason=(
                "Patch touches Rust/non-worker files "
                f"{list(rust_files + other_files)}; requires full cold-container build"
            ),
            touched_rust_files=rust_files,
            touched_worker_files=worker_files,
        )

    if baseline_root is None or source_root is None:
        return Tier0Eligibility(
            eligible=False, mode="cold_container_required",
            reason="Tier-0 requires both source revisions",
            touched_worker_files=worker_files,
        )
    active_surface = surface or default_xengine_surface()
    blast = analyze_changeset_blast_radius(
        active_surface,
        changed_files=changed,
        baseline_root=baseline_root,
        source_root=source_root,
        patch_text=patch_stats.patch.decode("utf-8", errors="replace"),
    )
    if not blast.can_hot_apply_in_workbench:
        return Tier0Eligibility(
            plan=blast,
            eligible=False,
            mode="cold_container_required",
            reason=(
                f"TargetSurface blast radius {blast.rung_name} cannot hot-apply in workbench; "
                "requires cold-container build"
            ),
            touched_rust_files=(),
            touched_worker_files=worker_files,
        )

    return Tier0Eligibility(
        plan=blast,
        eligible=True,
        mode="persistent_worker_python_only",
        reason=(
            f"Pure worker/xengine_worker/ patch ({len(worker_files)} file(s), {blast.rung_name}); "
            "eligible for Tier-0 persistent-worker pre-screen (cold Verify still mandatory)"
        ),
        touched_rust_files=(),
        touched_worker_files=worker_files,
    )


def evaluate_tier0_ministack_decision(
    metrics: Tier0MiniStackMetrics,
    spec: Tier0MiniStackSpec | None = None,
) -> Tier0MiniStackDecision:
    """Fail-closed Tier-0 Mini-Stack pre-screen evaluator."""
    cfg = spec or Tier0MiniStackSpec()
    reasons: list[str] = []
    speedup = metrics.baseline_step_ms / metrics.candidate_step_ms

    if cfg.require_cuda_graph_capture and not metrics.cuda_graph_captured:
        reasons.append(
            "[TKCC-2-01] Tier-0 mini-stack CUDAGraph capture failed "
            "| breaks low-latency decode graph invariant"
        )
    if cfg.require_zero_triton_recompilations and metrics.triton_recompilations > 0:
        reasons.append(
            f"[TKCC-2-02] Tier-0 observed {metrics.triton_recompilations} runtime Triton recompilation(s) "
            "| violates zero-recompilation hot-path gate"
        )
    if cfg.require_exact_greedy_match and metrics.greedy_exact_match_rate < 1.0:
        reasons.append(
            f"[TKCC-2-03] Tier-0 greedy exact match rate {metrics.greedy_exact_match_rate:.4f} < 1.0 "
            "| numerical/routing regression detected before full-model load"
        )
    if speedup < cfg.min_speedup_ratio:
        reasons.append(
            f"[TKCC-2-04] Tier-0 paired speedup {speedup:.4f}x < min {cfg.min_speedup_ratio:.4f}x "
            "| pruning negative/flat ROI candidate before 475 GiB cold verify"
        )

    passed = len(reasons) == 0
    return Tier0MiniStackDecision(
        passed_prescreen=passed,
        speedup_ratio=round(speedup, 4),
        proceed_to_cold_verify=passed,
        cold_verify_required=True,
        reasons=reasons,
    )


def run_workbench_tier0_prescreen(
    candidate_id: str,
    patch_stats: PatchStats,
    *,
    rpc_client: HotScreenClientProtocol,
    spec: Tier0MiniStackSpec | None = None,
    hook_code: str = "",
    evidence_dir: Path | None = None,
) -> tuple[Tier0MiniStackMetrics, Tier0MiniStackDecision]:
    """Execute a transactional `<5s` Tier-0 screen on a resident `WorkbenchGpuDaemon`."""
    cfg = spec or Tier0MiniStackSpec()
    base_resp = rpc_client.call("inner_screen")
    if not base_resp.get("ok", False):
        raise RuntimeError(
            f"Workbench baseline inner_screen failed: {base_resp.get('error', base_resp)}"
        )
    base_tok_s = float(base_resp["geomean_tok_s"])
    if not math.isfinite(base_tok_s) or base_tok_s <= 0:
        raise RuntimeError("Invalid incumbent throughput")
    base_step_ms = 1000.0 / base_tok_s

    patch_digest = hashlib.sha256(patch_stats.patch).hexdigest()
    started = time.monotonic()
    apply_resp = rpc_client.call(
        "hot_apply",
        candidate_id=candidate_id,
        changed_files=list(patch_stats.changed_files),
        patch_text=patch_stats.patch.decode("utf-8", errors="replace"),
        hook_code=hook_code,
        shadow_check=True,
    )
    apply_seconds = time.monotonic() - started
    try:
        if apply_resp.get("ok") is not True or apply_resp.get("committed") is not True:
            raise RuntimeError(f"Tier-0 apply failed: {apply_resp.get('failure_kind')}")
        if apply_resp.get("applied_patch_sha256") != patch_digest:
            raise RuntimeError("Tier-0 patch execution evidence missing or mismatched")
        cand_resp = rpc_client.call("inner_screen")
        if not cand_resp.get("ok", False):
            raise RuntimeError(
                f"Workbench candidate inner_screen failed: {cand_resp.get('error', cand_resp)}"
            )
        if cand_resp.get("active_patch_sha256") != patch_digest:
            raise RuntimeError("Tier-0 screen did not exercise the applied patch")
        cand_tok_s = float(cand_resp["geomean_tok_s"])
        if not math.isfinite(cand_tok_s) or cand_tok_s <= 0:
            raise RuntimeError("Invalid candidate throughput")
        cand_step_ms = 1000.0 / cand_tok_s
        eager_steps = cand_resp["eager_fallback_steps"]
        guard_fails = cand_resp["graph_guard_failures"]
        recomps = cand_resp["triton_recompilations"]
        counters = (eager_steps, guard_fails, recomps, cand_resp["graph_replay_steps"])
        if any(type(value) is not int or value < 0 for value in counters):
            raise RuntimeError("Invalid Tier-0 graph telemetry")
        token_match = float(apply_resp["shadow_token_match_rate"])
        if not 0 <= token_match <= 1:
            raise RuntimeError("Invalid shadow match rate")
        metrics = Tier0MiniStackMetrics(
            cuda_graph_captured=(eager_steps == 0 and guard_fails == 0 and cand_resp["graph_replay_steps"] > 0),
            triton_recompilations=recomps,
            greedy_exact_match_rate=token_match,
            baseline_step_ms=round(base_step_ms, 4),
            candidate_step_ms=round(cand_step_ms, 4),
        )
        decision = evaluate_tier0_ministack_decision(metrics, cfg)
        if evidence_dir is not None:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            (evidence_dir / "tier0-workbench-report.json").write_text(
                json.dumps(
                    {
                        "baseline": base_resp,
                        "hot_apply": apply_resp,
                        "candidate": cand_resp,
                        "metrics": metrics.model_dump(mode="json"),
                        "decision": decision.model_dump(mode="json"),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return metrics, decision
    finally:
        restored = None
        rollback_seconds = None
        try:
            if apply_resp.get("committed"):
                started = time.monotonic()
                restored = rpc_client.call("rollback_last", candidate_id=candidate_id)
                rollback_seconds = time.monotonic() - started
                if restored.get("ok") is not True or restored.get("rolled_back") is not True:
                    raise RuntimeError("Tier-0 incumbent restoration failed")
        finally:
            if evidence_dir is not None:
                evidence_dir.mkdir(parents=True, exist_ok=True)
                with (evidence_dir / "tier0-transitions.jsonl").open("a", encoding="utf-8") as stream:
                    record = {
                        "candidate_id": candidate_id,
                        "patch_sha256": patch_digest,
                        "apply_s": apply_seconds,
                        "rollback_s": rollback_seconds,
                        "apply": apply_resp,
                        "restore": restored,
                    }
                    stream.write(json.dumps(record, sort_keys=True) + "\n")

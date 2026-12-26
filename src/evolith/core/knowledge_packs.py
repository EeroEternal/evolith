"""Git-Tracked Structured Knowledge Capsules (`knowledge_packs/`).

Provides the single canonical repository-resident store for verified Ring-2
`DistilledFact` capsules (`facts.jsonl`), Ring-1 `DeclarativeGuardSpec`
contracts (`guards.json`), and read-only generated `benchmark_priors.json`
derived strictly from SHA-256-verified raw `EvalithReceiptV1` files and the
append-only hash-chained Promotion Ledger (`ledger/promotions.jsonl`).

Core principle:
    Knowledge packs only *record* adjudication outcomes; they never *decide* them.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
)
from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    DistilledGuardRegistry,
    load_distilled_guards,
    save_distilled_guards,
)
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    InvalidationFingerprint,
    _canonical_arch_family,
    _format_fact_lines,
    _select_and_format_facts,
    compute_fact_id,
    scan_privacy_leaks,
)
from evolith.core.knowledge_tiering import audit_knowledge_pack_tiering
from evolith.core.promotion_ledger import (
    BENCHMARK_RECEIPTS_DIRNAME,
    EXPERIMENTS_DIRNAME,
    MANDATORY_EVIDENCE_PACKS,
    PRIOR_SCENARIO_SPECS,
    PROMOTABLE_APPROVAL_STATES,
    PROMOTION_LEDGER_RELPATH,
    RUNS_REGISTRY_FILENAME,
    VERDICTS_DIRNAME,
    VERIFIED_WINNER_APPROVAL_STATES,
    BenchmarkContract,
    CandidateApprovalState,
    FailStopReceiptWitness,
    PromotionLedger,
    ReceiptVerificationError,
    RunsRegistry,
    canonical_json_sha256,
    load_abba_manifests,
    load_abba_manifests_raw,
    load_raw_historical_baseline_snapshots,
    load_verified_receipt,
    match_receipt_scenario,
    sync_promotion_ledger_append_only,
    validate_abba_experiment,
    validate_benchmark_contract,
    validate_benchmark_contract_identity,
    verify_pack_against_trusted_baseline,
    verify_promotion_ledger,
)
from evolith.core.upstream_knowledge import verify_upstream_research_packs

KNOWLEDGE_PACKS_DIRNAME = "knowledge_packs"
FACTS_JSONL_FILENAME = "facts.jsonl"
GUARDS_JSON_FILENAME = "guards.json"
BENCHMARK_PRIORS_FILENAME = "benchmark_priors.json"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_STALL_OR_OOM_METRIC_FLAGS: tuple[str, ...] = (
    "l32k_phase_stalled",
    "l32k_phase647_stalled",
    "l32k_oom_rejected",
)


def compute_prior_run_metrics_seal(
    *,
    run_key: str,
    engine: str,
    run_id: str,
    receipt_sha256: str,
    gates_passed: str,
    metrics: dict[str, float | int],
) -> str:
    """Compute a deterministic canonical SHA-256 seal over immutable run provenance & metrics."""
    payload = {
        "engine": engine,
        "gates_passed": gates_passed,
        "metrics": {k: metrics[k] for k in sorted(metrics)},
        "receipt_sha256": receipt_sha256,
        "run_id": run_id,
        "run_key": run_key,
    }
    return canonical_json_sha256(payload)


def compute_priors_history_seal(
    *,
    gpu_arch: str,
    evalith_suite: str,
    ledger_head_sha256: str | None,
    runs: Sequence[BenchmarkPriorRun],
) -> str:
    """Compute a deterministic canonical SHA-256 seal over the full ordered prior archive."""
    payload = {
        "evalith_suite": evalith_suite,
        "gpu_arch": gpu_arch,
        "ledger_head_sha256": ledger_head_sha256,
        "runs": [
            {
                "abba_group_id": r.abba_group_id,
                "abba_role": r.abba_role,
                "approval_state": r.approval_state.value,
                "engine": r.engine,
                "gates_passed": r.gates_passed,
                "is_deployment_approved": r.is_deployment_approved,
                "is_incumbent": r.is_incumbent,
                "is_verified_abba_winner": r.is_verified_abba_winner,
                "metrics_seal_sha256": r.metrics_seal_sha256,
                "paired_group_id": r.paired_group_id,
                "previous_incumbent_run_key": r.previous_incumbent_run_key,
                "receipt_sha256": r.receipt_sha256,
                "run_id": r.run_id,
                "run_key": r.run_key,
                "witness_receipt_sha256": r.witness_receipt_sha256,
            }
            for r in runs
        ],
    }
    return canonical_json_sha256(payload)


def _gates_fraction_all_passed(gates_passed: str) -> bool:
    parts = gates_passed.strip().split("/")
    if len(parts) != 2:
        return False
    try:
        passed_n = int(parts[0].strip())
        total_n = int(parts[1].strip())
    except ValueError:
        return False
    return total_n > 0 and passed_n == total_n


def _has_complete_six_scenario_metrics(metrics: dict[str, float | int]) -> bool:
    for prefix, _ in PRIOR_SCENARIO_SPECS:
        if (
            f"{prefix}_tps" not in metrics
            or f"{prefix}_ttft_ms" not in metrics
            or f"{prefix}_tpot_ms" not in metrics
        ):
            return False
    return True


class BenchmarkPriorRun(BaseModel):
    """Single unmixed hardware benchmark execution record derived from one raw receipt + ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_key: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    receipt_sha256: str
    witness_receipt_sha256: str | None = None
    gates_passed: str = Field(min_length=1)
    created_at_utc: str | None = None
    min_completion_rate: float | None = None
    is_incumbent: bool = False
    previous_incumbent_run_key: str | None = None
    approval_state: CandidateApprovalState = CandidateApprovalState.PROPOSED
    is_verified_abba_winner: bool = False
    is_deployment_approved: bool = False
    paired_group_id: str | None = None
    abba_group_id: str | None = None
    abba_role: Literal["A1", "B1", "B2", "A2"] | None = None
    metrics_seal_sha256: str | None = None
    config_summary: str = ""
    metrics: dict[str, float | int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_single_run_receipt(self) -> BenchmarkPriorRun:
        if not _SHA256_HEX_RE.match(self.receipt_sha256):
            raise ValueError(
                f"[Evolith-KDG-11] Invalid `receipt_sha256` `{self.receipt_sha256}` on `{self.run_key}` | "
                "every benchmark prior run must anchor to one 64-hex SHA-256 execution receipt | "
                "Fix: compute `hashlib.sha256(receipt_bytes).hexdigest()` for the single run."
            )
        if self.witness_receipt_sha256 is not None and not _SHA256_HEX_RE.match(
            self.witness_receipt_sha256
        ):
            raise ValueError(
                f"[Evolith-KDG-11] Invalid `witness_receipt_sha256` on `{self.run_key}`"
            )
        if not self.metrics:
            raise ValueError(
                f"[Evolith-KDG-11] Empty `metrics` on `{self.run_key}` (`run_id={self.run_id}`) | "
                "benchmark prior entries must carry measured scalar metrics | "
                "Fix: populate single-run scenario metrics from the receipt JSON."
            )
        if (self.abba_group_id is None) != (self.abba_role is None):
            raise ValueError(
                f"[Evolith-KDG-14] Incomplete AB/BA metadata on `{self.run_key}` "
                f"(`abba_group_id={self.abba_group_id!r}`, `abba_role={self.abba_role!r}`) | "
                "AB/BA leg identity requires both a non-empty `abba_group_id` and `abba_role` in {A1, B1, B2, A2} | "
                "Fix: set both `abba_group_id` and `abba_role` together, or leave both null."
            )
        if self.abba_group_id is not None and not self.abba_group_id.strip():
            raise ValueError(
                f"[Evolith-KDG-14] Blank `abba_group_id` on `{self.run_key}` | "
                "AB/BA experiments must declare a non-empty group identifier | "
                "Fix: assign a non-empty `abba_group_id` shared by all 4 legs."
            )
        if self.paired_group_id is not None and not self.paired_group_id.strip():
            raise ValueError(
                f"[Evolith-KDG-12] Blank `paired_group_id` on `{self.run_key}` | "
                "paired-repeat experiments must declare a non-empty group identifier | "
                "Fix: assign a non-empty `paired_group_id` shared by all repeat legs."
            )
        if self.is_incumbent and self.approval_state not in PROMOTABLE_APPROVAL_STATES:
            raise ValueError(
                f"[Evolith-KDG-12] Incumbent `{self.run_key}` has non-promotable `approval_state={self.approval_state.value}` | "
                "only ACCEPTED ledger states may establish `is_incumbent=True` | "
                "Fix: rebuild `benchmark_priors.json` from `ledger/promotions.jsonl`."
            )
        if (
            self.is_verified_abba_winner
            and self.approval_state not in VERIFIED_WINNER_APPROVAL_STATES
        ):
            raise ValueError(
                f"[Evolith-KDG-14] Run `{self.run_key}` sets `is_verified_abba_winner=True` with "
                f"`approval_state={self.approval_state.value}` | "
                "only ABBA_VERIFIED or DEPLOYMENT_APPROVED runs may claim verified AB/BA winner status | "
                "Fix: rebuild `benchmark_priors.json` from `ledger/promotions.jsonl`."
            )
        if (
            self.is_deployment_approved
            and self.approval_state != CandidateApprovalState.DEPLOYMENT_APPROVED
        ):
            raise ValueError(
                f"[Evolith-KDG-12] Run `{self.run_key}` sets `is_deployment_approved=True` with "
                f"`approval_state={self.approval_state.value}`"
            )
        if self.metrics_seal_sha256 is not None:
            if not _SHA256_HEX_RE.match(self.metrics_seal_sha256):
                raise ValueError(
                    f"[Evolith-KDG-11] Invalid `metrics_seal_sha256` `{self.metrics_seal_sha256}` on `{self.run_key}` | "
                    "metrics seal must be a 64-hex SHA-256 digest | "
                    "Fix: compute via `compute_prior_run_metrics_seal(...)`."
                )
            expected_seal = compute_prior_run_metrics_seal(
                run_key=self.run_key,
                engine=self.engine,
                run_id=self.run_id,
                receipt_sha256=self.receipt_sha256,
                gates_passed=self.gates_passed,
                metrics=self.metrics,
            )
            if self.metrics_seal_sha256 != expected_seal:
                raise ValueError(
                    f"[Evolith-KDG-11] Tampered metrics on `{self.run_key}` (`run_id={self.run_id}`): "
                    f"`metrics_seal_sha256` `{self.metrics_seal_sha256[:12]}` != computed `{expected_seal[:12]}` | "
                    "historical single-run metrics are sealed and immutable | "
                    "Fix: restore exact measured receipt metrics instead of editing historical values."
                )
        return self


class HardwareBenchmarkPriors(BaseModel):
    """Read-only generated benchmark priors view stored in `knowledge_packs/<arch>/benchmark_priors.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.benchmark_priors.v1"] = "evolith.benchmark_priors.v1"
    gpu_arch: str = Field(min_length=1)
    soc: str = ""
    cann_version: str = ""
    aic_cores: int = Field(default=0, ge=0)
    aiv_cores: int = Field(default=0, ge=0)
    hbm_gib_per_die: int = Field(default=0, ge=0)
    interconnect: str = ""
    topology_key: str = ""
    model_family: str = ""
    model: str = ""
    evalith_suite: str = ""
    min_archived_runs: int = Field(default=1, ge=1)
    generated_from_ledger_head_sha256: str = Field(min_length=64, max_length=64)
    history_seal_sha256: str = Field(min_length=64, max_length=64)
    runs: tuple[BenchmarkPriorRun, ...] = Field(min_length=1)

    @staticmethod
    def _is_eligible_lossless_shape(run: BenchmarkPriorRun) -> bool:
        if not _gates_fraction_all_passed(run.gates_passed):
            return False
        if run.metrics.get("kv_fp8_calibrated_lossy"):
            return False
        if any(run.metrics.get(flag) for flag in _STALL_OR_OOM_METRIC_FLAGS):
            return False
        if run.approval_state == CandidateApprovalState.EXTERNAL_BASELINE_REFERENCE:
            return False
        if run.min_completion_rate is not None and run.min_completion_rate < 0.99:
            return False
        return _has_complete_six_scenario_metrics(run.metrics)

    @model_validator(mode="after")
    def _validate_priors_integrity(self) -> HardwareBenchmarkPriors:
        if len(self.runs) < self.min_archived_runs:
            raise ValueError(
                f"[Evolith-KDG-11] `benchmark_priors.json` contains {len(self.runs)} runs < "
                f"`min_archived_runs={self.min_archived_runs}` | "
                "historical trials (including failed/rejected runs) must never be pruned from the lineage archive | "
                "Fix: restore all deleted historical runs so `len(runs) >= min_archived_runs`."
            )
        run_keys = [r.run_key for r in self.runs]
        if len(run_keys) != len(set(run_keys)):
            raise ValueError(
                f"[Evolith-KDG-11] Duplicate `run_key` in `benchmark_priors.json`: {run_keys} | "
                "each measured experiment must occupy a distinct key | "
                "Fix: assign a unique `run_key` per experimental receipt."
            )
        run_ids = [r.run_id for r in self.runs]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError(
                f"[Evolith-KDG-11] Duplicate `run_id` in `benchmark_priors.json`: {run_ids} | "
                "reusing a single receipt across multiple rows obscures single-run provenance | "
                "Fix: keep one `BenchmarkPriorRun` per `run_id`."
            )
        incumbents = [r.run_key for r in self.runs if r.is_incumbent]
        if len(incumbents) > 1:
            raise ValueError(
                f"[Evolith-KDG-11] Multiple `is_incumbent=True` runs {incumbents} in `benchmark_priors.json` | "
                "incumbent baselines must come from a single unmixed execution receipt | "
                "Fix: mark only the single active incumbent receipt `is_incumbent=True`."
            )
        any_eligible_lossless = any(self._is_eligible_lossless_shape(r) for r in self.runs)
        if any_eligible_lossless and len(incumbents) == 0:
            raise ValueError(
                "[Evolith-KDG-12] No `is_incumbent=True` run found in `benchmark_priors.json` despite "
                "archived eligible lossless 6-scenario receipt(s) | "
                "clearing all `is_incumbent` flags bypasses Evolith's incumbent lineage governance | "
                "Fix: mark the single verified undefeated lossless incumbent `is_incumbent=True`."
            )
        if len(incumbents) == 1:
            idx_by_key = {r.run_key: idx for idx, r in enumerate(self.runs)}
            by_key = {r.run_key: r for r in self.runs}
            inc = by_key[incumbents[0]]
            if not _gates_fraction_all_passed(inc.gates_passed):
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` has failing `gates_passed={inc.gates_passed!r}` | "
                    "only 100% gate-passing receipts may serve as an Evolith incumbent | "
                    "Fix: set `is_incumbent=False` on failing trials and preserve the last passing incumbent."
                )
            if inc.metrics.get("kv_fp8_calibrated_lossy"):
                raise ValueError(
                    f"[Evolith-KDG-12] Lossy run `{inc.run_key}` (`kv_fp8_calibrated_lossy=1`) cannot be promoted "
                    "as the default lossless incumbent | "
                    "calibrated_lossy KV quantization must stay on an explicit lossy track | "
                    "Fix: keep the last ACCEPTED lossless receipt as `is_incumbent=True`."
                )
            if any(inc.metrics.get(flag) for flag in _STALL_OR_OOM_METRIC_FLAGS):
                raise ValueError(
                    f"[Evolith-KDG-12] Stalled or OOM-rejected run `{inc.run_key}` cannot serve as incumbent | "
                    "incumbent baselines must complete every scenario without timeout or OOM | "
                    "Fix: keep the last clean ACCEPTED lossless receipt as `is_incumbent=True`."
                )
            if not _has_complete_six_scenario_metrics(inc.metrics):
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` (`run_id={inc.run_id}`) lacks complete "
                    f"6-scenario TPS + TTFT + TPOT metrics (`len(PRIOR_SCENARIO_SPECS)={len(PRIOR_SCENARIO_SPECS)}`) | "
                    "TPS-only or partial receipts must never bypass formal adjudication | "
                    "Fix: populate all 6 scenario `*_tps`, `*_ttft_ms`, and `*_tpot_ms` fields from the raw receipt."
                )

            eligible_indices = [
                idx
                for idx, r in enumerate(self.runs)
                if r.engine == inc.engine and self._is_eligible_lossless_shape(r)
            ]
            seed_idx = eligible_indices[0]
            inc_idx = idx_by_key[inc.run_key]
            seed_run = self.runs[seed_idx]
            if seed_run.previous_incumbent_run_key is not None:
                raise ValueError(
                    f"[Evolith-KDG-12] Earliest eligible baseline `{seed_run.run_key}` must have "
                    f"`previous_incumbent_run_key=None` (got {seed_run.previous_incumbent_run_key!r})"
                )

            chain_keys: set[str] = {inc.run_key}
            cur_run = inc
            cur_idx = inc_idx
            while cur_idx > seed_idx:
                prev_key = (cur_run.previous_incumbent_run_key or "").strip()
                if not prev_key or prev_key == cur_run.run_key or prev_key not in by_key:
                    raise ValueError(
                        f"[Evolith-KDG-12] Lineage node `{cur_run.run_key}` must specify a valid preceding "
                        f"`previous_incumbent_run_key` walking back to seed `{seed_run.run_key}` "
                        f"(got {cur_run.previous_incumbent_run_key!r})"
                    )
                if prev_key in chain_keys:
                    raise ValueError(
                        f"[Evolith-KDG-12] Cycle detected at `{prev_key}` in `previous_incumbent_run_key` chain"
                    )
                prev_run = by_key[prev_key]
                prev_idx = idx_by_key[prev_key]
                if prev_idx >= cur_idx or prev_run.engine != inc.engine:
                    raise ValueError(
                        f"[Evolith-KDG-12] `previous_incumbent_run_key={prev_key!r}` on `{cur_run.run_key}` "
                        "must reference an earlier receipt from the same engine"
                    )
                if not self._is_eligible_lossless_shape(prev_run):
                    raise ValueError(
                        f"[Evolith-KDG-12] `previous_incumbent_run_key={prev_key!r}` lacks complete 6-scenario "
                        "lossless metrics"
                    )
                chain_keys.add(prev_key)
                cur_run = prev_run
                cur_idx = prev_idx

            if cur_idx != seed_idx:
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` lineage terminated at `{cur_run.run_key}` "
                    f"instead of earliest eligible baseline `{seed_run.run_key}`"
                )
            orphaned_lineage = [
                r.run_key
                for r in self.runs
                if r.engine == inc.engine
                and r.previous_incumbent_run_key is not None
                and r.run_key not in chain_keys
            ]
            if orphaned_lineage:
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` bypassed recorded incumbent lineage node(s) "
                    f"{orphaned_lineage}"
                )

        if not _SHA256_HEX_RE.match(self.generated_from_ledger_head_sha256):
            raise ValueError(
                f"[Evolith-KDG-15] Invalid `generated_from_ledger_head_sha256` `{self.generated_from_ledger_head_sha256}` | "
                "benchmark_priors.json must bind to a verified 64-hex promotion ledger head digest | "
                "Fix: run `evolith knowledge rebuild`."
            )
        if not _SHA256_HEX_RE.match(self.history_seal_sha256):
            raise ValueError(
                f"[Evolith-KDG-11] Invalid `history_seal_sha256` `{self.history_seal_sha256}`"
            )
        expected_history_seal = compute_priors_history_seal(
            gpu_arch=self.gpu_arch,
            evalith_suite=self.evalith_suite,
            ledger_head_sha256=self.generated_from_ledger_head_sha256,
            runs=self.runs,
        )
        if self.history_seal_sha256 != expected_history_seal:
            raise ValueError(
                f"[Evolith-KDG-11] Tampered `history_seal_sha256` "
                f"(`{self.history_seal_sha256[:12]}` != `{expected_history_seal[:12]}`) | "
                "benchmark_priors.json is a read-only view generated from raw receipts and ledger | "
                "Fix: run `evolith knowledge rebuild`."
            )

        leaks = scan_privacy_leaks(
            json.dumps(self.model_dump(mode="json"), sort_keys=True),
            "HardwareBenchmarkPriors",
        )
        if leaks:
            raise ValueError(leaks[0])
        return self

    def _find_run(self, run_id_or_key: str) -> BenchmarkPriorRun | None:
        for r in self.runs:
            if r.run_key == run_id_or_key or r.run_id == run_id_or_key:
                return r
        return None

    def incumbent_run(self) -> BenchmarkPriorRun | None:
        return next((r for r in self.runs if r.is_incumbent), None)

    def is_incumbent(self, run_id_or_key: str) -> bool:
        r = self._find_run(run_id_or_key)
        return bool(r is not None and r.is_incumbent)

    def is_verified_winner(self, run_id_or_key: str) -> bool:
        r = self._find_run(run_id_or_key)
        return bool(
            r is not None
            and r.is_verified_abba_winner
            and r.approval_state in VERIFIED_WINNER_APPROVAL_STATES
        )

    def is_deployment_approved(self, run_id_or_key: str) -> bool:
        r = self._find_run(run_id_or_key)
        return bool(
            r is not None
            and r.is_deployment_approved
            and r.approval_state == CandidateApprovalState.DEPLOYMENT_APPROVED
        )

    def approval_state_for(self, run_id_or_key: str) -> CandidateApprovalState:
        r = self._find_run(run_id_or_key)
        return r.approval_state if r is not None else CandidateApprovalState.PROPOSED


def verify_benchmark_priors_promotion(
    previous: HardwareBenchmarkPriors,
    candidate: HardwareBenchmarkPriors,
) -> None:
    """Enforce append-only immutable run preservation, prefix order, and direct lineage transition."""
    if candidate.min_archived_runs < previous.min_archived_runs:
        raise ValueError(
            f"[Evolith-KDG-11] `min_archived_runs` lowered from {previous.min_archived_runs} to "
            f"{candidate.min_archived_runs} | "
            "the archive floor must monotonically preserve historical lineage | "
            f"Fix: keep `min_archived_runs >= {previous.min_archived_runs}`."
        )
    prev_keys = [r.run_key for r in previous.runs]
    cand_keys = [r.run_key for r in candidate.runs]
    cand_by_key = {r.run_key: r for r in candidate.runs}
    for old_run in previous.runs:
        if old_run.run_key not in cand_by_key:
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` (`run_id={old_run.run_id}`) was deleted | "
                "benchmark_priors.json must preserve append-only experimental lineage | "
                "Fix: retain all historical runs (including failed or rejected trials)."
            )
    if cand_keys[: len(prev_keys)] != prev_keys:
        raise ValueError(
            "[Evolith-KDG-11] Historical run prefix ordering was modified | "
            "reordering historical runs alters chronological adjudication | "
            "Fix: preserve exact prefix ordering of prior runs."
        )
    for old_run in previous.runs:
        new_entry = cand_by_key[old_run.run_key]
        if (
            new_entry.run_id != old_run.run_id
            or new_entry.receipt_sha256 != old_run.receipt_sha256
            or new_entry.engine != old_run.engine
            or new_entry.gates_passed != old_run.gates_passed
        ):
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` mutated immutable provenance "
                "(`run_id`/`receipt_sha256`/`engine`/`gates_passed`)"
            )
        if new_entry.metrics != old_run.metrics:
            changed_keys = sorted(
                k
                for k in set(old_run.metrics) | set(new_entry.metrics)
                if old_run.metrics.get(k) != new_entry.metrics.get(k)
            )
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` (`run_id={old_run.run_id}`) mutated "
                f"historical `metrics` keys {changed_keys}"
            )
        for meta_field in (
            "abba_group_id",
            "abba_role",
            "paired_group_id",
            "previous_incumbent_run_key",
        ):
            old_v = getattr(old_run, meta_field)
            new_v = getattr(new_entry, meta_field)
            if old_v is not None and new_v != old_v:
                raise ValueError(
                    f"[Evolith-KDG-12] Prior run `{old_run.run_key}` mutated `{meta_field}` "
                    f"({old_v!r} -> {new_v!r})"
                )
    old_inc = previous.incumbent_run()
    new_inc = candidate.incumbent_run()
    if old_inc is not None and new_inc is None:
        raise ValueError(
            f"[Evolith-KDG-12] Active incumbent `{old_inc.run_key}` was cleared (`is_incumbent=False` on all runs)"
        )
    if old_inc is not None and new_inc is not None and new_inc.run_key != old_inc.run_key:
        if new_inc.previous_incumbent_run_key != old_inc.run_key:
            raise ValueError(
                f"[Evolith-KDG-12] New incumbent `{new_inc.run_key}` must set "
                f"`previous_incumbent_run_key={old_inc.run_key!r}` (got {new_inc.previous_incumbent_run_key!r})"
            )


def _extract_metrics_from_raw_receipt(
    rec: EvalithReceiptV1,
    auxiliary_metrics: dict[str, float | int],
) -> tuple[dict[str, float | int], str, float | None]:
    """Extract canonical scalar metrics, gate fraction, and min completion_rate from a raw receipt."""
    metrics: dict[str, float | int] = dict(auxiliary_metrics)
    for prefix, _ in PRIOR_SCENARIO_SPECS:
        sc = match_receipt_scenario(rec, prefix)
        if sc is None:
            continue
        metrics[f"{prefix}_tps"] = float(sc.output_tps)
        metrics[f"{prefix}_ttft_ms"] = float(sc.ttft_mean_ms)
        metrics[f"{prefix}_tpot_ms"] = float(sc.tpot_mean_ms)
        metrics[f"{prefix}_p99_itl_ms"] = float(sc.itl_p99_ms)
    passed_cases = sum(1 for c in rec.gates.cases if c.passed)
    total_cases = len(rec.gates.cases)
    gates_str = f"{passed_cases}/{total_cases}"
    min_cr = min((float(s.completion_rate) for s in rec.scenarios), default=None)
    return metrics, gates_str, min_cr


def rebuild_benchmark_priors(
    pack_dir: Path,
    *,
    check: bool = False,
    rebuild_ledger: bool = False,
    bootstrap_from_scratch: bool = False,
    policy: EvalithRegressionPolicy | None = None,
) -> tuple[HardwareBenchmarkPriors | None, list[str]]:
    """Generate (or `--check`) read-only `benchmark_priors.json` strictly from raw receipts + ledger."""
    violations: list[str] = []
    registry_path = pack_dir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME

    if not registry_path.is_file():
        return None, [
            f"[Evolith-KDG-15] Missing `{pack_dir.name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}`"
        ]

    try:
        registry = RunsRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [f"[Evolith-KDG-15] Invalid `runs_registry.json`: {exc}"]

    if rebuild_ledger:
        if check:
            return None, ["[Evolith-KDG-15] Cannot combine `check=True` with `rebuild_ledger=True`"]
        try:
            sync_promotion_ledger_append_only(
                pack_dir,
                policy=policy,
                bootstrap_from_scratch=bootstrap_from_scratch,
            )
        except Exception as exc:
            return None, [f"[Evolith-Ledger-01] Ledger sync failed: {exc}"]

    ledger, ledger_violations = verify_promotion_ledger(pack_dir, policy=policy)
    if ledger_violations or ledger is None:
        return None, ledger_violations

    generated_runs: list[BenchmarkPriorRun] = []
    for entry in registry.runs:
        try:
            loaded = load_verified_receipt(
                entry.run_id,
                entry.receipt_sha256,
                receipts_dir,
                allow_failstop_witness=entry.is_failstop_witness,
                expected_witness_sha256=entry.witness_receipt_sha256,
            )
        except ReceiptVerificationError as exc:
            violations.append(str(exc))
            continue

        if isinstance(loaded, FailStopReceiptWitness):
            metrics = dict(loaded.extra_metrics)
            metrics.update(entry.auxiliary_metrics)
            gates_str = f"{loaded.gate_passed_cases}/{loaded.gate_total_cases}"
            created_utc = None
            min_cr = 0.0
            witness_sha = entry.witness_receipt_sha256
        else:
            id_errs = validate_benchmark_contract_identity(
                loaded,
                expected_contract=registry.contract,
                is_external_reference=entry.is_external_reference,
            )
            if id_errs:
                violations.extend(id_errs)
                continue
            approval_state = ledger.approval_state_for(entry.run_key)
            if (
                entry.is_external_reference
                or entry.precision_track == "calibrated_lossy"
                or approval_state in PROMOTABLE_APPROVAL_STATES
            ):
                full_errs = validate_benchmark_contract(
                    loaded,
                    expected_contract=registry.contract,
                    is_external_reference=entry.is_external_reference,
                    check_apc90_contract=not entry.is_external_reference,
                )
                if full_errs:
                    violations.extend(full_errs)
                    continue
            metrics, gates_str, extracted_min_cr = _extract_metrics_from_raw_receipt(
                loaded, entry.auxiliary_metrics
            )
            min_cr = extracted_min_cr if extracted_min_cr is not None else 0.0
            created_utc = loaded.created_at_utc or None
            witness_sha = None

        seal = compute_prior_run_metrics_seal(
            run_key=entry.run_key,
            engine=entry.engine,
            run_id=entry.run_id,
            receipt_sha256=entry.receipt_sha256,
            gates_passed=gates_str,
            metrics=metrics,
        )
        run_obj = BenchmarkPriorRun(
            run_key=entry.run_key,
            engine=entry.engine,
            run_id=entry.run_id,
            receipt_sha256=entry.receipt_sha256,
            witness_receipt_sha256=witness_sha,
            gates_passed=gates_str,
            created_at_utc=created_utc,
            min_completion_rate=min_cr,
            is_incumbent=ledger.is_incumbent(entry.run_key),
            previous_incumbent_run_key=ledger.predecessor_for(entry.run_key),
            approval_state=ledger.approval_state_for(entry.run_key),
            is_verified_abba_winner=ledger.is_verified_winner(entry.run_key),
            is_deployment_approved=ledger.is_deployment_approved(entry.run_key),
            paired_group_id=entry.paired_group_id,
            abba_group_id=entry.abba_group_id,
            abba_role=entry.abba_role,
            metrics_seal_sha256=seal,
            config_summary=entry.config_summary,
            metrics=metrics,
        )
        generated_runs.append(run_obj)

    if violations:
        return None, violations

    history_seal = compute_priors_history_seal(
        gpu_arch=registry.gpu_arch,
        evalith_suite=registry.evalith_suite,
        ledger_head_sha256=ledger.head_sha256,
        runs=generated_runs,
    )
    try:
        generated = HardwareBenchmarkPriors(
            gpu_arch=registry.gpu_arch,
            soc=registry.soc,
            cann_version=registry.cann_version,
            aic_cores=registry.aic_cores,
            aiv_cores=registry.aiv_cores,
            hbm_gib_per_die=registry.hbm_gib_per_die,
            interconnect=registry.interconnect,
            topology_key=registry.topology_key,
            model_family=registry.model_family,
            model=registry.model,
            evalith_suite=registry.evalith_suite,
            min_archived_runs=registry.min_archived_runs,
            generated_from_ledger_head_sha256=ledger.head_sha256,
            history_seal_sha256=history_seal,
            runs=tuple(generated_runs),
        )
    except Exception as exc:
        return None, [f"[Evolith-KDG-12] Failed constructing HardwareBenchmarkPriors: {exc}"]

    rendered = json.dumps(generated.model_dump(mode="json"), indent=2, sort_keys=False) + "\n"
    if check:
        if not priors_path.is_file():
            return None, [
                f"[Evolith-KDG-15] Missing read-only generated `{pack_dir.name}/{BENCHMARK_PRIORS_FILENAME}` | "
                "benchmark_priors.json cannot be deleted from a mandatory evidence pack | "
                "Fix: run `evolith knowledge rebuild`."
            ]
        try:
            on_disk_dict = json.loads(priors_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, [
                f"[Evolith-KDG-15] Malformed `{pack_dir.name}/{BENCHMARK_PRIORS_FILENAME}`: {exc}"
            ]
        generated_dict = generated.model_dump(mode="json")
        if on_disk_dict != generated_dict:
            return generated, [
                f"[Evolith-KDG-15] `{pack_dir.name}/{BENCHMARK_PRIORS_FILENAME}` drifted from read-only "
                "reconstruction over raw `receipts/` + `ledger/promotions.jsonl` | "
                "hand-editing benchmark_priors.json (even with recomputed seals) is forbidden | "
                "Fix: restore unmodified receipts/ledger and run `evolith knowledge rebuild`."
            ]
        return generated, []

    tmp_p = priors_path.with_suffix(".json.tmp")
    tmp_p.write_text(rendered, encoding="utf-8")
    tmp_p.replace(priors_path)
    return generated, []


def _verify_pack_raw_receipts(
    project_root: Path,
    pack_dir: Path,
    priors: HardwareBenchmarkPriors,
    *,
    is_mandatory: bool,
) -> list[str]:
    """Verify SHA-256 and exact raw `EvalithReceiptV1` parity for EVERY run in `priors`."""
    violations: list[str] = []
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    if not receipts_dir.is_dir():
        if is_mandatory:
            violations.append(
                f"[Evolith-KDG-11] `{pack_dir.name}/{BENCHMARK_RECEIPTS_DIRNAME}/` is missing | "
                "mandatory benchmark-evidence pack cannot omit its `receipts/` directory | "
                "Fix: restore all raw receipt JSON files."
            )
        return violations

    for receipt_path in sorted(receipts_dir.glob("*.json")):
        rel_r = receipt_path.relative_to(project_root).as_posix()
        try:
            raw_text = receipt_path.read_text(encoding="utf-8")
        except OSError as exc:
            violations.append(f"[Evolith-KDG-11] {rel_r}: unreadable receipt ({exc})")
            continue
        violations.extend(scan_privacy_leaks(raw_text, rel_r))

    for run in priors.runs:
        is_failstop = run.witness_receipt_sha256 is not None
        try:
            loaded = load_verified_receipt(
                run.run_id,
                run.receipt_sha256,
                receipts_dir,
                allow_failstop_witness=is_failstop,
                expected_witness_sha256=run.witness_receipt_sha256,
            )
        except ReceiptVerificationError as exc:
            violations.append(str(exc))
            continue

        if isinstance(loaded, FailStopReceiptWitness):
            if (
                run.is_incumbent
                or run.is_verified_abba_winner
                or run.approval_state in PROMOTABLE_APPROVAL_STATES
            ):
                violations.append(
                    f"[Evolith-KDG-12] Failstop witness `{run.run_key}` (`run_id={run.run_id}`) "
                    "cannot advance past REJECTED"
                )
            continue

        rec = loaded
        passed_cases = sum(1 for c in rec.gates.cases if c.passed)
        total_cases = len(rec.gates.cases)
        rec_gates = f"{passed_cases}/{total_cases}"
        if total_cases > 0 and rec_gates != run.gates_passed:
            violations.append(
                f"[Evolith-KDG-11] {pack_dir.name}/receipts/{run.run_id}.json: `gates_passed` mismatch on "
                f"`{run.run_key}` (prior={run.gates_passed!r} != receipt={rec_gates!r})"
            )
        is_eligible_clean = priors._is_eligible_lossless_shape(run)
        for prefix, _ in PRIOR_SCENARIO_SPECS:
            sc = match_receipt_scenario(rec, prefix)
            if sc is None:
                if f"{prefix}_tps" in run.metrics:
                    violations.append(
                        f"[Evolith-KDG-11] `{run.run_key}` declares `{prefix}_tps` absent from raw receipt"
                    )
                continue
            for metric_key, expected_val in (
                (f"{prefix}_tps", float(sc.output_tps)),
                (f"{prefix}_ttft_ms", float(sc.ttft_mean_ms)),
                (f"{prefix}_tpot_ms", float(sc.tpot_mean_ms)),
                (f"{prefix}_p99_itl_ms", float(sc.itl_p99_ms)),
            ):
                if metric_key not in run.metrics:
                    if is_eligible_clean:
                        violations.append(
                            f"[Evolith-KDG-11] eligible run `{run.run_key}` omits `{metric_key}` "
                            f"present in raw receipt ({expected_val})"
                        )
                    continue
                prior_val = float(run.metrics[metric_key])
                if not math.isclose(prior_val, expected_val, rel_tol=0.0, abs_tol=1e-2):
                    violations.append(
                        f"[Evolith-KDG-11] `{run.run_key}` metric `{metric_key}={prior_val}` "
                        f"!= raw receipt `{expected_val}` | "
                        "benchmark_priors.json metrics must match the SHA-pinned raw EvalithReceiptV1 | "
                        "Fix: restore exact raw receipt metrics via `evolith knowledge rebuild`."
                    )
    return violations


_PACK_DIR_BY_CANONICAL_ARCH: dict[str, str] = {
    "sm120": "nvidia_sm120",
    "sm100": "nvidia_sm100",
    "sm90": "nvidia_sm90",
    "sail_ppu": "sail_ppu",
    "ascend_910c": "ascend_910c",
    "ascend_950pr": "ascend_950pr",
    "hygon_bw1000": "hygon_bw1000",
    "rocm": "amd_rocm",
}


def resolve_pack_dir_name(gpu_arch: str) -> str:
    canon = _canonical_arch_family(gpu_arch)
    return _PACK_DIR_BY_CANONICAL_ARCH.get(canon, canon or "generic")


def discover_knowledge_pack_dirs(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[Path, ...]:
    """Return sorted `<project_root>/knowledge_packs/<pack_id>` directories matching `hardware_arch`."""
    root = project_root / KNOWLEDGE_PACKS_DIRNAME
    if not root.is_dir():
        return ()
    all_dirs = tuple(sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")))
    if not hardware_arch:
        return all_dirs
    target_canon = _canonical_arch_family(hardware_arch)
    matched: list[Path] = []
    for d in all_dirs:
        if d.name == "common" or _canonical_arch_family(d.name) == target_canon:
            matched.append(d)
    return tuple(matched)


def load_knowledge_pack_facts(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[DistilledFact, ...]:
    """Load all `DistilledFact` capsules from matching `knowledge_packs/*/facts.jsonl` files."""
    by_id: dict[str, DistilledFact] = {}
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        facts_path = pack_dir / FACTS_JSONL_FILENAME
        if not facts_path.is_file():
            continue
        for raw_line in facts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            fact = DistilledFact.model_validate_json(line)
            by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[k] for k in sorted(by_id))


def load_knowledge_pack_guards(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[DeclarativeGuardSpec, ...]:
    """Load all `DeclarativeGuardSpec` contracts from matching `knowledge_packs/*/guards.json` files."""
    by_id: dict[str, DeclarativeGuardSpec] = {}
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        guards_path = pack_dir / GUARDS_JSON_FILENAME
        if not guards_path.is_file():
            continue
        reg = load_distilled_guards(guards_path)
        for guard in reg.guards:
            if guard.applies_to_arch(hardware_arch):
                by_id.setdefault(guard.rule_id, guard)
    return tuple(by_id[k] for k in sorted(by_id))


def _normalize_model_id(raw: str | None) -> str:
    clean = (raw or "").strip().lower()
    return clean.rsplit("/", 1)[-1] if clean else ""


def load_knowledge_pack_benchmark_priors(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    model_family: str | None = None,
    model: str | None = None,
) -> tuple[HardwareBenchmarkPriors, ...]:
    """Load and cryptographically verify `HardwareBenchmarkPriors` before runtime consumption."""
    priors_list: list[HardwareBenchmarkPriors] = []
    norm_mf = (model_family or "").strip().lower()
    norm_model = _normalize_model_id(model)
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        if not priors_path.is_file():
            continue
        verified_priors, errs = rebuild_benchmark_priors(pack_dir, check=True)
        if errs or verified_priors is None:
            raise ValueError(
                f"[Evolith-KDG-15] Refusing to consume unverified `{pack_dir.name}/{BENCHMARK_PRIORS_FILENAME}` "
                f"at runtime: {'; '.join(errs)}"
            )
        if (
            norm_mf
            and verified_priors.model_family.strip()
            and verified_priors.model_family.strip().lower() != norm_mf
        ):
            continue
        priors_list.append(verified_priors)
    if norm_model:
        exact = [p for p in priors_list if _normalize_model_id(p.model) == norm_model]
        if exact:
            return tuple(exact)
    return tuple(priors_list)


def _format_prior_run_metrics(metrics: dict[str, float | int]) -> str:
    parts: list[str] = []
    for prefix, _ in PRIOR_SCENARIO_SPECS:
        val = metrics.get(f"{prefix}_tps")
        if isinstance(val, (int, float)):
            parts.append(f"{prefix.upper()}={float(val):.1f}")
    if not parts:
        for key in sorted(metrics)[:6]:
            parts.append(f"{key}={metrics[key]}")
    return ", ".join(parts)


def _format_prior_run_parts(run: BenchmarkPriorRun) -> tuple[str, str]:
    role = (
        f"INCUMBENT|{run.approval_state.value}"
        if run.is_incumbent
        else ("EXTERNAL_REF" if run.engine not in {"xengine", "zstep"} else run.approval_state.value)
    )
    metric_str = _format_prior_run_metrics(run.metrics)
    core = (
        f"  * [{role}] `{run.run_key}` (`run_id={run.run_id}`, gates={run.gates_passed}): "
        f"{metric_str} tok/s"
    )
    cfg_tail = f" | {run.config_summary}" if run.config_summary else ""
    return core, cfg_tail


def render_benchmark_priors_section(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    model_family: str | None = None,
    model: str | None = None,
    max_chars: int = 1600,
) -> str:
    """Render APC-deterministic single-run benchmark priors for the RSI proposer prompt."""
    if max_chars <= 0:
        return ""
    priors_tuple = load_knowledge_pack_benchmark_priors(
        project_root,
        hardware_arch=hardware_arch,
        model_family=model_family,
        model=model,
    )
    if not priors_tuple:
        return ""

    title = "[Verified Single-Run Hardware Benchmark Priors (`knowledge_packs/*/benchmark_priors.json`)]"
    if len(title) > max_chars:
        return ""

    pack_specs: list[tuple[str, list[tuple[str, str]], list[tuple[str, str]]]] = []
    for priors in priors_tuple:
        topo_note = ""
        if active_fingerprint is not None:
            a_topo = active_fingerprint.topology_key.strip().lower()
            p_topo = priors.topology_key.strip().lower()
            if a_topo and p_topo and a_topo != p_topo:
                topo_note = f" [TOPOLOGY_NOTE: prior={p_topo}, active={a_topo}]"
        hdr = (
            f"- Target `{priors.gpu_arch}`"
            + (f" (`{priors.soc}`)" if priors.soc else "")
            + (f" topo=`{priors.topology_key}`" if priors.topology_key else "")
            + (
                f" model=`{priors.model or priors.model_family}`"
                if (priors.model or priors.model_family)
                else ""
            )
            + topo_note
        )
        ordered_runs = sorted(
            priors.runs,
            key=lambda r: 0 if r.is_incumbent else (1 if r.engine not in {"xengine", "zstep"} else 2),
        )
        essentials: list[tuple[str, str]] = []
        secondaries: list[tuple[str, str]] = []
        for run in ordered_runs:
            parts = _format_prior_run_parts(run)
            if run.is_incumbent or run.engine not in {"xengine", "zstep"}:
                essentials.append(parts)
            else:
                secondaries.append(parts)
        if not essentials and secondaries:
            essentials.append(secondaries.pop(0))
        pack_specs.append((hdr, essentials, secondaries))

    remaining_essential_bytes = sum(
        (len(hdr) + 1 + sum(len(core) + 1 for core, _ in essentials))
        for hdr, essentials, _ in pack_specs
        if essentials
    )

    used = len(title)
    pack_blocks: list[tuple[str, list[str], list[tuple[str, str]]]] = []
    for hdr, essentials, secondaries in pack_specs:
        if not essentials:
            continue
        remaining_essential_bytes -= len(hdr) + 1
        if used + len(hdr) + 1 > max_chars:
            break
        used += len(hdr) + 1
        rendered_bullets: list[str] = []
        for core, cfg_tail in essentials:
            remaining_essential_bytes -= len(core) + 1
            if used + len(core) + 1 > max_chars:
                break
            avail_tail = max_chars - (used + len(core) + 1) - max(0, remaining_essential_bytes)
            if cfg_tail and len(cfg_tail) <= avail_tail:
                bullet = core + cfg_tail
            elif cfg_tail and avail_tail >= 16:
                bullet = core + cfg_tail[: avail_tail - 3].rstrip() + "..."
            else:
                bullet = core
            rendered_bullets.append(bullet)
            used += len(bullet) + 1
        if rendered_bullets:
            pack_blocks.append((hdr, rendered_bullets, secondaries))
        else:
            used -= len(hdr) + 1

    # Pass 2: Append secondary historical trials with any remaining character budget.
    for _, rendered_bullets, secondaries in pack_blocks:
        for core, cfg_tail in secondaries:
            bullet = core + cfg_tail
            if used + len(bullet) + 1 > max_chars:
                break
            rendered_bullets.append(bullet)
            used += len(bullet) + 1

    if not pack_blocks:
        return ""
    lines = [title]
    for hdr, rendered_bullets, _ in pack_blocks:
        lines.append(hdr)
        lines.extend(rendered_bullets)
    return "\n".join(lines)


def render_knowledge_packs_with_ids(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 4500,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> tuple[str, tuple[str, ...]]:
    """Render APC-deterministic Git-tracked capsules and return `(rendered_text, injected_fact_ids)`."""
    if max_chars <= 0:
        return "", ()
    facts = load_knowledge_pack_facts(project_root, hardware_arch=hardware_arch)
    if not facts:
        return "", ()
    eff_fp = active_fingerprint
    if eff_fp is None and hardware_arch:
        eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
    header = "[Verified Hardware & Engine Knowledge Capsules (`knowledge_packs/`)]\n"
    bullet_budget = max_chars - len(header)
    if bullet_budget <= 0:
        return "", ()
    bullets, injected_ids = _select_and_format_facts(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=bullet_budget,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    if not bullets:
        return "", ()
    return (
        header + "\n".join(bullets),
        injected_ids,
    )


def render_knowledge_packs_section(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 4500,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> str:
    """Render APC-deterministic Git-tracked knowledge capsules scoped by `allowed_roots` & `hardware_arch`."""
    section, _ = render_knowledge_packs_with_ids(
        project_root,
        allowed_roots=allowed_roots,
        hardware_arch=hardware_arch,
        active_fingerprint=active_fingerprint,
        max_chars=max_chars,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    return section


def render_knowledge_packs_markdown(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
) -> str:
    """Render a human-readable Markdown view of `knowledge_packs/` on demand (`xengine-memory --markdown`)."""
    facts = load_knowledge_pack_facts(project_root, hardware_arch=hardware_arch)
    guards = load_knowledge_pack_guards(project_root, hardware_arch=hardware_arch)
    eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch) if hardware_arch else None
    bullets = _format_fact_lines(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=100_000,
    )
    lines: list[str] = ["# Evolith Verified Knowledge Capsules"]
    if bullets:
        lines.extend(["", "## Distilled Facts (`facts.jsonl`)", "", *bullets])
    if guards:
        lines.extend(["", "## Active Declarative Static Guards (`guards.json`)", ""])
        for g in guards:
            arch_tag = f" (`{g.gpu_arch}`)" if g.gpu_arch else ""
            lines.append(
                f"- **`{g.rule_id}`**{arch_tag} [{g.category}]: {g.violated_invariant} -> Fix: {g.canonical_fix}"
            )
    priors_md = render_benchmark_priors_section(
        project_root,
        hardware_arch=hardware_arch,
        active_fingerprint=eff_fp,
        max_chars=100_000,
    )
    if priors_md:
        lines.extend(
            ["", "## Single-Run Benchmark Priors (`benchmark_priors.json`)", "", priors_md]
        )
    return "\n".join(lines) + "\n"


def prune_superseded_facts_for_guards(
    facts: Sequence[DistilledFact],
    guards: Sequence[DeclarativeGuardSpec],
) -> tuple[list[DistilledFact], list[str]]:
    """Drop Ring-2 facts already enforced by promoted Ring-1 guards (`supersedes_fact_subjects`, exact or glob)."""
    superseded_ids = {g.rule_id for g in guards}
    superseded_patterns = tuple(
        subj.strip() for g in guards for subj in g.supersedes_fact_subjects if subj.strip()
    )
    kept: list[DistilledFact] = []
    pruned_ids: list[str] = []
    for fact in facts:
        subj = fact.subject_key.strip()
        if (fact.superseded_by_guard_id and fact.superseded_by_guard_id in superseded_ids) or any(
            fnmatch.fnmatchcase(subj, pat) for pat in superseded_patterns
        ):
            pruned_ids.append(fact.fact_id)
            continue
        kept.append(fact)
    return kept, pruned_ids


def export_facts_to_knowledge_pack(
    facts: Sequence[DistilledFact],
    pack_dir: Path,
    *,
    active_guards: Sequence[DeclarativeGuardSpec] = (),
    replace_existing: bool = False,
) -> Path:
    """Merge (or replace), apply subtractive guard GC, and atomically write `facts` sorted by `fact_id`."""
    facts_path = pack_dir / FACTS_JSONL_FILENAME
    by_id: dict[str, DistilledFact] = {}
    if not replace_existing and facts_path.is_file():
        for raw_line in facts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                existing = DistilledFact.model_validate_json(line)
                by_id[existing.fact_id] = existing
    for fact in facts:
        validated = DistilledFact.model_validate(fact.model_dump(mode="json"))
        by_id[validated.fact_id] = validated

    merged = [by_id[k] for k in sorted(by_id)]
    guards_to_apply: list[DeclarativeGuardSpec] = list(active_guards)
    local_guards_path = pack_dir / GUARDS_JSON_FILENAME
    if not guards_to_apply and local_guards_path.is_file():
        guards_to_apply = list(load_distilled_guards(local_guards_path).guards)
    if guards_to_apply:
        merged, _ = prune_superseded_facts_for_guards(merged, guards_to_apply)

    pack_dir.mkdir(parents=True, exist_ok=True)
    serialized_lines = [
        json.dumps(item.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for item in merged
    ]
    tmp_path = facts_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text(
        ("\n".join(serialized_lines) + "\n") if serialized_lines else "",
        encoding="utf-8",
    )
    tmp_path.replace(facts_path)
    return facts_path


def export_guards_to_knowledge_pack(
    guards: Sequence[DeclarativeGuardSpec],
    pack_dir: Path,
    *,
    replace_existing: bool = False,
) -> Path:
    """Merge (or replace) and atomically write `guards` sorted by `rule_id` into `<pack_dir>/guards.json`."""
    guards_path = pack_dir / GUARDS_JSON_FILENAME
    by_id: dict[str, DeclarativeGuardSpec] = {}
    if not replace_existing and guards_path.is_file():
        for g in load_distilled_guards(guards_path).guards:
            by_id[g.rule_id] = g
    for g in guards:
        by_id[g.rule_id] = g
    ordered = tuple(by_id[k] for k in sorted(by_id))
    save_distilled_guards(DistilledGuardRegistry(guards=ordered), guards_path)
    return guards_path


def _is_single_run_evalith_receipt_json(path: Path) -> bool:
    try:
        EvalithReceiptV1.model_validate_json(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def _verify_fact_abba_winner(
    *,
    project_root: Path,
    pack_dir: Path,
    rel_facts: str,
    lineno: int,
    fact: DistilledFact,
    priors: HardwareBenchmarkPriors | None,
    contract: BenchmarkContract | None,
    ledger: PromotionLedger | None = None,
    registry: RunsRegistry | None = None,
) -> list[str]:
    """Enforce strict 4-leg registered AB/BA manifest + verified ledger event + raw adjudication."""
    violations: list[str] = []
    witness = fact.minimized_witness or {}
    abba_ids = witness.get("abba_run_ids")
    has_exact_4_distinct = (
        isinstance(abba_ids, list)
        and len(abba_ids) == 4
        and all(isinstance(x, str) and x.strip() for x in abba_ids)
        and len({x.strip() for x in abba_ids}) == 4
    )

    if (
        isinstance(witness.get("tracked_evidence_relpath"), str)
        and witness["tracked_evidence_relpath"].strip()
    ):
        ev_file = project_root / witness["tracked_evidence_relpath"].strip()
        if ev_file.is_file() and _is_single_run_evalith_receipt_json(ev_file):
            violations.append(
                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` sets "
                f"`tracked_evidence_relpath={witness['tracked_evidence_relpath']!r}` pointing to a single-run "
                "`EvalithReceiptV1` JSON while claiming `verified_abba_winner` | "
                "a single-run receipt cannot spoof a 4-leg AB/BA verdict | "
                "Fix: provide a verified 4-leg AB/BA verdict and 4 distinct passing `abba_run_ids`."
            )

    if not has_exact_4_distinct:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            "`evidence_kind='verified_abba_winner'` without exact 4 distinct interleaved "
            "`abba_run_ids` (`[A1, B1, B2, A2]`) in `minimized_witness` | "
            "`tracked_evidence_relpath` alone never bypasses 4-leg raw-receipt AB/BA adjudication | "
            "Fix: provide exact 4 distinct `[A1, B1, B2, A2]` `abba_run_ids` backed by raw receipts, or downgrade `evidence_kind`."
        )
        return violations

    if priors is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but `{BENCHMARK_PRIORS_FILENAME}` is missing or invalid in `{pack_dir.name}/` | "
            "AB/BA winner witnesses cannot bypass adjudication when `benchmark_priors.json` is absent | "
            "Fix: archive all 4 `[A1, B1, B2, A2]` raw receipts and rebuild `benchmark_priors.json`."
        )
        return violations

    assert abba_ids is not None
    priors_by_run_id = {r.run_id: r for r in priors.runs}
    priors_idx_by_run_id = {r.run_id: idx for idx, r in enumerate(priors.runs)}
    priors_by_key = {r.run_key: r for r in priors.runs}
    a1_id, b1_id, b2_id, a2_id = (str(x).strip() for x in abba_ids)
    leg_ids = (a1_id, b1_id, b2_id, a2_id)
    missing_legs = [rid for rid in leg_ids if rid not in priors_by_run_id]
    if missing_legs:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` references "
            f"unknown `abba_run_ids` {missing_legs} absent from `{BENCHMARK_PRIORS_FILENAME}`"
        )
        return violations

    legs = tuple(priors_by_run_id[rid] for rid in leg_ids)
    engines = {lg.engine for lg in legs}
    lossy_tracks = {bool(lg.metrics.get("kv_fp8_calibrated_lossy")) for lg in legs}
    leg_indices = [priors_idx_by_run_id[rid] for rid in leg_ids]
    group_ids = {lg.abba_group_id for lg in legs}
    roles = tuple(lg.abba_role for lg in legs)
    if len(engines) != 1 or len(lossy_tracks) != 1:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"mix engines ({sorted(engines)}) or precision tracks (lossy={sorted(lossy_tracks)})"
        )
        return violations
    if not (leg_indices[0] < leg_indices[1] < leg_indices[2] < leg_indices[3]):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"indices {leg_indices} are not strictly chronological (`A1 < B1 < B2 < A2`)"
        )
        return violations
    if len(group_ids) != 1 or next(iter(group_ids)) is None or roles != ("A1", "B1", "B2", "A2"):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"lack matching `abba_group_id` ({sorted(str(g) for g in group_ids)}) or exact "
            f"`abba_role` tuple {roles!r} != ('A1', 'B1', 'B2', 'A2')"
        )
        return violations

    group_id = str(next(iter(group_ids)))
    expected_legs = {"A1": a1_id, "B1": b1_id, "B2": b2_id, "A2": a2_id}
    try:
        registered_manifests = load_abba_manifests(pack_dir)
    except Exception as exc:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: failed loading registered AB/BA manifests: {exc}"
        )
        return violations
    matched_manifest = next(
        (
            m
            for m in registered_manifests
            if m.abba_group_id == group_id and m.legs == expected_legs
        ),
        None,
    )
    if matched_manifest is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'` for `abba_run_ids={list(leg_ids)}`, but no "
            f"pre-registered AB/BA manifest in `{pack_dir.name}/experiments/*_abba.json` matches those exact 4 legs | "
            "ad-hoc post-hoc AB/BA claims are forbidden | "
            "Fix: register a pre-execution `experiments/<id>_abba.json` manifest and verify it through the promotion ledger."
        )
        return violations

    if ledger is None or registry is None or contract is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` requires a verified "
            f"`ledger/promotions.jsonl` and `experiments/runs_registry.json` in `{pack_dir.name}/`"
        )
        return violations

    abba_ev = ledger.abba_event_for(matched_manifest.experiment_id)
    if (
        abba_ev is None
        or abba_ev.candidate_run_id != b1_id
        or abba_ev.verdict != "ACCEPTED"
        or abba_ev.approval_state not in VERIFIED_WINNER_APPROVAL_STATES
    ):
        ev_desc = (
            f"{abba_ev.verdict}/{abba_ev.approval_state.value}"
            if abba_ev is not None
            else "missing"
        )
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but ledger `abba_experiment_adjudication` for "
            f"`{matched_manifest.experiment_id}` is `{ev_desc}` (requires ACCEPTED / ABBA_VERIFIED or DEPLOYMENT_APPROVED) | "
            "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` until raw 4-leg AB/BA adjudication passes."
        )
        return violations

    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    receipt_sha_by_id = {r.run_id: r.receipt_sha256 for r in registry.runs}
    reg_by_id = {r.run_id: r for r in registry.runs}

    inc_raw: EvalithReceiptV1 | None = None
    if matched_manifest.precision_track == "lossless":
        inc_run = priors.incumbent_run()
        ref_inc = inc_run
        if inc_run is not None and inc_run.run_id in (b1_id, b2_id):
            prev_k = inc_run.previous_incumbent_run_key
            ref_inc = priors_by_key.get(prev_k) if prev_k is not None else None
        if ref_inc is not None:
            try:
                loaded_inc = load_verified_receipt(
                    ref_inc.run_id, ref_inc.receipt_sha256, receipts_dir
                )
                if isinstance(loaded_inc, EvalithReceiptV1):
                    inc_raw = loaded_inc
            except ReceiptVerificationError as exc:
                violations.append(
                    f"[Evolith-KDG-14] {rel_facts}:{lineno}: incumbent raw receipt error: {exc}"
                )
                return violations

    verdict = validate_abba_experiment(
        matched_manifest,
        receipts_dir,
        receipt_sha_by_id,
        expected_contract=contract,
        run_by_id=reg_by_id,
        approved_incumbent_receipt=inc_raw,
    )
    if (
        verdict.verdict != "ACCEPTED"
        or verdict.approval_state not in VERIFIED_WINNER_APPROVAL_STATES
    ):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but raw 4-leg AB/BA adjudication failed "
            f"({'; '.join(verdict.reasons)}) | "
            "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` until all 4 raw legs pass."
        )
    return violations


def verify_repository_knowledge_packs(
    project_root: Path,
    *,
    baseline_path: Path | None = None,
    require_trusted_baseline: bool = False,
    verify_receipts: bool = True,
    verify_ledger: bool = True,
) -> list[str]:
    """Run `<1s` CPU-only CI verification over `<project_root>/knowledge_packs/`."""
    violations: list[str] = []
    legacy_facts_dir = project_root / "memory" / "facts"
    if legacy_facts_dir.is_dir():
        legacy_mds = sorted(p.name for p in legacy_facts_dir.glob("*.md") if p.is_file())
        if legacy_mds:
            violations.append(
                f"[Evolith-KDG-06] Legacy handwritten fact cards {legacy_mds} exist under `memory/facts/` | "
                "creates dual-track drift alongside structured `knowledge_packs/` capsules | "
                "Fix: migrate empirical facts into `knowledge_packs/<arch>/facts.jsonl` and remove `memory/facts/*.md`."
            )

    baseline_bundles, baseline_errors = load_raw_historical_baseline_snapshots(
        project_root,
        baseline_path=baseline_path,
        require_trusted_baseline=require_trusted_baseline,
    )
    violations.extend(baseline_errors)

    baseline_packs_with_priors: set[str] = set()
    for bundle in baseline_bundles:
        for pname, snap in bundle.packs.items():
            if snap.benchmark_priors_raw is not None or snap.runs_registry_raw is not None:
                baseline_packs_with_priors.add(pname)

    common_guards_path = project_root / KNOWLEDGE_PACKS_DIRNAME / "common" / GUARDS_JSON_FILENAME
    common_guards: tuple[DeclarativeGuardSpec, ...] = ()
    if common_guards_path.is_file():
        try:
            common_guards = load_distilled_guards(common_guards_path).guards
        except Exception:
            common_guards = ()

    discovered_dirs = discover_knowledge_pack_dirs(project_root)
    discovered_names = {d.name for d in discovered_dirs}
    for pname in sorted(baseline_packs_with_priors):
        if pname not in discovered_names:
            violations.append(
                f"[Evolith-KDG-11] Mandatory benchmark-evidence pack `knowledge_packs/{pname}` "
                "present in trusted baseline was deleted"
            )

    for pack_dir in discovered_dirs:
        pack_name = pack_dir.name
        is_mandatory_pack = (
            pack_name in MANDATORY_EVIDENCE_PACKS or pack_name in baseline_packs_with_priors
        )
        pack_guards: list[DeclarativeGuardSpec] = list(common_guards)
        guards_path = pack_dir / GUARDS_JSON_FILENAME
        if guards_path.is_file():
            raw_guards = guards_path.read_text(encoding="utf-8")
            rel_guards = guards_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_guards, rel_guards))
            try:
                reg = load_distilled_guards(guards_path)
                rule_ids = [g.rule_id for g in reg.guards]
                if rule_ids != sorted(rule_ids):
                    violations.append(
                        f"[Evolith-GuardDSL-12] {rel_guards}: guards must be sorted by `rule_id`"
                    )
                if pack_name != "common":
                    for g in reg.guards:
                        if g.gpu_arch is None:
                            violations.append(
                                f"[Evolith-GuardDSL-13] {rel_guards}: arch-agnostic guard `{g.rule_id}` "
                                f"(`gpu_arch=None`) is trapped inside `{pack_name}/` | "
                                "other hardware backends will silently miss it | "
                                "Fix: move arch-agnostic guards into `knowledge_packs/common/guards.json`."
                            )
                    pack_guards.extend(reg.guards)
            except Exception as exc:
                violations.append(
                    f"[Evolith-GuardDSL-12] {rel_guards}: invalid guard registry ({exc})"
                )

        superseded_patterns = tuple(
            (subj.strip(), g.rule_id)
            for g in pack_guards
            for subj in g.supersedes_fact_subjects
            if subj.strip()
        )

        priors: HardwareBenchmarkPriors | None = None
        ledger: PromotionLedger | None = None
        reg_obj: RunsRegistry | None = None
        ledger_lines: list[str] = []
        pack_contract: BenchmarkContract | None = None
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
        experiments_dir = pack_dir / EXPERIMENTS_DIRNAME
        verdicts_dir = pack_dir / VERDICTS_DIRNAME
        registry_path = experiments_dir / RUNS_REGISTRY_FILENAME
        ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH

        has_evidence_surface = (
            is_mandatory_pack
            or priors_path.is_file()
            or receipts_dir.is_dir()
            or experiments_dir.is_dir()
            or verdicts_dir.is_dir()
            or ledger_path.is_file()
        )

        if has_evidence_surface:
            if not priors_path.is_file():
                violations.append(
                    f"[Evolith-KDG-11] Mandatory `{pack_name}/{BENCHMARK_PRIORS_FILENAME}` is missing/deleted | "
                    "deleting benchmark_priors.json cannot bypass verification | "
                    "Fix: restore `benchmark_priors.json` via `evolith knowledge rebuild`."
                )
            if not receipts_dir.is_dir():
                violations.append(
                    f"[Evolith-KDG-11] Mandatory `{pack_name}/{BENCHMARK_RECEIPTS_DIRNAME}/` directory is missing/deleted | "
                    "deleting raw receipts cannot bypass verification | "
                    "Fix: restore all raw receipt files."
                )
            if not experiments_dir.is_dir() or not registry_path.is_file():
                violations.append(
                    f"[Evolith-KDG-15] Mandatory `{pack_name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` is missing/deleted"
                )
            if not ledger_path.is_file():
                violations.append(
                    f"[Evolith-Ledger-01] Mandatory `{pack_name}/{PROMOTION_LEDGER_RELPATH}` is missing/deleted"
                )

        if registry_path.is_file():
            try:
                reg_obj = RunsRegistry.model_validate_json(
                    registry_path.read_text(encoding="utf-8")
                )
                pack_contract = reg_obj.contract
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-15] `{pack_name}/experiments/runs_registry.json`: {exc}"
                )

        if ledger_path.is_file():
            ledger_lines = [
                ln.strip()
                for ln in ledger_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

        if priors_path.is_file():
            raw_priors = priors_path.read_text(encoding="utf-8")
            rel_priors = priors_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_priors, rel_priors))
            try:
                priors = HardwareBenchmarkPriors.model_validate_json(raw_priors)
                if pack_name != "common" and _canonical_arch_family(
                    priors.gpu_arch
                ) != _canonical_arch_family(pack_name):
                    violations.append(
                        f"[Evolith-KDG-11] {rel_priors}: `gpu_arch={priors.gpu_arch}` mismatches pack `{pack_name}`"
                    )
                if verify_receipts:
                    violations.extend(
                        _verify_pack_raw_receipts(
                            project_root,
                            pack_dir,
                            priors,
                            is_mandatory=has_evidence_surface,
                        )
                    )
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-11] {rel_priors}: invalid HardwareBenchmarkPriors ({exc})"
                )

        if (
            has_evidence_surface
            and verify_ledger
            and ledger_path.is_file()
            and registry_path.is_file()
            and receipts_dir.is_dir()
        ):
            ledger, ledger_errs = verify_promotion_ledger(pack_dir)
            violations.extend(ledger_errs)
            if not ledger_errs:
                _, rebuild_errs = rebuild_benchmark_priors(pack_dir, check=True)
                violations.extend(rebuild_errs)

        if priors is not None:
            cur_abba_raw = load_abba_manifests_raw(pack_dir)
            for bundle in baseline_bundles:
                base_snap = bundle.packs.get(pack_name)
                if base_snap is not None:
                    violations.extend(
                        verify_pack_against_trusted_baseline(
                            pack_name=pack_name,
                            baseline_ref=f"{bundle.baseline_ref}@{bundle.commit_sha[:10]}",
                            baseline_snap=base_snap,
                            current_priors_runs=priors.runs,
                            current_min_archived_runs=priors.min_archived_runs,
                            current_ledger=ledger,
                            current_ledger_lines=ledger_lines,
                            current_abba_manifests_raw=cur_abba_raw,
                        )
                    )

        _, tier_violations = audit_knowledge_pack_tiering(pack_dir)
        violations.extend(tier_violations)

        facts_path = pack_dir / FACTS_JSONL_FILENAME
        if facts_path.is_file():
            raw_text = facts_path.read_text(encoding="utf-8")
            rel_facts = facts_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_text, rel_facts))
            seen_ids: list[str] = []
            for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    fact = DistilledFact.model_validate_json(line)
                except Exception as exc:
                    violations.append(
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: invalid DistilledFact ({exc})"
                    )
                    continue
                expected_id = compute_fact_id(
                    kind=fact.kind,
                    gpu_arch=fact.fingerprint.gpu_arch,
                    subject_key=fact.subject_key,
                    scope_roots=fact.scope_roots,
                    topology_key=fact.fingerprint.topology_key,
                )
                if fact.fact_id != expected_id:
                    violations.append(
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: `fact_id` `{fact.fact_id}` != canonical `{expected_id}`"
                    )
                matched_guard_id = next(
                    (
                        gid
                        for pat, gid in superseded_patterns
                        if fnmatch.fnmatchcase(fact.subject_key.strip(), pat)
                    ),
                    None,
                )
                if matched_guard_id is not None:
                    violations.append(
                        f"[Evolith-KDG-10] {rel_facts}:{lineno}: fact `{fact.subject_key}` is already enforced "
                        f"by Ring-1 guard `{matched_guard_id}`"
                    )
                seen_ids.append(fact.fact_id)

                if fact.evidence_kind == CausalEvidenceKind.VERIFIED_ABBA_WINNER:
                    violations.extend(
                        _verify_fact_abba_winner(
                            project_root=project_root,
                            pack_dir=pack_dir,
                            rel_facts=rel_facts,
                            lineno=lineno,
                            fact=fact,
                            priors=priors,
                            contract=pack_contract,
                            ledger=ledger,
                            registry=reg_obj,
                        )
                    )

                if fact.minimized_witness and isinstance(
                    fact.minimized_witness.get("tracked_evidence_relpath"), str
                ):
                    ev_rel = fact.minimized_witness["tracked_evidence_relpath"]
                    ev_file = project_root / ev_rel
                    if not ev_file.is_file():
                        violations.append(
                            f"[Evolith-KDG-09] {rel_facts}:{lineno}: tracked evidence `{ev_rel}` not found"
                        )
                    else:
                        actual_sha = hashlib.sha256(ev_file.read_bytes()).hexdigest()
                        if actual_sha != fact.evidence_sha256:
                            violations.append(
                                f"[Evolith-KDG-09] {rel_facts}:{lineno}: `evidence_sha256` mismatch against `{ev_rel}` "
                                f"({fact.evidence_sha256[:12]} != {actual_sha[:12]})"
                            )

            if seen_ids != sorted(seen_ids) or len(seen_ids) != len(set(seen_ids)):
                violations.append(
                    f"[Evolith-KDG-08] {rel_facts}: lines must be deduplicated and strictly sorted by `fact_id`"
                )

    violations.extend(verify_upstream_research_packs(project_root))
    return violations


__all__ = [
    "BENCHMARK_PRIORS_FILENAME",
    "BENCHMARK_RECEIPTS_DIRNAME",
    "BenchmarkPriorRun",
    "CandidateApprovalState",
    "FACTS_JSONL_FILENAME",
    "GUARDS_JSON_FILENAME",
    "HardwareBenchmarkPriors",
    "KNOWLEDGE_PACKS_DIRNAME",
    "compute_prior_run_metrics_seal",
    "compute_priors_history_seal",
    "discover_knowledge_pack_dirs",
    "export_facts_to_knowledge_pack",
    "export_guards_to_knowledge_pack",
    "load_knowledge_pack_benchmark_priors",
    "load_knowledge_pack_facts",
    "load_knowledge_pack_guards",
    "prune_superseded_facts_for_guards",
    "rebuild_benchmark_priors",
    "render_benchmark_priors_section",
    "render_knowledge_packs_markdown",
    "render_knowledge_packs_section",
    "render_knowledge_packs_with_ids",
    "resolve_pack_dir_name",
    "verify_benchmark_priors_promotion",
    "verify_repository_knowledge_packs",
]

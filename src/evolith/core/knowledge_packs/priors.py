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
from evolith.core.knowledge import (
    scan_privacy_leaks,
)
from evolith.core.promotion_ledger import (
    BENCHMARK_RECEIPTS_DIRNAME,
    EXPERIMENTS_DIRNAME,
    PRIOR_SCENARIO_SPECS,
    PROMOTABLE_APPROVAL_STATES,
    RUNS_REGISTRY_FILENAME,
    VERIFIED_WINNER_APPROVAL_STATES,
    CandidateApprovalState,
    FailStopReceiptWitness,
    ReceiptVerificationError,
    RunsRegistry,
    canonical_json_sha256,
    load_verified_receipt,
    match_receipt_scenario,
    sync_promotion_ledger_append_only,
    validate_benchmark_contract,
    validate_benchmark_contract_identity,
    verify_promotion_ledger,
)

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

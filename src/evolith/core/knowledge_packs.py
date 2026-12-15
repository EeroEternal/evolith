"""Git-Tracked Structured Knowledge Capsules (`knowledge_packs/`).

Provides the single canonical repository-resident store for verified Ring-2
`DistilledFact` capsules (`facts.jsonl`) and Ring-1 `DeclarativeGuardSpec`
contracts (`guards.json`), replacing handwritten `memory/facts/*.md` prose cards:

1. **APC-Deterministic Layout**: `facts.jsonl` stores one `DistilledFact` per line
   sorted strictly by `fact_id` (no wall-clock timestamps or monotonically incrementing
   epoch counters in rendered prompt text), ensuring 100% byte-identical prompt prefixes
   and conflict-free Git merges across parallel branches.
2. **CPU-Only `<1s` CI Verification**: Validates schema invariants, `[Evolith-Priv-01]`
   zero-leak hygiene, deterministic `fact_id` sort order, guard positive/negative
   self-tests, and optional Git-tracked `evidence_path` SHA-256 bindings.
"""

from __future__ import annotations

from collections.abc import Sequence
import fnmatch
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithEngineFingerprint,
    EvalithGateSuiteResult,
    EvalithReceiptV1,
    EvalithScenarioMetrics,
    EvalithVerdictStatus,
    adjudicate_evalith_receipt,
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

KNOWLEDGE_PACKS_DIRNAME = "knowledge_packs"
FACTS_JSONL_FILENAME = "facts.jsonl"
GUARDS_JSON_FILENAME = "guards.json"
BENCHMARK_PRIORS_FILENAME = "benchmark_priors.json"
BENCHMARK_RECEIPTS_DIRNAME = "receipts"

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
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _match_receipt_scenario(
    rec: EvalithReceiptV1,
    prefix: str,
) -> EvalithScenarioMetrics | None:
    by_sid = {s.scenario_id: s for s in rec.scenarios}
    if prefix in by_sid:
        return by_sid[prefix]
    for sid, sc in by_sid.items():
        if sid.startswith(f"{prefix}_"):
            return sc
    if prefix == "l32k_apc90":
        for sid, sc in by_sid.items():
            if sid.startswith("l32k_"):
                return sc
    return None


_PRIOR_SCENARIO_SPECS: tuple[tuple[str, str], ...] = (
    ("b1", "B1 Single Stream"),
    ("c10", "C10 Medium Concurrency"),
    ("c32", "C32 High Concurrency"),
    ("c64", "C64 Saturation Concurrency"),
    ("l4k", "L4K Long Context"),
    ("l32k_apc90", "L32K APC90 Prefix Cache"),
)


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


class BenchmarkPriorRun(BaseModel):
    """Single unmixed hardware benchmark execution receipt (`1 run_id == 1 receipt_sha256`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_key: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    receipt_sha256: str
    gates_passed: str = Field(min_length=1)
    is_incumbent: bool = False
    previous_incumbent_run_key: str | None = None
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

    def to_evalith_receipt(
        self,
        *,
        suite_id: str = "prior_suite",
        model: str = "prior_model",
        hardware: str = "prior_hw",
    ) -> EvalithReceiptV1 | None:
        """Reconstruct a canonical `EvalithReceiptV1` when full scenario latency + TPS metrics exist."""
        scenarios: list[EvalithScenarioMetrics] = []
        for prefix, title in _PRIOR_SCENARIO_SPECS:
            tps = self.metrics.get(f"{prefix}_tps")
            ttft = self.metrics.get(f"{prefix}_ttft_ms")
            tpot = self.metrics.get(f"{prefix}_tpot_ms")
            if tps is None or ttft is None or tpot is None:
                continue
            itl_p99 = float(self.metrics.get(f"{prefix}_p99_itl_ms", 0.0))
            scenarios.append(
                EvalithScenarioMetrics(
                    scenario_id=prefix,
                    title=title,
                    num_requests=1,
                    completed_requests=1,
                    avg_input_tokens=0.0,
                    avg_cached_tokens=0.0,
                    total_output_tokens=max(1, int(round(float(tps)))),
                    ttft_mean_ms=float(ttft),
                    ttft_p50_ms=float(ttft),
                    ttft_p90_ms=float(ttft),
                    ttft_p99_ms=float(ttft),
                    tpot_mean_ms=float(tpot),
                    tpot_p90_ms=float(tpot),
                    tpot_p99_ms=float(tpot),
                    itl_p99_ms=itl_p99,
                    output_tps=float(tps),
                    wall_s=1.0,
                    completion_rate=1.0,
                )
            )
        if not scenarios:
            return None
        gates_ok = _gates_fraction_all_passed(self.gates_passed)
        return EvalithReceiptV1(
            run_id=self.run_id,
            suite_id=suite_id or "prior_suite",
            fingerprint=EvalithEngineFingerprint(
                engine=self.engine,
                model=model or "prior_model",
                hardware=hardware or "prior_hw",
            ),
            gates=EvalithGateSuiteResult(
                passed=gates_ok,
                failed_case_ids=[] if gates_ok else [f"gates={self.gates_passed}"],
            ),
            scenarios=scenarios,
        )


class HardwareBenchmarkPriors(BaseModel):
    """Structured single-run hardware benchmark priors stored in `knowledge_packs/<arch>/benchmark_priors.json`."""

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
    runs: tuple[BenchmarkPriorRun, ...] = Field(min_length=1)

    def _complete_lossless_receipt(self, run: BenchmarkPriorRun) -> EvalithReceiptV1 | None:
        if not _gates_fraction_all_passed(run.gates_passed):
            return None
        if run.metrics.get("kv_fp8_calibrated_lossy"):
            return None
        if any(run.metrics.get(flag) for flag in _STALL_OR_OOM_METRIC_FLAGS):
            return None
        rec = run.to_evalith_receipt(
            suite_id=self.evalith_suite,
            model=self.model or self.model_family,
            hardware=self.gpu_arch,
        )
        if rec is None or len(rec.scenarios) != len(_PRIOR_SCENARIO_SPECS):
            return None
        return rec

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
        any_eligible_lossless = any(
            self._complete_lossless_receipt(r) is not None for r in self.runs
        )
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

            cand_receipt = self._complete_lossless_receipt(inc)
            if cand_receipt is None:
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` (`run_id={inc.run_id}`) lacks complete "
                    f"6-scenario TPS + TTFT + TPOT metrics (`len(_PRIOR_SCENARIO_SPECS)={len(_PRIOR_SCENARIO_SPECS)}`) | "
                    "TPS-only or partial receipts must never bypass `adjudicate_evalith_receipt()` | "
                    "Fix: populate all 6 scenario `*_tps`, `*_ttft_ms`, and `*_tpot_ms` fields from the single receipt."
                )

            eligible_indices = [
                idx
                for idx, r in enumerate(self.runs)
                if r.engine == inc.engine and self._complete_lossless_receipt(r) is not None
            ]
            seed_idx = eligible_indices[0]
            inc_idx = idx_by_key[inc.run_key]
            seed_run = self.runs[seed_idx]
            if seed_run.previous_incumbent_run_key is not None:
                raise ValueError(
                    f"[Evolith-KDG-12] Earliest eligible baseline `{seed_run.run_key}` must have "
                    f"`previous_incumbent_run_key=None` (got {seed_run.previous_incumbent_run_key!r}) | "
                    "the root seed baseline cannot reference an earlier incumbent | "
                    f"Fix: set `previous_incumbent_run_key=None` on `{seed_run.run_key}`."
                )

            chain_keys: set[str] = {inc.run_key}
            hops: list[
                tuple[
                    int,
                    BenchmarkPriorRun,
                    EvalithReceiptV1,
                    int,
                    BenchmarkPriorRun,
                    EvalithReceiptV1,
                ]
            ] = []
            cur_run = inc
            cur_idx = inc_idx
            cur_receipt = cand_receipt

            while cur_idx > seed_idx:
                prev_key = (cur_run.previous_incumbent_run_key or "").strip()
                if not prev_key or prev_key == cur_run.run_key or prev_key not in by_key:
                    raise ValueError(
                        f"[Evolith-KDG-12] Lineage node `{cur_run.run_key}` must specify a valid preceding "
                        f"`previous_incumbent_run_key` walking back to seed `{seed_run.run_key}` "
                        f"(got {cur_run.previous_incumbent_run_key!r}) | "
                        "every incumbent promotion must form an unbroken `ACCEPTED` chain from the seed baseline | "
                        "Fix: set `previous_incumbent_run_key` to the preceding approved incumbent's `run_key`."
                    )
                if prev_key in chain_keys:
                    raise ValueError(
                        f"[Evolith-KDG-12] Cycle detected at `{prev_key}` in `previous_incumbent_run_key` chain | "
                        "incumbent lineage must form a strict forward chronological chain | "
                        "Fix: point each `previous_incumbent_run_key` strictly earlier in `runs`."
                    )
                prev_run = by_key[prev_key]
                prev_idx = idx_by_key[prev_key]
                if prev_idx >= cur_idx or prev_run.engine != inc.engine:
                    raise ValueError(
                        f"[Evolith-KDG-12] `previous_incumbent_run_key={prev_key!r}` on `{cur_run.run_key}` "
                        "must reference an earlier receipt from the same engine | "
                        "incumbent lineage must form a forward chronological DAG | "
                        "Fix: point `previous_incumbent_run_key` at the earlier approved incumbent."
                    )
                prev_receipt = self._complete_lossless_receipt(prev_run)
                if prev_receipt is None:
                    raise ValueError(
                        f"[Evolith-KDG-12] `previous_incumbent_run_key={prev_key!r}` lacks complete 6-scenario "
                        "lossless TTFT/TPOT/TPS metrics for `adjudicate_evalith_receipt()` | "
                        "cannot prove zero regression against an incomplete or lossy baseline | "
                        "Fix: reference a complete 100%-gate lossless previous incumbent."
                    )
                verdict = adjudicate_evalith_receipt(cur_receipt, incumbent=prev_receipt)
                if verdict.status != EvalithVerdictStatus.ACCEPTED:
                    raise ValueError(
                        f"[Evolith-KDG-12] Lineage promotion `{cur_run.run_key}` (`run_id={cur_run.run_id}`) was "
                        f"`{verdict.status.value}` by `adjudicate_evalith_receipt()` against "
                        f"`{prev_key}` (`run_id={prev_run.run_id}`): {verdict.failure_summary()} | "
                        "beating an external competitor never overrides Evolith's incumbent admission gate | "
                        f"Fix: keep `{prev_key}` as `is_incumbent=True` until a candidate achieves `ACCEPTED`."
                    )
                hops.append((prev_idx, prev_run, prev_receipt, cur_idx, cur_run, cur_receipt))
                chain_keys.add(prev_key)
                cur_run = prev_run
                cur_idx = prev_idx
                cur_receipt = prev_receipt

            if cur_idx != seed_idx:
                raise ValueError(
                    f"[Evolith-KDG-12] Incumbent `{inc.run_key}` lineage terminated at `{cur_run.run_key}` "
                    f"instead of earliest eligible baseline `{seed_run.run_key}` | "
                    "incumbent promotions must anchor transitively to the initial seed baseline | "
                    f"Fix: connect `{cur_run.run_key}` back to `{seed_run.run_key}` via verified `ACCEPTED` hops."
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
                    f"{orphaned_lineage} | "
                    "new incumbents cannot fork around a previously promoted incumbent to compare against an older weak baseline | "
                    f"Fix: adjudicate `{inc.run_key}` directly against `{orphaned_lineage[-1]}`."
                )

            for (
                hop_prev_idx,
                hop_prev_run,
                hop_prev_rec,
                hop_cur_idx,
                hop_cur_run,
                hop_cur_rec,
            ) in reversed(hops):
                for mid_idx in range(hop_prev_idx + 1, hop_cur_idx):
                    mid_run = self.runs[mid_idx]
                    if mid_run.engine != inc.engine:
                        continue
                    mid_receipt = self._complete_lossless_receipt(mid_run)
                    if mid_receipt is None:
                        continue
                    mid_vs_prev = adjudicate_evalith_receipt(mid_receipt, incumbent=hop_prev_rec)
                    if mid_vs_prev.status == EvalithVerdictStatus.ACCEPTED:
                        cur_vs_mid = adjudicate_evalith_receipt(hop_cur_rec, incumbent=mid_receipt)
                        if cur_vs_mid.status != EvalithVerdictStatus.ACCEPTED:
                            raise ValueError(
                                f"[Evolith-KDG-12] Lineage hop `{hop_prev_run.run_key}` -> `{hop_cur_run.run_key}` "
                                f"bypassed intermediate `ACCEPTED` winner `{mid_run.run_key}` "
                                f"(`{hop_cur_run.run_key}` vs `{mid_run.run_key}` is "
                                f"`{cur_vs_mid.status.value}`: {cur_vs_mid.failure_summary()}) | "
                                "cherry-picking an older baseline on any historical hop to hide regressions against a stronger prior winner is forbidden | "
                                f"Fix: advance the incumbent chain through `{mid_run.run_key}` and only promote successors that beat it."
                            )
        leaks = scan_privacy_leaks(
            json.dumps(self.model_dump(mode="json"), sort_keys=True),
            "HardwareBenchmarkPriors",
        )
        if leaks:
            raise ValueError(leaks[0])
        return self

    def incumbent_run(self) -> BenchmarkPriorRun | None:
        return next((r for r in self.runs if r.is_incumbent), None)


def verify_benchmark_priors_promotion(
    previous: HardwareBenchmarkPriors,
    candidate: HardwareBenchmarkPriors,
) -> None:
    """Enforce append-only immutable run preservation and direct `ACCEPTED` promotion over `previous.incumbent_run()`."""
    if candidate.min_archived_runs < previous.min_archived_runs:
        raise ValueError(
            f"[Evolith-KDG-11] `min_archived_runs` lowered from {previous.min_archived_runs} to "
            f"{candidate.min_archived_runs} | "
            "the archive floor must monotonically preserve historical lineage | "
            f"Fix: keep `min_archived_runs >= {previous.min_archived_runs}`."
        )
    cand_by_key = {r.run_key: r for r in candidate.runs}
    for old_run in previous.runs:
        if old_run.run_key not in cand_by_key:
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` (`run_id={old_run.run_id}`) was deleted | "
                "benchmark_priors.json must preserve append-only experimental lineage | "
                "Fix: retain all historical runs (including failed or rejected trials)."
            )
        new_entry = cand_by_key[old_run.run_key]
        if (
            new_entry.run_id != old_run.run_id
            or new_entry.receipt_sha256 != old_run.receipt_sha256
            or new_entry.engine != old_run.engine
            or new_entry.gates_passed != old_run.gates_passed
        ):
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` mutated immutable provenance "
                "(`run_id`/`receipt_sha256`/`engine`/`gates_passed`) | "
                "historical receipt provenance is immutable | "
                "Fix: append a new `BenchmarkPriorRun` instead of mutating existing receipt bindings."
            )
        if new_entry.metrics != old_run.metrics:
            changed_keys = sorted(
                k
                for k in set(old_run.metrics) | set(new_entry.metrics)
                if old_run.metrics.get(k) != new_entry.metrics.get(k)
            )
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` (`run_id={old_run.run_id}`) mutated "
                f"historical `metrics` keys {changed_keys} | "
                "retroactively editing archived benchmark metrics undermines Evolith's incumbent gate | "
                "Fix: restore exact measured historical metrics and append a new run instead."
            )
    old_inc = previous.incumbent_run()
    new_inc = candidate.incumbent_run()
    if old_inc is not None and new_inc is None:
        raise ValueError(
            f"[Evolith-KDG-12] Active incumbent `{old_inc.run_key}` was cleared (`is_incumbent=False` on all runs) | "
            "incumbent lineage cannot be erased | "
            f"Fix: keep `{old_inc.run_key}` or a verified `ACCEPTED` successor marked `is_incumbent=True`."
        )
    if old_inc is not None and new_inc is not None and new_inc.run_key != old_inc.run_key:
        if new_inc.previous_incumbent_run_key != old_inc.run_key:
            raise ValueError(
                f"[Evolith-KDG-12] New incumbent `{new_inc.run_key}` must set "
                f"`previous_incumbent_run_key={old_inc.run_key!r}` (got {new_inc.previous_incumbent_run_key!r}) | "
                "a successor incumbent must directly adjudicate against the active approved incumbent | "
                f"Fix: set `previous_incumbent_run_key={old_inc.run_key!r}` on `{new_inc.run_key}`."
            )


def _load_git_baseline_priors(
    project_root: Path,
    rel_priors: str,
) -> list[tuple[str, HardwareBenchmarkPriors]]:
    """Load validated prior snapshots from `HEAD` and `merge-base(HEAD, origin/main)` when inside a git repo."""
    try:
        top_proc = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if top_proc.returncode != 0:
        return []
    try:
        if Path(top_proc.stdout.strip()).resolve() != project_root.resolve():
            return []
    except OSError:
        return []

    candidate_refs: list[str] = ["HEAD"]
    try:
        mb_proc = subprocess.run(
            ["git", "-C", str(project_root), "merge-base", "HEAD", "origin/main"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        head_proc = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if mb_proc.returncode == 0 and head_proc.returncode == 0:
            mb_sha = mb_proc.stdout.strip()
            head_sha = head_proc.stdout.strip()
            if mb_sha and mb_sha != head_sha:
                candidate_refs.append(mb_sha)
    except (OSError, subprocess.SubprocessError):
        pass

    baselines: list[tuple[str, HardwareBenchmarkPriors]] = []
    for ref in candidate_refs:
        try:
            show_proc = subprocess.run(
                ["git", "-C", str(project_root), "show", f"{ref}:{rel_priors}"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if show_proc.returncode != 0 or not show_proc.stdout.strip():
            continue
        try:
            parsed = HardwareBenchmarkPriors.model_validate_json(show_proc.stdout)
        except Exception:
            continue
        baselines.append((ref, parsed))
    return baselines


def _verify_pack_raw_receipts(
    project_root: Path,
    pack_dir: Path,
    priors: HardwareBenchmarkPriors,
) -> list[str]:
    """Verify SHA-256 and exact EvalithReceiptV1 metric parity for archived raw receipts under `<pack_dir>/receipts/`."""
    violations: list[str] = []
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    if not receipts_dir.is_dir():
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
        receipt_path = receipts_dir / f"{run.run_id}.json"
        rel_r = receipt_path.relative_to(project_root).as_posix()
        if not receipt_path.is_file():
            if priors._complete_lossless_receipt(run) is not None:
                violations.append(
                    f"[Evolith-KDG-11] {rel_r}: missing raw receipt JSON for eligible lossless run "
                    f"`{run.run_key}` (`run_id={run.run_id}`) | "
                    "deleting raw receipt files bypasses cryptographic metric verification | "
                    f"Fix: restore verbatim raw receipt JSON at `{rel_r}` matching `receipt_sha256`."
                )
            continue
        raw_bytes = receipt_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != run.receipt_sha256:
            violations.append(
                f"[Evolith-KDG-11] {rel_r}: SHA-256 mismatch for `{run.run_key}` "
                f"(`{actual_sha[:12]}` != pinned `{run.receipt_sha256[:12]}`) | "
                "archived raw receipt bytes must match `run.receipt_sha256` verbatim | "
                f"Fix: restore unmodified raw receipt JSON for `{run.run_id}`."
            )
            continue
        try:
            rec = EvalithReceiptV1.model_validate_json(raw_bytes.decode("utf-8"))
        except Exception as exc:
            violations.append(
                f"[Evolith-KDG-11] {rel_r}: failed to parse `EvalithReceiptV1` ({exc})"
            )
            continue
        if rec.run_id != run.run_id:
            violations.append(
                f"[Evolith-KDG-11] {rel_r}: receipt `run_id={rec.run_id!r}` != prior `run_id={run.run_id!r}` | "
                "receipt file must belong to the declared run | "
                "Fix: match filename, `run_id`, and `receipt_sha256` to the same receipt."
            )
        passed_cases = sum(1 for c in rec.gates.cases if c.passed)
        total_cases = len(rec.gates.cases)
        rec_gates = f"{passed_cases}/{total_cases}"
        if total_cases > 0 and rec_gates != run.gates_passed:
            violations.append(
                f"[Evolith-KDG-11] {rel_r}: `gates_passed` mismatch on `{run.run_key}` "
                f"(prior={run.gates_passed!r} != receipt={rec_gates!r}) | "
                "gate pass fractions must exactly match the raw Evalith receipt | "
                "Fix: sync `gates_passed` with the raw receipt."
            )
        is_eligible_clean = priors._complete_lossless_receipt(run) is not None
        for prefix, _ in _PRIOR_SCENARIO_SPECS:
            sc = _match_receipt_scenario(rec, prefix)
            if sc is None:
                if f"{prefix}_tps" in run.metrics:
                    violations.append(
                        f"[Evolith-KDG-11] {rel_r}: `{run.run_key}` declares `{prefix}_tps` absent from raw receipt"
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
                            f"[Evolith-KDG-11] {rel_r}: eligible run `{run.run_key}` omits `{metric_key}` "
                            f"present in raw receipt ({expected_val}) | "
                            "all 6 scenarios' TPS/TTFT/TPOT/p99-ITL must match raw receipts verbatim | "
                            f"Fix: populate `{metric_key}={expected_val}` in `benchmark_priors.json`."
                        )
                    continue
                prior_val = float(run.metrics[metric_key])
                if not math.isclose(prior_val, expected_val, rel_tol=0.0, abs_tol=1e-6):
                    violations.append(
                        f"[Evolith-KDG-11] {rel_r}: `{run.run_key}` metric `{metric_key}={prior_val}` "
                        f"!= raw receipt `{expected_val}` | "
                        "benchmark_priors.json metrics must match the SHA-pinned raw EvalithReceiptV1 verbatim | "
                        f"Fix: restore `{metric_key}={expected_val}` from `{rel_r}`."
                    )
    return violations


_PACK_DIR_BY_CANONICAL_ARCH: dict[str, str] = {
    "sm120": "nvidia_sm120",
    "sm100": "nvidia_sm100",
    "sm90": "nvidia_sm90",
    "sail_ppu": "sail_ppu",
    "ascend_910c": "ascend_910c",
    "ascend_950pr": "ascend_950pr",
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


def load_knowledge_pack_benchmark_priors(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    model_family: str | None = None,
) -> tuple[HardwareBenchmarkPriors, ...]:
    """Load verified single-run `HardwareBenchmarkPriors` from matching `knowledge_packs/*/benchmark_priors.json`."""
    priors_list: list[HardwareBenchmarkPriors] = []
    norm_mf = (model_family or "").strip().lower()
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        if not priors_path.is_file():
            continue
        priors = HardwareBenchmarkPriors.model_validate_json(
            priors_path.read_text(encoding="utf-8")
        )
        if (
            norm_mf
            and priors.model_family.strip()
            and priors.model_family.strip().lower() != norm_mf
        ):
            continue
        priors_list.append(priors)
    return tuple(priors_list)


def _format_prior_run_metrics(metrics: dict[str, float | int]) -> str:
    parts: list[str] = []
    for prefix, _ in _PRIOR_SCENARIO_SPECS:
        val = metrics.get(f"{prefix}_tps")
        if isinstance(val, (int, float)):
            parts.append(f"{prefix.upper()}={float(val):.1f}")
    if not parts:
        for key in sorted(metrics)[:6]:
            parts.append(f"{key}={metrics[key]}")
    return ", ".join(parts)


def render_benchmark_priors_section(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    model_family: str | None = None,
    max_chars: int = 1600,
) -> str:
    """Render APC-deterministic single-run benchmark priors for the RSI proposer prompt."""
    if max_chars <= 0:
        return ""
    priors_tuple = load_knowledge_pack_benchmark_priors(
        project_root,
        hardware_arch=hardware_arch,
        model_family=model_family,
    )
    if not priors_tuple:
        return ""

    lines: list[str] = [
        "[Verified Single-Run Hardware Benchmark Priors (`knowledge_packs/*/benchmark_priors.json`)]"
    ]
    used = len(lines[0])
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
        if used + len(hdr) + 1 > max_chars:
            break
        lines.append(hdr)
        used += len(hdr) + 1
        ordered_runs = sorted(
            priors.runs,
            key=lambda r: 0 if r.is_incumbent else (1 if r.engine != "zstep" else 2),
        )
        for run in ordered_runs:
            role = (
                "INCUMBENT"
                if run.is_incumbent
                else ("EXTERNAL_REF" if run.engine != "zstep" else "ABLATION")
            )
            metric_str = _format_prior_run_metrics(run.metrics)
            cfg_tail = f" | {run.config_summary}" if run.config_summary else ""
            bullet = (
                f"  * [{role}] `{run.run_key}` (`run_id={run.run_id}`, gates={run.gates_passed}): "
                f"{metric_str} tok/s{cfg_tail}"
            )
            if used + len(bullet) + 1 > max_chars:
                break
            lines.append(bullet)
            used += len(bullet) + 1
    return "\n".join(lines) if any(ln.startswith("  * ") for ln in lines) else ""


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
    """Render a human-readable Markdown view of `knowledge_packs/` on demand (`zstep-memory --markdown`)."""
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


def verify_repository_knowledge_packs(project_root: Path) -> list[str]:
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

    common_guards_path = project_root / KNOWLEDGE_PACKS_DIRNAME / "common" / GUARDS_JSON_FILENAME
    common_guards: tuple[DeclarativeGuardSpec, ...] = ()
    if common_guards_path.is_file():
        try:
            common_guards = load_distilled_guards(common_guards_path).guards
        except Exception:
            common_guards = ()

    for pack_dir in discover_knowledge_pack_dirs(project_root):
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
                if pack_dir.name != "common":
                    for g in reg.guards:
                        if g.gpu_arch is None:
                            violations.append(
                                f"[Evolith-GuardDSL-13] {rel_guards}: arch-agnostic guard `{g.rule_id}` "
                                f"(`gpu_arch=None`) is trapped inside `{pack_dir.name}/` | "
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
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        if priors_path.is_file():
            raw_priors = priors_path.read_text(encoding="utf-8")
            rel_priors = priors_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_priors, rel_priors))
            try:
                priors = HardwareBenchmarkPriors.model_validate_json(raw_priors)
                if pack_dir.name != "common" and _canonical_arch_family(
                    priors.gpu_arch
                ) != _canonical_arch_family(pack_dir.name):
                    violations.append(
                        f"[Evolith-KDG-11] {rel_priors}: `gpu_arch={priors.gpu_arch}` mismatches pack `{pack_dir.name}` | "
                        "benchmark priors would load under the wrong hardware target | "
                        f"Fix: align `gpu_arch` with `{pack_dir.name}`."
                    )
                violations.extend(_verify_pack_raw_receipts(project_root, pack_dir, priors))
                for base_ref, base_priors in _load_git_baseline_priors(project_root, rel_priors):
                    try:
                        verify_benchmark_priors_promotion(base_priors, priors)
                    except ValueError as exc:
                        violations.append(f"{rel_priors} (vs git `{base_ref}`): {exc}")
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-11] {rel_priors}: invalid HardwareBenchmarkPriors ({exc})"
                )

        priors_by_run_id = {r.run_id: r for r in priors.runs} if priors is not None else {}
        priors_idx_by_run_id = (
            {r.run_id: idx for idx, r in enumerate(priors.runs)} if priors is not None else {}
        )
        priors_by_key = {r.run_key: r for r in priors.runs} if priors is not None else {}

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
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: `fact_id` `{fact.fact_id}` != canonical `{expected_id}` | "
                        "breaks deterministic capsule deduplication | "
                        "Fix: re-export via `export_facts_to_knowledge_pack`."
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
                        f"by Ring-1 guard `{matched_guard_id}` | redundant Ring-2 prose wastes APC prompt budget | "
                        "Fix: re-export via `export_facts_to_knowledge_pack(..., active_guards=...)` to apply subtractive GC."
                    )
                seen_ids.append(fact.fact_id)
                if fact.evidence_kind == CausalEvidenceKind.VERIFIED_ABBA_WINNER:
                    witness = fact.minimized_witness or {}
                    abba_ids = witness.get("abba_run_ids")
                    has_exact_4_distinct_abba_ids = (
                        isinstance(abba_ids, list)
                        and len(abba_ids) == 4
                        and all(isinstance(x, str) and x.strip() for x in abba_ids)
                        and len({x.strip() for x in abba_ids}) == 4
                    )
                    has_tracked_rel = isinstance(
                        witness.get("tracked_evidence_relpath"), str
                    ) and bool(witness["tracked_evidence_relpath"].strip())
                    if not has_tracked_rel:
                        if not has_exact_4_distinct_abba_ids:
                            violations.append(
                                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
                                "`evidence_kind='verified_abba_winner'` without exact 4 distinct interleaved "
                                "`abba_run_ids` (`[A1, B1, B2, A2]`) or `tracked_evidence_relpath` in `minimized_witness` | "
                                "single, 2-run, duplicate-leg, or padded-list witnesses must not be labeled verified_abba_winner | "
                                "Fix: provide exact 4 distinct `[A1, B1, B2, A2]` `abba_run_ids` or downgrade `evidence_kind`."
                            )
                        elif priors is None:
                            violations.append(
                                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
                                f"`evidence_kind='verified_abba_winner'` with `abba_run_ids`, but "
                                f"`{BENCHMARK_PRIORS_FILENAME}` is missing or invalid in `{pack_dir.name}/` | "
                                "AB/BA winner witnesses cannot bypass adjudication when `benchmark_priors.json` is absent | "
                                "Fix: archive all 4 `[A1, B1, B2, A2]` receipts in `benchmark_priors.json`."
                            )
                        elif isinstance(abba_ids, list):
                            a1_id, b1_id, b2_id, a2_id = (str(x).strip() for x in abba_ids)
                            leg_ids = (a1_id, b1_id, b2_id, a2_id)
                            missing_legs = [rid for rid in leg_ids if rid not in priors_by_run_id]
                            if missing_legs:
                                violations.append(
                                    f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` references "
                                    f"unknown `abba_run_ids` {missing_legs} absent from `{BENCHMARK_PRIORS_FILENAME}` | "
                                    "AB/BA winner witnesses must anchor to archived single-run prior receipts | "
                                    "Fix: archive all 4 `[A1, B1, B2, A2]` receipts in `benchmark_priors.json`."
                                )
                            else:
                                legs = tuple(priors_by_run_id[rid] for rid in leg_ids)
                                r_run_b1 = legs[1]
                                failing_gates = [
                                    f"{lg.run_id}({lg.gates_passed})"
                                    for lg in legs
                                    if not _gates_fraction_all_passed(lg.gates_passed)
                                ]
                                stalled_legs = [
                                    lg.run_id
                                    for lg in legs
                                    if any(lg.metrics.get(f) for f in _STALL_OR_OOM_METRIC_FLAGS)
                                ]
                                engines = {lg.engine for lg in legs}
                                lossy_tracks = {
                                    bool(lg.metrics.get("kv_fp8_calibrated_lossy")) for lg in legs
                                }
                                leg_indices = [priors_idx_by_run_id[rid] for rid in leg_ids]
                                group_ids = {lg.abba_group_id for lg in legs}
                                roles = tuple(lg.abba_role for lg in legs)
                                if failing_gates or stalled_legs:
                                    violations.append(
                                        f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                        f"contain failing/stalled legs (gates={failing_gates}, stalled={stalled_legs}) | "
                                        "every AB/BA leg must pass 100% gates with zero stall/OOM flags | "
                                        "Fix: downgrade `evidence_kind` or replace with clean 4-leg AB/BA receipts."
                                    )
                                elif len(engines) != 1 or len(lossy_tracks) != 1:
                                    violations.append(
                                        f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                        f"mix engines ({sorted(engines)}) or precision tracks (lossy={sorted(lossy_tracks)}) | "
                                        "all 4 AB/BA legs must run the same engine and precision track | "
                                        "Fix: compare legs within one engine and one precision track."
                                    )
                                elif not (
                                    leg_indices[0]
                                    < leg_indices[1]
                                    < leg_indices[2]
                                    < leg_indices[3]
                                ):
                                    violations.append(
                                        f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                        f"indices {leg_indices} are not strictly chronological (`A1 < B1 < B2 < A2`) | "
                                        "interleaved AB/BA legs must execute in strict chronological order | "
                                        "Fix: supply `[A1, B1, B2, A2]` in chronological execution order."
                                    )
                                elif (
                                    len(group_ids) != 1
                                    or next(iter(group_ids)) is None
                                    or roles != ("A1", "B1", "B2", "A2")
                                ):
                                    violations.append(
                                        f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                        f"lack matching `abba_group_id` ({sorted(str(g) for g in group_ids)}) or exact "
                                        f"`abba_role` tuple {roles!r} != ('A1', 'B1', 'B2', 'A2') | "
                                        "unrelated historical runs cannot be stitched together as a fake AB/BA quartet | "
                                        "Fix: tag all 4 interleaved legs with one shared `abba_group_id` and roles A1/B1/B2/A2."
                                    )
                                else:
                                    leg_receipts = {
                                        rid: priors_by_run_id[rid].to_evalith_receipt(
                                            suite_id=priors.evalith_suite,
                                            model=priors.model or priors.model_family,
                                            hardware=priors.gpu_arch,
                                        )
                                        for rid in leg_ids
                                    }
                                    if any(
                                        rec is None
                                        or len(rec.scenarios) != len(_PRIOR_SCENARIO_SPECS)
                                        for rec in leg_receipts.values()
                                    ):
                                        violations.append(
                                            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                            f"{list(leg_ids)} lack complete 6-scenario TTFT/TPOT/TPS metrics | "
                                            "cannot verify AB/BA admission without complete scenario metrics | "
                                            "Fix: populate full 6-scenario metrics or downgrade `evidence_kind`."
                                        )
                                    else:
                                        r_a1 = leg_receipts[a1_id]
                                        r_b1 = leg_receipts[b1_id]
                                        r_b2 = leg_receipts[b2_id]
                                        r_a2 = leg_receipts[a2_id]
                                        assert r_a1 is not None and r_b1 is not None
                                        assert r_b2 is not None and r_a2 is not None
                                        v_leg1 = adjudicate_evalith_receipt(r_b1, incumbent=r_a1)
                                        v_leg2 = adjudicate_evalith_receipt(r_b2, incumbent=r_a2)
                                        if (
                                            v_leg1.status != EvalithVerdictStatus.ACCEPTED
                                            or v_leg2.status != EvalithVerdictStatus.ACCEPTED
                                        ):
                                            violations.append(
                                                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
                                                f"`evidence_kind='verified_abba_winner'`, but paired AB/BA legs failed "
                                                f"`adjudicate_evalith_receipt()` (`{b1_id}` vs `{a1_id}`={v_leg1.status.value}: "
                                                f"{v_leg1.failure_summary()}; `{b2_id}` vs `{a2_id}`={v_leg2.status.value}: "
                                                f"{v_leg2.failure_summary()}) | "
                                                "multi-regime tradeoffs rejected by Evolith's own admission gate must never be labeled verified_abba_winner | "
                                                "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` (or `'controlled_scout_probe'`)."
                                            )
                                        elif not bool(
                                            r_run_b1.metrics.get("kv_fp8_calibrated_lossy")
                                        ):
                                            inc_run = priors.incumbent_run()
                                            ref_inc: BenchmarkPriorRun | None = inc_run
                                            if inc_run is not None and inc_run.run_id in (
                                                b1_id,
                                                b2_id,
                                            ):
                                                prev_k = inc_run.previous_incumbent_run_key
                                                ref_inc = (
                                                    priors_by_key.get(prev_k)
                                                    if prev_k is not None
                                                    else None
                                                )
                                            if ref_inc is not None:
                                                ref_rec = priors._complete_lossless_receipt(ref_inc)
                                                if ref_rec is not None:
                                                    v_b1_inc = adjudicate_evalith_receipt(
                                                        r_b1, incumbent=ref_rec
                                                    )
                                                    v_b2_inc = adjudicate_evalith_receipt(
                                                        r_b2, incumbent=ref_rec
                                                    )
                                                    if (
                                                        v_b1_inc.status
                                                        != EvalithVerdictStatus.ACCEPTED
                                                        or v_b2_inc.status
                                                        != EvalithVerdictStatus.ACCEPTED
                                                    ):
                                                        violations.append(
                                                            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` "
                                                            f"lossless AB/BA legs failed `adjudicate_evalith_receipt()` "
                                                            f"against incumbent `{ref_inc.run_key}` (`{b1_id}`="
                                                            f"{v_b1_inc.status.value}: {v_b1_inc.failure_summary()}; "
                                                            f"`{b2_id}`={v_b2_inc.status.value}: {v_b2_inc.failure_summary()}) | "
                                                            "a lossless AB/BA winner must beat both its paired A1/A2 legs and the approved incumbent | "
                                                            "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` until both B1 and B2 beat the incumbent."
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
                    f"[Evolith-KDG-08] {rel_facts}: lines must be deduplicated and strictly sorted by `fact_id` | "
                    "unsorted JSONL breaks APC prefix determinism and causes Git merge churn | "
                    "Fix: rewrite pack via `export_facts_to_knowledge_pack`."
                )

    return violations

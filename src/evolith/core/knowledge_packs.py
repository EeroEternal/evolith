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
from pathlib import Path
import re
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

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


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
    runs: tuple[BenchmarkPriorRun, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_priors_integrity(self) -> HardwareBenchmarkPriors:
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
            if any(
                inc.metrics.get(flag)
                for flag in (
                    "l32k_phase_stalled",
                    "l32k_phase647_stalled",
                    "l32k_oom_rejected",
                )
            ):
                raise ValueError(
                    f"[Evolith-KDG-12] Stalled or OOM-rejected run `{inc.run_key}` cannot serve as incumbent | "
                    "incumbent baselines must complete every scenario without timeout or OOM | "
                    "Fix: keep the last clean ACCEPTED lossless receipt as `is_incumbent=True`."
                )

            def _complete_lossless_receipt(run: BenchmarkPriorRun) -> EvalithReceiptV1 | None:
                if not _gates_fraction_all_passed(run.gates_passed):
                    return None
                if run.metrics.get("kv_fp8_calibrated_lossy"):
                    return None
                if any(
                    run.metrics.get(flag)
                    for flag in (
                        "l32k_phase_stalled",
                        "l32k_phase647_stalled",
                        "l32k_oom_rejected",
                    )
                ):
                    return None
                rec = run.to_evalith_receipt(
                    suite_id=self.evalith_suite,
                    model=self.model or self.model_family,
                    hardware=self.gpu_arch,
                )
                if rec is None or len(rec.scenarios) != len(_PRIOR_SCENARIO_SPECS):
                    return None
                return rec

            cand_receipt = _complete_lossless_receipt(inc)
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
                if r.engine == inc.engine and _complete_lossless_receipt(r) is not None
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
            cur_run = inc
            cur_idx = inc_idx
            cur_receipt = cand_receipt
            first_prev_idx: int | None = None
            first_prev_run: BenchmarkPriorRun | None = None
            first_prev_receipt: EvalithReceiptV1 | None = None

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
                prev_receipt = _complete_lossless_receipt(prev_run)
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
                if first_prev_idx is None:
                    first_prev_idx = prev_idx
                    first_prev_run = prev_run
                    first_prev_receipt = prev_receipt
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

            if (
                first_prev_idx is not None
                and first_prev_run is not None
                and first_prev_receipt is not None
            ):
                for mid_idx in range(first_prev_idx + 1, inc_idx):
                    mid_run = self.runs[mid_idx]
                    if mid_run.engine != inc.engine:
                        continue
                    mid_receipt = _complete_lossless_receipt(mid_run)
                    if mid_receipt is None:
                        continue
                    mid_vs_prev = adjudicate_evalith_receipt(
                        mid_receipt, incumbent=first_prev_receipt
                    )
                    if mid_vs_prev.status == EvalithVerdictStatus.ACCEPTED:
                        inc_vs_mid = adjudicate_evalith_receipt(cand_receipt, incumbent=mid_receipt)
                        if inc_vs_mid.status != EvalithVerdictStatus.ACCEPTED:
                            raise ValueError(
                                f"[Evolith-KDG-12] Incumbent `{inc.run_key}` points back to weaker baseline "
                                f"`{first_prev_run.run_key}` while bypassing intermediate `ACCEPTED` run "
                                f"`{mid_run.run_key}` (`{inc.run_key}` vs `{mid_run.run_key}` is "
                                f"`{inc_vs_mid.status.value}`: {inc_vs_mid.failure_summary()}) | "
                                "cherry-picking an older baseline to hide regressions against a stronger prior winner is forbidden | "
                                f"Fix: keep `{mid_run.run_key}` as incumbent until `{inc.run_key}` beats `{mid_run.run_key}`."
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
    """Enforce append-only run preservation and direct `ACCEPTED` promotion over `previous.incumbent_run()`."""
    cand_by_key = {r.run_key: r for r in candidate.runs}
    for old_run in previous.runs:
        if old_run.run_key not in cand_by_key:
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` (`run_id={old_run.run_id}`) was deleted | "
                "benchmark_priors.json must preserve append-only experimental lineage | "
                "Fix: retain all historical runs (including failed or rejected trials)."
            )
        new_entry = cand_by_key[old_run.run_key]
        if new_entry.run_id != old_run.run_id or new_entry.receipt_sha256 != old_run.receipt_sha256:
            raise ValueError(
                f"[Evolith-KDG-11] Prior run `{old_run.run_key}` mutated `run_id`/`receipt_sha256` | "
                "historical receipt provenance is immutable | "
                "Fix: append a new `BenchmarkPriorRun` instead of mutating existing receipt bindings."
            )
    old_inc = previous.incumbent_run()
    new_inc = candidate.incumbent_run()
    if old_inc is not None and new_inc is not None and new_inc.run_key != old_inc.run_key:
        if new_inc.previous_incumbent_run_key != old_inc.run_key:
            raise ValueError(
                f"[Evolith-KDG-12] New incumbent `{new_inc.run_key}` must set "
                f"`previous_incumbent_run_key={old_inc.run_key!r}` (got {new_inc.previous_incumbent_run_key!r}) | "
                "a successor incumbent must directly adjudicate against the active approved incumbent | "
                f"Fix: set `previous_incumbent_run_key={old_inc.run_key!r}` on `{new_inc.run_key}`."
            )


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
            key=lambda r: (0 if r.is_incumbent else (1 if r.engine != "zstep" else 2)),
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
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-11] {rel_priors}: invalid HardwareBenchmarkPriors ({exc})"
                )

        priors_by_run_id = {r.run_id: r for r in priors.runs} if priors is not None else {}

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
                    has_valid_abba_ids = (
                        isinstance(abba_ids, list)
                        and len(abba_ids) >= 4
                        and all(isinstance(x, str) and x.strip() for x in abba_ids)
                        and len({x.strip() for x in abba_ids}) >= 4
                    )
                    has_tracked_rel = isinstance(
                        witness.get("tracked_evidence_relpath"), str
                    ) and bool(witness["tracked_evidence_relpath"].strip())
                    if not (has_valid_abba_ids or has_tracked_rel):
                        violations.append(
                            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
                            "`evidence_kind='verified_abba_winner'` without 4-leg interleaved "
                            "`abba_run_ids` or `tracked_evidence_relpath` in `minimized_witness` | "
                            "single or 2-run paired repeats must not be mislabeled as AB/BA winners | "
                            "Fix: use `evidence_kind='paired_repeat_winner'` unless backed by 4 "
                            "distinct `[A1, B1, B2, A2]` `abba_run_ids`."
                        )
                    elif has_valid_abba_ids and priors is not None and isinstance(abba_ids, list):
                        a1_id, b1_id, b2_id, a2_id = (str(x).strip() for x in abba_ids[:4])
                        missing_legs = [
                            rid
                            for rid in (a1_id, b1_id, b2_id, a2_id)
                            if rid not in priors_by_run_id
                        ]
                        if missing_legs:
                            violations.append(
                                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` references "
                                f"unknown `abba_run_ids` {missing_legs} absent from `{BENCHMARK_PRIORS_FILENAME}` | "
                                "AB/BA winner witnesses must anchor to archived single-run prior receipts | "
                                "Fix: archive all 4 `[A1, B1, B2, A2]` receipts in `benchmark_priors.json`."
                            )
                        else:
                            leg_receipts = {
                                rid: priors_by_run_id[rid].to_evalith_receipt(
                                    suite_id=priors.evalith_suite,
                                    model=priors.model or priors.model_family,
                                    hardware=priors.gpu_arch,
                                )
                                for rid in (a1_id, b1_id, b2_id, a2_id)
                            }
                            if any(
                                rec is None or len(rec.scenarios) != len(_PRIOR_SCENARIO_SPECS)
                                for rec in leg_receipts.values()
                            ):
                                violations.append(
                                    f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
                                    f"{[a1_id, b1_id, b2_id, a2_id]} lack complete 6-scenario TTFT/TPOT/TPS metrics | "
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

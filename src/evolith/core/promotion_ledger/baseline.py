"""Trusted Promotion Ledger, Raw-Receipt Adjudication, AB/BA Manifests, and Baseline Verification.

Architectural principle:
    Knowledge packs may only *record* adjudication outcomes; they never *decide* them.
    Only the Trusted Adjudicator operating on SHA-256-verified raw `EvalithReceiptV1`
    files together with the hash-chained append-only Promotion Ledger (`ledger/promotions.jsonl`)
    can establish `is_incumbent`, `is_verified_winner`, or `is_deployment_approved`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
)
from evolith.core.knowledge import scan_privacy_leaks
from evolith.core.promotion_ledger.abba import (
    ABBAExperimentManifest,
    ABBAExperimentVerdict,
)
from evolith.core.promotion_ledger.contracts import (
    BENCHMARK_RECEIPTS_DIRNAME,
    EXPERIMENTS_DIRNAME,
    MANDATORY_EVIDENCE_PACKS,
    PROMOTION_LEDGER_RELPATH,
    RUNS_REGISTRY_FILENAME,
    VERDICTS_DIRNAME,
    FailStopReceiptWitness,
    ReceiptVerificationError,
    RunsRegistry,
    canonical_json_sha256,
    load_verified_receipt,
)
from evolith.core.promotion_ledger.ledger import (
    PromotionLedger,
    PromotionLedgerEvent,
    PromotionLedgerStateMachine,
    load_abba_manifests,
)


def _load_pack_registry_and_receipts(
    pack_dir: Path,
) -> tuple[
    RunsRegistry,
    dict[str, EvalithReceiptV1 | FailStopReceiptWitness],
    dict[str, ABBAExperimentManifest],
]:
    registry_path = pack_dir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME
    registry = RunsRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    loaded_receipts: dict[str, EvalithReceiptV1 | FailStopReceiptWitness] = {}
    for entry in registry.runs:
        loaded_receipts[entry.run_id] = load_verified_receipt(
            entry.run_id,
            entry.receipt_sha256,
            receipts_dir,
            allow_failstop_witness=entry.is_failstop_witness,
            expected_witness_sha256=entry.witness_receipt_sha256,
        )
    manifests_by_id = {m.experiment_id: m for m in load_abba_manifests(pack_dir)}
    return registry, loaded_receipts, manifests_by_id


def build_promotion_ledger_from_registry(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
) -> tuple[PromotionLedger, dict[str, ABBAExperimentVerdict]]:
    """Bootstrap the hash-chained Promotion Ledger & AB/BA verdicts from scratch."""
    registry, loaded_receipts, manifests_by_id = _load_pack_registry_and_receipts(pack_dir)
    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    for entry in registry.runs:
        sm.emit_entry_events(entry)
    for exp_id in sorted(manifests_by_id):
        sm.emit_abba_event(manifests_by_id[exp_id])
    return PromotionLedger(sm.events), sm.verdicts


def _write_abba_verdict_files(
    pack_dir: Path,
    verdicts: Mapping[str, ABBAExperimentVerdict],
) -> None:
    verdicts_dir = pack_dir / VERDICTS_DIRNAME
    verdicts_dir.mkdir(parents=True, exist_ok=True)
    for exp_id, verdict_obj in sorted(verdicts.items()):
        v_path = verdicts_dir / f"{exp_id.replace('-', '_')}.verdict.json"
        tmp_v = v_path.with_suffix(".json.tmp")
        tmp_v.write_text(
            json.dumps(verdict_obj.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_v.replace(v_path)


def sync_promotion_ledger_append_only(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
    bootstrap_from_scratch: bool = False,
) -> tuple[PromotionLedger, dict[str, ABBAExperimentVerdict]]:
    """Preserve existing `ledger/promotions.jsonl` lines `0..N-1` byte-for-byte and append new events only."""
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH
    if bootstrap_from_scratch or not ledger_path.is_file():
        ledger, verdicts = build_promotion_ledger_from_registry(pack_dir, policy=policy)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_l = ledger_path.with_suffix(".jsonl.tmp")
        tmp_l.write_text(ledger.to_jsonl(), encoding="utf-8")
        tmp_l.replace(ledger_path)
        _write_abba_verdict_files(pack_dir, verdicts)
        return ledger, verdicts

    registry, loaded_receipts, manifests_by_id = _load_pack_registry_and_receipts(pack_dir)
    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    existing_raw_lines = [
        ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    replay_violations: list[str] = []
    for raw_ln in existing_raw_lines:
        ev = PromotionLedgerEvent.model_validate_json(raw_ln)
        replay_violations.extend(sm.step_verify(ev, check_verdict_files=False))
    if replay_violations:
        raise ReceiptVerificationError(
            "Cannot append-only sync over corrupted existing ledger: "
            + "; ".join(replay_violations)
        )

    new_events: list[PromotionLedgerEvent] = []
    for entry in registry.runs:
        if entry.run_id not in sm.audited_run_ids:
            new_events.extend(sm.emit_entry_events(entry))
    for exp_id in sorted(manifests_by_id):
        if exp_id not in sm.adjudicated_experiment_ids:
            new_events.append(sm.emit_abba_event(manifests_by_id[exp_id]))

    new_lines = [
        json.dumps(ev.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for ev in new_events
    ]
    all_lines = [*existing_raw_lines, *new_lines]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_l = ledger_path.with_suffix(".jsonl.tmp")
    tmp_l.write_text(("\n".join(all_lines) + "\n") if all_lines else "", encoding="utf-8")
    tmp_l.replace(ledger_path)
    _write_abba_verdict_files(pack_dir, sm.verdicts)
    return PromotionLedger(sm.events), sm.verdicts


def append_candidate_adjudication_to_pack(
    pack_dir: Path,
    *,
    candidate_run_key: str,
    candidate_run_id: str,
    candidate_receipt_sha256: str,
    evaluated_against_incumbent_run_id: str,
    policy: EvalithRegressionPolicy | None = None,
) -> tuple[PromotionLedger, PromotionLedgerEvent]:
    """Append a single-run candidate adjudication (including `RETEST_REQUIRED`) to persisted pack ledger."""
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH
    registry_path = pack_dir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME
    registry = RunsRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    reg_by_id = {r.run_id: r for r in registry.runs}
    entry = reg_by_id.get(candidate_run_id)
    if entry is None:
        raise ReceiptVerificationError(
            f"[Evolith-Ledger-02] Candidate `{candidate_run_id}` must be registered in `runs_registry.json` first"
        )
    if entry.run_key != candidate_run_key or entry.receipt_sha256 != candidate_receipt_sha256:
        raise ReceiptVerificationError(
            f"[Evolith-Ledger-02] Candidate `{candidate_run_id}` metadata mismatches `runs_registry.json`"
        )

    existing_raw_lines = [
        ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    ledger, pre_errs = verify_promotion_ledger(
        pack_dir,
        policy=policy,
        allow_unaudited_run_ids={candidate_run_id},
    )
    if pre_errs or ledger is None:
        raise ReceiptVerificationError(
            f"Refusing to append to unverified ledger: {'; '.join(pre_errs)}"
        )

    new_ledger, ev = ledger.append_candidate_adjudication(
        candidate_run_key=candidate_run_key,
        candidate_run_id=candidate_run_id,
        candidate_receipt_sha256=candidate_receipt_sha256,
        evaluated_against_incumbent_run_id=evaluated_against_incumbent_run_id,
        receipts_dir=pack_dir / BENCHMARK_RECEIPTS_DIRNAME,
        expected_contract=registry.contract,
        policy=policy,
    )
    new_line = json.dumps(ev.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    tmp_l = ledger_path.with_suffix(".jsonl.tmp")
    tmp_l.write_text("\n".join([*existing_raw_lines, new_line]) + "\n", encoding="utf-8")
    tmp_l.replace(ledger_path)
    return new_ledger, ev


def verify_promotion_ledger(
    pack_dir: Path,
    *,
    policy: EvalithRegressionPolicy | None = None,
    allow_unaudited_run_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[PromotionLedger | None, list[str]]:
    """Independently verify `ledger/promotions.jsonl` against raw receipts and manifests."""
    violations: list[str] = []
    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    exp_dir = pack_dir / EXPERIMENTS_DIRNAME
    registry_path = exp_dir / RUNS_REGISTRY_FILENAME
    ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH

    if not receipts_dir.is_dir():
        violations.append(
            f"[Evolith-KDG-11] `{pack_dir.name}/{BENCHMARK_RECEIPTS_DIRNAME}/` directory is missing | "
            "mandatory raw receipts directory cannot be deleted | "
            "Fix: restore all raw receipt files."
        )
        return None, violations
    if not exp_dir.is_dir() or not registry_path.is_file():
        violations.append(
            f"[Evolith-KDG-15] `{pack_dir.name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` is missing | "
            "experiment registry is required to verify raw receipts and rebuild benchmark_priors.json | "
            "Fix: restore `experiments/runs_registry.json`."
        )
        return None, violations
    if not ledger_path.is_file():
        violations.append(
            f"[Evolith-Ledger-01] `{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}` is missing | "
            "append-only promotion ledger is mandatory for trusted promotion governance | "
            "Fix: restore `ledger/promotions.jsonl`."
        )
        return None, violations

    try:
        registry_raw_text = registry_path.read_text(encoding="utf-8")
        violations.extend(
            scan_privacy_leaks(
                registry_raw_text, f"{pack_dir.name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}"
            )
        )
        registry = RunsRegistry.model_validate_json(registry_raw_text)
    except Exception as exc:
        violations.append(f"[Evolith-KDG-15] Invalid `runs_registry.json`: {exc}")
        return None, violations

    try:
        ledger_raw_text = ledger_path.read_text(encoding="utf-8")
        violations.extend(
            scan_privacy_leaks(ledger_raw_text, f"{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}")
        )
        ledger = PromotionLedger.from_jsonl_text(ledger_raw_text)
    except Exception as exc:
        violations.append(f"[Evolith-Ledger-01] Invalid `ledger/promotions.jsonl`: {exc}")
        return None, violations

    if not ledger.events:
        violations.append(
            f"[Evolith-Ledger-01] `{pack_dir.name}/{PROMOTION_LEDGER_RELPATH}` is empty"
        )
        return None, violations

    try:
        manifests_by_id = {m.experiment_id: m for m in load_abba_manifests(pack_dir)}
    except Exception as exc:
        violations.append(f"[Evolith-KDG-14] Invalid AB/BA manifest in `{pack_dir.name}/experiments/`: {exc}")
        return ledger, violations

    loaded_receipts: dict[str, EvalithReceiptV1 | FailStopReceiptWitness] = {}
    for entry in registry.runs:
        try:
            loaded_receipts[entry.run_id] = load_verified_receipt(
                entry.run_id,
                entry.receipt_sha256,
                receipts_dir,
                allow_failstop_witness=entry.is_failstop_witness,
                expected_witness_sha256=entry.witness_receipt_sha256,
            )
        except ReceiptVerificationError as exc:
            violations.append(str(exc))

    if violations:
        return ledger, violations

    sm = PromotionLedgerStateMachine(
        pack_dir=pack_dir,
        registry=registry,
        loaded_receipts=loaded_receipts,
        manifests_by_id=manifests_by_id,
        policy=policy,
    )
    for ev in ledger.events:
        violations.extend(sm.step_verify(ev, check_verdict_files=True))

    missing_audited = [
        r.run_id
        for r in registry.runs
        if r.run_id not in sm.audited_run_ids and r.run_id not in allow_unaudited_run_ids
    ]
    if missing_audited:
        violations.append(
            f"[Evolith-Ledger-02] Runs {missing_audited} in `runs_registry.json` are missing from `ledger/promotions.jsonl`"
        )

    missing_manifests = sorted(set(manifests_by_id) - sm.adjudicated_experiment_ids)
    if missing_manifests:
        violations.append(
            f"[Evolith-KDG-14] AB/BA manifests {missing_manifests} are missing `abba_experiment_adjudication` events in `ledger/promotions.jsonl`"
        )

    return ledger, violations


# ---------------------------------------------------------------------------
# Trusted Historical Baseline Bundle (`29D` — local Git + remote CI bundle)
# ---------------------------------------------------------------------------


class TrustedBaselinePackSnapshot(BaseModel):
    """Raw (schema-evolution-safe) baseline snapshot for one knowledge pack."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_name: str = Field(min_length=1)
    benchmark_priors_raw: dict[str, Any] | None = None
    benchmark_priors_sha256: str | None = None
    runs_registry_raw: dict[str, Any] | None = None
    runs_registry_sha256: str | None = None
    abba_manifests_raw: dict[str, str] = Field(default_factory=dict)
    ledger_lines: tuple[str, ...] = ()
    ledger_sha256: str | None = None
    manifest_sha256: str

    def compute_manifest_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("manifest_sha256", None)
        return canonical_json_sha256(payload)

    @model_validator(mode="after")
    def _validate_manifest_hash(self) -> TrustedBaselinePackSnapshot:
        expected = self.compute_manifest_sha256()
        if self.manifest_sha256 != expected:
            raise ValueError(
                f"[Evolith-KDG-12-BASELINE] Corrupted pack snapshot `{self.pack_name}` "
                f"(`{self.manifest_sha256[:12]}` != `{expected[:12]}`)"
            )
        return self


class TrustedBaselineBundle(BaseModel):
    """Portable trusted historical baseline bundle transferred by `scripts/ci_linux.sh`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.trusted_baseline.v1"] = "evolith.trusted_baseline.v1"
    baseline_ref: str = Field(min_length=1)
    commit_sha: str = Field(min_length=7)
    packs: dict[str, TrustedBaselinePackSnapshot] = Field(default_factory=dict)
    bundle_sha256: str

    def compute_bundle_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("bundle_sha256", None)
        return canonical_json_sha256(payload)

    @model_validator(mode="after")
    def _validate_bundle_hash(self) -> TrustedBaselineBundle:
        expected = self.compute_bundle_sha256()
        if self.bundle_sha256 != expected:
            raise ValueError(
                f"[Evolith-KDG-12-BASELINE] Corrupted trusted baseline bundle "
                f"(`{self.bundle_sha256[:12]}` != `{expected[:12]}`)"
            )
        return self


def _git_is_repo_root(project_root: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    try:
        return Path(proc.stdout.strip()).resolve() == project_root.resolve()
    except OSError:
        return False


def _git_show_optional_file(project_root: Path, ref: str, relpath: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "-C", str(project_root), "show", f"{ref}:{relpath}"],
        capture_output=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_list_tree_files(project_root: Path, ref: str, rel_dir: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(project_root), "ls-tree", "--name-only", ref, f"{rel_dir}/"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return []
    return sorted(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())


def _build_pack_snapshot_from_git(
    project_root: Path,
    commit_sha: str,
    pack_name: str,
) -> TrustedBaselinePackSnapshot | None:
    base_rel = f"knowledge_packs/{pack_name}"
    priors_bytes = _git_show_optional_file(project_root, commit_sha, f"{base_rel}/benchmark_priors.json")
    reg_bytes = _git_show_optional_file(
        project_root, commit_sha, f"{base_rel}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}"
    )
    ledger_bytes = _git_show_optional_file(project_root, commit_sha, f"{base_rel}/{PROMOTION_LEDGER_RELPATH}")

    abba_manifests_raw: dict[str, str] = {}
    for rel_path in _git_list_tree_files(project_root, commit_sha, f"{base_rel}/{EXPERIMENTS_DIRNAME}"):
        fname = Path(rel_path).name
        if fname.endswith("_abba.json"):
            m_bytes = _git_show_optional_file(project_root, commit_sha, rel_path)
            if m_bytes is not None:
                abba_manifests_raw[fname] = m_bytes.decode("utf-8")

    if priors_bytes is None and reg_bytes is None and ledger_bytes is None and not abba_manifests_raw:
        return None

    priors_raw: dict[str, Any] | None = None
    priors_sha: str | None = None
    if priors_bytes is not None:
        priors_sha = hashlib.sha256(priors_bytes).hexdigest()
        try:
            parsed_priors = json.loads(priors_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Malformed historical `{base_rel}/benchmark_priors.json` "
                f"at `{commit_sha[:10]}`: {exc}"
            ) from exc
        if not isinstance(parsed_priors, dict):
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Historical `{base_rel}/benchmark_priors.json` at `{commit_sha[:10]}` is not a JSON object"
            )
        priors_raw = parsed_priors

    reg_raw: dict[str, Any] | None = None
    reg_sha: str | None = None
    if reg_bytes is not None:
        reg_sha = hashlib.sha256(reg_bytes).hexdigest()
        try:
            parsed_reg = json.loads(reg_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Malformed historical `{base_rel}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` "
                f"at `{commit_sha[:10]}`: {exc}"
            ) from exc
        if not isinstance(parsed_reg, dict):
            raise ValueError(
                f"[Evolith-KDG-12-MIGRATION] Historical runs_registry at `{commit_sha[:10]}` is not a JSON object"
            )
        reg_raw = parsed_reg

    ledger_lines: tuple[str, ...] = ()
    ledger_sha: str | None = None
    if ledger_bytes is not None:
        ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()
        ledger_lines = tuple(
            ln.strip() for ln in ledger_bytes.decode("utf-8").splitlines() if ln.strip()
        )

    unsigned_snap: dict[str, Any] = {
        "pack_name": pack_name,
        "benchmark_priors_raw": priors_raw,
        "benchmark_priors_sha256": priors_sha,
        "runs_registry_raw": reg_raw,
        "runs_registry_sha256": reg_sha,
        "abba_manifests_raw": abba_manifests_raw,
        "ledger_lines": list(ledger_lines),
        "ledger_sha256": ledger_sha,
    }
    manifest_sha = canonical_json_sha256(unsigned_snap)
    return TrustedBaselinePackSnapshot.model_validate(
        {**unsigned_snap, "manifest_sha256": manifest_sha}
    )


def _is_head_self_ref(ref: str) -> bool:
    return ref.strip() in {"HEAD", "@"}


def export_trusted_baseline_bundle(
    project_root: Path,
    *,
    baseline_ref: str = "origin/main",
    output_path: Path | None = None,
    require_trusted_baseline: bool = False,
) -> TrustedBaselineBundle:
    """Export a raw historical baseline bundle from Git without degrading `origin/main` to `HEAD`."""
    if not _git_is_repo_root(project_root):
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] `{project_root}` is not a Git repository root; cannot export baseline bundle"
        )
    if require_trusted_baseline and _is_head_self_ref(baseline_ref):
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] Refusing to use `{baseline_ref}` self-comparison under "
            "`require_trusted_baseline=True` | "
            "comparing HEAD against itself hides committed tampering | "
            "Fix: fetch `origin/main` and pass `--baseline-ref origin/main`."
        )
    rev_proc = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "--verify", f"{baseline_ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    if rev_proc.returncode != 0:
        raise ValueError(
            f"[Evolith-KDG-12-BASELINE] Refusing to fall back to HEAD self-comparison when trusted "
            f"baseline ref `{baseline_ref}` is unavailable | "
            "shallow clones or missing remotes must fail closed rather than silently self-comparing | "
            f"Fix: fetch `{baseline_ref}` before running verification."
        )
    commit_sha = rev_proc.stdout.strip()

    pack_names: set[str] = set(MANDATORY_EVIDENCE_PACKS)
    kp_dir = project_root / "knowledge_packs"
    if kp_dir.is_dir():
        for child in kp_dir.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                pack_names.add(child.name)

    packs: dict[str, TrustedBaselinePackSnapshot] = {}
    for pname in sorted(pack_names):
        snap = _build_pack_snapshot_from_git(project_root, commit_sha, pname)
        if snap is not None:
            packs[pname] = snap

    unsigned_bundle: dict[str, Any] = {
        "schema_version": "evolith.trusted_baseline.v1",
        "baseline_ref": baseline_ref,
        "commit_sha": commit_sha,
        "packs": {k: v.model_dump(mode="json") for k, v in packs.items()},
    }
    bundle_sha = canonical_json_sha256(unsigned_bundle)
    bundle = TrustedBaselineBundle.model_validate({**unsigned_bundle, "bundle_sha256": bundle_sha})
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(bundle.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(output_path)
    return bundle


def _load_bundle_file(
    bundle_path: Path,
    *,
    must_have_baseline: bool,
) -> tuple[TrustedBaselineBundle | None, list[str]]:
    if not bundle_path.is_file():
        return None, [
            f"[Evolith-KDG-12-BASELINE] Trusted baseline bundle `{bundle_path}` does not exist | "
            "cannot verify append-only historical lineage without trusted baseline | "
            "Fix: generate a trusted baseline bundle via `scripts/ci_linux.sh`."
        ]
    try:
        bundle = TrustedBaselineBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [
            f"[Evolith-KDG-12-BASELINE] Invalid trusted baseline bundle `{bundle_path}`: {exc}"
        ]
    if must_have_baseline and _is_head_self_ref(bundle.baseline_ref):
        return None, [
            f"[Evolith-KDG-12-BASELINE] Refusing trusted baseline bundle `{bundle_path}` exported from "
            f"`{bundle.baseline_ref}` under `require_trusted_baseline=True` | "
            "Fix: export baseline from `origin/main` (never HEAD)."
        ]
    return bundle, []


def load_raw_historical_baseline_snapshots(
    project_root: Path,
    *,
    baseline_path: Path | None = None,
    require_trusted_baseline: bool = False,
    baseline_ref: str | None = None,
) -> tuple[list[TrustedBaselineBundle], list[str]]:
    """Load trusted baseline bundle(s) with Git history precedence over workspace files.

    When `.git` is present, never auto-discovers `.evolith_trusted_baseline.json` from inside
    `project_root` (preventing workspace shadowing); always loads from Git, and if an explicit
    `baseline_path` was ALSO passed, verifies BOTH Git and `baseline_path`.
    """
    violations: list[str] = []
    env_root_raw = os.environ.get("EVOLITH_TRUSTED_BASELINE_ROOT", "").strip()
    env_applies_to_root = True
    if env_root_raw:
        try:
            env_applies_to_root = Path(env_root_raw).resolve() == project_root.resolve()
        except OSError:
            env_applies_to_root = False

    env_require = env_applies_to_root and (
        os.environ.get("EVOLITH_REQUIRE_TRUSTED_BASELINE", "").strip().lower()
        in ("1", "true", "yes")
    )
    must_have_baseline = require_trusted_baseline or env_require

    eff_baseline_ref = (
        baseline_ref
        or (os.environ.get("EVOLITH_BASELINE_GIT_REF", "").strip() if env_applies_to_root else "")
        or "origin/main"
    )

    if _git_is_repo_root(project_root):
        bundles: list[TrustedBaselineBundle] = []
        if must_have_baseline:
            if _is_head_self_ref(eff_baseline_ref):
                violations.append(
                    f"[Evolith-KDG-12-BASELINE] Refusing to use `{eff_baseline_ref}` self-comparison "
                    "when `require_trusted_baseline=True` | "
                    "Fix: set `--baseline-ref origin/main`."
                )
            else:
                try:
                    bundles.append(
                        export_trusted_baseline_bundle(
                            project_root,
                            baseline_ref=eff_baseline_ref,
                            require_trusted_baseline=True,
                        )
                    )
                except Exception as exc:
                    violations.append(str(exc))
        else:
            refs: list[str] = []
            mb_proc = subprocess.run(
                ["git", "-C", str(project_root), "merge-base", "HEAD", eff_baseline_ref],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if mb_proc.returncode == 0 and mb_proc.stdout.strip():
                refs.append(mb_proc.stdout.strip())
            else:
                refs.append("HEAD")
            for ref in refs:
                try:
                    bundles.append(export_trusted_baseline_bundle(project_root, baseline_ref=ref))
                except Exception as exc:
                    violations.append(str(exc))

        if baseline_path is not None:
            file_bundle, file_errs = _load_bundle_file(
                baseline_path, must_have_baseline=must_have_baseline
            )
            violations.extend(file_errs)
            if file_bundle is not None:
                bundles.append(file_bundle)
        return bundles, violations

    resolved_path = baseline_path
    if resolved_path is None:
        env_path = (
            os.environ.get("EVOLITH_TRUSTED_BASELINE_PATH", "").strip()
            if env_applies_to_root
            else ""
        )
        if env_path:
            resolved_path = Path(env_path)

    if resolved_path is not None:
        file_bundle, file_errs = _load_bundle_file(
            resolved_path, must_have_baseline=must_have_baseline
        )
        violations.extend(file_errs)
        return ([file_bundle] if file_bundle is not None else []), violations

    if must_have_baseline:
        violations.append(
            "[Evolith-KDG-12-BASELINE] Missing trusted baseline: neither local `.git` repository nor "
            "`EVOLITH_TRUSTED_BASELINE_PATH` bundle is available while `require_trusted_baseline=True` | "
            "remote CI workspaces stripped of `.git` cannot detect historical deletions or reorderings without a trusted baseline | "
            "Fix: export trusted baseline bundle before `rsync` or pass `--baseline-ref origin/main` to `./scripts/ci_linux.sh`."
        )
    return [], violations


def verify_pack_against_trusted_baseline(
    *,
    pack_name: str,
    baseline_ref: str,
    baseline_snap: TrustedBaselinePackSnapshot,
    current_priors_runs: Sequence[Any],
    current_min_archived_runs: int,
    current_ledger: PromotionLedger | None,
    current_ledger_lines: Sequence[str],
    current_abba_manifests_raw: Mapping[str, str] | None = None,
) -> list[str]:
    """Verify exact prefix order, immutability, predecessor lineage, AB/BA manifests, and ledger append-only prefix."""
    violations: list[str] = []
    ref_tag = baseline_ref[:12]

    if baseline_snap.benchmark_priors_raw is not None:
        base_raw = baseline_snap.benchmark_priors_raw
        base_min = base_raw.get("min_archived_runs")
        if isinstance(base_min, int) and current_min_archived_runs < base_min:
            violations.append(
                f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): `min_archived_runs` lowered "
                f"from {base_min} to {current_min_archived_runs}"
            )
        base_runs_raw = base_raw.get("runs")
        if not isinstance(base_runs_raw, list):
            violations.append(
                f"[Evolith-KDG-12-MIGRATION] {pack_name} (vs baseline `{ref_tag}`): baseline `runs` is not a list"
            )
            return violations

        legacy_inc_rows = [
            row
            for row in base_runs_raw
            if isinstance(row, dict) and bool(row.get("is_incumbent"))
        ]
        legacy_inc_key = (
            str(legacy_inc_rows[0]["run_key"])
            if len(legacy_inc_rows) == 1 and "run_key" in legacy_inc_rows[0]
            else None
        )
        legacy_inc_migrated = (
            legacy_inc_key is not None
            and current_ledger is not None
            and current_ledger.has_historical_migration_for(legacy_inc_key)
        )
        if (
            legacy_inc_key == "zstep_wave24a_async_admit_persistent_rep1"
            and not legacy_inc_migrated
        ):
            violations.append(
                f"[Evolith-KDG-12-MIGRATION] MIGRATION REQUIRED for `{pack_name}` (vs baseline `{ref_tag}`): "
                f"legacy incumbent `{legacy_inc_key}` was replaced without a verified `historical_migration` "
                "event in `ledger/promotions.jsonl` | "
                "Fix: record an explicit `historical_migration` audit event in `ledger/promotions.jsonl`."
            )

        base_keys = [
            str(row["run_key"]) for row in base_runs_raw if isinstance(row, dict) and "run_key" in row
        ]
        cur_keys = [str(r.run_key) for r in current_priors_runs]
        cur_by_key = {str(r.run_key): r for r in current_priors_runs}

        for rk in base_keys:
            if rk not in cur_by_key:
                violations.append(
                    f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` was deleted"
                )

        if len(cur_keys) >= len(base_keys) and cur_keys[: len(base_keys)] != base_keys:
            violations.append(
                f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): historical run prefix order was modified | "
                "reordering historical runs alters chronological incumbent adjudication | "
                "Fix: preserve exact append-only prefix order of all prior runs."
            )

        for row in base_runs_raw:
            if not isinstance(row, dict) or "run_key" not in row:
                continue
            rk = str(row["run_key"])
            if rk not in cur_by_key:
                continue
            cur = cur_by_key[rk]
            if (
                cur.run_id != row.get("run_id")
                or cur.receipt_sha256 != row.get("receipt_sha256")
                or cur.engine != row.get("engine")
                or cur.gates_passed != row.get("gates_passed")
            ):
                violations.append(
                    f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                    "immutable provenance (`run_id`/`receipt_sha256`/`engine`/`gates_passed`)"
                )
            old_metrics = row.get("metrics")
            if isinstance(old_metrics, dict):
                changed_keys = sorted(
                    k
                    for k, old_v in old_metrics.items()
                    if k not in cur.metrics or cur.metrics[k] != old_v
                )
                if changed_keys:
                    violations.append(
                        f"[Evolith-KDG-11] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                        f"historical `metrics` keys {changed_keys}"
                    )
            for meta_field in ("abba_group_id", "abba_role", "paired_group_id"):
                old_val = row.get(meta_field)
                cur_val = getattr(cur, meta_field, None)
                if old_val is not None and cur_val != old_val:
                    violations.append(
                        f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                        f"immutable `{meta_field}` ({old_val!r} -> {cur_val!r}) | "
                        "modifying historical AB/BA or paired cohort metadata is forbidden | "
                        f"Fix: restore `{meta_field}={old_val!r}` on `{rk}`."
                    )
            old_prev = row.get("previous_incumbent_run_key")
            cur_prev = getattr(cur, "previous_incumbent_run_key", None)
            if old_prev is not None and cur_prev != old_prev and not legacy_inc_migrated:
                violations.append(
                    f"[Evolith-KDG-12] {pack_name} (vs baseline `{ref_tag}`): prior run `{rk}` mutated "
                    f"immutable `previous_incumbent_run_key` ({old_prev!r} -> {cur_prev!r}) | "
                    "rewriting historical predecessor lineage is forbidden | "
                    f"Fix: restore `previous_incumbent_run_key={old_prev!r}` on `{rk}`."
                )

    if baseline_snap.abba_manifests_raw:
        cur_manifests = current_abba_manifests_raw or {}
        for fname, base_text in sorted(baseline_snap.abba_manifests_raw.items()):
            cur_text = cur_manifests.get(fname)
            if cur_text is None:
                violations.append(
                    f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): pre-registered AB/BA "
                    f"manifest `experiments/{fname}` was deleted"
                )
                continue
            try:
                base_obj = json.loads(base_text)
                cur_obj = json.loads(cur_text)
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): malformed AB/BA manifest "
                    f"`experiments/{fname}` ({exc})"
                )
                continue
            for mfield in (
                "experiment_id",
                "abba_group_id",
                "protocol",
                "precision_track",
                "execution_order",
                "legs",
                "baseline_config_fingerprint",
                "candidate_config_fingerprint",
                "hardware_target",
                "model_id",
                "suite_id",
                "preregistered_at_utc",
                "registration_sha256",
            ):
                if mfield in base_obj and cur_obj.get(mfield) != base_obj.get(mfield):
                    violations.append(
                        f"[Evolith-KDG-14] {pack_name} (vs baseline `{ref_tag}`): pre-registered AB/BA "
                        f"manifest `experiments/{fname}` mutated immutable field `{mfield}` | "
                        "retroactive mutation of AB/BA manifests is forbidden | "
                        f"Fix: restore original `experiments/{fname}`."
                    )

    if baseline_snap.ledger_lines:
        base_n = len(baseline_snap.ledger_lines)
        if (
            len(current_ledger_lines) < base_n
            or tuple(current_ledger_lines[:base_n]) != baseline_snap.ledger_lines
        ):
            violations.append(
                f"[Evolith-Ledger-01] {pack_name} (vs baseline `{ref_tag}`): `ledger/promotions.jsonl` "
                "violated append-only prefix equality | "
                "historical promotion ledger entries cannot be deleted or rewritten | "
                "Fix: preserve all prior ledger lines verbatim and append new events only."
            )

    return violations

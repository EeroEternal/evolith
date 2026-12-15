"""Wave 29 Trusted Promotion Pipeline: 16 Mandatory Negative Tests & Global Monotonicity Property.

Verifies the core architectural invariant:
    Knowledge packs only record adjudication outcomes; they never decide them.
    If `adjudicate_evalith_receipt(raw_candidate, incumbent=raw_incumbent).status != ACCEPTED`,
    then `promotion_ledger.can_promote(candidate) == False`,
    `knowledge_pack.is_incumbent(candidate) == False`, and
    `knowledge_pack.is_verified_winner(candidate) == False`.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any

import pytest

from evolith.core.evalith_receipt import (
    EvalithLogprobDriftResult,
    EvalithReceiptV1,
    EvalithTelemetryAnomaly,
    EvalithVerdictStatus,
    adjudicate_evalith_receipt,
)
from evolith.core.knowledge import CausalEvidenceKind
from evolith.core.knowledge_packs import (
    HardwareBenchmarkPriors,
    compute_prior_run_metrics_seal,
    compute_priors_history_seal,
    export_facts_to_knowledge_pack,
    load_knowledge_pack_benchmark_priors,
    load_knowledge_pack_facts,
    rebuild_benchmark_priors,
    verify_repository_knowledge_packs,
)
from evolith.core.promotion_ledger import (
    CandidateApprovalState,
    PromotionLedger,
    RunsRegistry,
    export_trusted_baseline_bundle,
    load_verified_receipt,
    validate_benchmark_contract,
    verify_pack_against_trusted_baseline,
    verify_promotion_ledger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASCEND_950_PACK = REPO_ROOT / "knowledge_packs" / "ascend_950pr"
ACTIVE_INCUMBENT_ID = "5f0e247484"


def _copy_950pr_repo(tmp_path: Path, name: str, *, with_git: bool = False) -> tuple[Path, Path]:
    repo = tmp_path / name
    pack = repo / "knowledge_packs" / "ascend_950pr"
    shutil.copytree(ASCEND_950_PACK, pack)
    if with_git:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "evolith-ci@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Evolith CI"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=repo, check=True)
    return repo, pack


def _load_incumbent_raw_dict(pack: Path = ASCEND_950_PACK) -> dict[str, Any]:
    return json.loads((pack / "receipts" / f"{ACTIVE_INCUMBENT_ID}.json").read_text(encoding="utf-8"))


def _write_synthetic_receipt(
    pack: Path,
    run_id: str,
    raw_dict: dict[str, Any],
) -> tuple[Path, str, EvalithReceiptV1]:
    raw_dict["run_id"] = run_id
    out_bytes = (json.dumps(raw_dict, indent=2) + "\n").encode("utf-8")
    out_path = pack / "receipts" / f"{run_id}.json"
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    return out_path, sha, EvalithReceiptV1.model_validate_json(out_bytes)


def _scale_all_scenarios(raw_dict: dict[str, Any], tps_mult: float, lat_mult: float) -> None:
    for sc in raw_dict["scenarios"]:
        sc["output_tps"] = round(float(sc["output_tps"]) * tps_mult, 2)
        for k in ("ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p90_ms", "tpot_p99_ms", "itl_p99_ms"):
            sc[k] = round(float(sc[k]) * lat_mult, 2)


def _append_registry_run(pack: Path, *, run_key: str, run_id: str, sha: str) -> None:
    reg_path = pack / "experiments" / "runs_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    reg["runs"].append(
        {
            "run_key": run_key,
            "run_id": run_id,
            "wave": "wave29",
            "engine": "zstep",
            "precision_track": "lossless",
            "topology": "dp2_tp4_ep8",
            "receipt_relpath": f"receipts/{run_id}.json",
            "receipt_sha256": sha,
            "config_summary": "Wave 29 synthetic test candidate",
            "auxiliary_metrics": {},
        }
    )
    reg["min_archived_runs"] = len(reg["runs"])
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")


def test_no_synthetic_to_evalith_receipt_in_adjudication_modules() -> None:
    """29A static guard: neither knowledge_packs.py nor promotion_ledger.py may define or call `to_evalith_receipt`."""
    for rel in ("src/evolith/core/knowledge_packs.py", "src/evolith/core/promotion_ledger.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "to_evalith_receipt":
                raise AssertionError(f"{rel} must not define `to_evalith_receipt`")
            if isinstance(node, ast.Attribute) and node.attr == "to_evalith_receipt":
                raise AssertionError(f"{rel} must not call `.to_evalith_receipt()`")
            if isinstance(node, ast.Name) and node.id == "to_evalith_receipt":
                raise AssertionError(f"{rel} must not reference `to_evalith_receipt`")


# ---------------------------------------------------------------------------
# 16 Mandatory Negative Regression Tests (Wave 29 Section 八)
# ---------------------------------------------------------------------------


def test_neg01_half_completion_rate_with_tps_gain_rejected(tmp_path: Path) -> None:
    """Case 1: 50% completion_rate with +20% TPS MUST be REJECTED by raw adjudicator & ledger."""
    _, pack = _copy_950pr_repo(tmp_path, "neg01")
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))
    cand_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_dict, tps_mult=1.20, lat_mult=0.90)
    cand_dict["scenarios"][0]["num_requests"] = 10
    cand_dict["scenarios"][0]["completed_requests"] = 5
    cand_dict["scenarios"][0]["completion_rate"] = 0.50
    _, sha, cand_rec = _write_synthetic_receipt(pack, "neg0100001", cand_dict)

    verdict = adjudicate_evalith_receipt(cand_rec, incumbent=inc_rec)
    assert verdict.status == EvalithVerdictStatus.REJECTED

    _append_registry_run(pack, run_key="zstep_wave29_neg01_half_cr", run_id="neg0100001", sha=sha)
    priors, errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs == [] and priors is not None
    ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    assert ledger.can_promote("neg0100001") is False
    assert priors.is_incumbent("neg0100001") is False
    assert priors.is_verified_winner("neg0100001") is False
    assert priors.approval_state_for("neg0100001") == CandidateApprovalState.REJECTED


def test_neg02_correctness_gate_failed_6_of_7_with_50pct_tps_rejected(tmp_path: Path) -> None:
    """Case 2: Correctness gate failed (6/7) with +50% TPS MUST be REJECTED."""
    _, pack = _copy_950pr_repo(tmp_path, "neg02")
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))
    cand_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_dict, tps_mult=1.50, lat_mult=0.80)
    cand_dict["gates"]["passed"] = False
    cand_dict["gates"]["cases"][-1]["passed"] = False
    cand_dict["gates"]["failed_case_ids"] = [cand_dict["gates"]["cases"][-1]["case_id"]]
    _, sha, cand_rec = _write_synthetic_receipt(pack, "neg0200001", cand_dict)

    verdict = adjudicate_evalith_receipt(cand_rec, incumbent=inc_rec)
    assert verdict.status == EvalithVerdictStatus.REJECTED

    _append_registry_run(pack, run_key="zstep_wave29_neg02_gate67", run_id="neg0200001", sha=sha)
    priors, errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs == [] and priors is not None
    ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    assert ledger.can_promote("neg0200001") is False
    assert priors.is_incumbent("neg0200001") is False
    assert priors.is_verified_winner("neg0200001") is False


def test_neg03_logprob_drift_failed_rejected(tmp_path: Path) -> None:
    """Case 3: Logprob drift failed MUST be REJECTED even with strong TPS gains."""
    _, pack = _copy_950pr_repo(tmp_path, "neg03")
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))
    cand_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_dict, tps_mult=1.15, lat_mult=0.92)
    cand_dict["logprob_drift"] = EvalithLogprobDriftResult(
        passed=False,
        mode="teacher_forced",
        num_prompts=8,
        num_tokens_compared=1024,
        exact_top1_match_rate=0.72,
        mean_js_divergence=0.14,
        max_token_kl=1.8,
        cascading_drift_detected=True,
        reason="KL divergence exceeded threshold",
    ).model_dump(mode="json")
    _, sha, cand_rec = _write_synthetic_receipt(pack, "neg0300001", cand_dict)

    verdict = adjudicate_evalith_receipt(cand_rec, incumbent=inc_rec)
    assert verdict.status == EvalithVerdictStatus.REJECTED

    _append_registry_run(pack, run_key="zstep_wave29_neg03_logprob", run_id="neg0300001", sha=sha)
    priors, errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs == [] and priors is not None
    ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    assert ledger.can_promote("neg0300001") is False
    assert priors.is_incumbent("neg0300001") is False
    assert priors.is_verified_winner("neg0300001") is False


def test_neg04_telemetry_anomaly_present_rejected(tmp_path: Path) -> None:
    """Case 4: Telemetry anomaly (e.g. TPOT_NEAR_ZERO) MUST be REJECTED."""
    _, pack = _copy_950pr_repo(tmp_path, "neg04")
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))
    cand_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_dict, tps_mult=1.25, lat_mult=0.88)
    cand_dict["telemetry_anomalies"] = [
        EvalithTelemetryAnomaly(
            scenario_id="c64_128_256",
            code="TPOT_NEAR_ZERO",
            message="Suspicious sub-millisecond streaming burst",
            source="candidate",
        ).model_dump(mode="json")
    ]
    _, sha, cand_rec = _write_synthetic_receipt(pack, "neg0400001", cand_dict)

    verdict = adjudicate_evalith_receipt(cand_rec, incumbent=inc_rec)
    assert verdict.status == EvalithVerdictStatus.REJECTED

    _append_registry_run(pack, run_key="zstep_wave29_neg04_anomaly", run_id="neg0400001", sha=sha)
    priors, errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs == [] and priors is not None
    ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    assert ledger.can_promote("neg0400001") is False
    assert priors.is_incumbent("neg0400001") is False
    assert priors.is_verified_winner("neg0400001") is False


def test_neg05_delete_all_receipts_dir_fails(tmp_path: Path) -> None:
    """Case 5: Deleting the entire `receipts/` directory MUST FAIL verification."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg05")
    shutil.rmtree(pack / "receipts")
    violations = verify_repository_knowledge_packs(repo)
    assert any("[Evolith-KDG-11]" in v and "receipts" in v for v in violations), violations


def test_neg06_delete_single_failed_or_lossy_or_failstop_receipt_fails(tmp_path: Path) -> None:
    """Case 6: Deleting ANY single failed, FP8 lossy, or failstop witness receipt MUST FAIL."""
    for target_file in (
        "5c51deb4dc.json",        # stalled failed trial
        "3e5b67304e.json",        # FP8 calibrated_lossy trial
        "32182f3fb4.failstop.json",  # historical 6/7 failstop witness
    ):
        repo, pack = _copy_950pr_repo(tmp_path, f"neg06_{target_file.replace('.', '_')}")
        (pack / "receipts" / target_file).unlink()
        violations = verify_repository_knowledge_packs(repo)
        assert any("[Evolith-KDG-11]" in v and "Missing" in v for v in violations), (
            target_file,
            violations,
        )


def test_neg07_delete_benchmark_priors_json_fails(tmp_path: Path) -> None:
    """Case 7: Deleting `benchmark_priors.json` from a mandatory pack MUST FAIL verification."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg07")
    (pack / "benchmark_priors.json").unlink()
    violations = verify_repository_knowledge_packs(repo)
    assert any("benchmark_priors.json" in v and "missing" in v.lower() for v in violations), violations


def test_neg08_reorder_historical_runs_fails(tmp_path: Path) -> None:
    """Case 8: Reordering historical runs (e.g. moving Wave 26B1 right after Wave 20C) MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg08", with_git=True)
    reg_path = pack / "experiments" / "runs_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    runs = reg["runs"]
    w26b1_idx = next(i for i, r in enumerate(runs) if r["run_id"] == ACTIVE_INCUMBENT_ID)
    w20c_idx = next(i for i, r in enumerate(runs) if r["run_id"] == "921ec3203d")
    w26b1_entry = runs.pop(w26b1_idx)
    runs.insert(w20c_idx + 1, w26b1_entry)
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    _, _ = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)

    violations = verify_repository_knowledge_packs(repo)
    assert any("prefix order" in v for v in violations), violations


def test_neg09_modify_historical_predecessor_fails(tmp_path: Path) -> None:
    """Case 9: Modifying historical `previous_incumbent_run_key` MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg09", with_git=True)
    priors_path = pack / "benchmark_priors.json"
    doc = json.loads(priors_path.read_text(encoding="utf-8"))
    for row in doc["runs"]:
        if row["run_id"] == ACTIVE_INCUMBENT_ID:
            row["previous_incumbent_run_key"] = "zstep_wave21a_ep8sp64_chunk1024_ccu_k4_all"
    doc["history_seal_sha256"] = None
    priors_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    violations = verify_repository_knowledge_packs(repo)
    assert any("previous_incumbent_run_key" in v or "[Evolith-KDG-15]" in v for v in violations), violations


def test_neg10_modify_historical_abba_role_or_group_fails(tmp_path: Path) -> None:
    """Case 10: Modifying historical `abba_role` or `abba_group_id` MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg10", with_git=True)
    reg_path = pack / "experiments" / "runs_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for row in reg["runs"]:
        if row["run_id"] == "d82a6e2735":
            row["abba_group_id"] = "tampered_group"
            row["abba_role"] = "A1"
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    violations = verify_repository_knowledge_packs(repo)
    assert any("abba_group_id" in v or "abba_role" in v for v in violations), violations


def test_neg11_modify_metrics_and_recompute_history_seal_fails(tmp_path: Path) -> None:
    """Case 11: Editing metrics in `benchmark_priors.json` AND recomputing ALL seals MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg11")
    priors_path = pack / "benchmark_priors.json"
    doc = json.loads(priors_path.read_text(encoding="utf-8"))
    for row in doc["runs"]:
        if row["run_id"] == ACTIVE_INCUMBENT_ID:
            row["metrics"]["b1_tps"] = 999.9
            row["metrics_seal_sha256"] = compute_prior_run_metrics_seal(
                run_key=row["run_key"],
                engine=row["engine"],
                run_id=row["run_id"],
                receipt_sha256=row["receipt_sha256"],
                gates_passed=row["gates_passed"],
                metrics=row["metrics"],
            )
    doc["history_seal_sha256"] = None
    parsed = HardwareBenchmarkPriors.model_validate(doc)
    recomputed_history_seal = compute_priors_history_seal(
        gpu_arch=parsed.gpu_arch,
        evalith_suite=parsed.evalith_suite,
        ledger_head_sha256=parsed.generated_from_ledger_head_sha256,
        runs=parsed.runs,
    )
    doc["history_seal_sha256"] = recomputed_history_seal
    HardwareBenchmarkPriors.model_validate(doc)
    priors_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    violations = verify_repository_knowledge_packs(repo)
    assert any("[Evolith-KDG-11]" in v and "b1_tps" in v for v in violations), violations
    assert any("[Evolith-KDG-15]" in v and "drifted" in v for v in violations), violations


def test_neg12_substitute_receipt_from_another_model_or_engine_fails(tmp_path: Path) -> None:
    """Case 12: Substituting a receipt from another model or engine MUST FAIL contract & ledger."""
    _, pack = _copy_950pr_repo(tmp_path, "neg12")
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    for tag, field, bad_val in (
        ("other_model", "model", "Qwen/Qwen3-32B-Instruct"),
        ("other_engine", "engine", "vllm-ascend"),
    ):
        cand_dict = _load_incumbent_raw_dict(pack)
        _scale_all_scenarios(cand_dict, tps_mult=1.20, lat_mult=0.90)
        cand_dict["fingerprint"][field] = bad_val
        rid = f"neg12_{tag}"
        _, sha, cand_rec = _write_synthetic_receipt(pack, rid, cand_dict)

        contract_errs = validate_benchmark_contract(
            cand_rec, expected_contract=registry.contract, is_external_reference=False
        )
        assert any("[Evolith-KDG-13]" in e for e in contract_errs), (tag, contract_errs)

        ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
        new_ledger, ev = ledger.append_candidate_adjudication(
            candidate_run_key=f"zstep_wave29_{tag}",
            candidate_run_id=rid,
            candidate_receipt_sha256=sha,
            evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
            receipts_dir=pack / "receipts",
            expected_contract=registry.contract,
        )
        assert ev.verdict == "REJECTED"
        assert ev.approval_state == CandidateApprovalState.INVALID_EVIDENCE
        assert new_ledger.can_promote(rid) is False


def test_neg13_cold_cache_spoofing_l32k_apc90_contract_fails(tmp_path: Path) -> None:
    """Case 13: Using a Cold Cache receipt (`avg_cached_tokens=0`) to spoof L32K APC90 MUST FAIL."""
    _, pack = _copy_950pr_repo(tmp_path, "neg13")
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    cand_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_dict, tps_mult=1.15, lat_mult=0.90)
    for sc in cand_dict["scenarios"]:
        if sc["scenario_id"].startswith("l32k"):
            sc["avg_cached_tokens"] = 0.0
    _, sha, cand_rec = _write_synthetic_receipt(pack, "neg13cold1", cand_dict)

    contract_errs = validate_benchmark_contract(
        cand_rec, expected_contract=registry.contract, is_external_reference=False
    )
    assert any("[Evolith-KDG-13]" in e and "cache hit rate" in e for e in contract_errs), contract_errs

    ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    new_ledger, ev = ledger.append_candidate_adjudication(
        candidate_run_key="zstep_wave29_neg13_cold_apc90",
        candidate_run_id="neg13cold1",
        candidate_receipt_sha256=sha,
        evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
        receipts_dir=pack / "receipts",
        expected_contract=registry.contract,
    )
    assert ev.verdict == "REJECTED"
    assert ev.approval_state == CandidateApprovalState.INVALID_EVIDENCE
    assert new_ledger.can_promote("neg13cold1") is False


def test_neg14_single_run_tracked_evidence_relpath_spoofing_abba_winner_fails(
    tmp_path: Path,
) -> None:
    """Case 14: Single-run `tracked_evidence_relpath` spoofing `VERIFIED_ABBA_WINNER` MUST FAIL KDG-14."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg14")
    facts = load_knowledge_pack_facts(repo, hardware_arch="ascend_950pr")
    base_fact = facts[0]
    single_rel = f"knowledge_packs/ascend_950pr/receipts/{ACTIVE_INCUMBENT_ID}.json"
    single_sha = hashlib.sha256((repo / single_rel).read_bytes()).hexdigest()

    # Subcase A: tracked_evidence_relpath ONLY (no abba_run_ids) -> MUST FAIL KDG-14!
    spoof_only_rel = base_fact.model_copy(
        update={
            "evidence_kind": CausalEvidenceKind.VERIFIED_ABBA_WINNER,
            "evidence_sha256": single_sha,
            "minimized_witness": {"tracked_evidence_relpath": single_rel},
        }
    )
    export_facts_to_knowledge_pack([spoof_only_rel], pack, replace_existing=True)
    v_only = verify_repository_knowledge_packs(repo)
    assert any("[Evolith-KDG-14]" in v for v in v_only), v_only

    # Subcase B: tracked_evidence_relpath + failing 4-leg Wave 26 AB/BA -> MUST ALSO FAIL KDG-14!
    spoof_with_failed_abba = base_fact.model_copy(
        update={
            "evidence_kind": CausalEvidenceKind.VERIFIED_ABBA_WINNER,
            "evidence_sha256": single_sha,
            "minimized_witness": {
                "tracked_evidence_relpath": single_rel,
                "abba_run_ids": ["3c20a0d4af", "5f0e247484", "d82a6e2735", "2bc3929a46"],
            },
        }
    )
    export_facts_to_knowledge_pack([spoof_with_failed_abba], pack, replace_existing=True)
    v_both = verify_repository_knowledge_packs(repo)
    assert any("[Evolith-KDG-14]" in v and "single-run" in v for v in v_both), v_both
    assert any("[Evolith-KDG-14]" in v and "raw 4-leg AB/BA adjudication failed" in v for v in v_both), v_both


def test_neg15_remote_ci_without_git_or_trusted_baseline_bundle_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case 15: Remote CI mode (no `.git`, no bundle) fails when `require_trusted_baseline=True`, passes WITH bundle."""
    monkeypatch.delenv("EVOLITH_TRUSTED_BASELINE_PATH", raising=False)
    monkeypatch.delenv("EVOLITH_REQUIRE_TRUSTED_BASELINE", raising=False)

    # 1. Strip .git -> verify fails with [Evolith-KDG-12-BASELINE]
    remote_repo, _ = _copy_950pr_repo(tmp_path, "neg15_remote_nogit", with_git=False)
    assert not (remote_repo / ".git").exists()
    missing_v = verify_repository_knowledge_packs(remote_repo, require_trusted_baseline=True)
    assert any("[Evolith-KDG-12-BASELINE]" in v for v in missing_v), missing_v

    # 2. Export trusted baseline bundle from a git repo and transfer to the .git-stripped remote copy -> PASS!
    git_repo, _ = _copy_950pr_repo(tmp_path, "neg15_local_git", with_git=True)
    bundle_path = remote_repo / ".evolith_trusted_baseline.json"
    export_trusted_baseline_bundle(git_repo, baseline_ref="HEAD", output_path=bundle_path)
    assert verify_repository_knowledge_packs(
        remote_repo,
        baseline_path=bundle_path,
        require_trusted_baseline=True,
    ) == []

    # 3. Also test unmigrated legacy Wave 24A baseline triggers deterministic [Evolith-KDG-12-MIGRATION]
    ledger_without_migration = PromotionLedger(
        [
            ev
            for ev in PromotionLedger.load(ASCEND_950_PACK / "ledger" / "promotions.jsonl").events
            if ev.event_kind != "historical_migration"
        ]
    )
    legacy_bundle = export_trusted_baseline_bundle(git_repo, baseline_ref="HEAD")
    legacy_snap = legacy_bundle.packs["ascend_950pr"]
    assert legacy_snap.benchmark_priors_raw is not None
    raw_legacy_priors = json.loads(json.dumps(legacy_snap.benchmark_priors_raw))
    for row in raw_legacy_priors["runs"]:
        row["is_incumbent"] = row["run_key"] == "zstep_wave24a_async_admit_persistent_rep1"
    from evolith.core.promotion_ledger import TrustedBaselinePackSnapshot, canonical_json_sha256

    unsign = {
        "pack_name": "ascend_950pr",
        "benchmark_priors_raw": raw_legacy_priors,
        "benchmark_priors_sha256": legacy_snap.benchmark_priors_sha256,
        "runs_registry_raw": None,
        "runs_registry_sha256": None,
        "ledger_lines": [],
        "ledger_sha256": None,
    }
    tampered_snap = TrustedBaselinePackSnapshot.model_validate(
        {**unsign, "manifest_sha256": canonical_json_sha256(unsign)}
    )
    priors = load_knowledge_pack_benchmark_priors(REPO_ROOT, hardware_arch="ascend_950pr")[0]
    mig_errs = verify_pack_against_trusted_baseline(
        pack_name="ascend_950pr",
        baseline_ref="legacy-pre-w28",
        baseline_snap=tampered_snap,
        current_priors_runs=priors.runs,
        current_min_archived_runs=priors.min_archived_runs,
        current_ledger=ledger_without_migration,
        current_ledger_lines=[],
    )
    assert any("[Evolith-KDG-12-MIGRATION]" in e and "MIGRATION REQUIRED" in e for e in mig_errs), mig_errs


def test_neg16_concurrent_promotion_after_incumbent_changed_requires_retest(
    tmp_path: Path,
) -> None:
    """Case 16: After A -> B promotes, candidate C evaluated against stale A MUST return `RETEST_REQUIRED`."""
    _, pack = _copy_950pr_repo(tmp_path, "neg16")
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    ledger_a = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")
    assert ledger_a.active_incumbent_run_id() == ACTIVE_INCUMBENT_ID

    # Candidate B beats A (+10% TPS, -5% latency) -> promoted to active incumbent B!
    cand_b = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_b, tps_mult=1.10, lat_mult=0.95)
    _, sha_b, _ = _write_synthetic_receipt(pack, "candb00001", cand_b)
    ledger_b, ev_b = ledger_a.append_candidate_adjudication(
        candidate_run_key="zstep_wave29_cand_b",
        candidate_run_id="candb00001",
        candidate_receipt_sha256=sha_b,
        evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
        receipts_dir=pack / "receipts",
        expected_contract=registry.contract,
    )
    assert ev_b.verdict == "ACCEPTED"
    assert ev_b.approval_state == CandidateApprovalState.SINGLE_RUN_ACCEPTED
    assert ledger_b.active_incumbent_run_id() == "candb00001"

    # Candidate C was measured against stale A -> concurrent promotion guard returns RETEST_REQUIRED!
    cand_c = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_c, tps_mult=1.12, lat_mult=0.94)
    _, sha_c, _ = _write_synthetic_receipt(pack, "candc00001", cand_c)
    ledger_c, ev_c = ledger_b.append_candidate_adjudication(
        candidate_run_key="zstep_wave29_cand_c",
        candidate_run_id="candc00001",
        candidate_receipt_sha256=sha_c,
        evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,  # stale A!
        receipts_dir=pack / "receipts",
        expected_contract=registry.contract,
    )
    assert ev_c.verdict == "RETEST_REQUIRED"
    assert ev_c.approval_state == CandidateApprovalState.RETEST_REQUIRED
    assert ledger_c.active_incumbent_run_id() == "candb00001"
    assert ledger_c.can_promote("candc00001") is False
    assert ledger_c.is_incumbent("candc00001") is False


# ---------------------------------------------------------------------------
# Global Monotonicity Property Test (Wave 29 Section 八 #17)
# ---------------------------------------------------------------------------


def test_global_monotonicity_property_historical_and_randomized(tmp_path: Path) -> None:
    """Global theorem: whenever raw `adjudicate_evalith_receipt` != ACCEPTED,
    `ledger.can_promote(cand) == False`, `knowledge_pack.is_incumbent(cand) == False`,
    and `knowledge_pack.is_verified_winner(cand) == False`.
    """
    ledger, ledger_errs = verify_promotion_ledger(ASCEND_950_PACK)
    assert ledger_errs == [] and ledger is not None
    knowledge_pack = load_knowledge_pack_benchmark_priors(
        REPO_ROOT, hardware_arch="ascend_950pr"
    )[0]
    registry = RunsRegistry.model_validate_json(
        (ASCEND_950_PACK / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    receipts_dir = ASCEND_950_PACK / "receipts"

    # Part 1: Every single historical event in ascend_950pr ledger
    for ev in ledger.events:
        if ev.event_kind != "single_run_adjudication" or ev.incumbent_run_id is None:
            continue
        reg_entry = next(r for r in registry.runs if r.run_id == ev.candidate_run_id)
        if reg_entry.is_failstop_witness:
            assert not ledger.can_promote(ev.candidate_run_id)
            assert not knowledge_pack.is_incumbent(ev.candidate_run_id)
            assert not knowledge_pack.is_verified_winner(ev.candidate_run_id)
            continue
        cand_raw = load_verified_receipt(ev.candidate_run_id, reg_entry.receipt_sha256, receipts_dir)
        inc_entry = next(r for r in registry.runs if r.run_id == ev.incumbent_run_id)
        inc_raw = load_verified_receipt(ev.incumbent_run_id, inc_entry.receipt_sha256, receipts_dir)
        assert isinstance(cand_raw, EvalithReceiptV1) and isinstance(inc_raw, EvalithReceiptV1)
        raw_verdict = adjudicate_evalith_receipt(cand_raw, incumbent=inc_raw)
        if raw_verdict.status != EvalithVerdictStatus.ACCEPTED:
            assert not ledger.can_promote(ev.candidate_run_id)
            assert not knowledge_pack.is_incumbent(ev.candidate_run_id)
            assert not knowledge_pack.is_verified_winner(ev.candidate_run_id)

    # Zero runs in ascend_950pr currently hold ABBA_VERIFIED or DEPLOYMENT_APPROVED
    for run in knowledge_pack.runs:
        assert not knowledge_pack.is_verified_winner(run.run_id)
        assert not knowledge_pack.is_deployment_approved(run.run_id)

    # Part 2: Randomized synthetic degraded receipts (20 deterministic seeds covering every failure mode)
    rng = random.Random(20261215)
    _, pack = _copy_950pr_repo(tmp_path, "mono_prop")
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))
    base_ledger = PromotionLedger.load(pack / "ledger" / "promotions.jsonl")

    for trial_idx in range(20):
        cand_dict = _load_incumbent_raw_dict(pack)
        mode = trial_idx % 5
        if mode == 0:
            # Random TPS regression on one scenario
            sc = cand_dict["scenarios"][rng.randrange(len(cand_dict["scenarios"]))]
            sc["output_tps"] = round(float(sc["output_tps"]) * rng.uniform(0.60, 0.95), 2)
        elif mode == 1:
            # Random TTFT/TPOT latency regression
            sc = cand_dict["scenarios"][rng.randrange(len(cand_dict["scenarios"]))]
            sc["tpot_mean_ms"] = round(float(sc["tpot_mean_ms"]) * rng.uniform(1.08, 1.50), 2)
        elif mode == 2:
            # Random incomplete completion_rate
            sc = cand_dict["scenarios"][rng.randrange(len(cand_dict["scenarios"]))]
            sc["num_requests"] = 10
            sc["completed_requests"] = rng.randint(1, 9)
            sc["completion_rate"] = round(sc["completed_requests"] / 10.0, 2)
        elif mode == 3:
            # Gate failure with huge TPS boost
            _scale_all_scenarios(cand_dict, tps_mult=1.35, lat_mult=0.85)
            cand_dict["gates"]["passed"] = False
            cand_dict["gates"]["cases"][0]["passed"] = False
            cand_dict["gates"]["failed_case_ids"] = [cand_dict["gates"]["cases"][0]["case_id"]]
        else:
            # Insufficient gain (< 1% weighted TPS gain)
            _scale_all_scenarios(cand_dict, tps_mult=rng.uniform(0.99, 1.005), lat_mult=1.0)

        rid = f"mono{trial_idx:06d}"
        _, sha, cand_rec = _write_synthetic_receipt(pack, rid, cand_dict)
        raw_verdict = adjudicate_evalith_receipt(cand_rec, incumbent=inc_rec)
        new_ledger, _ = base_ledger.append_candidate_adjudication(
            candidate_run_key=f"zstep_wave29_mono_{trial_idx}",
            candidate_run_id=rid,
            candidate_receipt_sha256=sha,
            evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
            receipts_dir=pack / "receipts",
            expected_contract=registry.contract,
        )
        if raw_verdict.status != EvalithVerdictStatus.ACCEPTED:
            assert not new_ledger.can_promote(rid)
            assert not new_ledger.is_incumbent(rid)
            assert not new_ledger.is_verified_winner(rid)

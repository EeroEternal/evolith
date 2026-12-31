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
import random
import shutil
import subprocess
from pathlib import Path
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
    BenchmarkPriorRun,
    HardwareBenchmarkPriors,
    compute_prior_run_metrics_seal,
    compute_priors_history_seal,
    export_facts_to_knowledge_pack,
    load_knowledge_pack_benchmark_priors,
    load_knowledge_pack_facts,
    rebuild_benchmark_priors,
    render_benchmark_priors_section,
    verify_repository_knowledge_packs,
)
from evolith.core.promotion_ledger import (
    VERIFIED_WINNER_APPROVAL_STATES,
    ABBAExperimentManifest,
    CandidateApprovalState,
    PromotionLedger,
    RunsRegistry,
    append_candidate_adjudication_to_pack,
    compute_abba_registration_sha256,
    compute_canonical_receipt_config_fingerprint,
    export_trusted_baseline_bundle,
    load_abba_manifests,
    load_verified_receipt,
    make_ledger_event,
    trusted_policy_sha256,
    validate_abba_experiment,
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
        subprocess.run(
            ["git", "config", "user.email", "evolith-ci@example.com"], cwd=repo, check=True
        )
        subprocess.run(["git", "config", "user.name", "Evolith CI"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=repo, check=True)
    return repo, pack


def _load_incumbent_raw_dict(pack: Path = ASCEND_950_PACK) -> dict[str, Any]:
    return json.loads(
        (pack / "receipts" / f"{ACTIVE_INCUMBENT_ID}.json").read_text(encoding="utf-8")
    )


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
        for k in (
            "ttft_mean_ms",
            "ttft_p50_ms",
            "ttft_p90_ms",
            "ttft_p99_ms",
            "tpot_mean_ms",
            "tpot_p90_ms",
            "tpot_p99_ms",
            "itl_p99_ms",
        ):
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
    """29A static guard: neither knowledge_packs/ nor promotion_ledger/ may define or call `to_evalith_receipt`."""
    pack_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "src/evolith/core/knowledge_packs").glob("*.py")
    )
    ledger_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "src/evolith/core/promotion_ledger").glob("*.py")
    )
    assert pack_files, "expected knowledge_packs package modules"
    assert ledger_files, "expected promotion_ledger package modules"
    for rel in (*pack_files, *ledger_files):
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
        "5c51deb4dc.json",  # stalled failed trial
        "3e5b67304e.json",  # FP8 calibrated_lossy trial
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
    assert any("benchmark_priors.json" in v and "missing" in v.lower() for v in violations), (
        violations
    )


def test_neg08_reorder_historical_runs_fails(tmp_path: Path) -> None:
    """Case 8: Reordering historical runs (e.g. moving Wave 26B1 or swapping 2 rejected runs) MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "neg08", with_git=True)
    reg_path = pack / "experiments" / "runs_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    runs = reg["runs"]
    w26b1_idx = next(i for i, r in enumerate(runs) if r["run_id"] == ACTIVE_INCUMBENT_ID)
    w20c_idx = next(i for i, r in enumerate(runs) if r["run_id"] == "921ec3203d")
    w26b1_entry = runs.pop(w26b1_idx)
    runs.insert(w20c_idx + 1, w26b1_entry)
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    _, sync_errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert sync_errs, "append-only rebuild must reject reordered runs against existing ledger"

    # Even swapping two non-incumbent historical runs and re-bootstrapping from scratch fails baseline prefix order!
    repo2, pack2 = _copy_950pr_repo(tmp_path, "neg08_swap_rejected", with_git=True)
    reg2_path = pack2 / "experiments" / "runs_registry.json"
    reg2 = json.loads(reg2_path.read_text(encoding="utf-8"))
    reg2["runs"][1], reg2["runs"][2] = reg2["runs"][2], reg2["runs"][1]
    reg2_path.write_text(json.dumps(reg2, indent=2) + "\n", encoding="utf-8")
    _, boot_errs = rebuild_benchmark_priors(
        pack2, check=False, rebuild_ledger=True, bootstrap_from_scratch=True
    )
    assert boot_errs == [], boot_errs
    violations = verify_repository_knowledge_packs(repo2)
    assert any("prefix order" in v for v in violations), violations
    assert any("[Evolith-Ledger-01]" in v for v in violations), violations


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
    assert any("previous_incumbent_run_key" in v or "[Evolith-KDG-15]" in v for v in violations), (
        violations
    )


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
    _, sync_errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert any("[Evolith-KDG-14]" in e for e in sync_errs), sync_errs
    rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True, bootstrap_from_scratch=True)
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
    run_objs = [BenchmarkPriorRun.model_validate(r) for r in doc["runs"]]
    recomputed_history_seal = compute_priors_history_seal(
        gpu_arch=doc["gpu_arch"],
        evalith_suite=doc["evalith_suite"],
        ledger_head_sha256=doc["generated_from_ledger_head_sha256"],
        runs=run_objs,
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
    assert any("[Evolith-KDG-13]" in e and "cache hit rate" in e for e in contract_errs), (
        contract_errs
    )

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
    assert any("[Evolith-KDG-14]" in v and "abba_experiment_adjudication" in v for v in v_both), (
        v_both
    )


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

    # 2. Export trusted baseline bundle from `origin/main` in a git repo and transfer to .git-stripped copy -> PASS!
    git_repo, _ = _copy_950pr_repo(tmp_path, "neg15_local_git", with_git=True)
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=git_repo, check=True
    )
    bundle_path = remote_repo / ".evolith_trusted_baseline.json"
    with pytest.raises(ValueError, match="Evolith-KDG-12-BASELINE"):
        export_trusted_baseline_bundle(git_repo, baseline_ref="HEAD", require_trusted_baseline=True)
    export_trusted_baseline_bundle(
        git_repo,
        baseline_ref="origin/main",
        output_path=bundle_path,
        require_trusted_baseline=True,
    )
    assert (
        verify_repository_knowledge_packs(
            remote_repo,
            baseline_path=bundle_path,
            require_trusted_baseline=True,
        )
        == []
    )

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
        "abba_manifests_raw": {},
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
    assert any("[Evolith-KDG-12-MIGRATION]" in e and "MIGRATION REQUIRED" in e for e in mig_errs), (
        mig_errs
    )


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
    knowledge_pack = load_knowledge_pack_benchmark_priors(REPO_ROOT, hardware_arch="ascend_950pr")[
        0
    ]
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
        cand_raw = load_verified_receipt(
            ev.candidate_run_id, reg_entry.receipt_sha256, receipts_dir
        )
        inc_entry = next(r for r in registry.runs if r.run_id == ev.incumbent_run_id)
        inc_raw = load_verified_receipt(ev.incumbent_run_id, inc_entry.receipt_sha256, receipts_dir)
        assert isinstance(cand_raw, EvalithReceiptV1) and isinstance(inc_raw, EvalithReceiptV1)
        raw_verdict = adjudicate_evalith_receipt(cand_raw, incumbent=inc_raw)
        if raw_verdict.status != EvalithVerdictStatus.ACCEPTED:
            assert not ledger.can_promote(ev.candidate_run_id)
            assert not knowledge_pack.is_incumbent(ev.candidate_run_id)
            assert not knowledge_pack.is_verified_winner(ev.candidate_run_id)

    # Evidence-consistency invariant (future-proof): a run holds verified AB/BA winner or
    # deployment-approved status iff backed by a registered 4-leg manifest + verified ledger
    # `abba_experiment_adjudication` event whose raw 4-leg + live-incumbent recomputation is ACCEPTED.
    manifests_by_b1 = {m.legs["B1"]: m for m in load_abba_manifests(ASCEND_950_PACK)}
    reg_by_id = {r.run_id: r for r in registry.runs}
    sha_by_id = {r.run_id: r.receipt_sha256 for r in registry.runs}
    for run in knowledge_pack.runs:
        is_winner = knowledge_pack.is_verified_winner(run.run_id)
        is_deploy = knowledge_pack.is_deployment_approved(run.run_id)
        if is_winner or is_deploy:
            manifest = manifests_by_b1.get(run.run_id)
            assert manifest is not None, (
                f"winner {run.run_id} lacks registered ABBAExperimentManifest"
            )
            abba_ev = ledger.abba_event_for(manifest.experiment_id)
            assert abba_ev is not None and abba_ev.verdict == "ACCEPTED"
            assert abba_ev.approval_state in VERIFIED_WINNER_APPROVAL_STATES
            assert abba_ev.incumbent_run_id is not None
            inc_raw_m = load_verified_receipt(
                abba_ev.incumbent_run_id, sha_by_id[abba_ev.incumbent_run_id], receipts_dir
            )
            assert isinstance(inc_raw_m, EvalithReceiptV1)
            recomp_abba = validate_abba_experiment(
                manifest,
                receipts_dir,
                sha_by_id,
                expected_contract=registry.contract,
                run_by_id=reg_by_id,
                approved_incumbent_receipt=inc_raw_m,
            )
            assert recomp_abba.verdict == "ACCEPTED"
            assert recomp_abba.approval_state in VERIFIED_WINNER_APPROVAL_STATES

    # Specific historical verdicts for archived Wave 26 / Wave 27 experiments
    assert (
        knowledge_pack.approval_state_for("5f0e247484")
        == CandidateApprovalState.SINGLE_RUN_ACCEPTED
    )
    w26_ev = ledger.abba_event_for("wave26-abba")
    w27_ev = ledger.abba_event_for("wave27-abba")
    assert w26_ev is not None and w26_ev.verdict == "REJECTED"
    assert w27_ev is not None and w27_ev.verdict == "REJECTED"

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


# ---------------------------------------------------------------------------
# Wave 29B Surgical Adversarial Remediation Tests (All GPT-6.3 Findings)
# ---------------------------------------------------------------------------


def _build_passing_abba_quartet_in_pack(
    pack: Path,
    *,
    prefix: str,
    group_id: str,
    exp_id: str,
    ref_inc_id: str,
    base_ts_hour: int = 3,
) -> tuple[dict[str, str], dict[str, EvalithReceiptV1], Path]:
    reg_path = pack / "experiments" / "runs_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    legs: dict[str, str] = {}
    recs: dict[str, EvalithReceiptV1] = {}
    for role, minute, ver_tag, tps_m, lat_m in (
        ("A1", 10, "a1", 1.00, 1.00),
        ("B1", 20, "b1", 1.09, 0.94),
        ("B2", 30, "b2", 1.09, 0.94),
        ("A2", 40, "a2", 1.00, 1.00),
    ):
        rid = f"{prefix}{role.lower()}0001"
        raw = _load_incumbent_raw_dict(pack)
        raw["created_at_utc"] = f"2026-12-15T{base_ts_hour:02d}:{minute:02d}:00+00:00"
        raw["fingerprint"]["version"] = f"{prefix}_abba_{ver_tag}_cfg"
        _scale_all_scenarios(raw, tps_mult=tps_m, lat_mult=lat_m)
        _, sha, rec_obj = _write_synthetic_receipt(pack, rid, raw)
        legs[role] = rid
        recs[role] = rec_obj
        reg["runs"].append(
            {
                "run_key": f"zstep_{prefix}_{role.lower()}",
                "run_id": rid,
                "wave": "wave30",
                "engine": "zstep",
                "precision_track": "lossless",
                "topology": "dp2_tp4_ep8",
                "receipt_relpath": f"receipts/{rid}.json",
                "receipt_sha256": sha,
                "abba_group_id": group_id,
                "abba_role": role,
                "config_summary": f"Wave 30 synthetic {role}",
                "auxiliary_metrics": {},
            }
        )
    reg["min_archived_runs"] = len(reg["runs"])
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")

    base_fp = compute_canonical_receipt_config_fingerprint(recs["A1"])
    cand_fp = compute_canonical_receipt_config_fingerprint(recs["B1"])
    prereg_utc = f"2026-12-15T{base_ts_hour:02d}:00:00+00:00"
    reg_sha = compute_abba_registration_sha256(
        experiment_id=exp_id,
        abba_group_id=group_id,
        protocol="ABBA",
        precision_track="lossless",
        execution_order=("A1", "B1", "B2", "A2"),
        baseline_config_fingerprint=base_fp,
        candidate_config_fingerprint=cand_fp,
        hardware_target="huawei-ascend-950pr-8x",
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        suite_id="dsv41_ascend_950pr_h2h",
        preregistered_at_utc=prereg_utc,
    )
    m_doc = {
        "schema_version": "evolith.abba_manifest.v1",
        "experiment_id": exp_id,
        "abba_group_id": group_id,
        "protocol": "ABBA",
        "precision_track": "lossless",
        "execution_order": ["A1", "B1", "B2", "A2"],
        "legs": legs,
        "baseline_config_fingerprint": base_fp,
        "candidate_config_fingerprint": cand_fp,
        "hardware_target": "huawei-ascend-950pr-8x",
        "model_id": "deepseek-ai/DeepSeek-V4.1-Flash",
        "suite_id": "dsv41_ascend_950pr_h2h",
        "preregistered_at_utc": prereg_utc,
        "registration_sha256": reg_sha,
        "reference_incumbent_run_id": ref_inc_id,
        "candidate_tradeoff_note": "",
    }
    m_path = pack / "experiments" / f"{exp_id.replace('-', '_')}.json"
    m_path.write_text(json.dumps(m_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return legs, recs, m_path


def test_wave29b_abba_cross_candidate_spoofing_with_half_completion_fails(tmp_path: Path) -> None:
    """P1-1: Attaching a 50%-completion REJECTED candidate to another passing AB/BA experiment MUST FAIL."""
    _, pack = _copy_950pr_repo(tmp_path, "w29b_p1_1")
    legs, _, _ = _build_passing_abba_quartet_in_pack(
        pack,
        prefix="w30pass",
        group_id="ascend_950pr_w30_pass",
        exp_id="wave30-pass-abba",
        ref_inc_id=ACTIVE_INCUMBENT_ID,
    )
    # Add a 50%-completion candidate (32/64 on C64, +5% TPS -> single-run REJECTED)
    bad_raw = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(bad_raw, tps_mult=1.05, lat_mult=0.98)
    for sc in bad_raw["scenarios"]:
        if sc["scenario_id"] == "c64_128_256":
            sc["num_requests"] = 64
            sc["completed_requests"] = 32
            sc["completion_rate"] = 0.5
    _, bad_sha, _ = _write_synthetic_receipt(pack, "badhalf001", bad_raw)
    _append_registry_run(pack, run_key="zstep_wave30_bad_half_cr", run_id="badhalf001", sha=bad_sha)
    _, errs = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs == [], errs

    # Tamper the `wave30-pass-abba` ledger event so `candidate_run_id` points to `badhalf001`!
    ledger_path = pack / "ledger" / "promotions.jsonl"
    orig_ledger = PromotionLedger.load(ledger_path)
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    new_events = []
    prev_sha = "0" * 64
    for ev in orig_ledger.events:
        if (
            ev.event_kind == "abba_experiment_adjudication"
            and ev.experiment_id == "wave30-pass-abba"
        ):
            spoofed = make_ledger_event(
                sequence=len(new_events),
                previous_event_sha256=prev_sha,
                event_kind="abba_experiment_adjudication",
                candidate_run_key="zstep_wave30_bad_half_cr",
                candidate_run_id="badhalf001",
                candidate_receipt_sha256=bad_sha,
                incumbent_run_key=ev.incumbent_run_key,
                incumbent_run_id=ev.incumbent_run_id,
                incumbent_receipt_sha256=ev.incumbent_receipt_sha256,
                policy_sha256=trusted_policy_sha256(),
                benchmark_contract_sha256=registry.contract.canonical_sha256(),
                verdict="ACCEPTED",
                approval_state=CandidateApprovalState.ABBA_VERIFIED,
                experiment_id="wave30-pass-abba",
                reason="Adversarial cross-candidate spoof attempt",
            )
            new_events.append(spoofed)
            prev_sha = spoofed.event_sha256
        else:
            re_ev = make_ledger_event(
                sequence=len(new_events),
                previous_event_sha256=prev_sha,
                event_kind=ev.event_kind,
                candidate_run_key=ev.candidate_run_key,
                candidate_run_id=ev.candidate_run_id,
                candidate_receipt_sha256=ev.candidate_receipt_sha256,
                incumbent_run_key=ev.incumbent_run_key,
                incumbent_run_id=ev.incumbent_run_id,
                incumbent_receipt_sha256=ev.incumbent_receipt_sha256,
                policy_sha256=ev.policy_sha256,
                benchmark_contract_sha256=ev.benchmark_contract_sha256,
                verdict=ev.verdict,
                approval_state=ev.approval_state,
                experiment_id=ev.experiment_id,
                migration_from_run_key=ev.migration_from_run_key,
                reason=ev.reason,
            )
            new_events.append(re_ev)
            prev_sha = re_ev.event_sha256

    tampered_ledger = PromotionLedger(new_events)
    ledger_path.write_text(tampered_ledger.to_jsonl(), encoding="utf-8")

    # Even in-memory global monotonicity lock refuses promotion for previously REJECTED `badhalf001`!
    assert tampered_ledger.can_promote("badhalf001") is False
    assert tampered_ledger.is_incumbent("badhalf001") is False
    assert tampered_ledger.is_verified_winner("badhalf001") is False

    # And `verify_promotion_ledger` catches BOTH [Evolith-KDG-14] leg B1 mismatch AND [Evolith-Ledger-02] monotonicity!
    _, verify_errs = verify_promotion_ledger(pack)
    assert any("[Evolith-KDG-14]" in e and legs["B1"] in e for e in verify_errs), verify_errs
    assert any("[Evolith-Ledger-02]" in e and "monotonicity" in e for e in verify_errs), verify_errs


def test_wave29b_post_hoc_four_receipt_splicing_and_stale_baseline_fails(tmp_path: Path) -> None:
    """P1-2: Post-hoc splicing of 4 unrelated receipts + stale `921ec3203d` baseline MUST FAIL."""
    _, pack = _copy_950pr_repo(tmp_path, "w29b_p1_2")
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    reg_by_id = {r.run_id: r for r in registry.runs}
    sha_by_id = {r.run_id: r.receipt_sha256 for r in registry.runs}
    stale_base = load_verified_receipt("921ec3203d", sha_by_id["921ec3203d"], pack / "receipts")
    assert isinstance(stale_base, EvalithReceiptV1)

    r_a1 = load_verified_receipt("105e05f11a", sha_by_id["105e05f11a"], pack / "receipts")
    r_b1 = load_verified_receipt("3c20a0d4af", sha_by_id["3c20a0d4af"], pack / "receipts")
    assert isinstance(r_a1, EvalithReceiptV1) and isinstance(r_b1, EvalithReceiptV1)
    base_fp = compute_canonical_receipt_config_fingerprint(r_a1)
    cand_fp = compute_canonical_receipt_config_fingerprint(r_b1)
    prereg_utc = "2026-12-14T00:00:00+00:00"
    reg_sha = compute_abba_registration_sha256(
        experiment_id="spliced-abba",
        abba_group_id="ascend_950pr_wave26_abba",
        protocol="ABBA",
        precision_track="lossless",
        execution_order=("A1", "B1", "B2", "A2"),
        baseline_config_fingerprint=base_fp,
        candidate_config_fingerprint=cand_fp,
        hardware_target=registry.contract.hardware,
        model_id=registry.contract.model,
        suite_id=registry.contract.suite_id,
        preregistered_at_utc=prereg_utc,
    )
    spliced_manifest = ABBAExperimentManifest(
        experiment_id="spliced-abba",
        abba_group_id="ascend_950pr_wave26_abba",
        precision_track="lossless",
        legs={
            "A1": "105e05f11a",  # non-AB/BA
            "B1": "3c20a0d4af",  # Wave 26 A1
            "B2": "5f0e247484",  # Wave 26 B1
            "A2": "8051a6cd9e",  # Wave 27 A1
        },
        baseline_config_fingerprint=base_fp,
        candidate_config_fingerprint=cand_fp,
        hardware_target=registry.contract.hardware,
        model_id=registry.contract.model,
        suite_id=registry.contract.suite_id,
        preregistered_at_utc=prereg_utc,
        registration_sha256=reg_sha,
        reference_incumbent_run_id="921ec3203d",
    )

    verdict = validate_abba_experiment(
        spliced_manifest,
        pack / "receipts",
        sha_by_id,
        expected_contract=registry.contract,
        run_by_id=reg_by_id,
        approved_incumbent_receipt=stale_base,
    )
    assert verdict.verdict == "REJECTED"
    assert verdict.approval_state == CandidateApprovalState.INVALID_EVIDENCE
    joined = " | ".join(verdict.reasons)
    assert "post-hoc leg splicing forbidden" in joined
    assert "role reassignment forbidden" in joined
    assert "config fingerprint mismatch" in joined.lower()

    # Passing `approved_incumbent_receipt=None` on lossless AB/BA MUST also return INVALID_EVIDENCE!
    verdict_no_inc = validate_abba_experiment(
        spliced_manifest,
        pack / "receipts",
        sha_by_id,
        expected_contract=registry.contract,
        run_by_id=reg_by_id,
        approved_incumbent_receipt=None,
    )
    assert verdict_no_inc.verdict == "REJECTED"
    assert verdict_no_inc.approval_state == CandidateApprovalState.INVALID_EVIDENCE
    assert any("approved_incumbent_receipt" in r for r in verdict_no_inc.reasons)


def test_wave29b_six_raw_receipt_adversarial_mutations_rejected(tmp_path: Path) -> None:
    """P1-3: All 6 GPT-6.3 raw receipt exploits MUST be REJECTED by adjudicator AND fail contract."""
    _, pack = _copy_950pr_repo(tmp_path, "w29b_p1_3")
    registry = RunsRegistry.model_validate_json(
        (pack / "experiments" / "runs_registry.json").read_text(encoding="utf-8")
    )
    inc_rec = EvalithReceiptV1.model_validate(_load_incumbent_raw_dict(pack))

    def _base_winning_cand() -> dict[str, Any]:
        d = _load_incumbent_raw_dict(pack)
        _scale_all_scenarios(d, tps_mult=1.10, lat_mult=0.95)
        return d

    # 1. C64 completed 63/64 (98.4375%) while lying completion_rate = 1.0
    d1 = _base_winning_cand()
    for sc in d1["scenarios"]:
        if sc["scenario_id"] == "c64_128_256":
            sc["num_requests"] = 64
            sc["completed_requests"] = 63
            sc["completion_rate"] = 1.0
    r1 = EvalithReceiptV1.model_validate(d1)
    assert adjudicate_evalith_receipt(r1, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r1, expected_contract=registry.contract)

    # 2. Delete all correctness gate cases (cases=[]), keeping gates.passed=True
    d2 = _base_winning_cand()
    d2["gates"]["cases"] = []
    d2["gates"]["failed_case_ids"] = []
    d2["gates"]["passed"] = True
    r2 = EvalithReceiptV1.model_validate(d2)
    assert adjudicate_evalith_receipt(r2, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r2, expected_contract=registry.contract)

    # 3. Drop C64 TPS to 500 and rename scenario_id suffix (`c64_128_256` -> `c64_128_256_x`)
    d3 = _base_winning_cand()
    for sc in d3["scenarios"]:
        if sc["scenario_id"] == "c64_128_256":
            sc["scenario_id"] = "c64_128_256_x"
            sc["output_tps"] = 500.0
    r3 = EvalithReceiptV1.model_validate(d3)
    assert adjudicate_evalith_receipt(r3, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r3, expected_contract=registry.contract)

    # 4. Duplicate a high-gain scenario in receipt.scenarios
    d4 = _base_winning_cand()
    d4["scenarios"].append(dict(d4["scenarios"][0]))
    r4 = EvalithReceiptV1.model_validate(d4)
    assert adjudicate_evalith_receipt(r4, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r4, expected_contract=registry.contract)

    # 5. Change TP from 8 to 4 (fingerprint.tp_size = 4)
    d5 = _base_winning_cand()
    d5["fingerprint"]["tp_size"] = 4
    r5 = EvalithReceiptV1.model_validate(d5)
    assert adjudicate_evalith_receipt(r5, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r5, expected_contract=registry.contract)

    # 6. Set TTFT to a negative number
    d6 = _base_winning_cand()
    d6["scenarios"][0]["ttft_mean_ms"] = -12.5
    r6 = EvalithReceiptV1.model_validate(d6)
    assert adjudicate_evalith_receipt(r6, incumbent=inc_rec).status == EvalithVerdictStatus.REJECTED
    assert validate_benchmark_contract(r6, expected_contract=registry.contract)


def test_wave29b_incremental_append_only_ledger_sync_preserves_48_lines_byte_for_byte(
    tmp_path: Path,
) -> None:
    """P1-4: Appending a Wave 30 failed trial AND a passing AB/BA quartet preserves lines 0..47 byte-for-byte."""
    repo, pack = _copy_950pr_repo(tmp_path, "w29b_p1_4", with_git=True)
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True)
    baseline_bundle = tmp_path / "w29b_p1_4_baseline.json"
    export_trusted_baseline_bundle(
        repo, baseline_ref="origin/main", output_path=baseline_bundle, require_trusted_baseline=True
    )
    ledger_path = pack / "ledger" / "promotions.jsonl"
    orig_lines = ledger_path.read_text(encoding="utf-8").splitlines()
    n_orig = len(orig_lines)
    assert n_orig >= 48

    # Part A: append a Wave 30 failed trial
    fail_dict = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(fail_dict, tps_mult=0.85, lat_mult=1.20)
    _, fail_sha, _ = _write_synthetic_receipt(pack, "w30fail001", fail_dict)
    _append_registry_run(
        pack, run_key="zstep_wave30_failed_trial", run_id="w30fail001", sha=fail_sha
    )
    _, errs1 = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs1 == [], errs1
    lines_after_fail = ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_after_fail) == n_orig + 1
    assert lines_after_fail[:n_orig] == orig_lines
    assert (
        verify_repository_knowledge_packs(
            repo, baseline_path=baseline_bundle, require_trusted_baseline=True
        )
        == []
    )

    # Part B: append a passing 4-leg Wave 30 AB/BA experiment
    _build_passing_abba_quartet_in_pack(
        pack,
        prefix="w30win",
        group_id="ascend_950pr_w30_win",
        exp_id="wave30-win-abba",
        ref_inc_id=ACTIVE_INCUMBENT_ID,
        base_ts_hour=5,
    )
    priors2, errs2 = rebuild_benchmark_priors(pack, check=False, rebuild_ledger=True)
    assert errs2 == [] and priors2 is not None
    lines_after_abba = ledger_path.read_text(encoding="utf-8").splitlines()
    assert (
        len(lines_after_abba) == n_orig + 6
    )  # +1 failed + 4 legs + 1 abba_experiment_adjudication
    assert lines_after_abba[:n_orig] == orig_lines
    assert priors2.is_verified_winner("w30winb10001") is True
    assert priors2.is_incumbent("w30winb10001") is True
    assert (
        verify_repository_knowledge_packs(
            repo, baseline_path=baseline_bundle, require_trusted_baseline=True
        )
        == []
    )


def test_wave29b_concurrent_promotion_retest_required_persisted_round_trip(tmp_path: Path) -> None:
    """P1-5: Persisting `RETEST_REQUIRED` via `append_candidate_adjudication_to_pack` verifies with 0 violations."""
    repo, pack = _copy_950pr_repo(tmp_path, "w29b_p1_5")

    # 1. Promote candidate B against active incumbent A (`5f0e247484`)
    cand_b = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_b, tps_mult=1.10, lat_mult=0.94)
    _, sha_b, _ = _write_synthetic_receipt(pack, "w30conc_b1", cand_b)
    _append_registry_run(pack, run_key="zstep_wave30_conc_b", run_id="w30conc_b1", sha=sha_b)
    _, ev_b = append_candidate_adjudication_to_pack(
        pack,
        candidate_run_key="zstep_wave30_conc_b",
        candidate_run_id="w30conc_b1",
        candidate_receipt_sha256=sha_b,
        evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
    )
    assert ev_b.verdict == "ACCEPTED"
    assert ev_b.approval_state == CandidateApprovalState.SINGLE_RUN_ACCEPTED

    # 2. Submit concurrent candidate C evaluated against stale A -> persisted RETEST_REQUIRED!
    cand_c = _load_incumbent_raw_dict(pack)
    _scale_all_scenarios(cand_c, tps_mult=1.12, lat_mult=0.92)
    _, sha_c, _ = _write_synthetic_receipt(pack, "w30conc_c1", cand_c)
    _append_registry_run(pack, run_key="zstep_wave30_conc_c", run_id="w30conc_c1", sha=sha_c)
    _, ev_c = append_candidate_adjudication_to_pack(
        pack,
        candidate_run_key="zstep_wave30_conc_c",
        candidate_run_id="w30conc_c1",
        candidate_receipt_sha256=sha_c,
        evaluated_against_incumbent_run_id=ACTIVE_INCUMBENT_ID,
    )
    assert ev_c.verdict == "RETEST_REQUIRED"
    assert ev_c.approval_state == CandidateApprovalState.RETEST_REQUIRED
    assert ev_c.incumbent_run_id == ACTIVE_INCUMBENT_ID

    priors, rebuild_errs = rebuild_benchmark_priors(pack, check=False)
    assert rebuild_errs == [] and priors is not None
    assert priors.is_incumbent("w30conc_b1") is True
    assert priors.is_incumbent("w30conc_c1") is False
    assert priors.approval_state_for("w30conc_c1") == CandidateApprovalState.RETEST_REQUIRED
    assert verify_repository_knowledge_packs(repo) == []


def test_wave29b_shallow_git_clone_no_head_fallback_and_no_workspace_shadowing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-6: Shallow clone without `origin/main` MUST FAIL under `require_trusted_baseline=True` & ignore workspace bundle."""
    monkeypatch.delenv("EVOLITH_TRUSTED_BASELINE_PATH", raising=False)
    monkeypatch.delenv("EVOLITH_REQUIRE_TRUSTED_BASELINE", raising=False)
    monkeypatch.delenv("EVOLITH_BASELINE_GIT_REF", raising=False)

    # Repo has `.git` with HEAD commit, NO `origin/main`
    shallow_repo, pack = _copy_950pr_repo(tmp_path, "w29b_shallow", with_git=True)
    errs = verify_repository_knowledge_packs(shallow_repo, require_trusted_baseline=True)
    assert any("[Evolith-KDG-12-BASELINE]" in e and "HEAD" in e for e in errs), errs

    # Dropping a fake `.evolith_trusted_baseline.json` into the `.git` workspace CANNOT shadow `.git`!
    fake_bundle = shallow_repo / ".evolith_trusted_baseline.json"
    export_trusted_baseline_bundle(shallow_repo, baseline_ref="HEAD", output_path=fake_bundle)
    errs_with_shadow = verify_repository_knowledge_packs(
        shallow_repo, require_trusted_baseline=True
    )
    assert any("[Evolith-KDG-12-BASELINE]" in e for e in errs_with_shadow), errs_with_shadow


def test_wave29b_runtime_proposer_rejects_tampered_deployment_approved_priors(
    tmp_path: Path,
) -> None:
    """Section 1.6.1: Runtime priors loader & renderer MUST reject tampered `DEPLOYMENT_APPROVED` priors."""
    repo, pack = _copy_950pr_repo(tmp_path, "w29b_runtime_tamper")
    priors_path = pack / "benchmark_priors.json"
    doc = json.loads(priors_path.read_text(encoding="utf-8"))
    for row in doc["runs"]:
        if row["run_id"] == ACTIVE_INCUMBENT_ID:
            row["approval_state"] = "DEPLOYMENT_APPROVED"
            row["is_verified_abba_winner"] = True
            row["is_deployment_approved"] = True
    run_objs = [BenchmarkPriorRun.model_validate(r) for r in doc["runs"]]
    doc["history_seal_sha256"] = compute_priors_history_seal(
        gpu_arch=doc["gpu_arch"],
        evalith_suite=doc["evalith_suite"],
        ledger_head_sha256=doc["generated_from_ledger_head_sha256"],
        runs=run_objs,
    )
    priors_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Evolith-KDG-15"):
        load_knowledge_pack_benchmark_priors(repo, hardware_arch="ascend_950pr")
    with pytest.raises(ValueError, match="Evolith-KDG-15"):
        render_benchmark_priors_section(repo, hardware_arch="ascend_950pr")


def test_wave29b_standalone_nvidia_sm120_priors_without_evidence_fails(tmp_path: Path) -> None:
    """Section 1.6.2: Adding standalone `nvidia_sm120/benchmark_priors.json` without receipts/registry/ledger MUST FAIL."""
    repo, pack = _copy_950pr_repo(tmp_path, "w29b_sm120_fake")
    sm120_dir = repo / "knowledge_packs" / "nvidia_sm120"
    sm120_dir.mkdir(parents=True)
    doc = json.loads((pack / "benchmark_priors.json").read_text(encoding="utf-8"))
    doc["gpu_arch"] = "sm120"
    run_objs = [BenchmarkPriorRun.model_validate(r) for r in doc["runs"]]
    doc["history_seal_sha256"] = compute_priors_history_seal(
        gpu_arch="sm120",
        evalith_suite=doc["evalith_suite"],
        ledger_head_sha256=doc["generated_from_ledger_head_sha256"],
        runs=run_objs,
    )
    (sm120_dir / "benchmark_priors.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )

    errs = verify_repository_knowledge_packs(repo)
    assert any("nvidia_sm120" in e and "runs_registry.json" in e for e in errs), errs
    assert any("nvidia_sm120" in e and "promotions.jsonl" in e for e in errs), errs
    with pytest.raises(ValueError, match="Evolith-KDG-15"):
        load_knowledge_pack_benchmark_priors(repo, hardware_arch="sm120")


def test_wave29b_runs_registry_top_level_model_mismatch_fails(tmp_path: Path) -> None:
    """Section 1.6.4: Top-level `runs_registry.json` model/model_family mismatch MUST FAIL immediately."""
    _, pack = _copy_950pr_repo(tmp_path, "w29b_model_mismatch")
    reg_path = pack / "experiments" / "runs_registry.json"
    base_reg = json.loads(reg_path.read_text(encoding="utf-8"))

    bad_model = json.loads(json.dumps(base_reg))
    bad_model["model"] = "Qwen/Qwen4-35B"
    with pytest.raises(ValueError, match="Evolith-KDG-13"):
        RunsRegistry.model_validate(bad_model)

    bad_family = json.loads(json.dumps(base_reg))
    bad_family["model_family"] = "qwen"
    with pytest.raises(ValueError, match="Evolith-KDG-13"):
        RunsRegistry.model_validate(bad_family)


def test_wave29b_memory_ring_renders_incumbent_and_vllm_ascend_without_truncating_directives(
    tmp_path: Path,
) -> None:
    """Section 1.6.5: `memory_ring.py` renders BOTH Wave 26B1 and `vllm_ascend` at 16000 & 14000 budgets."""
    from evolith.xengine.memory_ring import (
        build_xengine_invalidation_fingerprint,
        infer_runtime_tags_from_task,
        load_memory_ring_with_ids,
    )

    active_fp = build_xengine_invalidation_fingerprint(
        None,
        gpu_arch="ascend_950pr",
        interconnect="hccs_8npu",
        topology_key="dp2_tp4_ep8",
        runtime_tags=infer_runtime_tags_from_task(
            "vllm-ascend:v0.30.0-a5-at625x2", gpu_arch="ascend_950pr"
        ),
    )
    for budget in (16000, 14000, 8000):
        ring_text, injected_ids = load_memory_ring_with_ids(
            REPO_ROOT,
            hardware_arch="ascend_950pr",
            active_fingerprint=active_fp,
            model_family="deepseek_v41",
            knowledge_dir=tmp_path / f"empty_kd_{budget}",
            max_chars=budget,
        )
        assert len(ring_text) <= budget
        assert "...[truncated]" not in ring_text
        assert "Agent 仅在受保护账本外围演化调度启发式与数据面算子。" in ring_text
        if budget >= 14000:
            assert "run_id=5f0e247484" in ring_text
            assert "run_id=d83c366207" in ring_text
        if budget >= 16000:
            assert len(injected_ids) >= 15


def test_wave30_multi_pack_model_filtering_and_two_pass_priors_render(
    tmp_path: Path,
) -> None:
    """Multi-model `ascend_950pr` + `ascend_950pr_dsv41_1214` packs render both incumbents & external refs without starvation."""
    import shutil

    from evolith.core.knowledge_packs import rebuild_benchmark_priors

    repo, pack0 = _copy_950pr_repo(tmp_path, "w30_multipack")
    pack1 = repo / "knowledge_packs" / "ascend_950pr_dsv41_1214"
    pack1.mkdir(parents=True, exist_ok=True)
    (pack1 / "receipts").mkdir(exist_ok=True)
    (pack1 / "experiments").mkdir(exist_ok=True)

    # Build a minimal verified 2-run (`vllm` + `zstep` incumbent) 1214 sibling pack
    inc_raw = json.loads(
        (pack0 / "receipts" / f"{ACTIVE_INCUMBENT_ID}.json").read_text(encoding="utf-8")
    )
    inc_raw["run_id"] = "1214zstep1"
    inc_raw["fingerprint"]["model"] = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    vllm_raw = json.loads((pack0 / "receipts" / "d83c366207.json").read_text(encoding="utf-8"))
    vllm_raw["run_id"] = "1214vllm01"
    vllm_raw["fingerprint"]["model"] = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

    _, z_sha, _ = _write_synthetic_receipt(pack1, "1214zstep1", inc_raw)
    _, v_sha, _ = _write_synthetic_receipt(pack1, "1214vllm01", vllm_raw)

    reg0 = json.loads((pack0 / "experiments" / "runs_registry.json").read_text(encoding="utf-8"))
    reg1 = {
        "schema_version": reg0["schema_version"],
        "gpu_arch": "ascend_950pr",
        "soc": reg0["soc"],
        "cann_version": reg0["cann_version"],
        "aic_cores": reg0["aic_cores"],
        "aiv_cores": reg0["aiv_cores"],
        "hbm_gib_per_die": reg0["hbm_gib_per_die"],
        "interconnect": reg0["interconnect"],
        "topology_key": reg0["topology_key"],
        "model_family": "deepseek_v41",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "evalith_suite": reg0["evalith_suite"],
        "min_archived_runs": 2,
        "contract": {**reg0["contract"], "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"},
        "runs": [
            {
                "run_key": "zstep_wave30_1214_b1",
                "run_id": "1214zstep1",
                "wave": "wave30",
                "engine": "zstep",
                "precision_track": "lossless",
                "topology": reg0["topology_key"],
                "receipt_relpath": "receipts/1214zstep1.json",
                "receipt_sha256": z_sha,
                "config_summary": "Wave 30 1214 candidate on 8x950PR",
                "auxiliary_metrics": {},
            },
            {
                "run_key": "vllm_ascend_1214_ref",
                "run_id": "1214vllm01",
                "wave": "external",
                "engine": "vllm_ascend",
                "precision_track": "external_reference",
                "topology": reg0["topology_key"],
                "receipt_relpath": "receipts/1214vllm01.json",
                "receipt_sha256": v_sha,
                "is_external_reference": True,
                "config_summary": "vllm-ascend external baseline on 1214",
                "auxiliary_metrics": {},
            },
        ],
    }
    (pack1 / "experiments" / "runs_registry.json").write_text(
        json.dumps(reg1, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(pack0 / "guards.json", pack1 / "guards.json")
    priors1, errs1 = rebuild_benchmark_priors(pack1, check=False, rebuild_ledger=True)
    assert errs1 == [] and priors1 is not None

    all_priors = load_knowledge_pack_benchmark_priors(repo, hardware_arch="ascend_950pr")
    assert len(all_priors) == 2
    only_1214 = load_knowledge_pack_benchmark_priors(
        repo, hardware_arch="ascend_950pr", model="DeepSeek-V4.1-Flash-1214"
    )
    assert len(only_1214) == 1 and only_1214[0].model == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    only_base = load_knowledge_pack_benchmark_priors(
        repo, hardware_arch="ascend_950pr", model="deepseek-ai/DeepSeek-V4.1-Flash"
    )
    assert len(only_base) == 1 and only_base[0].model == "deepseek-ai/DeepSeek-V4.1-Flash"

    sec_single_950 = render_benchmark_priors_section(
        repo,
        hardware_arch="ascend_950pr",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        max_chars=950,
    )
    assert len(sec_single_950) <= 950
    assert "run_id=5f0e247484" in sec_single_950 and "run_id=d83c366207" in sec_single_950

    sec_1200 = render_benchmark_priors_section(repo, hardware_arch="ascend_950pr", max_chars=1200)
    assert len(sec_1200) <= 1200
    for must_have in (
        "run_id=5f0e247484",
        "run_id=d83c366207",
        "run_id=1214zstep1",
        "run_id=1214vllm01",
    ):
        assert must_have in sec_1200, sec_1200

"""Integration tests for Evolith consuming Evalith Receipt v1 (`evalith.receipt.v1`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.evalith_receipt import (
    ApprovedIncumbent,
    CandidateArtifactIdentity,
    EvalithColdJitFinding,
    EvalithEnduranceCertificationV1,
    EvalithEndurancePairedEvidence,
    EvalithEnduranceSeriesVerdict,
    EvalithEnduranceVerdictPayload,
    EvalithEngineFingerprint,
    EvalithGateCaseResult,
    EvalithGateSuiteResult,
    EvalithLogprobDriftResult,
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithScenarioMetrics,
    EvalithVerdictStatus,
    TrustedAdmissionPolicy,
    adjudicate_endurance_certification,
    adjudicate_evalith_receipt,
    load_endurance_certification_receipt,
    load_evalith_receipt,
    verify_endurance_certification_evidence,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.evalith_bridge import (
    ingest_endurance_certification_into_archive,
    ingest_evalith_receipt_into_archive,
)
from evolith.xengine.task import CandidateStatus

_SAMPLE_XENGINE_PATCH = b"""diff --git a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
--- a/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
+++ b/worker/xengine_worker/kernels_sail/qwen4_exp_ops.py
@@ -1,2 +1,2 @@
-BLOCK_V = 64
+BLOCK_V = 32
"""


def _receipt(
    *,
    run_id: str,
    version: str,
    tps: float,
    ttft: float,
    tpot: float,
    gate_passed: bool = True,
    cold_jit: bool = False,
    notes: str = "",
) -> EvalithReceiptV1:
    return EvalithReceiptV1(
        run_id=run_id,
        created_at_utc="2026-12-10T09:00:00+00:00",
        suite_id="qwen4_plan1_plan2",
        fingerprint=EvalithEngineFingerprint(
            engine="xengine",
            version=version,
            model="Qwen/Qwen4-35B-A3B",
            hardware="ppu-zw810e",
            tp_size=2,
        ),
        gates=EvalithGateSuiteResult(
            passed=gate_passed,
            cases=[
                EvalithGateCaseResult(
                    case_id="needle_4k_repeated_cold",
                    kind="needle_repeated_cold",
                    passed=gate_passed,
                    prompt_tokens=4822,
                    cached_tokens=0,
                    reason="" if gate_passed else "missing '739184'",
                )
            ],
            failed_case_ids=[] if gate_passed else ["needle_4k_repeated_cold"],
        ),
        scenarios=[
            EvalithScenarioMetrics(
                scenario_id="p1_32k_0pct_c16",
                title="Plan1 32K / 0% / C16",
                num_requests=16,
                completed_requests=16,
                avg_input_tokens=32648.0,
                avg_cached_tokens=0.0,
                total_output_tokens=16384,
                ttft_mean_ms=ttft,
                ttft_p50_ms=ttft,
                ttft_p90_ms=ttft,
                ttft_p99_ms=ttft,
                tpot_mean_ms=tpot,
                tpot_p90_ms=tpot,
                tpot_p99_ms=tpot,
                itl_p99_ms=tpot,
                output_tps=tps,
                wall_s=40.0,
                completion_rate=1.0,
            )
        ],
        cold_jit_findings=(
            [
                EvalithColdJitFinding(
                    scenario_id="p1_8k_0pct_c31",
                    cold_ttft_ms=8941.8,
                    warm_ttft_ms=5126.5,
                    ratio=1.74,
                    message="Cold pass TTFT was 1.74x slower than warm pass.",
                )
            ]
            if cold_jit
            else []
        ),
        notes=notes,
    )


def test_evalith_receipt_load_enforces_privacy(tmp_path: Path) -> None:
    ip = ".".join(["10", "255", "0", "42"])
    dirty = _receipt(run_id="priv1", version="dev", tps=300.0, ttft=1000.0, tpot=10.0, notes=f"host {ip}")
    p = tmp_path / "dirty.json"
    p.write_text(dirty.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="Evolith-Evalith-Priv-01"):
        load_evalith_receipt(p, enforce_privacy=True)

    clean = _receipt(run_id="clean1", version="v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39)
    p2 = tmp_path / "clean.json"
    p2.write_text(clean.model_dump_json(), encoding="utf-8")
    loaded = load_evalith_receipt(p2, enforce_privacy=True)
    assert loaded.schema_version == "evalith.receipt.v1"
    assert loaded.run_id == "clean1"


def test_ingest_accepted_updates_archive_incumbent_and_xengine_patch(tmp_path: Path) -> None:
    inc = _receipt(run_id="inc1", version="v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91)
    cand = _receipt(
        run_id="cand1",
        version="v1.6.5",
        tps=373.1,
        ttft=16970.8,
        tpot=25.39,
        cold_jit=True,
    )
    comp = _receipt(run_id="comp1", version="vllm-0.34", tps=316.3, ttft=20892.0, tpot=27.06)

    db_path = tmp_path / "archive.sqlite"
    ev_root = tmp_path / "evidence"
    with XEngineArchive(db_path) as archive:
        res = ingest_evalith_receipt_into_archive(
            archive,
            cand,
            evidence_root=ev_root,
            incumbent=inc,
            competitor=comp,
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            hypothesis="Block-16 IEEE WY + arbitrary misaligned APC saver",
            auto_sync_engines=False,
        )
        assert res.verdict.status == EvalithVerdictStatus.ACCEPTED
        assert res.archive_status == CandidateStatus.ACCEPTED.value
        assert res.verdict.geomean_gain > 0.8
        assert len(res.verdict.cold_jit_warnings) == 1
        assert Path(res.xengine_patch_path).is_file()
        assert "xengine_worker" in Path(res.xengine_patch_path).read_text(encoding="utf-8")

        row = archive.get_candidate(res.candidate_id)
        assert row["status"] == CandidateStatus.ACCEPTED.value
        assert row["origin"] == "evalith"
        current_inc = archive.current_incumbent()
        assert current_inc is not None and current_inc["candidate_id"] == res.candidate_id
        other = cand.model_copy(update={
            "run_id": "foreign",
            "fingerprint": cand.fingerprint.model_copy(update={"engine": "zstep"}),
        })
        refused = ingest_evalith_receipt_into_archive(
            archive, other, evidence_root=ev_root, incumbent=inc, competitor=comp,
            patch_bytes=_SAMPLE_XENGINE_PATCH, auto_sync_engines=False,
        )
        assert refused.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert not refused.xengine_patch_path
        assert archive.current_incumbent() == current_inc


def test_ingest_rejected_on_gate_failure_preserves_append_only_lineage(tmp_path: Path) -> None:
    inc = _receipt(run_id="inc1", version="v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91)
    # Even +150% faster TPS must be REJECTED if repeated-key needle gate fails.
    bad_gate = _receipt(
        run_id="neumann-bad",
        version="bad",
        tps=510.0,
        ttft=9000.0,
        tpot=15.0,
        gate_passed=False,
    )
    regressed = _receipt(
        run_id="reg-bad",
        version="reg",
        tps=180.0,
        ttft=42000.0,
        tpot=44.0,
        gate_passed=True,
    )

    db_path = tmp_path / "archive.sqlite"
    ev_root = tmp_path / "evidence"
    with XEngineArchive(db_path) as archive:
        res_gate = ingest_evalith_receipt_into_archive(
            archive,
            bad_gate,
            evidence_root=ev_root,
            incumbent=inc,
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert res_gate.verdict.status == EvalithVerdictStatus.REJECTED
        assert res_gate.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert res_gate.xengine_patch_path == ""
        assert "needle_4k_repeated_cold" in res_gate.verdict.failure_summary()

        res_reg = ingest_evalith_receipt_into_archive(
            archive,
            regressed,
            evidence_root=ev_root,
            incumbent=inc,
            policy=EvalithRegressionPolicy(max_tps_regression_pct=3.0),
            auto_sync_engines=False,
        )
        assert res_reg.verdict.status == EvalithVerdictStatus.REJECTED
        assert archive.current_incumbent() is None
        mem = archive.compressed_lineage_memory()
        assert "needle_4k_repeated_cold" in mem


def test_logprob_drift_failure_forces_rejected_even_when_gates_and_tps_pass(tmp_path: Path) -> None:
    inc = _receipt(run_id="inc_lp", version="v1.6.5", tps=300.0, ttft=15000.0, tpot=20.0)
    drifted = _receipt(run_id="fp8_drift", version="fp8-bad", tps=480.0, ttft=10000.0, tpot=13.0).model_copy(
        update={
            "logprob_drift": EvalithLogprobDriftResult(
                passed=False,
                num_prompts=4,
                num_tokens_compared=128,
                exact_top1_match_rate=0.72,
                mean_js_divergence=0.065,
                max_token_kl=0.58,
                mean_abs_logprob_diff=0.41,
                reason="mean_js_divergence=0.06500 > 0.02000",
            )
        }
    )
    verdict = adjudicate_evalith_receipt(drifted, incumbent=inc)
    assert verdict.status == EvalithVerdictStatus.REJECTED
    assert "logprob drift failed" in verdict.failure_summary()

    with XEngineArchive(tmp_path / "lp_archive.sqlite") as archive:
        ing = ingest_evalith_receipt_into_archive(
            archive,
            drifted,
            evidence_root=tmp_path / "ev",
            incumbent=inc,
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert ing.verdict.status == EvalithVerdictStatus.REJECTED
        assert ing.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert ing.xengine_patch_path == ""
        assert "mean_js_divergence" in archive.compressed_lineage_memory()


def test_evalith_ingest_cli_end_to_end(tmp_path: Path) -> None:
    inc = _receipt(run_id="inc_cli", version="v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91)
    cand = _receipt(run_id="cand_cli", version="v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39)
    inc_p = tmp_path / "inc.json"
    cand_p = tmp_path / "cand.json"
    patch_p = tmp_path / "cand.patch"
    inc_p.write_text(inc.model_dump_json(), encoding="utf-8")
    cand_p.write_text(cand.model_dump_json(), encoding="utf-8")
    patch_p.write_bytes(_SAMPLE_XENGINE_PATCH)

    v = adjudicate_evalith_receipt(cand, incumbent=inc)
    assert v.status == EvalithVerdictStatus.ACCEPTED

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "evalith-ingest",
            str(cand_p),
            "--incumbent",
            str(inc_p),
            "--patch",
            str(patch_p),
            "--archive-db",
            str(tmp_path / "db.sqlite"),
            "--evidence-root",
            str(tmp_path / "ev"),
            "--no-auto-sync-engines",
        ],
    )
    assert res.exit_code == 0, res.output
    assert '"ACCEPTED"' in res.output


def test_measurement_without_incumbent_and_diagnostic_receipts_cannot_certify() -> None:
    """P0-1: single measurement without incumbent & diagnostic receipts MUST NOT be ACCEPTED."""
    meas = _receipt(
        run_id="meas_only", version="v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39
    ).model_copy(update={"receipt_kind": "measurement", "certification_eligible": True})
    v_meas = adjudicate_evalith_receipt(meas)
    assert v_meas.status == EvalithVerdictStatus.INCONCLUSIVE
    assert any("measurement receipts cannot certify" in r for r in v_meas.reasons)

    diag = _receipt(
        run_id="diag_only", version="v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39
    ).model_copy(
        update={
            "receipt_kind": "diagnostic",
            "certification_eligible": False,
            "certification_block_reasons": ["diagnostic_only_run_cannot_certify"],
        }
    )
    inc = _receipt(run_id="inc_ok", version="v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91)
    v_diag = adjudicate_evalith_receipt(diag, incumbent=inc)
    assert v_diag.status == EvalithVerdictStatus.INCONCLUSIVE

    diag_inc = inc.model_copy(update={"receipt_kind": "diagnostic", "certification_eligible": False})
    v_diag_inc = adjudicate_evalith_receipt(meas, incumbent=diag_inc)
    assert v_diag_inc.status == EvalithVerdictStatus.INCONCLUSIVE


def test_single_measurement_pair_cannot_promote_and_certification_receipt_works(
    tmp_path: Path,
) -> None:
    """P0-1: Two measurement receipts cannot promote directly; endurance certification receipt does."""
    import hashlib
    import json

    meas_inc = _receipt(
        run_id="m_inc", version="v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91
    ).model_copy(update={"receipt_kind": "measurement", "certification_eligible": True})
    meas_cand = _receipt(
        run_id="m_cand", version="v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39
    ).model_copy(update={"receipt_kind": "measurement", "certification_eligible": True})

    # Measurement + Measurement incumbent MUST NOT promote directly!
    v_pair = adjudicate_evalith_receipt(meas_cand, incumbent=meas_inc)
    assert v_pair.status == EvalithVerdictStatus.INCONCLUSIVE

    with XEngineArchive(tmp_path / "meas_archive.sqlite") as archive:
        ing = ingest_evalith_receipt_into_archive(
            archive,
            meas_cand,
            evidence_root=tmp_path / "ev",
            incumbent=meas_inc,
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert ing.verdict.status == EvalithVerdictStatus.INCONCLUSIVE
        assert ing.archive_status != CandidateStatus.ACCEPTED.value

    # Build a valid evalith.endurance_certification.v1 JSON and verify full Evolith consumer chain.
    policy = {
        "min_ab_ba_pairs": 2,
        "require_ab_ba_order": True,
        "verify_execution_order": True,
        "require_serial_global_schedule": True,
    }
    policy_sha = hashlib.sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    sample_patch_sha = hashlib.sha256(_SAMPLE_XENGINE_PATCH).hexdigest()
    cand_fp = meas_cand.fingerprint.model_copy(
        update={
            "extra_flags": {
                **meas_cand.fingerprint.extra_flags,
                "patch_sha256": sample_patch_sha,
                "upstream_commit": "a6819fa",
                "candidate_commit": "c0ffee1",
            }
        }
    )
    cert_obj = EvalithEnduranceCertificationV1(
        status=EvalithVerdictStatus.ACCEPTED,
        certification_eligible=True,
        policy_sha256=policy_sha,
        candidate_fingerprint=cand_fp,
        incumbent_fingerprint=meas_inc.fingerprint,
        ab_ba_evidence=[
            EvalithEndurancePairedEvidence(
                order="AB",
                candidate_run_id="c1",
                candidate_content_sha256="a" * 32,
                candidate_started_epoch_s=20.0,
                candidate_finished_epoch_s=30.0,
                incumbent_run_id="i1",
                incumbent_content_sha256="b" * 32,
                incumbent_started_epoch_s=10.0,
                incumbent_finished_epoch_s=19.0,
            ),
            EvalithEndurancePairedEvidence(
                order="BA",
                candidate_run_id="c2",
                candidate_content_sha256="c" * 32,
                candidate_started_epoch_s=40.0,
                candidate_finished_epoch_s=50.0,
                incumbent_run_id="i2",
                incumbent_content_sha256="d" * 32,
                incumbent_started_epoch_s=51.0,
                incumbent_finished_epoch_s=60.0,
            ),
        ],
        verdict=EvalithEnduranceVerdictPayload(
            status=EvalithVerdictStatus.ACCEPTED,
            policy=policy,
            series_verdicts={
                "tool_use": EvalithEnduranceSeriesVerdict(
                    series="tool_use",
                    status=EvalithVerdictStatus.ACCEPTED,
                    pair_count=2,
                    orders_observed=["AB", "BA"],
                    cold_ttft={"candidate_p50": 300.0, "incumbent_p50": 310.0},
                    warm_ttft={"candidate_p50": 55.0, "incumbent_p50": 80.0},
                    tpot_p95_delta_pct=-4.2,
                    task_completion_p95_delta_pct=-6.1,
                    goodput_delta_pct=12.5,
                    phase_deltas=[{"phase": "phase4_delayed_resume", "regressed": False}],
                )
            },
        ),
    )
    payload_dict = cert_obj.model_dump(mode="json")
    payload_dict.pop("certification_sha256", None)
    payload_dict.pop("created_at_utc", None)
    cert_sha = hashlib.sha256(
        json.dumps(payload_dict, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    cert_obj = cert_obj.model_copy(update={"certification_sha256": cert_sha})

    cert_path = tmp_path / "endurance_cert.json"
    cert_path.write_text(cert_obj.model_dump_json(indent=2) + "\n", encoding="utf-8")
    loaded = load_endurance_certification_receipt(cert_path, enforce_privacy=True)
    ok, errs = verify_endurance_certification_evidence(loaded)
    assert ok is True and errs == []

    trusted_pol = TrustedAdmissionPolicy(approved_policy_sha256=policy_sha)
    v_ok = adjudicate_endurance_certification(
        loaded,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
        admission_policy=trusted_pol,
    )
    assert v_ok.status == EvalithVerdictStatus.ACCEPTED

    modified = loaded.model_copy(deep=True)
    assert modified.candidate_fingerprint is not None
    modified.candidate_fingerprint.extra_flags["patch_sha256"] = "f" * 64
    changed = adjudicate_endurance_certification(
        modified,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
        admission_policy=trusted_pol,
    )
    assert changed.status == EvalithVerdictStatus.INCONCLUSIVE
    assert "certification changed after loading" in changed.reasons

    # P2-1: Missing approved_policy_sha256 under default TrustedAdmissionPolicy -> INCONCLUSIVE!
    v_missing_pol = adjudicate_endurance_certification(
        loaded,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
    )
    assert v_missing_pol.status == EvalithVerdictStatus.INCONCLUSIVE

    # Missing approved_incumbent -> INCONCLUSIVE (never ACCEPTED!)
    v_missing_inc = adjudicate_endurance_certification(
        loaded,
        approved_incumbent=None,
        admission_policy=trusted_pol,
    )
    assert v_missing_inc.status == EvalithVerdictStatus.INCONCLUSIVE

    # Unapproved incumbent -> REJECTED
    v_wrong_inc = adjudicate_endurance_certification(
        loaded,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v9.9.9"),
        admission_policy=trusted_pol,
    )
    assert v_wrong_inc.status == EvalithVerdictStatus.REJECTED

    # Unapproved policy_sha256 -> REJECTED
    v_wrong_pol = adjudicate_endurance_certification(
        loaded,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
        admission_policy=TrustedAdmissionPolicy(approved_policy_sha256="0" * 64),
    )
    assert v_wrong_pol.status == EvalithVerdictStatus.REJECTED

    # Two AB pairs (no BA) with weakened receipt policy require_ab_ba_order=False ->
    # Evolith's independent TrustedAdmissionPolicy STILL blocks with INCONCLUSIVE!
    weak_policy = {**policy, "require_ab_ba_order": False}
    weak_pol_sha = hashlib.sha256(
        json.dumps(weak_policy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    weak_cert = cert_obj.model_copy(
        update={
            "policy_sha256": weak_pol_sha,
            "ab_ba_evidence": [
                cert_obj.ab_ba_evidence[0],
                cert_obj.ab_ba_evidence[1].model_copy(
                    update={
                        "order": "AB",
                        "incumbent_started_epoch_s": 40.0,
                        "incumbent_finished_epoch_s": 50.0,
                        "candidate_started_epoch_s": 51.0,
                        "candidate_finished_epoch_s": 60.0,
                    }
                ),
            ],
            "verdict": cert_obj.verdict.model_copy(update={"policy": weak_policy}),
        }
    )
    v_weak = adjudicate_endurance_certification(
        weak_cert,
        approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
        admission_policy=TrustedAdmissionPolicy(approved_policy_sha256=weak_pol_sha),
    )
    assert v_weak.status == EvalithVerdictStatus.INCONCLUSIVE

    # Full archive ingestion via ingest_endurance_certification_into_archive()
    cand_art = CandidateArtifactIdentity(
        engine="xengine",
        upstream_commit="a6819fa",
        candidate_commit="c0ffee1",
        patch_sha256=sample_patch_sha,
    )
    with XEngineArchive(tmp_path / "cert_archive.sqlite") as archive:
        ing_ok = ingest_endurance_certification_into_archive(
            archive,
            loaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
            expected_candidate_version="v1.6.5",
            candidate_artifact=cand_art,
            evidence_root=tmp_path / "ev_ok",
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert ing_ok.verdict.status == EvalithVerdictStatus.ACCEPTED
        assert ing_ok.archive_status == CandidateStatus.ACCEPTED.value
        assert ing_ok.xengine_patch_path and Path(ing_ok.xengine_patch_path).is_file()

        # P0-2: Archived certification file MUST reload cleanly with intact SHA256 & replay verdict!
        reloaded = load_endurance_certification_receipt(
            Path(ing_ok.receipt_path), enforce_privacy=True
        )
        assert reloaded.certification_sha256 == loaded.certification_sha256
        assert reloaded.verdict.series_verdicts["tool_use"].phase_deltas == [
            {"phase": "phase4_delayed_resume", "regressed": False}
        ]
        replayed = adjudicate_endurance_certification(
            reloaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
        )
        assert replayed.status == EvalithVerdictStatus.ACCEPTED

        # P0-1: Same certificate CANNOT promote a DIFFERENT patch (BLOCK_V=64 -> 128)!
        diff_patch = _SAMPLE_XENGINE_PATCH.replace(b"+BLOCK_V = 32", b"+BLOCK_V = 128")
        ing_diff_patch = ingest_endurance_certification_into_archive(
            archive,
            loaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
            expected_candidate_version="v1.6.5",
            evidence_root=tmp_path / "ev_diff_patch",
            candidate_id="cand-diff-patch",
            patch_bytes=diff_patch,
            auto_sync_engines=False,
        )
        assert ing_diff_patch.verdict.status == EvalithVerdictStatus.REJECTED
        assert ing_diff_patch.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert ing_diff_patch.xengine_patch_path == ""

        # P0-1: Patchless observation run archived without deployable patch promotion -> INCONCLUSIVE!
        ing_patchless = ingest_endurance_certification_into_archive(
            archive,
            loaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
            expected_candidate_version="v1.6.5",
            evidence_root=tmp_path / "ev_patchless",
            candidate_id="cand-patchless",
            patch_bytes=b"",
            auto_sync_engines=False,
        )
        assert ing_patchless.verdict.status == EvalithVerdictStatus.INCONCLUSIVE
        assert ing_patchless.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert ing_patchless.xengine_patch_path == ""

        # Version mismatch -> REJECTED
        ing_mismatch = ingest_endurance_certification_into_archive(
            archive,
            loaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
            expected_candidate_version="v-different",
            evidence_root=tmp_path / "ev_bad",
            candidate_id="cand-ver-mismatch",
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert ing_mismatch.verdict.status == EvalithVerdictStatus.REJECTED
        assert ing_mismatch.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert ing_mismatch.xengine_patch_path == ""


def test_certification_missing_patch_identity_and_lossless_roundtrip_with_extra_evalith_fields(
    tmp_path: Path,
) -> None:
    """P0-1 & P0-2: Missing signed patch_sha256 -> INCONCLUSIVE; Evalith extra fields round-trip."""
    import hashlib
    import json

    policy = {
        "min_ab_ba_pairs": 2,
        "require_ab_ba_order": True,
        "verify_execution_order": True,
        "require_serial_global_schedule": True,
    }
    policy_sha = hashlib.sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    # Construct raw Evalith-style JSON containing ALL extra Evalith fields & NO patch_sha256
    raw_payload: dict[str, object] = {
        "schema_version": "evalith.endurance_certification.v1",
        "evalith_version": "0.4.0",
        "created_at_utc": "2026-12-16T10:00:00+00:00",
        "receipt_kind": "certification",
        "status": "ACCEPTED",
        "certification_eligible": True,
        "policy_sha256": policy_sha,
        "candidate_fingerprint": {
            "engine": "xengine",
            "version": "v1.6.5",
            "model": "DeepSeek-V4.1-Flash",
            "hardware": "sm120-rtx6000d",
            "tp_size": 8,
            "extra_flags": {},
        },
        "incumbent_fingerprint": {
            "engine": "xengine",
            "version": "v1.6.4",
            "model": "DeepSeek-V4.1-Flash",
            "hardware": "sm120-rtx6000d",
            "tp_size": 8,
            "extra_flags": {},
        },
        "ab_ba_evidence": [
            {
                "order": "AB",
                "candidate_run_id": "c1",
                "candidate_content_sha256": "a" * 32,
                "candidate_integrity_sha256": "1" * 32,
                "candidate_started_epoch_s": 20.0,
                "candidate_finished_epoch_s": 30.0,
                "incumbent_run_id": "i1",
                "incumbent_content_sha256": "b" * 32,
                "incumbent_integrity_sha256": "2" * 32,
                "incumbent_started_epoch_s": 10.0,
                "incumbent_finished_epoch_s": 19.0,
                "workload_id": "wl-1",
                "schedule_sha256": "s" * 16,
            },
            {
                "order": "BA",
                "candidate_run_id": "c2",
                "candidate_content_sha256": "c" * 32,
                "candidate_integrity_sha256": "3" * 32,
                "candidate_started_epoch_s": 40.0,
                "candidate_finished_epoch_s": 50.0,
                "incumbent_run_id": "i2",
                "incumbent_content_sha256": "d" * 32,
                "incumbent_integrity_sha256": "4" * 32,
                "incumbent_started_epoch_s": 51.0,
                "incumbent_finished_epoch_s": 60.0,
                "workload_id": "wl-2",
                "schedule_sha256": "t" * 16,
            },
        ],
        "verdict": {
            "schema_version": "evalith.endurance_verdict.v1",
            "status": "ACCEPTED",
            "policy": policy,
            "series_verdicts": {
                "tool_use": {
                    "series": "tool_use",
                    "status": "ACCEPTED",
                    "diagnostic_blocked": False,
                    "pair_count": 2,
                    "orders_observed": ["AB", "BA"],
                    "cold_ttft": {"candidate_p50": 295.0, "incumbent_p50": 300.0},
                    "warm_ttft": {"candidate_p50": 55.0, "incumbent_p50": 80.0},
                    "tpot_p95_delta_pct": -1.5,
                    "task_completion_p95_delta_pct": -3.2,
                    "goodput_delta_pct": 11.0,
                    "cold_faster_warm_tail_worse": False,
                    "phase_deltas": [
                        {"phase": "phase2_interleaved_long", "regressed": False},
                        {"phase": "phase4_delayed_resume", "regressed": False},
                    ],
                    "gate_or_resource_failures": [],
                    "regression_reasons": [],
                    "compatibility_issues": [],
                    "insufficiency_issues": [],
                    "reasons": [],
                    "future_evalith_extension_field": {"preserved": True},
                }
            },
            "reasons": [],
        },
    }
    hashable = dict(raw_payload)
    hashable.pop("created_at_utc", None)
    raw_payload["certification_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    orig_path = tmp_path / "orig_evalith_cert.json"
    orig_path.write_text(json.dumps(raw_payload, indent=2) + "\n", encoding="utf-8")

    # P0-2: Load -> model_dump_json() roundtrip -> reload MUST preserve exact digest & all fields!
    loaded = load_endurance_certification_receipt(orig_path, enforce_privacy=True)
    roundtrip_path = tmp_path / "roundtrip_cert.json"
    roundtrip_path.write_text(loaded.model_dump_json(indent=2) + "\n", encoding="utf-8")
    reloaded = load_endurance_certification_receipt(roundtrip_path, enforce_privacy=True)
    assert reloaded.certification_sha256 == loaded.certification_sha256
    sv = reloaded.verdict.series_verdicts["tool_use"]
    assert sv.cold_ttft == {"candidate_p50": 295.0, "incumbent_p50": 300.0}
    assert sv.warm_ttft == {"candidate_p50": 55.0, "incumbent_p50": 80.0}
    assert sv.tpot_p95_delta_pct == -1.5
    assert sv.task_completion_p95_delta_pct == -3.2
    assert len(sv.phase_deltas) == 2

    # P0-1: Certificate WITHOUT signed patch_sha256 MUST return INCONCLUSIVE when promoting patch!
    trusted_pol = TrustedAdmissionPolicy(approved_policy_sha256=policy_sha)
    with XEngineArchive(tmp_path / "no_patch_id_archive.sqlite") as archive:
        ing = ingest_endurance_certification_into_archive(
            archive,
            loaded,
            approved_incumbent=ApprovedIncumbent(engine="xengine", version="v1.6.4"),
            admission_policy=trusted_pol,
            expected_candidate_version="v1.6.5",
            evidence_root=tmp_path / "ev_no_patch_id",
            patch_bytes=_SAMPLE_XENGINE_PATCH,
            auto_sync_engines=False,
        )
        assert ing.verdict.status == EvalithVerdictStatus.INCONCLUSIVE
        assert ing.archive_status == CandidateStatus.VERIFY_REJECTED.value
        assert ing.xengine_patch_path == ""

        # P0-2: Even on INCONCLUSIVE archive record, persisted certification JSON reloads cleanly!
        reloaded_archived = load_endurance_certification_receipt(
            Path(ing.receipt_path), enforce_privacy=True
        )
        assert reloaded_archived.certification_sha256 == loaded.certification_sha256


def test_evalith_comparison_requires_compatible_incumbent_and_gate_identity() -> None:
    inc = _receipt(run_id="old", version="v1", tps=100, ttft=50, tpot=10)
    cand = _receipt(run_id="new", version="v2", tps=120, ttft=50, tpot=10)
    assert adjudicate_evalith_receipt(cand).status == EvalithVerdictStatus.ACCEPTED
    assert adjudicate_evalith_receipt(cand, incumbent=inc).status == EvalithVerdictStatus.ACCEPTED
    for key in ("suite_digest", "protocol_version"):
        tagged = cand.model_copy(update={key: "a"})
        assert tagged.contract_sha256() != cand.contract_sha256()
        for value in (None, "b"):
            other = inc.model_copy(update={key: value})
            assert adjudicate_evalith_receipt(tagged, incumbent=other).status == EvalithVerdictStatus.REJECTED
    case = cand.gates.cases[0]
    for cases in ([case, case], [case.model_copy(update={"kind": "other"})]):
        modified = cand.model_copy(update={"gates": cand.gates.model_copy(update={"cases": cases})})
        assert adjudicate_evalith_receipt(modified, incumbent=inc).status == EvalithVerdictStatus.REJECTED
    for update in (
        {"gates": inc.gates.model_copy(update={"passed": False})},
        {"scenarios": [inc.scenarios[0].model_copy(update={"completed_requests": 0})]},
        {"certification_block_reasons": ["diagnostic"]},
    ):
        other = inc.model_copy(update=update)
        assert adjudicate_evalith_receipt(cand, incumbent=other).status != EvalithVerdictStatus.ACCEPTED


def test_archived_verdict_matches_engine_admission(tmp_path: Path) -> None:
    inc = _receipt(run_id="old", version="v1", tps=100, ttft=50, tpot=10)
    cand = _receipt(run_id="new", version="v2", tps=120, ttft=50, tpot=10)
    cand.fingerprint.engine = "vllm"
    with XEngineArchive(tmp_path / "archive.sqlite") as archive:
        result = ingest_evalith_receipt_into_archive(
            archive, cand, evidence_root=tmp_path / "evidence", incumbent=inc,
            patch_bytes=_SAMPLE_XENGINE_PATCH,
        )
        assert result.verdict.status == EvalithVerdictStatus.REJECTED
        assert result.verdict.model_dump_json(indent=2) == Path(result.verdict_path).read_text().strip()
        assert archive.get_candidate(result.candidate_id)["status"] == CandidateStatus.VERIFY_REJECTED.value
        assert not result.xengine_patch_path


def test_genesis_validation_does_not_authorize_patch_promotion(tmp_path: Path) -> None:
    cand = _receipt(run_id="first", version="v1", tps=120, ttft=50, tpot=10)
    with XEngineArchive(tmp_path / "archive.sqlite") as archive:
        result = ingest_evalith_receipt_into_archive(
            archive, cand, evidence_root=tmp_path / "evidence",
            patch_bytes=_SAMPLE_XENGINE_PATCH,
        )
        assert result.verdict.status == EvalithVerdictStatus.INCONCLUSIVE
        assert not result.xengine_patch_path
        assert archive.current_parent(upstream_sha="v1") is None

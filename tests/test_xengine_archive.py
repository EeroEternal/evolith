from pathlib import Path
import sqlite3

import pytest

from evolith.models import EvolutionPlane
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.task import CandidateStatus


def test_archive_restores_accepted_patch_stack_and_syncs_stepping_stones(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "archive.sqlite3"
    archive = XEngineArchive(db_path)
    archive.start_candidate(
        "g0001-a",
        1,
        None,
        b"patch-a",
        "sha-a",
        plane=EvolutionPlane.L1_KERNEL,
        niche_key="(plane=l1_kernel,focus=moe_epilogue)",
        changed_lines=24,
        changed_files=("worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",),
        hypothesis="Fuse MoE epilogue scale+add to cut SM120 global memory traffic",
        patch_summary="Fused epilogue in dsv41_native_ops.py (24 LOC)",
    )
    archive.accept_candidate(
        "g0001-a",
        "evidence/g0001-a",
        0.042,
        net_gate_ratio=1.042,
        metric_delta="geomean=+4.20% [in512_c16:+3.8%, in512_c128:+4.6%]",
    )
    archive.start_candidate(
        "g0002-b",
        2,
        "g0001-a",
        b"patch-b",
        "sha-b",
        changed_lines=15,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        hypothesis="Pack host decode metadata into single H2D copy",
        patch_summary="Packed decode I/O in deepseek_v41_sm120.py (15 LOC)",
    )
    archive.finish_candidate(
        "g0002-b",
        CandidateStatus.VERIFY_REJECTED,
        "evidence/g0002-b",
        "geomean throughput gain -0.08% below required minimum",
        geomean_gain=-0.0008,
        metric_delta="geomean=-0.08%",
    )

    assert archive.accepted_patches() == [b"patch-a"]
    assert archive.current_parent() == "g0001-a"
    assert archive.next_generation() == 3

    memory = archive.compressed_lineage_memory()
    assert "Fuse MoE epilogue scale+add" in memory
    assert "Pack host decode metadata" in memory
    assert "geomean=+4.20%" in memory

    nodes = archive.stepping_stones.list_nodes(target_name="xengine_deepseek_v41")
    assert len(nodes) == 2
    assert nodes[0].accepted_by_gate is True
    assert nodes[1].accepted_by_gate is False
    archive.close()

    restored = XEngineArchive(db_path)
    assert restored.accepted_patches() == [b"patch-a"]
    assert restored.evidence_dir("g0002-b") == "evidence/g0002-b"
    restored.close()


def test_archive_migrates_legacy_schema_seamlessly(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE candidates (
            candidate_id TEXT PRIMARY KEY,
            generation INTEGER NOT NULL,
            parent_id TEXT,
            patch BLOB NOT NULL,
            source_hash TEXT NOT NULL,
            status TEXT NOT NULL,
            evidence_dir TEXT NOT NULL DEFAULT '',
            failure_reason TEXT NOT NULL DEFAULT '',
            geomean_gain REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        "INSERT INTO candidates (candidate_id, generation, patch, source_hash, status) VALUES ('g0001-old', 1, ?, 'sha', 'verify_rejected')",
        (b"diff",),
    )
    conn.commit()
    conn.close()

    with XEngineArchive(db_path) as archive:
        entries = archive.list_candidates()
        assert len(entries) == 1
        assert entries[0]["candidate_id"] == "g0001-old"
        assert "g0001-old" in archive.compressed_lineage_memory()
        with pytest.raises(KeyError):
            archive.evidence_dir("missing")


def test_blocked_niches_tracks_two_strikes_and_ignores_infra_failures(
    tmp_path: Path,
) -> None:
    with XEngineArchive(tmp_path / "strikes.sqlite3") as archive:
        # Infra failure (GPU busy) does not count as a premise strike
        archive.start_candidate(
            "g0001", 1, None, b"diff-1", "s1", niche_key="(plane=l2_scheduler,focus=h2d_pack)"
        )
        archive.finish_candidate("g0001", CandidateStatus.FAILED, "ev1", "GPU 0 occupied")
        assert archive.blocked_niches(strike_limit=2, parent_id=None) == {}

        # Strike 1 + Strike 2 on the same niche under parent=None
        for gen, cid in ((2, "g0002"), (3, "g0003")):
            archive.start_candidate(
                cid, gen, None, b"diff", f"s{gen}", niche_key="(plane=l2_scheduler,focus=h2d_pack)"
            )
            archive.finish_candidate(
                cid, CandidateStatus.VERIFY_REJECTED, f"ev{gen}", "gain +0.1% below min"
            )

        blocked = archive.blocked_niches(strike_limit=2, parent_id=None)
        assert "(plane=l2_scheduler,focus=h2d_pack)" in blocked
        assert len(blocked["(plane=l2_scheduler,focus=h2d_pack)"]) == 2
        # Advancing to a new accepted parent starts with a clean slate
        assert archive.blocked_niches(strike_limit=2, parent_id="g0004-accepted") == {}


def test_summarize_failure_reason_preserves_diagnostic_over_json_and_teardown_noise(
    tmp_path: Path,
) -> None:
    filler = "x" * 290
    noisy_log = (
        "Remote benchmark exited 1:\n"
        f"  {filler}\n"
        "Error: exact_token_match_rate 0.8125 < 1.0 on prime_squares_table\n"
        f"  \"verbose_tail\": \"{filler}\"\n"
        "  ]\n"
        "}\n"
        "TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=5\n"
    )
    with XEngineArchive(tmp_path / "diag.sqlite3") as archive:
        archive.start_candidate("g0006", 6, None, b"diff", "s6")
        archive.finish_candidate("g0006", CandidateStatus.SCREEN_REJECTED, "ev6", noisy_log)
        row = archive.get_candidate("g0006")
        reason = str(row["failure_reason"])
        assert "exact_token_match_rate 0.8125 < 1.0" in reason
        assert "TRITON_RECOMPILATIONS=0" not in reason


def test_archive_redacts_hidden_verify_tier_labels_and_records_events(tmp_path: Path) -> None:
    with XEngineArchive(tmp_path / "events.sqlite3") as archive:
        archive.start_candidate("g0007", 7, None, b"diff", "s7", hypothesis="Split PXB ring")
        archive.update_stage("g0007", "verify")
        archive.finish_candidate(
            "g0007",
            CandidateStatus.VERIFY_REJECTED,
            "ev7",
            "in1024_c128 p99 ITL regressed +7.2%",
            metric_delta="geomean=+1.2% [in1024_c128:-4.1%, in512_c16:+2.0%]",
        )
        redacted = archive.compressed_lineage_memory(
            hidden_tier_labels=("in1024_c128", "in512_c16")
        )
        assert "in1024_c128" not in redacted
        assert "in512_c16" not in redacted
        assert "verify_tier" in redacted
        assert "p99 ITL regressed" in redacted

        events = archive.list_events("g0007")
        assert [e["event_type"] for e in events] == [
            "start_candidate",
            "update_stage",
            "finish_candidate",
        ]
        assert len(archive.list_events()) == 3


def test_archive_manual_override_lineage_and_origin_stats(tmp_path: Path) -> None:
    with XEngineArchive(tmp_path / "lineage.sqlite3") as archive:
        ok0, _ = archive.verify_baseline_lineage("f2c23b1")
        assert ok0

        archive.start_candidate(
            "g0001",
            1,
            None,
            b"diff1",
            "s1",
            upstream_sha="f2c23b1",
            origin="proposer",
            gate_contract_sha256="a" * 64,
        )
        archive.accept_candidate("g0001", "ev1", 0.04)

        # Unrecorded baseline jump must be flagged
        ok_jump, msg_jump = archive.verify_baseline_lineage("8ad676f")
        assert not ok_jump
        assert "unrecorded baseline advance" in msg_jump

        # Recording an explicit manual override restores auditable lineage
        ov = archive.record_manual_override(
            previous_sha="f2c23b1",
            new_sha="8ad676f",
            reason="Landed curated multi-regime round2 composition",
            active_gate_config={"min_geomean_gain": 0.03, "repeats": 4, "min_paired_se_z": 2.0},
            candidate_id="g0002-human",
        )
        assert ov["new_sha"] == "8ad676f"
        assert len(str(ov["gate_contract_sha256"])) == 64
        ok_after, _ = archive.verify_baseline_lineage("8ad676f")
        assert ok_after

        archive.start_candidate(
            "g0002",
            2,
            "g0001",
            b"diff2",
            "s2",
            upstream_sha="8ad676f",
            origin="human_override",
        )
        archive.accept_candidate("g0002", "ev2", 0.02)

        stats = archive.origin_stats()
        assert stats["total_candidates"] == 2
        assert stats["total_accepted"] == 2
        assert stats["autonomous_accepted"] == 1
        assert stats["autonomous_accepted_ratio"] == 0.5
        assert stats["manual_overrides"] == 1


def test_archive_incumbent_triple_rebase_and_anchor_checks(tmp_path: Path) -> None:
    import pytest

    with XEngineArchive(tmp_path / "incumbents.sqlite3") as archive:
        anchor = archive.ensure_initial_anchor(
            upstream_sha="f2c23b1",
            gate_contract_sha256="1" * 64,
            gate_contract_json='{"min_geomean_gain":0.03,"repeats":4}',
        )
        assert anchor["is_anchor"] == 1
        assert anchor["event_kind"] == "initial_anchor"

        archive.start_candidate(
            "g0001",
            1,
            None,
            b"diff-a",
            "s1",
            upstream_sha="f2c23b1",
            gate_contract_sha256="1" * 64,
        )
        archive.accept_candidate("g0001", "ev1", 0.045, metric_delta="geomean=+4.50%")
        promoted = archive.current_incumbent()
        assert promoted is not None
        assert promoted["event_kind"] == "promotion"
        assert promoted["candidate_id"] == "g0001"
        assert promoted["patch_stack_hash"] != anchor["patch_stack_hash"]

        # Unverified rebase must be rejected
        with pytest.raises(ValueError, match="rebase refused"):
            archive.record_rebase(
                new_upstream_sha="3a1e298",
                gate_contract_sha256="1" * 64,
                verified_non_regression=False,
                rebase_geomean_gain=-0.02,
            )

        rebased = archive.record_rebase(
            new_upstream_sha="3a1e298",
            gate_contract_sha256="1" * 64,
            verified_non_regression=True,
            rebase_geomean_gain=0.004,
        )
        assert rebased["event_kind"] == "rebase"
        assert rebased["upstream_sha"] == "3a1e298"

        check = archive.record_anchor_check(
            incumbent_id=int(rebased["incumbent_id"]),
            measured_gain_vs_anchor=0.049,
            passed=True,
            detail="cumulative gain confirmed against f2c23b1",
        )
        assert check["passed"] == 1
        assert len(archive.list_anchor_checks()) == 1
        assert archive.current_incumbent()["verified_vs_anchor_gain"] == pytest.approx(0.049)  # type: ignore[index]


def test_archive_screening_calibration_stats_and_gain_per_gpu_hour(tmp_path: Path) -> None:
    import pytest

    with XEngineArchive(tmp_path / "calibration.sqlite3") as archive:
        # 1. Rejected at screen
        archive.start_candidate("g0001", 1, None, b"d1", "s1")
        archive.update_stage("g0001", "screen", screen_gain=-0.01)
        archive.finish_candidate("g0001", CandidateStatus.SCREEN_REJECTED, "ev1", "regressed", gpu_hours=0.5)

        # 2. Passed screen (+5.0%) but rejected at verify (+0.5%) -> false positive, decay=+4.5%
        archive.start_candidate("g0002", 2, None, b"d2", "s2")
        archive.update_stage("g0002", "verify", screen_gain=0.05)
        archive.finish_candidate(
            "g0002",
            CandidateStatus.VERIFY_REJECTED,
            "ev2",
            "below threshold",
            geomean_gain=0.005,
            gpu_hours=2.0,
        )

        # 3. Passed screen (+4.0%) and accepted at verify (+3.5%) -> decay=+0.5%
        archive.start_candidate("g0003", 3, None, b"d3", "s3")
        archive.update_stage("g0003", "verify", screen_gain=0.04)
        archive.accept_candidate("g0003", "ev3", 0.035, gpu_hours=2.5)

        cal = archive.screening_calibration_stats()
        assert cal["screen_evaluated"] == 3
        assert cal["screen_rejected"] == 1
        assert cal["reached_verify"] == 2
        assert cal["verify_accepted"] == 1
        assert cal["verify_rejected"] == 1
        assert cal["screen_pass_rate"] == pytest.approx(2 / 3, abs=1e-4)
        assert cal["screen_false_positive_rate"] == pytest.approx(0.5)
        assert cal["mean_screen_to_verify_decay"] == pytest.approx(0.025)
        assert cal["total_gpu_hours"] == pytest.approx(5.0)
        assert cal["verified_gain_per_gpu_hour"] == pytest.approx(0.035 / 5.0)


def test_blocked_niches_allows_distinct_formal_rejections_and_blocks_repeated_clause(
    tmp_path: Path,
) -> None:
    niche = "(plane=l1_kernel,focus=sm120_dispatch_buckets)"
    with XEngineArchive(tmp_path / "formal-strikes.sqlite3") as archive:
        # Two DISTINCT formal clause rejections must NOT prematurely lock out the campaign niche.
        archive.start_candidate("g0001", 1, None, b"diff-1", "s1", niche_key=niche)
        archive.finish_candidate(
            "g0001",
            CandidateStatus.LOCAL_REJECTED,
            "ev1",
            "Formal verification REJECTED: Z3_FUSED_AR_3WAY_SOUNDNESS [VIOLATION] (Integrity): rows=65",
        )
        archive.start_candidate("g0002", 2, None, b"diff-2", "s2", niche_key=niche)
        archive.finish_candidate(
            "g0002",
            CandidateStatus.LOCAL_REJECTED,
            "ev2",
            "Formal verification REJECTED: Z3_DSPARK_BT_CACHE_HORIZON [VIOLATION] (CacheCoherence): col=1",
        )
        assert archive.blocked_niches(strike_limit=2, parent_id=None) == {}

        # Repeating the SAME formal clause a second time MUST trip the 2-strike breaker.
        archive.start_candidate("g0003", 3, None, b"diff-3", "s3", niche_key=niche)
        archive.finish_candidate(
            "g0003",
            CandidateStatus.LOCAL_REJECTED,
            "ev3",
            "Formal verification REJECTED: Z3_FUSED_AR_3WAY_SOUNDNESS [VIOLATION] (Integrity): rows=66",
        )
        blocked = archive.blocked_niches(strike_limit=2, parent_id=None)
        assert niche in blocked
        assert len(blocked[niche]) == 2


def test_compressed_lineage_memory_excludes_inflight_placeholder_and_excluded_id(
    tmp_path: Path,
) -> None:
    with XEngineArchive(tmp_path / "lineage-filter.sqlite3") as archive:
        # Completed Gen 1 rejection
        archive.start_candidate(
            "g0001-done",
            1,
            None,
            b"diff-1",
            "s1",
            hypothesis="Real gen1 hyp",
            patch_summary="Real gen1 patch",
        )
        archive.finish_candidate(
            "g0001-done",
            CandidateStatus.LOCAL_REJECTED,
            "ev1",
            "Formal verification REJECTED: Z3_FUSED_AR_3WAY_SOUNDNESS",
        )
        # In-flight Gen 2 placeholder created by register_attempt before prompt generation
        archive.register_attempt("g0002-inflight", 2, None, "ev2")

        rendered = archive.compressed_lineage_memory(
            limit=8, exclude_candidate_id="g0002-inflight"
        )
        assert "g0001-done" in rendered
        assert "g0002-inflight" not in rendered
        assert "legacy candidate" not in rendered
        assert "unannotated patch" not in rendered

        # Even without explicit exclude_candidate_id, empty in-flight placeholders are suppressed
        rendered_default = archive.compressed_lineage_memory(limit=8)
        assert "g0002-inflight" not in rendered_default
        assert "g0001-done" in rendered_default

        # A real propose_only PROPOSED candidate (non-empty patch/hypothesis) IS still shown
        archive.start_candidate(
            "g0003-proposed",
            3,
            None,
            b"diff-3",
            "s3",
            hypothesis="Real proposed hyp",
            patch_summary="Real proposed patch",
        )
        rendered_with_prop = archive.compressed_lineage_memory(limit=8)
        assert "g0003-proposed" in rendered_with_prop
        assert "Real proposed hyp" in rendered_with_prop


from __future__ import annotations

import json
from pathlib import Path

from evolith.core.regime import PrecisionTrack
from evolith.xengine.gates import (
    check_benchmark_provenance,
    evaluate_candidate,
    load_benchmark,
)
from evolith.xengine.task import XEngineRSITask
from evolith.xengine.trace_conformance import (
    is_valid_git_commit_provenance,
    verify_trace_conformance,
)


def _write_bench(path: Path, tok_s: float, *, git_commit: str | None = None) -> Path:
    payload: dict[str, object] = {
        "tiers": [
            {
                "label": "in512_c128",
                "repeat": rep,
                "output_throughput_tok_s": tok_s,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 20.0,
            }
            for rep in range(4)
        ]
    }
    if git_commit is not None:
        payload["git_commit"] = git_commit
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_candidate3_parity(
    path: Path,
    *,
    all_matched: bool = False,
    batched_vs_single: bool = False,
    chunked_vs_unchunked: bool = False,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "all_matched": all_matched,
                "batched_vs_single_exact_match": batched_vs_single,
                "chunked_vs_unchunked_exact_match": chunked_vs_unchunked,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_cross_mode_parity_flags_block_promotion_even_when_prime_squares_passes(
    tmp_path: Path,
) -> None:
    base_json = _write_bench(tmp_path / "base.json", 1000.0, git_commit="70906ee")
    cand_json = _write_bench(tmp_path / "cand.json", 1200.0, git_commit="70906ee")
    parity_json = _write_candidate3_parity(
        tmp_path / "verify-parity.json",
        all_matched=False,
        batched_vs_single=False,
        chunked_vs_unchunked=False,
    )
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "repo",
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
    )

    decision = evaluate_candidate(
        load_benchmark(base_json),
        load_benchmark(cand_json),
        parity_json,
        task,
    )
    assert decision.accepted is False
    joined = "\n".join(decision.reasons)
    assert "[Evolith-Parity-01]" in joined
    assert "[Evolith-Parity-02]" in joined
    assert "[Evolith-Parity-03]" in joined

    report = verify_trace_conformance(
        parity_json,
        cand_json,
        require_schedule_exposure=False,
        raise_on_failure=False,
    )
    assert report.gate_verdict == "VIOLATION"
    assert any("[Evolith-Parity-01]" in v for v in report.violations)


def test_lossy_track_allows_all_matched_false_only_when_cross_mode_invariance_holds(
    tmp_path: Path,
) -> None:
    base_json = _write_bench(tmp_path / "base.json", 1000.0)
    cand_json = _write_bench(tmp_path / "cand.json", 1200.0)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "repo",
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        precision_track=PrecisionTrack.CALIBRATED_LOSSY,
    )

    # Cross-mode invariant (True/True) with reference-only mismatch (all_matched=False):
    # must NOT trigger any `[Evolith-Parity-*]` rejection under CALIBRATED_LOSSY.
    parity_ok = _write_candidate3_parity(
        tmp_path / "parity-lossy-ok.json",
        all_matched=False,
        batched_vs_single=True,
        chunked_vs_unchunked=True,
    )
    dec_ok = evaluate_candidate(
        load_benchmark(base_json), load_benchmark(cand_json), parity_ok, task
    )
    assert not any("[Evolith-Parity-" in r for r in dec_ok.reasons)

    # Self-contradictory cross-mode divergence (batched_vs_single=False) is STILL blocked even under CALIBRATED_LOSSY.
    parity_bad = _write_candidate3_parity(
        tmp_path / "parity-lossy-bad.json",
        all_matched=False,
        batched_vs_single=False,
        chunked_vs_unchunked=True,
    )
    dec_bad = evaluate_candidate(
        load_benchmark(base_json), load_benchmark(cand_json), parity_bad, task
    )
    assert dec_bad.accepted is False
    assert any("[Evolith-Parity-01]" in r for r in dec_bad.reasons)


def test_git_commit_provenance_blocks_unknown_and_accepts_real_sha(tmp_path: Path) -> None:
    assert is_valid_git_commit_provenance("70906ee") is True
    assert is_valid_git_commit_provenance("70906ee-dirty") is True
    assert is_valid_git_commit_provenance("unknown") is False
    assert is_valid_git_commit_provenance("") is False
    assert is_valid_git_commit_provenance(None) is False

    unknown_bench = _write_bench(tmp_path / "unknown.json", 1200.0, git_commit="unknown")
    valid_bench = _write_bench(tmp_path / "valid.json", 1200.0, git_commit="8fb9e32")
    missing_bench = _write_bench(tmp_path / "missing.json", 1200.0)
    parity_ok = _write_candidate3_parity(
        tmp_path / "parity-ok.json",
        all_matched=True,
        batched_vs_single=True,
        chunked_vs_unchunked=True,
    )

    errs_unknown = check_benchmark_provenance(unknown_bench)
    assert len(errs_unknown) == 1 and "[Evolith-Prov-01]" in errs_unknown[0]
    assert check_benchmark_provenance(valid_bench) == []
    assert check_benchmark_provenance(missing_bench, require_present=False) == []
    assert len(check_benchmark_provenance(missing_bench, require_present=True)) == 1

    rep_unknown = verify_trace_conformance(
        parity_ok,
        unknown_bench,
        require_schedule_exposure=False,
        raise_on_failure=False,
    )
    assert rep_unknown.gate_verdict == "VIOLATION"
    assert any("[Evolith-Prov-01]" in v for v in rep_unknown.violations)

    rep_valid = verify_trace_conformance(
        parity_ok,
        valid_bench,
        require_schedule_exposure=False,
        require_git_commit_provenance=True,
        raise_on_failure=False,
    )
    assert rep_valid.gate_verdict == "CONFORMANT"


def test_all_round_receipts_match_archived_revision(tmp_path: Path) -> None:
    from evolith.xengine.gates import verification_receipt_errors

    def errors() -> list[str]:
        return verification_receipt_errors(tmp_path, 2, "70906ee", lossless=True)

    parity = tmp_path / "verify-parity.json"
    data = dict(git_sha="70906ee", all_matched=True, batched_vs_single_exact_match=True,
                chunked_vs_unchunked_exact_match=True)
    parity.write_text(json.dumps(data))
    for role in ("baseline", "candidate"):
        aggregate = tmp_path / f"{role}-metrics.json"
        _write_bench(aggregate, 100.0)
        rows = json.loads(aggregate.read_text())["tiers"][:2]
        aggregate.write_text(json.dumps({"tiers": rows}))
        for index in range(2):
            path = tmp_path / f"{role}-r{index}.json"
            path.write_text(json.dumps({
                "provenance": {"git_commit": "70906ee"}, "repeat": index,
                "round_order": ["candidate", "baseline"] if index == 0 else ["baseline", "candidate"],
                "tiers": [{**rows[index], "repeat": 0}],
            }))
    assert not errors()
    for role in ("baseline", "candidate"):
        aggregate = tmp_path / f"{role}-metrics.json"
        original = aggregate.read_bytes()
        altered = json.loads(original)
        for tier in altered["tiers"]:
            tier["output_throughput_tok_s"] = 200.0
        aggregate.write_text(json.dumps(altered))
        assert any("Prov-02" in err and aggregate.name in err for err in errors())
        aggregate.write_bytes(original)
    assert not errors()
    parity.write_text(json.dumps({**data, "chunked_vs_unchunked_exact_match": "true"}))
    assert "Parity-02" in errors()[0]
    parity.write_text(json.dumps({**data, "git_sha": "unknown"}))
    assert "Prov-01" in errors()[0]
    parity.write_text(json.dumps(data))
    for invalid in ("unknown", "deadbee", 7090622, None):
        path.write_text(json.dumps({"provenance": {"git_commit": invalid}}))
        assert "candidate-r1" in errors()[0]
    path.unlink()
    assert errors()

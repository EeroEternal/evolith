from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess

import pytest

from evolith.xengine.gates import (
    build_gate_contract,
    evaluate_candidate,
    evaluate_screen,
    load_benchmark,
    run_local_gates,
    validate_monotonic_gate_contract,
    verify_gate_contract,
    write_gate_contract,
)
from evolith.xengine.task import XEngineRSITask


def make_task(tmp_path: Path, **overrides: object) -> XEngineRSITask:
    values: dict[str, object] = {
        "project_root": tmp_path,
        "source_repo": tmp_path / "source",
        "verify_tiers": "public:1:8:512:64;hidden:16:48:512:256",
    }
    values.update(overrides)
    return XEngineRSITask(**values)  # type: ignore[arg-type]


def test_local_gates_run_and_preserve_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "ok\n", "")

    monkeypatch.setattr("evolith.xengine.gates.subprocess.run", fake_run)
    monkeypatch.setattr("evolith.xengine.gates.shutil.which", lambda _: None)

    run_local_gates(tmp_path, make_task(tmp_path), tmp_path / "evidence")

    cargo_test = (
        ["cargo", "test", "-p", "xe-kv", "-p", "xe-wire"]
        if platform.system() == "Darwin"
        else ["cargo", "test", "--workspace"]
    )
    assert commands == [["cargo", "fmt", "--all", "--check"], cargo_test]
    assert (tmp_path / "evidence/local-00-cargo.log").read_text() == "ok\n"
    assert (tmp_path / "evidence/local-01-cargo.log").read_text() == "ok\n"


def test_local_gates_include_linux_target_check_ruff_and_python_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[:3] == ["rustup", "target", "list"]:
            return subprocess.CompletedProcess(
                args, 0, "aarch64-apple-darwin\nx86_64-unknown-linux-gnu\n", ""
            )
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "ok\n", "")

    (tmp_path / "worker/tests").mkdir(parents=True)
    (tmp_path / "worker/tests/test_shm_layout_parity.py").write_text("pass\n")

    monkeypatch.setattr("evolith.xengine.gates.platform.system", lambda: "Darwin")
    monkeypatch.setattr("evolith.xengine.gates.subprocess.run", fake_run)
    monkeypatch.setattr("evolith.xengine.gates.shutil.which", lambda name: f"/usr/bin/{name}")

    run_local_gates(tmp_path, make_task(tmp_path), tmp_path / "evidence")

    assert ["cargo", "check", "--workspace", "--tests", "--target", "x86_64-unknown-linux-gnu"] in commands
    assert ["ruff", "check", "worker/"] in commands
    assert any("pytest" in cmd and "worker/tests/test_shm_layout_parity.py" in cmd for cmd in commands)


def test_local_gate_stops_at_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 1, "", "fmt failed\n")

    monkeypatch.setattr("evolith.xengine.gates.subprocess.run", fake_run)
    monkeypatch.setattr("evolith.xengine.gates.shutil.which", lambda _: None)

    with pytest.raises(RuntimeError, match="cargo fmt"):
        run_local_gates(tmp_path, make_task(tmp_path), tmp_path / "evidence")

    assert len(commands) == 1
    assert (tmp_path / "evidence/local-00-cargo.log").read_text() == "fmt failed\n"


def benchmark_file(
    tmp_path: Path,
    name: str,
    throughput: float,
    ttft: float = 100.0,
    tpot: float = 10.0,
    itl: float = 20.0,
    labels: tuple[str, ...] = ("public", "hidden"),
) -> Path:
    rows = []
    for label in labels:
        for repeat in range(4):
            rows.append(
                {
                    "label": label,
                    "repeat": repeat,
                    "output_throughput_tok_s": throughput + repeat,
                    "median_ttft_ms": ttft,
                    "mean_tpot_ms": tpot,
                    "p99_itl_ms": itl,
                }
            )
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
    return path


def benchmark(
    tmp_path: Path,
    name: str,
    throughput: float,
    ttft: float = 100.0,
    tpot: float = 10.0,
    itl: float = 20.0,
) -> dict[str, list[object]]:
    return load_benchmark(benchmark_file(tmp_path, name, throughput, ttft, tpot, itl))  # type: ignore[return-value]


def parity_report(tmp_path: Path, recompilations: int, rate: float, name: str = "parity.json") -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "triton_recompilations": recompilations,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": rate},
                        "batched_match": {"exact_token_match_rate": rate},
                        "chunked_match": {"exact_token_match_rate": rate},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_screen_gate_blocks_throughput_regression_and_recompilation(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    base_screen = benchmark_file(tmp_path, "base-screen", 90.0, labels=("in512_c1",))
    regressed_screen = benchmark_file(tmp_path, "cand-reg", 80.0, labels=("in512_c1",))
    good_screen = benchmark_file(tmp_path, "cand-good", 92.0, labels=("in512_c1",))

    reg_decision = evaluate_screen(
        regressed_screen, parity_report(tmp_path, 0, 1.0, "p1.json"), task, base_screen
    )
    assert not reg_decision.passed
    assert any("screen in512_c1 throughput regressed" in r for r in reg_decision.reasons)

    recomp_decision = evaluate_screen(
        good_screen, parity_report(tmp_path, 2, 1.0, "p2.json"), task, base_screen
    )
    assert not recomp_decision.passed
    assert any("Triton recompilations" in r for r in recomp_decision.reasons)

    ok_decision = evaluate_screen(
        good_screen, parity_report(tmp_path, 0, 1.0, "p3.json"), task, base_screen
    )
    assert ok_decision.passed
    assert ok_decision.gain > 0


def test_screen_cv_threshold_rejects_high_variance_candidate(tmp_path: Path) -> None:
    # P4: optional screen-stage CV early-stop (default-off, backward compatible).
    base_screen = benchmark_file(tmp_path, "base-cv", 90.0, labels=("in512_c1",))

    # 3 repeats with throughput 80/115/150 tok/s -> mean=115, pstdev ~= 28.7, CV ~= 0.25.
    noisy = tmp_path / "screen-noisy.json"
    noisy.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c1",
                        "repeat": r,
                        "output_throughput_tok_s": tp,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                    }
                    for r, tp in enumerate((80.0, 115.0, 150.0))
                ]
            }
        ),
        encoding="utf-8",
    )

    # Default (screen_cv_threshold=None): no CV gate at screen -> passes on parity+throughput.
    default_task = make_task(tmp_path)
    assert default_task.screen_cv_threshold is None
    d_default = evaluate_screen(
        noisy, parity_report(tmp_path, 0, 1.0, "pcv-def.json"), default_task, base_screen
    )
    assert d_default.passed

    # With a 0.10 threshold: high-variance screen candidate rejected before verify.
    # screen_repeats>=2 is required for the CV early-stop to have >1 sample (validator-enforced).
    cv_task = make_task(tmp_path, screen_cv_threshold=0.10, screen_repeats=3)
    d_cv = evaluate_screen(
        noisy, parity_report(tmp_path, 0, 1.0, "pcv-on.json"), cv_task, base_screen
    )
    assert not d_cv.passed
    assert any("early-stop" in r and "CV" in r for r in d_cv.reasons)

    # Low-variance candidate (throughput 100/101/102, CV ~= 0.008) passes even with the gate.
    calm = tmp_path / "screen-calm.json"
    calm.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c1",
                        "repeat": r,
                        "output_throughput_tok_s": tp,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                    }
                    for r, tp in enumerate((100.0, 101.0, 102.0))
                ]
            }
        ),
        encoding="utf-8",
    )
    d_calm = evaluate_screen(
        calm, parity_report(tmp_path, 0, 1.0, "pcv-calm.json"), cv_task, base_screen
    )
    assert d_calm.passed


def test_screen_cv_threshold_fail_closed_on_truncated_samples(tmp_path: Path) -> None:
    # Phase 0 follow-up: a truncated screen-metrics.json (e.g. only 1 valid sample)
    # must NOT silently skip the CV early-stop; it must fail closed.
    base_screen = benchmark_file(tmp_path, "base-trunc", 90.0, labels=("in512_c1",))
    cv_task = make_task(tmp_path, screen_cv_threshold=0.10, screen_repeats=3)

    # Only 1 valid throughput sample (below required max(2, screen_repeats)=3).
    truncated = tmp_path / "screen-trunc.json"
    truncated.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c1",
                        "repeat": 0,
                        "output_throughput_tok_s": 120.0,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    d = evaluate_screen(
        truncated, parity_report(tmp_path, 0, 1.0, "ptrunc.json"), cv_task, base_screen
    )
    assert not d.passed
    assert any("fail-closed" in r and "valid throughput sample" in r for r in d.reasons)


def test_benchmark_parser_groups_all_repeats(tmp_path: Path) -> None:
    parsed = benchmark(tmp_path, "baseline", 100.0)

    assert set(parsed) == {"public", "hidden"}
    assert len(parsed["public"]) == 4
    assert parsed["public"][2].output_throughput_tok_s == 102.0  # type: ignore[attr-defined]


def test_acceptance_requires_gain_and_all_guards(tmp_path: Path) -> None:
    decision = evaluate_candidate(
        benchmark(tmp_path, "base-accept", 100.0),  # type: ignore[arg-type]
        benchmark(tmp_path, "candidate-accept", 105.0, 102.0, 10.2, 20.5),  # type: ignore[arg-type]
        parity_report(tmp_path, 0, 1.0),
        make_task(tmp_path),
        changed_lines=30,
    )

    assert decision.accepted
    assert decision.geomean_gain == pytest.approx((106.5 / 101.5) - 1.0)
    assert "geomean=" in decision.metric_delta


def test_occams_razor_gate_rejects_bloated_marginal_patch(tmp_path: Path) -> None:
    # +3.1% raw gain with 290 changed lines (>120 free lines, penalty=170*0.0002=0.034 -> net_ratio=0.997 < 1.03)
    decision = evaluate_candidate(
        benchmark(tmp_path, "base-bloat", 100.0),  # type: ignore[arg-type]
        benchmark(tmp_path, "cand-bloat", 103.13),  # type: ignore[arg-type]
        parity_report(tmp_path, 0, 1.0),
        make_task(tmp_path),
        changed_lines=290,
    )

    assert not decision.accepted
    assert any("Occam's Razor" in r for r in decision.reasons)


def test_hidden_tier_regression_rejects_candidate(tmp_path: Path) -> None:
    decision = evaluate_candidate(
        benchmark(tmp_path, "base-regression", 100.0),  # type: ignore[arg-type]
        benchmark(tmp_path, "candidate-regression", 95.0),  # type: ignore[arg-type]
        parity_report(tmp_path, 0, 1.0),
        make_task(tmp_path),
    )

    assert not decision.accepted
    assert any("throughput" in reason for reason in decision.reasons)


def test_recompilation_or_prime_square_mismatch_rejects_candidate(tmp_path: Path) -> None:
    base = benchmark(tmp_path, "base-parity", 100.0)
    candidate = benchmark(tmp_path, "candidate-parity", 105.0)

    recompiled = evaluate_candidate(
        base, candidate, parity_report(tmp_path, 1, 1.0), make_task(tmp_path)  # type: ignore[arg-type]
    )
    mismatched = evaluate_candidate(
        base, candidate, parity_report(tmp_path, 0, 0.99), make_task(tmp_path)  # type: ignore[arg-type]
    )

    assert not recompiled.accepted
    assert not mismatched.accepted


def test_missing_candidate_tier_is_rejected(tmp_path: Path) -> None:
    base = benchmark(tmp_path, "base-missing", 100.0)
    candidate = benchmark(tmp_path, "candidate-missing", 105.0)
    del candidate["hidden"]

    decision = evaluate_candidate(
        base, candidate, parity_report(tmp_path, 0, 1.0), make_task(tmp_path)  # type: ignore[arg-type]
    )

    assert not decision.accepted
    assert any("missing" in reason for reason in decision.reasons)


def test_parity_exposure_invariance_and_cross_mode_logit_drift_guards(
    tmp_path: Path,
) -> None:
    base = benchmark(tmp_path, "base-exp", 100.0)
    cand = benchmark(tmp_path, "cand-exp", 106.0)
    task = make_task(tmp_path)

    # 1. Bypassed chunked/mixed schedule fails exposure gate
    bypassed = tmp_path / "parity-bypassed.json"
    bypassed.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "chunked_schedule": {
                    "chunked_prefill_steps": 0,
                    "decode_steps_with_partial_prefill": 0,
                },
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
    d_bypassed = evaluate_candidate(base, cand, bypassed, task)  # type: ignore[arg-type]
    assert not d_bypassed.accepted
    assert any("exposure gate" in r for r in d_bypassed.reasons)

    # 2. Catastrophic cross-batch logit drift (e.g. slot bleed / stream WAR corruption) fails
    corrupted = tmp_path / "parity-corrupted.json"
    corrupted.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "chunked_schedule": {
                    "chunked_prefill_steps": 4,
                    "decode_steps_with_partial_prefill": 3,
                },
                "cases": [
                    {
                        "name": "france_capital",
                        "single_vs_batched_first_mismatch": {
                            "token_index": 2,
                            "left_top2": {"top1_logit": 21.0},
                            "right_top2": {"top1_logit": 5.5},
                        },
                    },
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                        "single_vs_batched_first_mismatch": None,
                        "batched_vs_chunked_first_mismatch": None,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    d_corrupted = evaluate_candidate(base, cand, corrupted, task)  # type: ignore[arg-type]
    assert not d_corrupted.accepted
    assert any("logit drift" in r for r in d_corrupted.reasons)

    # 3. Healthy exposure + bounded drift passes
    healthy = tmp_path / "parity-healthy.json"
    healthy.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "chunked_schedule": {
                    "chunked_prefill_steps": 4,
                    "decode_steps_with_partial_prefill": 3,
                },
                "cases": [
                    {
                        "name": "france_capital",
                        "single_vs_batched_first_mismatch": {
                            "token_index": 4,
                            "left_top2": {"top1_logit": 18.0},
                            "right_top2": {"top1_logit": 13.25},
                        },
                    },
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                        "single_vs_batched_first_mismatch": None,
                        "batched_vs_chunked_first_mismatch": None,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    d_healthy = evaluate_candidate(base, cand, healthy, task)  # type: ignore[arg-type]
    assert d_healthy.accepted

    # 4. Post-run idle KV cache leak fails both screen and verify gates
    leaky_screen = tmp_path / "screen-leak.json"
    leaky_screen.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c1",
                        "repeat": 0,
                        "output_throughput_tok_s": 120.0,
                        "median_ttft_ms": 140.0,
                        "mean_tpot_ms": 8.2,
                        "p99_itl_ms": 8.8,
                        "idle_kv_cache_usage": 0.0125,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    s_leak = evaluate_screen(leaky_screen, None, task)
    assert not s_leak.passed
    assert any("leaked idle KV cache" in r for r in s_leak.reasons)

    cand_leaky = {
        label: [row.model_copy(update={"idle_kv_cache_usage": 0.02}) for row in rows]
        for label, rows in cand.items()
    }
    v_leak = evaluate_candidate(base, cand_leaky, healthy, task)  # type: ignore[arg-type]
    assert not v_leak.accepted
    assert any("leaked idle KV cache" in r for r in v_leak.reasons)


def test_fail_closed_cv_nan_null_chunked_and_missing_parity_guards(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    base = benchmark(tmp_path, "base-fc", 100.0)
    cand_ok = benchmark(tmp_path, "cand-fc", 108.0)

    # 1. `require_parity=True` rejects missing parity file on screen
    good_screen = benchmark_file(tmp_path, "cand-reqp", 95.0, labels=("in512_c1",))
    s_no_p = evaluate_screen(good_screen, None, task, require_parity=True)
    assert not s_no_p.passed
    assert any("parity report missing" in r for r in s_no_p.reasons)

    # 2. `chunked_schedule: null` or missing `top1_logit` fails closed
    null_sched = tmp_path / "parity-null-sched.json"
    null_sched.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "chunked_schedule": None,
                "cases": [
                    {
                        "name": "france_capital",
                        "single_vs_batched_first_mismatch": {
                            "token_index": 2,
                            "left_top2": {},
                            "right_top2": {"top1_logit": 15.0},
                        },
                    },
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    d_null = evaluate_candidate(base, cand_ok, null_sched, task)  # type: ignore[arg-type]
    assert not d_null.accepted
    assert any("chunked_schedule" in r for r in d_null.reasons)
    assert any("top1_logit" in r for r in d_null.reasons)

    # 3. Excessive round-to-round CV (`> max_tier_cv = 0.10`) is rejected
    noisy_cand = {
        label: [
            rows[0].model_copy(update={"output_throughput_tok_s": 80.0}),
            rows[1].model_copy(update={"output_throughput_tok_s": 115.0}),
            rows[2].model_copy(update={"output_throughput_tok_s": 150.0}),
            rows[3].model_copy(update={"output_throughput_tok_s": 90.0}),
        ]
        for label, rows in cand_ok.items()
    }
    d_cv = evaluate_candidate(base, noisy_cand, parity_report(tmp_path, 0, 1.0, "pcv.json"), task)  # type: ignore[arg-type]
    assert not d_cv.accepted
    assert any("CV" in r for r in d_cv.reasons)

    # 4. Non-positive / NaN throughput fails closed without math domain crash
    nan_cand = {
        label: [row.model_copy(update={"output_throughput_tok_s": float("nan")}) for row in rows]
        for label, rows in cand_ok.items()
    }
    d_nan = evaluate_candidate(base, nan_cand, parity_report(tmp_path, 0, 1.0, "pnan.json"), task)  # type: ignore[arg-type]
    assert not d_nan.accepted
    assert any("invalid" in r.lower() or "finite" in r.lower() for r in d_nan.reasons)


def test_evaluate_candidate_rejects_incomplete_tiers_repeats_and_unpaired_se_gate(
    tmp_path: Path,
) -> None:
    # Default XEngineRSITask requires 4 verify_tiers x 3 repeats; enable paired SE gate too.
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        min_paired_se_z=2.0,
    )
    parity = parity_report(tmp_path, 0, 1.0, "parity-complete.json")
    all_labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")

    def make_rows(
        labels: tuple[str, ...],
        repeats: tuple[int, ...],
        throughput: float,
    ) -> dict[str, list[object]]:
        rows = [
            {
                "label": label,
                "repeat": rep,
                "output_throughput_tok_s": throughput + rep * 0.5,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 20.0,
            }
            for label in labels
            for rep in repeats
        ]
        path = tmp_path / f"m-{len(labels)}-{len(repeats)}-{throughput}.json"
        path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
        return load_benchmark(path)  # type: ignore[return-value]

    # 1. Single tier + single repeat for both baseline and candidate must be rejected
    dec_sparse = evaluate_candidate(
        make_rows(("in512_c16",), (0,), 100.0),  # type: ignore[arg-type]
        make_rows(("in512_c16",), (0,), 120.0),  # type: ignore[arg-type]
        parity,
        task,
    )
    assert not dec_sparse.accepted
    assert any("baseline missing configured verify tier in512_c128" in r for r in dec_sparse.reasons)
    assert any("candidate missing configured verify tier in1024_c128" in r for r in dec_sparse.reasons)
    assert any("missing repeat(s) [1, 2, 3]" in r for r in dec_sparse.reasons)
    assert any("paired round statistics unavailable" in r for r in dec_sparse.reasons)

    # 2. All 4 tiers present, but missing 1 repeat on candidate -> rejected
    base_full = make_rows(all_labels, (0, 1, 2, 3), 100.0)
    cand_missing_rep = make_rows(all_labels, (0, 1, 2), 110.0)
    dec_missing_rep = evaluate_candidate(
        base_full,  # type: ignore[arg-type]
        cand_missing_rep,  # type: ignore[arg-type]
        parity,
        task,
    )
    assert not dec_missing_rep.accepted
    assert any("candidate in512_c16 missing repeat(s) [3]" in r for r in dec_missing_rep.reasons)

    # 3. Duplicate repeat index (e.g. [0, 0, 1, 2]) -> rejected
    dup_rows = [
        {
            "label": label,
            "repeat": rep,
            "output_throughput_tok_s": 110.0,
            "median_ttft_ms": 100.0,
            "mean_tpot_ms": 10.0,
            "p99_itl_ms": 20.0,
        }
        for label in all_labels
        for rep in (0, 0, 1, 2)
    ]
    dup_path = tmp_path / "cand-dup.json"
    dup_path.write_text(json.dumps({"tiers": dup_rows}), encoding="utf-8")
    dec_dup = evaluate_candidate(
        base_full,  # type: ignore[arg-type]
        load_benchmark(dup_path),
        parity,
        task,
    )
    assert not dec_dup.accepted
    assert any("duplicate repeat entries" in r for r in dec_dup.reasons)

    # 4. repeats=1 with min_paired_se_z > 0 cannot silently skip paired SE check
    task_r1_se = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        repeats=1,
        min_paired_se_z=2.0,
    )
    dec_r1_se = evaluate_candidate(
        make_rows(all_labels, (0,), 100.0),  # type: ignore[arg-type]
        make_rows(all_labels, (0,), 115.0),  # type: ignore[arg-type]
        parity,
        task_r1_se,
    )
    assert not dec_r1_se.accepted
    assert any("paired round statistics unavailable" in r for r in dec_r1_se.reasons)

    # 5. Complete 4 tiers x 4 repeats with consistent gain passes all checks
    cand_full = make_rows(all_labels, (0, 1, 2, 3), 110.0)
    dec_ok = evaluate_candidate(
        base_full,  # type: ignore[arg-type]
        cand_full,  # type: ignore[arg-type]
        parity,
        task,
    )
    assert dec_ok.accepted
    assert dec_ok.paired_lcb_2se is not None and dec_ok.paired_lcb_2se > 0.0


def test_gate_contract_write_and_verify_detects_post_hoc_relaxation(tmp_path: Path) -> None:
    ev = tmp_path / "evidence"
    locked_task = make_task(tmp_path, max_vram_used_mib=74000.0, min_geomean_gain=0.03)
    sha = write_gate_contract(locked_task, ev)
    assert verify_gate_contract(locked_task, ev, expected_sha256=sha) == sha

    relaxed_task = locked_task.model_copy(update={"max_vram_used_mib": 80000.0})
    with pytest.raises(RuntimeError, match="do not match pre-measurement locked gate contract"):
        verify_gate_contract(relaxed_task, ev, expected_sha256=sha)

    contract_path = ev / "gate-contract.json"
    tampered = json.loads(contract_path.read_text(encoding="utf-8"))
    tampered["contract"]["min_geomean_gain"] = 0.01
    contract_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="was modified"):
        verify_gate_contract(locked_task, ev, expected_sha256=sha)


def test_validate_monotonic_gate_contract_allows_tightening_and_blocks_relaxation(
    tmp_path: Path,
) -> None:
    strict_task = make_task(
        tmp_path,
        repeats=4,
        min_geomean_gain=0.03,
        min_paired_se_z=2.0,
        max_vram_used_mib=74000.0,
    )
    prev_contract, _ = build_gate_contract(strict_task)

    tighter_task = strict_task.model_copy(
        update={
            "repeats": 6,
            "min_geomean_gain": 0.04,
            "max_vram_used_mib": 70000.0,
        }
    )
    tighter_contract, _ = build_gate_contract(tighter_task)
    ok_tight, violations_tight = validate_monotonic_gate_contract(prev_contract, tighter_contract)
    assert ok_tight and not violations_tight

    relaxed_task = strict_task.model_copy(
        update={
            "repeats": 2,
            "min_geomean_gain": 0.015,
            "min_paired_se_z": 0.0,
            "max_vram_used_mib": None,
        }
    )
    relaxed_contract, _ = build_gate_contract(relaxed_task)
    ok_relax, violations_relax = validate_monotonic_gate_contract(prev_contract, relaxed_contract)
    assert not ok_relax
    assert any("repeats" in v for v in violations_relax)
    assert any("min_geomean_gain" in v for v in violations_relax)
    assert any("min_paired_se_z" in v for v in violations_relax)
    assert any("max_vram_used_mib" in v for v in violations_relax)


def test_p4_calibrated_screen_tightens_default_regression_floor_without_overriding_explicit(
    tmp_path: Path,
) -> None:
    # Historical defaults stay unchanged when screen_cv_threshold is not set or > 0.05.
    t_default = make_task(tmp_path)
    assert t_default.max_screen_throughput_regression == pytest.approx(0.02)

    t_loose_cv = make_task(tmp_path, screen_repeats=2, screen_cv_threshold=0.10)
    assert t_loose_cv.max_screen_throughput_regression == pytest.approx(0.02)

    # Enabling calibrated P4 low-noise screening (repeats >= 2, CV <= 0.05) tightens default to 0.01.
    t_cal = make_task(tmp_path, screen_repeats=2, screen_cv_threshold=0.05)
    assert t_cal.max_screen_throughput_regression == pytest.approx(0.01)

    # Explicit caller override is always respected.
    t_explicit = make_task(
        tmp_path,
        screen_repeats=2,
        screen_cv_threshold=0.05,
        max_screen_throughput_regression=0.025,
    )
    assert t_explicit.max_screen_throughput_regression == pytest.approx(0.025)

    # Verify a -1.96% tier regression (observed in real 8x6000D drill) is caught at screen under t_cal.
    base_path = tmp_path / "base-screen.json"
    cand_path = tmp_path / "cand-screen.json"
    base_path.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c32",
                        "repeat": r,
                        "output_throughput_tok_s": 1100.0 + r * 0.5,
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                    }
                    for r in (0, 1)
                ]
            }
        ),
        encoding="utf-8",
    )
    cand_path.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c32",
                        "repeat": r,
                        "output_throughput_tok_s": 1078.5 + r * 0.5,  # -1.95% regression, low CV
                        "median_ttft_ms": 100.0,
                        "mean_tpot_ms": 10.0,
                        "p99_itl_ms": 20.0,
                    }
                    for r in (0, 1)
                ]
            }
        ),
        encoding="utf-8",
    )
    parity = parity_report(tmp_path, 0, 1.0, "parity-p4-floor.json")
    dec = evaluate_screen(cand_path, parity, t_cal, baseline_metrics_path=base_path)
    assert not dec.passed
    assert any("regressed" in r and "-1.00%" in r for r in dec.reasons)



def test_fa4_final_gate_requires_new_execution_for_each_decision(tmp_path: Path) -> None:
    import math
    import struct

    from evolith.xengine.fa4_probe import challenge_inputs

    spec = {"entrypoint": "xengine_worker.attention:forward", "keys": 3}
    task = make_task(tmp_path, fa4_execution=spec)
    baseline = benchmark(tmp_path, "fa4-base", 100.0)
    candidate = benchmark(tmp_path, "fa4-candidate", 105.0, 102.0, 10.2, 20.5)
    parity = parity_report(tmp_path, 0, 1.0)
    sha = "a" * 64

    def decide(probe=None):
        return evaluate_candidate(
            baseline, candidate, parity, task, source_hash=sha, fa4_probe=probe
        )

    def cast(x, fmt):
        return struct.unpack(fmt, struct.pack(fmt, x))[0]

    saved = []

    def reference(request):
        assert request["source_hash"] == sha
        q, k, v = challenge_inputs(request["seed"], request["keys"])
        outputs = []
        for row in q:
            weights = [math.exp(sum(x * y for x, y in zip(row, key, strict=True)) * 0.125) for key in k]
            total = sum(weights)
            out = [cast(sum(x * y for x, y in zip(weights, col, strict=True)) / total, "e") for col in zip(*v, strict=True)]
            outputs.append([out, cast(math.log(total), "f")])
        response = dict(seed=request["seed"], source_hash=sha, outputs=outputs)
        saved.append(response)
        return response

    assert not decide().accepted
    assert decide(reference).accepted
    assert decide(reference).accepted
    assert saved[0]["seed"] != saved[1]["seed"]
    assert not decide(lambda req: saved[0]).accepted
    assert not decide(lambda req: saved[0] | {"seed": req["seed"]}).accepted
    assert not decide(lambda req: reference(req) | {"source_hash": "b" * 64}).accepted
    assert not decide(lambda req: reference(req) | {"outputs": []}).accepted
    assert not decide().accepted
    assert len(list(tmp_path.glob("fa4-execution-*.json"))) == 6


def test_fa4_execution_contract_is_pinned(tmp_path: Path) -> None:
    spec = {"entrypoint": "evokernels.sm120.attention:forward", "keys": 129}
    task = make_task(tmp_path, fa4_execution=spec)
    contract, sha = build_gate_contract(task)
    for changes in (
        {"fa4_execution": None},
        {"image": "changed"},
        {"fa4_execution": spec | {"keys": 128}},
        {"fa4_execution": spec | {"entrypoint": "xengine_worker.test:other"}},
    ):
        new, digest = build_gate_contract(
            make_task(tmp_path, **({"fa4_execution": spec} | changes))
        )
        assert sha != digest
        assert not validate_monotonic_gate_contract(contract, new)[0]
    for invalid in (
        {"keys": True},
        {"keys": 8193},
        {"entrypoint": "a.b:f"},
        {"entrypoint": "xengine_worker..a:f"},
    ):
        with pytest.raises(ValueError):
            make_task(tmp_path, fa4_execution=spec | invalid)

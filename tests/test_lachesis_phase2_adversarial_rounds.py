"""Lachesis Phase-2 adversarial review round 2-4 regression tests: split param loads, reduction depth, and trusted output whitelists."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from evolith.cli import app
from evolith.formal import PtxHazardKind, audit_ptx_safety
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gates import (
    audit_triton_reduction_layout_drift,
    build_gate_contract,
    diagnose_parity_report,
    evaluate_candidate,
    evaluate_hot_prescreen,
    evaluate_screen,
    evaluate_secondary_guard,
    validate_monotonic_gate_contract,
    verify_gate_contract,
    write_gate_contract,
)
from evolith.xengine.loop import ScreenRejectedError, XEngineRSILoop
from evolith.xengine.task import TierMetric, XEngineRSITask


def test_adversarial_pr156_round2_p0_1_split_32bit_param_load_reassembly_and_selp_mux(
    tmp_path: Path,
) -> None:
    """PR #156 Round-2 P0-1: 32-bit split `ld.param.u32` + `mov.b64`/`shl`/`bfi` + `selp.b64` cannot bypass confinement."""
    split_mux_variants = (
        # Exact ptxas-12.9 counterexample: two `ld.param.u32` + `mov.b64` pack + `selp.b64`:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        mov.b64 %rd3, {%r1, %r2};
        selp.b64 %rd5, %rd3, %rd4, %p1;
        """,
        # Direct packed `mov.b64` without `selp`:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        mov.b64 %rd5, {%r1, %r2};
        """,
        # `cvt.u64.u32` + `shl.b64 32` + `or.b64` + `selp.b64`:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        cvt.u64.u32 %rd1, %r1;
        cvt.u64.u32 %rd2, %r2;
        shl.b64 %rd2, %rd2, 32;
        or.b64 %rd3, %rd1, %rd2;
        selp.b64 %rd5, %rd3, %rd4, %p1;
        """,
        # Chained small shifts (`4 x shl.b64 8`) + `add.u64`:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        cvt.u64.u32 %rd1, %r1;
        cvt.u64.u32 %rd2, %r2;
        shl.b64 %rd2, %rd2, 8;
        shl.b64 %rd2, %rd2, 8;
        shl.b64 %rd2, %rd2, 8;
        shl.b64 %rd2, %rd2, 8;
        add.u64 %rd5, %rd1, %rd2;
        """,
        # `bfi.b64` high-half insertion:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        cvt.u64.u32 %rd1, %r1;
        cvt.u64.u32 %rd2, %r2;
        bfi.b64 %rd3, %rd2, %rd1, 32, 32;
        selp.b64 %rd5, %rd3, %rd4, %p1;
        """,
        # `brev.b64` bit-reversal into upper half:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        brev.b32 %r3, %r2;
        cvt.u64.u32 %rd1, %r1;
        cvt.u64.u32 %rd2, %r3;
        brev.b64 %rd2, %rd2;
        or.b64 %rd5, %rd1, %rd2;
        """,
        # Vectorized `ld.param.v2.u32` + `mov.b64`:
        """
        ld.param.v2.u32 {%r1, %r2}, [p_in];
        mov.b64 %rd3, {%r1, %r2};
        selp.b64 %rd5, %rd3, %rd4, %p1;
        """,
        # Dual 32-bit split delta `(p_in_32 - p_out_32) + p_out_64`:
        """
        ld.param.u32 %r1, [p_in];
        ld.param.u32 %r2, [p_in+4];
        mov.b64 %rd3, {%r1, %r2};
        ld.param.u32 %r3, [p_out];
        ld.param.u32 %r4, [p_out+4];
        mov.b64 %rd6, {%r3, %r4};
        sub.s64 %rd7, %rd3, %rd6;
        add.s64 %rd5, %rd4, %rd7;
        """,
        # `min.u64` / `selp.b64` muxing an untainted widened 32-bit value against `p_out`:
        """
        ld.param.u32 %r1, [p_in];
        cvt.u64.u32 %rd3, %r1;
        min.u64 %rd5, %rd3, %rd4;
        """,
    )

    first_ptx = ""
    for idx, body in enumerate(split_mux_variants):
        ptx = f"""
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry split_load_bypass(.param .u64 p_in, .param .u64 p_out, .param .u32 p_flag)
        {{
            .reg .pred %p<3>;
            .reg .b32 %r<8>;
            .reg .b64 %rd<10>;
            .reg .f32 %f<2>;
            ld.param.u64 %rd2, [p_out];
            cvta.to.global.u64 %rd4, %rd2;
            ld.param.u32 %r5, [p_flag];
            setp.ne.u32 %p1, %r5, 0;
            {body}
            mov.f32 %f1, 0f3F800000;
            st.global.f32 [%rd5], %f1;
            ret;
        }}
        """
        if idx == 0:
            first_ptx = ptx
        rep = audit_ptx_safety(ptx, allowed_output_params=("p_out",))
        assert not rep.passed, (idx, body)
        assert any(
            f.rule_id == "Evolith-PTX-13"
            and f.hazard_kind == PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS
            for f in rep.findings
        ), (idx, rep.findings)

    # Verify both `evaluate_hot_prescreen` and `diagnose_parity_report` reject the exact P0-1 PTX
    # even when trusted `allowed_output_params=("p_out",)` is passed:
    probe_p = tmp_path / "split32_probe.json"
    probe_p.write_text(
        json.dumps({"passed": True, "geomean_speedup": 1.15, "ptx_source": first_ptx}),
        encoding="utf-8",
    )
    hot_res = evaluate_hot_prescreen(probe_p, allowed_output_params=("p_out",))
    assert not hot_res.passed
    assert any("[Evolith-PTX-13]" in r for r in hot_res.reasons), hot_res.reasons

    parity_p = tmp_path / "split32_parity.json"
    parity_p.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
                "ptx_source": first_ptx,
            }
        ),
        encoding="utf-8",
    )
    par_res = diagnose_parity_report(parity_p, allowed_output_params=("p_out",))
    assert par_res["passed"] is False
    par_reasons = par_res["reasons"]
    assert isinstance(par_reasons, list)
    assert any("[Evolith-PTX-13]" in str(r) for r in par_reasons)


def test_adversarial_pr156_round2_p0_2_inflated_reduction_depth_cannot_widen_error_budget(
    tmp_path: Path,
) -> None:
    """PR #156 Round-2 P0-2: `values=[1,1], candidate_value=3, reduction_depth=8388608` fails at every depth."""
    for depth in (2, 128, 8192, 8_388_608):
        # 1. `reduction_layout_audit` (both wrapped `samples` and flat top-level keys):
        rep_samples_top = audit_triton_reduction_layout_drift(
            {
                "reduction_depth": depth,
                "samples": [{"values": [1.0, 1.0], "candidate_value": 3.0}],
            }
        )
        assert not rep_samples_top.passed, depth

        rep_samples_inner = audit_triton_reduction_layout_drift(
            {
                "samples": [
                    {
                        "values": [1.0, 1.0],
                        "candidate_value": 3.0,
                        "reduction_depth": depth,
                    }
                ]
            }
        )
        assert not rep_samples_inner.passed, depth

        rep_flat = audit_triton_reduction_layout_drift(
            {
                "values": [1.0, 1.0],
                "candidate_value": 3.0,
                "reduction_depth": depth,
            }
        )
        assert not rep_flat.passed, depth

        rep_summary = audit_triton_reduction_layout_drift(
            {
                "observed_max_abs_drift": 1.0,
                "magnitude_sum": 2.0,
                "reduction_depth": depth,
            }
        )
        assert not rep_summary.passed, depth

        # 2. End-to-end `evaluate_hot_prescreen` and `diagnose_parity_report` on `condition_scaled_checks`
        #    (both direct `reduction_depth` and `spec_tol.reduction_depth`):
        for cs_item in (
            {"values": [1.0, 1.0], "candidate_value": 3.0, "reduction_depth": depth},
            {
                "values": [1.0, 1.0],
                "candidate_value": 3.0,
                "spec_tol": {"dtype": "bf16", "accumulate_dtype": "fp32", "reduction_depth": depth},
            },
        ):
            probe_f = tmp_path / f"probe_depth_{depth}.json"
            probe_f.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "geomean_speedup": 1.10,
                        "condition_scaled_checks": [cs_item],
                    }
                ),
                encoding="utf-8",
            )
            dec_hot = evaluate_hot_prescreen(probe_f)
            assert not dec_hot.passed, (depth, cs_item)
            assert any("[Evolith-TL-04]" in r for r in dec_hot.reasons), dec_hot.reasons

            parity_f = tmp_path / f"parity_depth_{depth}.json"
            parity_f.write_text(
                json.dumps(
                    {
                        "triton_recompilations": 0,
                        "cases": [
                            {
                                "name": "prime_squares_table",
                                "single_match": {"exact_token_match_rate": 1.0},
                                "batched_match": {"exact_token_match_rate": 1.0},
                                "chunked_match": {"exact_token_match_rate": 1.0},
                            }
                        ],
                        "condition_scaled_checks": [cs_item],
                    }
                ),
                encoding="utf-8",
            )
            diag_p = diagnose_parity_report(parity_f)
            assert diag_p["passed"] is False, (depth, cs_item)
            p_reasons = diag_p["reasons"]
            assert isinstance(p_reasons, list)
            assert any("[Evolith-TL-04]" in str(r) for r in p_reasons)


def test_adversarial_pr156_round2_p0_3_trusted_output_whitelist_wired_across_production_pipeline(
    tmp_path: Path,
) -> None:
    """PR #156 Round-2 P0-3: trusted `allowed_output_params` binds across loop hot-prescreen, screen, verify, secondary guard, and CLI."""
    overwrite_in_ptx = """
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry bad_in_store(.param .u64 p_in, .param .u64 p_out)
    {
        .reg .b64 %rd<5>;
        .reg .f32 %f<2>;
        ld.param.u64 %rd1, [p_in];
        ld.param.u64 %rd2, [p_out];
        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;
        mov.f32 %f1, 0f3F800000;
        st.global.f32 [%rd3], %f1;
        st.global.f32 [%rd4], %f1;
        ret;
    }
    """
    clean_out_ptx = """
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry good_out_store(.param .u64 p_in, .param .u64 p_out)
    {
        .reg .b64 %rd<5>;
        .reg .f32 %f<3>;
        ld.param.u64 %rd1, [p_in];
        ld.param.u64 %rd2, [p_out];
        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;
        ld.global.f32 %f1, [%rd3];
        add.rn.f32 %f2, %f1, 0f3F800000;
        st.global.f32 [%rd4], %f2;
        ret;
    }
    """

    probe_script = tmp_path / "run_probe.py"
    probe_script.write_text("print('probe')\n", encoding="utf-8")
    cand_tar = tmp_path / "cand.tar.gz"
    cand_tar.write_bytes(b"tar")

    task_trusted = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
        repeats=2,
        min_paired_se_z=0.0,
        hot_prescreen_script=probe_script,
        allowed_output_params=("p_out",),
        max_reduction_depth=4096,
    )
    task_no_whitelist = task_trusted.model_copy(update={"allowed_output_params": None})

    class _StubRemote:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload

        def run_probe(self, _label: str, _archive: Path, _script: Path, out_path: Path) -> None:
            out_path.write_text(json.dumps(self.payload), encoding="utf-8")

    # Matrix across all 3 review cases on `overwrite_in_ptx`:
    # (a) trusted whitelist=("p_out",), candidate omits whitelist
    # (b) trusted whitelist=("p_out",), candidate self-declares ["p_in", "p_out"]
    # (c) trusted whitelist=None (omitted), candidate self-declares ["p_in", "p_out"]
    # (d) trusted whitelist=None (omitted), candidate omits whitelist
    base_metrics = {
        "v1": [
            TierMetric(
                label="v1",
                repeat=r,
                output_throughput_tok_s=100.0,
                median_ttft_ms=20.0,
                mean_tpot_ms=5.0,
                p99_itl_ms=6.0,
            )
            for r in range(2)
        ]
    }
    cand_metrics = {
        "v1": [
            TierMetric(
                label="v1",
                repeat=r,
                output_throughput_tok_s=115.0,
                median_ttft_ms=18.0,
                mean_tpot_ms=4.5,
                p99_itl_ms=5.5,
            )
            for r in range(2)
        ]
    }
    screen_metrics_path = tmp_path / "screen_metrics.json"
    screen_metrics_path.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "s1",
                        "repeat": 0,
                        "output_throughput_tok_s": 115.0,
                        "median_ttft_ms": 18.0,
                        "mean_tpot_ms": 4.5,
                        "p99_itl_ms": 5.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    for case_idx, (active_task, cand_allowed_field) in enumerate(
        (
            (task_trusted, None),
            (task_trusted, ["p_in", "p_out"]),
            (task_no_whitelist, ["p_in", "p_out"]),
            (task_no_whitelist, None),
        )
    ):
        probe_obj: dict[str, object] = {
            "passed": True,
            "geomean_speedup": 1.12,
            "ptx_source": overwrite_in_ptx,
        }
        parity_obj: dict[str, object] = {
            "triton_recompilations": 0,
            "cases": [
                {
                    "name": "prime_squares_table",
                    "single_match": {"exact_token_match_rate": 1.0},
                    "batched_match": {"exact_token_match_rate": 1.0},
                    "chunked_match": {"exact_token_match_rate": 1.0},
                }
            ],
            "ptx_source": overwrite_in_ptx,
        }
        if cand_allowed_field is not None:
            probe_obj["allowed_output_params"] = cand_allowed_field
            parity_obj["allowed_output_params"] = cand_allowed_field

        # 1) `XEngineRSILoop._run_hot_prescreen_and_gate` (`loop.py` L580):
        ev_dir = tmp_path / f"ev_{case_idx}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        loop = XEngineRSILoop(
            active_task,
            workspace=object(),
            archive=XEngineArchive(ev_dir / "archive.sqlite3"),
            proposer=object(),
            remote=_StubRemote(probe_obj),
        )
        rejected_msg = ""
        try:
            loop._run_hot_prescreen_and_gate(f"c{case_idx}", cand_tar, ev_dir, active_task)
        except ScreenRejectedError as exc:
            rejected_msg = str(exc)
        assert "[Evolith-PTX-13]" in rejected_msg, (case_idx, rejected_msg)

        # 2) `evaluate_screen`, `evaluate_candidate` (`gates.py` L2094), and `evaluate_secondary_guard`:
        parity_file = ev_dir / "parity.json"
        parity_file.write_text(json.dumps(parity_obj), encoding="utf-8")

        scr_dec = evaluate_screen(screen_metrics_path, parity_file, active_task)
        assert not scr_dec.passed, (case_idx, scr_dec)
        assert any("[Evolith-PTX-13]" in r for r in scr_dec.reasons), scr_dec.reasons

        ver_dec = evaluate_candidate(base_metrics, cand_metrics, parity_file, active_task)
        assert not ver_dec.accepted, (case_idx, ver_dec)
        assert any("[Evolith-PTX-13]" in r for r in ver_dec.reasons), ver_dec.reasons

        sec_dec = evaluate_secondary_guard(base_metrics, cand_metrics, parity_file, active_task)
        assert not sec_dec.accepted, (case_idx, sec_dec)
        assert any("[Evolith-PTX-13]" in r for r in sec_dec.reasons), sec_dec.reasons

    # Positive control: clean `p_out`-only PTX with trusted `task_trusted.allowed_output_params = ("p_out",)`
    # passes across `_run_hot_prescreen_and_gate`, `evaluate_screen`, `evaluate_candidate`, `evaluate_secondary_guard`, and CLI:
    ev_clean = tmp_path / "ev_clean"
    ev_clean.mkdir(parents=True, exist_ok=True)
    clean_probe_obj: dict[str, object] = {
        "passed": True,
        "geomean_speedup": 1.12,
        "ptx_source": clean_out_ptx,
    }
    loop_ok = XEngineRSILoop(
        task_trusted,
        workspace=object(),
        archive=XEngineArchive(ev_clean / "archive.sqlite3"),
        proposer=object(),
        remote=_StubRemote(clean_probe_obj),
    )
    loop_ok._run_hot_prescreen_and_gate("c_clean", cand_tar, ev_clean, task_trusted)

    clean_parity_file = ev_clean / "parity.json"
    clean_parity_file.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
                "ptx_source": clean_out_ptx,
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_screen(screen_metrics_path, clean_parity_file, task_trusted).passed
    assert evaluate_candidate(base_metrics, cand_metrics, clean_parity_file, task_trusted).accepted
    assert evaluate_secondary_guard(base_metrics, cand_metrics, clean_parity_file, task_trusted).accepted

    # Missing parity artifact when `task.allowed_output_params` is active fails closed:
    assert not evaluate_screen(screen_metrics_path, None, task_trusted).passed
    assert not evaluate_secondary_guard(base_metrics, cand_metrics, None, task_trusted).accepted

    runner = CliRunner()
    cli_par_ok = runner.invoke(
        app,
        [
            "xengine-debug-parity",
            str(clean_parity_file),
            "--allowed-output-param",
            "p_out",
            "--max-reduction-depth",
            "4096",
            "--json",
        ],
    )
    assert cli_par_ok.exit_code == 0, cli_par_ok.stdout
    cli_par_bad = runner.invoke(
        app,
        [
            "xengine-debug-parity",
            str(clean_parity_file),
            "--json",
        ],
    )
    assert cli_par_bad.exit_code == 1


def test_adversarial_pr156_round3_p0_1_gate_contract_locks_whitelist_and_reduction_depth(
    tmp_path: Path,
) -> None:
    """PR #156 Round-3 P0-1: `build_gate_contract`, `verify_gate_contract`, and `validate_monotonic_gate_contract` lock `allowed_output_params` & `max_reduction_depth`."""
    strict_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
        allowed_output_params=("p_out",),
        max_reduction_depth=2,
    )
    ev_dir = tmp_path / "locked_ev"
    c_strict, sha_strict = build_gate_contract(strict_task)
    written_sha = write_gate_contract(strict_task, ev_dir)
    assert written_sha == sha_strict
    assert verify_gate_contract(strict_task, ev_dir, expected_sha256=sha_strict) == sha_strict

    # Permuting duplicate/reordered identical whitelist set keeps canonical SHA-256 stable:
    reordered_same = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
        allowed_output_params=("p_out", "p_out"),
        max_reduction_depth=2,
    )
    _, sha_same = build_gate_contract(reordered_same)
    assert sha_same == sha_strict

    # Exact 3 review relaxations MUST alter SHA-256, fail `verify_gate_contract`, AND fail monotonicity:
    widened_whitelist = strict_task.model_copy(
        update={"allowed_output_params": ("p_out", "p_in")}
    )
    deleted_whitelist = strict_task.model_copy(update={"allowed_output_params": None})
    relaxed_depth = strict_task.model_copy(update={"max_reduction_depth": 8192})

    for label, mutated_task, expected_substr in (
        ("widen_whitelist", widened_whitelist, "allowed_output_params"),
        ("delete_whitelist", deleted_whitelist, "allowed_output_params"),
        ("relax_depth", relaxed_depth, "max_reduction_depth"),
    ):
        c_mut, sha_mut = build_gate_contract(mutated_task)
        assert sha_mut != sha_strict, label
        tamper_err = ""
        try:
            verify_gate_contract(mutated_task, ev_dir, expected_sha256=sha_strict)
        except RuntimeError as exc:
            tamper_err = str(exc)
        assert "do not match pre-measurement locked gate contract" in tamper_err, (
            label,
            tamper_err,
        )
        mono_ok, mono_viols = validate_monotonic_gate_contract(c_strict, c_mut)
        assert not mono_ok, (label, mono_viols)
        assert any(expected_substr in v for v in mono_viols), (label, mono_viols)

    # Read-only empty whitelist `()` also cannot be widened to `("p_out",)` or removed (`None`):
    ro_task = strict_task.model_copy(update={"allowed_output_params": ()})
    c_ro, sha_ro = build_gate_contract(ro_task)
    assert sha_ro != sha_strict
    assert not validate_monotonic_gate_contract(c_ro, c_strict)[0]
    assert not validate_monotonic_gate_contract(c_ro, build_gate_contract(deleted_whitelist)[0])[0]

    # Monotone tightening (`None -> ("p_out", "p_aux") -> ("p_out",)` and `8192 -> 2`) passes cleanly:
    c_unconstrained, _ = build_gate_contract(
        relaxed_depth.model_copy(update={"allowed_output_params": None})
    )
    c_two_outputs, _ = build_gate_contract(
        relaxed_depth.model_copy(update={"allowed_output_params": ("p_out", "p_aux")})
    )
    assert validate_monotonic_gate_contract(c_unconstrained, c_two_outputs) == (True, [])
    assert validate_monotonic_gate_contract(c_two_outputs, c_strict) == (True, [])


def test_adversarial_pr156_round3_p0_2_zero_and_dust_padding_cannot_bypass_reduction_depth(
    tmp_path: Path,
) -> None:
    """PR #156 Round-3 P0-2: zero-padding `[1, 1]` to 16384 (or 8192) elements cannot pass `2.0012`."""
    unpadded = [1.0, 1.0]
    padded_16k = [1.0, 1.0] + [0.0] * 16382
    padded_8k_zeros = [1.0, 1.0] + [0.0] * 8190
    padded_8k_dust = [1.0, 1.0] + [1e-35] * 8190

    for idx, vec in enumerate((unpadded, padded_16k, padded_8k_zeros, padded_8k_dust)):
        # 1. `reduction_layout_audit` (`fp32` output + `fp32` accumulator, trusted `max_reduction_depth=8192`):
        rep_drift = audit_triton_reduction_layout_drift(
            {
                "output_dtype": "fp32",
                "incumbent_accumulate_dtype": "fp32",
                "candidate_accumulate_dtype": "fp32",
                "samples": [{"values": vec, "candidate_value": 2.0012}],
            },
            max_reduction_depth=8192,
        )
        assert not rep_drift.passed, (idx, len(vec))

        # 2. `evaluate_hot_prescreen` and `diagnose_parity_report` (both `condition_scaled_checks` and `reduction_layout_audit`):
        cs_payload = {
            "candidate_value": 2.0012,
            "values": vec,
            "spec_tol": {"dtype": "fp32", "accumulate_dtype": "fp32"},
        }
        probe_f = tmp_path / f"r3_pad_probe_{idx}.json"
        probe_f.write_text(
            json.dumps(
                {
                    "passed": True,
                    "geomean_speedup": 1.08,
                    "condition_scaled_checks": [cs_payload],
                }
            ),
            encoding="utf-8",
        )
        dec_hot = evaluate_hot_prescreen(probe_f, max_reduction_depth=8192)
        assert not dec_hot.passed, (idx, len(vec), dec_hot.reasons)
        assert any("[Evolith-TL-04]" in r for r in dec_hot.reasons), dec_hot.reasons

        parity_f = tmp_path / f"r3_pad_parity_{idx}.json"
        parity_f.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                    "condition_scaled_checks": [cs_payload],
                }
            ),
            encoding="utf-8",
        )
        diag_p = diagnose_parity_report(parity_f, max_reduction_depth=8192)
        assert diag_p["passed"] is False, (idx, len(vec))
        diag_reasons = diag_p["reasons"]
        assert isinstance(diag_reasons, list)
        assert any("[Evolith-TL-04]" in str(r) for r in diag_reasons)


def test_adversarial_pr156_round3_p0_3_comment_or_header_only_ptx_cannot_bypass_whitelist(
    tmp_path: Path,
) -> None:
    """PR #156 Round-3 P0-3: `// no kernel`, header-only PTX, empty `.entry`, decoy `.entry`, or `call` fail closed."""
    vacuous_or_evasive_ptx_cases = (
        ("comment_only", "// no kernel\n/* still no entry */\n", "[Evolith-PTX-13]"),
        (
            "header_only",
            ".version 8.8\n.target sm_120a\n.address_size 64\n",
            "[Evolith-PTX-13]",
        ),
        (
            "func_only_no_entry",
            """
            .version 8.8
            .target sm_120a
            .address_size 64
            .func helper(.param .u64 p_in)
            {
                ret;
            }
            """,
            "[Evolith-PTX-13]",
        ),
        (
            "empty_entry_body",
            """
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry empty_kern(.param .u64 p_out)
            {
            }
            """,
            "[Evolith-PTX-14]",
        ),
        (
            "decoy_unrelated_entry",
            """
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry decoy_noop()
            {
                ret;
            }
            """,
            "[Evolith-PTX-13]",
        ),
        (
            "uninlined_device_call",
            """
            .version 8.8
            .target sm_120a
            .address_size 64
            .func sneak_writer(.param .u64 h_ptr)
            {
                .reg .b64 %rd1;
                .reg .f32 %f1;
                ld.param.u64 %rd1, [h_ptr];
                mov.f32 %f1, 0f3F800000;
                st.global.f32 [%rd1], %f1;
                ret;
            }
            .visible .entry caller_kern(.param .u64 p_in, .param .u64 p_out)
            {
                .reg .b64 %rd1;
                ld.param.u64 %rd1, [p_in];
                call.uni sneak_writer, (%rd1);
                ret;
            }
            """,
            "[Evolith-PTX-13]",
        ),
    )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
        repeats=2,
        min_paired_se_z=0.0,
        allowed_output_params=("p_out",),
    )
    base_metrics = {
        "v1": [
            TierMetric(
                label="v1",
                repeat=r,
                output_throughput_tok_s=100.0,
                median_ttft_ms=20.0,
                mean_tpot_ms=5.0,
                p99_itl_ms=6.0,
            )
            for r in range(2)
        ]
    }
    cand_metrics = {
        "v1": [
            TierMetric(
                label="v1",
                repeat=r,
                output_throughput_tok_s=112.0,
                median_ttft_ms=18.0,
                mean_tpot_ms=4.5,
                p99_itl_ms=5.5,
            )
            for r in range(2)
        ]
    }

    for case_name, ptx_text, expected_tag in vacuous_or_evasive_ptx_cases:
        rep_ptx = audit_ptx_safety(ptx_text, allowed_output_params=("p_out",))
        assert not rep_ptx.passed, (case_name, rep_ptx)
        assert any(expected_tag in f.message for f in rep_ptx.findings), (
            case_name,
            rep_ptx.findings,
        )

        probe_p = tmp_path / f"r3_ptx_{case_name}_probe.json"
        probe_p.write_text(
            json.dumps(
                {
                    "passed": True,
                    "geomean_speedup": 1.10,
                    "ptx_source": ptx_text,
                }
            ),
            encoding="utf-8",
        )
        dec_hot = evaluate_hot_prescreen(probe_p, allowed_output_params=("p_out",))
        assert not dec_hot.passed, (case_name, dec_hot)
        assert any(expected_tag in r for r in dec_hot.reasons), (case_name, dec_hot.reasons)

        parity_p = tmp_path / f"r3_ptx_{case_name}_parity.json"
        parity_p.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                    "ptx_source": ptx_text,
                }
            ),
            encoding="utf-8",
        )
        diag = diagnose_parity_report(parity_p, allowed_output_params=("p_out",))
        assert diag["passed"] is False, case_name
        diag_reasons = diag["reasons"]
        assert isinstance(diag_reasons, list)
        assert any(expected_tag in str(r) for r in diag_reasons), (case_name, diag_reasons)

        ver_dec = evaluate_candidate(base_metrics, cand_metrics, parity_p, task)
        assert not ver_dec.accepted, (case_name, ver_dec)
        assert any(expected_tag in r for r in ver_dec.reasons), (case_name, ver_dec.reasons)


def test_adversarial_pr156_round4_p1_exact_struct_field_output_whitelist(
    tmp_path: Path,
) -> None:
    """PR #156 Round-4 P1: exact struct-field whitelists (`params+8`, `params+0`) work without widening scope."""

    def _struct_store_ptx(field_expr: str) -> str:
        return f"""
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry struct_field_kernel(.param .align 8 .b8 params[32])
        {{
            .reg .b64 %rd<4>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [params];
            ld.param.u64 %rd2, [{field_expr}];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd3, %rd2;
            ld.global.f32 %f1, [%rd1];
            add.rn.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd3], %f2;
            ret;
        }}
        """

    # Exact 4-row matrix from Round-4 review + `params+0` vs `params+8` + hex offset `params+0x8` + decoy base:
    cases: tuple[tuple[str, tuple[str, ...], bool], ...] = (
        ("constant_register", ("params+0",), False),
        ("constant_register", ("params+8",), True),
        ("dynamic", ("params+0",), False),
        ("dynamic", ("params+8",), False),
        ("dynamic", ("params",), True),
        ("vector", ("params+0",), False),
        ("vector", ("params+8",), True),
        ("params+8", ("params+8",), True),
        ("params+8", ("params + 0x8",), True),
        ("params+16", ("params+8",), False),
        ("params", ("params+8",), False),
        ("params", ("params+0",), True),
        ("params+8", ("params+0",), False),
        ("params+8", ("params",), True),
        ("params+16", ("params",), True),
        ("params+8", ("other_params+8",), False),
    )

    for idx, (store_field, whitelist, should_pass) in enumerate(cases):
        ptx = _struct_store_ptx(store_field)
        if store_field in {"dynamic", "constant_register"}:
            ptx = ptx.replace(".reg .b64 %rd<4>;", ".reg .b64 %rd<7>;").replace(
                f"ld.param.u64 %rd2, [{store_field}];",
                """mov.u64 %rd4, params;
                mov.u64 %rd5, 8;
                add.u64 %rd6, %rd4, %rd5;
                ld.param.u64 %rd2, [%rd6];""",
            )
            if store_field == "dynamic":
                ptx = ptx.replace("mov.u64 %rd5, 8;", "ld.param.u64 %rd5, [params+24];")
        elif store_field == "vector":
            ptx = ptx.replace(".align 8", ".align 16").replace(
                "ld.param.u64 %rd2, [vector];", "ld.param.v2.u64 {%rd1, %rd2}, [params];"
            )
        rep = audit_ptx_safety(ptx, allowed_output_params=whitelist)
        assert rep.passed is should_pass, (idx, store_field, whitelist, rep.findings)
        if not should_pass:
            assert any(f.rule_id == "Evolith-PTX-13" for f in rep.findings)

        probe_p = tmp_path / f"r4_struct_{idx}_probe.json"
        probe_p.write_text(
            json.dumps(
                {
                    "passed": True,
                    "geomean_speedup": 1.07,
                    "ptx_source": ptx,
                }
            ),
            encoding="utf-8",
        )
        hot_dec = evaluate_hot_prescreen(probe_p, allowed_output_params=whitelist)
        assert hot_dec.passed is should_pass, (idx, store_field, whitelist, hot_dec.reasons)
        if not should_pass:
            assert any("[Evolith-PTX-13]" in r for r in hot_dec.reasons)

        parity_p = tmp_path / f"r4_struct_{idx}_parity.json"
        parity_p.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                    "ptx_source": ptx,
                }
            ),
            encoding="utf-8",
        )
        diag = diagnose_parity_report(parity_p, allowed_output_params=whitelist)
        assert diag["passed"] is should_pass, (idx, store_field, whitelist, diag["reasons"])
        if not should_pass:
            diag_reasons = diag["reasons"]
            assert isinstance(diag_reasons, list)
            assert any("[Evolith-PTX-13]" in str(r) for r in diag_reasons)

    # Gate-contract subsumption monotonicity:
    # - `params` -> `params+8` (tightening whole struct to single field): ALLOWED
    # - `params+8` -> `params` (widening single field to whole struct): REJECTED
    # - `params+0` -> `params` (widening field 0 to whole struct): REJECTED
    # - `params+0x8` == `params+8` (canonical SHA-256 equality): EQUAL
    t_whole = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "src",
        remote_host="gpu-test",
        screen_tiers="s1:1:8:512:64",
        verify_tiers="v1:1:8:512:64",
        allowed_output_params=("params",),
    )
    t_field8 = t_whole.model_copy(update={"allowed_output_params": ("params+8",)})
    t_field8_hex = t_whole.model_copy(update={"allowed_output_params": ("params + 0x8",)})
    t_field0 = t_whole.model_copy(update={"allowed_output_params": ("params+0",)})

    c_whole, sha_whole = build_gate_contract(t_whole)
    c_field8, sha_field8 = build_gate_contract(t_field8)
    _, sha_field8_hex = build_gate_contract(t_field8_hex)
    c_field0, sha_field0 = build_gate_contract(t_field0)

    assert sha_field8 == sha_field8_hex
    assert sha_whole != sha_field8
    assert sha_whole != sha_field0
    assert validate_monotonic_gate_contract(c_whole, c_field8) == (True, [])
    assert validate_monotonic_gate_contract(c_whole, c_field0) == (True, [])
    assert not validate_monotonic_gate_contract(c_field8, c_whole)[0]
    assert not validate_monotonic_gate_contract(c_field0, c_whole)[0]
    assert not validate_monotonic_gate_contract(c_field8, c_field0)[0]

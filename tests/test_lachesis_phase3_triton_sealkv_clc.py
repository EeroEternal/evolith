"""Adversarial & calibration regression suite for Lachesis Phase 3 (`PTX-15`, `TL-06`, `Drift-04`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.topology import PrecisionTrack
from evolith.formal import (
    PtxHazardKind,
    audit_formal_surface_completeness,
    audit_ptx_safety,
    build_triton_evolution_audit_bundle,
    discover_compiled_ptx_artifact,
    extract_triton_kernel_reduction_spec,
    verify_sealkv_split_attention_merge,
)
from evolith.xengine.gates import diagnose_parity_report, evaluate_hot_prescreen
from evolith.xengine.tree_search import SurgicalRepairCategory, classify_surgical_repair_reason


def _round_to_bf16(x: float) -> float:
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    round_bias = 0x7FFF + ((bits >> 16) & 1)
    bf_bits = ((bits + round_bias) >> 16) << 16
    return float(struct.unpack(">f", struct.pack(">I", bf_bits))[0])


def test_formal_surface_ledger_covers_phase3_rules() -> None:
    rep = audit_formal_surface_completeness()
    assert rep.passed, rep.violations
    assert PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL.value in rep.covered_ptx_hazards


def test_clc_e4_clcpred_handle_provenance_accepts_clean_and_rejects_adversarial_guards() -> None:
    clean_scoped_clc_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry clc_clean_persistent(.param .u64 p_out)
    {
        .reg .pred %p<8>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<8>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar], 1;
        bar.sync 0;
        mov.b32 %r10, 0;

    L_TILE:
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 16;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
        {
            .reg .pred P1;
        LAB_WAIT:
            mbarrier.try_wait.parity.shared.b64 P1, [mbar], %r10;
            @P1 bra DONE;
            bra LAB_WAIT;
        DONE:
        }
        ld.shared.v2.b64 {%rd1, %rd2}, [resp];
        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p2, %clc_h;
        }
        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            mov.b32 %r2, 0;
            @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        }
        fence.proxy.async.shared::cta;
        xor.b32 %r10, %r10, 1;
        @%p2 bra L_TILE;

        ld.param.u64 %rd3, [p_out];
        st.global.u32 [%rd3], %r2;
        ret;
    }
    """
    rep_clean = audit_ptx_safety(clean_scoped_clc_ptx, allowed_output_params=("p_out",))
    assert rep_clean.passed, rep_clean.findings

    # Clean branch-dominated `get_first_ctaid` (`@!%p2 bra L_EXIT` before unpredicated `get_first_ctaid`):
    clean_branch_clc_ptx = clean_scoped_clc_ptx.replace(
        "@%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;",
        "@!%p2 bra L_EXIT;\n            clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;",
    ).replace(
        "ld.param.u64 %rd3, [p_out];",
        "L_EXIT:\n        ld.param.u64 %rd3, [p_out];",
    )
    rep_branch_clean = audit_ptx_safety(clean_branch_clc_ptx, allowed_output_params=("p_out",))
    assert rep_branch_clean.passed, rep_branch_clean.findings

    # Adversarial variants of `E4-clcpred` (`CUTLASS #3937` fallthrough, inverted predicate, fake predicate, wrong handle, stale overwritten handle):
    adversarial_decode_blocks = (
        # 1. CUTLASS #3937: `@%p2 bra CANCELED; get_first_ctaid` on failed fallthrough path:
        """
        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            @%p2 bra L_CANCELED;
            clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        L_CANCELED:
        }
        """,
        # 2. Inverted `@!%p2` predicate:
        """
        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            @!%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        }
        """,
        # 3. Unrelated tautological predicate `@%p5`:
        """
        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            setp.eq.u32 %p5, 1, 1;
            @%p5 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        }
        """,
        # 4. Handle mismatch (`%p2` checked `{%rd1, %rd2}`, `get_first_ctaid` queries `{%rd4, %rd5}`):
        """
        {
            .reg .b128 %clc_other;
            mov.u64 %rd4, 0;
            mov.u64 %rd5, 0;
            mov.b128 %clc_other, {%rd4, %rd5};
            @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_other;
        }
        """,
        # 5. Stale predicate after underlying word `%rd1` is overwritten:
        """
        {
            .reg .b128 %clc_h;
            mov.u64 %rd1, 0;
            mov.b128 %clc_h, {%rd1, %rd2};
            @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        }
        """,
    )
    target_block = """        {
            .reg .b128 %clc_h;
            mov.b128 %clc_h, {%rd1, %rd2};
            mov.b32 %r2, 0;
            @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %clc_h;
        }"""
    for idx, bad_block in enumerate(adversarial_decode_blocks):
        bad_ptx = clean_scoped_clc_ptx.replace(target_block, bad_block)
        rep = audit_ptx_safety(bad_ptx, allowed_output_params=("p_out",))
        assert not rep.passed, (idx, bad_block)
        assert any(f.rule_id == "Evolith-PTX-06" for f in rep.findings), (idx, rep.findings)


def test_ptx15_clc_async_response_multicast_exit_and_post_failure_retry() -> None:
    # 1. Unawaited response read (including partial `[resp+8]`, generic `cvta.to.shared` + `ld.b128`, `selp` alias, and `bar.sync` / one-shot wait):
    for idx, wait_and_load in enumerate(
        (
            "ld.shared.b128 %rq0, [resp];",
            "ld.shared.u64 %rd1, [resp+8];\n        mov.b128 %rq0, {%rd1, %rd1};",
            "cvta.to.shared.u64 %rd6, resp;\n        ld.b128 %rq0, [%rd6];",
            "mov.u32 %r4, resp;\n        mov.u32 %r5, resp_alt;\n        setp.eq.u32 %p4, 1, 1;\n        selp.u32 %r6, %r4, %r5, %p4;\n        ld.shared.b128 %rq0, [%r6];",
            "bar.sync 0;\n        ld.shared.b128 %rq0, [resp];",
            "mbarrier.try_wait.parity.shared.b64 %p3, [mbar], 0;\n        @!%p3 bra L_SKIP_EXIT;\n        ld.shared.b128 %rq0, [resp];",
        )
    ):
        ptx = f"""
        .version 8.8
        .target sm_103a
        .address_size 64

        .visible .entry clc_unawaited_read_{idx}()
        {{
            .reg .pred %p<8>;
            .reg .b32 %r<12>;
            .reg .b64 %rd<8>;
            .reg .b128 %rq<2>;
            .shared .align 16 .b8 resp[16];
            .shared .align 16 .b8 resp_alt[16];
            .shared .align 8 .b64 mbar;

            elect.sync %r0|%p0, -1;
            @%p0 mbarrier.init.shared::cta.b64 [mbar], 1;
            bar.sync 0;
            elect.sync %r1|%p1, -1;
            @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 16;
            @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
            {wait_and_load}
        L_SKIP_EXIT:
            ret;
        }}
        """
        rep = audit_ptx_safety(ptx)
        assert not rep.passed, (idx, wait_and_load)
        assert any(
            f.rule_id == "Evolith-PTX-15"
            and f.hazard_kind == PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL
            for f in rep.findings
        ), (idx, rep.findings)

    # 2. Unawaited double `try_cancel` overwriting `[resp]` vs clean 2-stage pipelined `[resp0]`/`[resp1]`:
    overwrite_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry clc_double_overwrite()
    {
        .reg .pred %p<6>;
        .reg .b32 %r<6>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar0;
        .shared .align 8 .b64 mbar1;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar0], 1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar1], 1;
        bar.sync 0;
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar0], 16;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar0];
        @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar1], 16;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar1];
        ret;
    }
    """
    rep_ov = audit_ptx_safety(overwrite_ptx)
    assert not rep_ov.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_ov.findings)

    # 3. Multicast `try_cancel` exiting in-flight without wait vs waiting before exit:
    multicast_bad_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry clc_mcast_exit_bad()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb], 16;
        barrier.cluster.arrive.release;
        barrier.cluster.wait.acquire;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [resp], [mb];
        ret;
    }
    """
    rep_mcast_bad = audit_ptx_safety(multicast_bad_ptx)
    assert not rep_mcast_bad.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_mcast_bad.findings)

    multicast_clean_ptx = multicast_bad_ptx.replace(
        "ret;",
        "LW:\n        mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p2, [mb], 0;\n        @!%p2 bra LW;\n        barrier.cluster.arrive.release;\n        barrier.cluster.wait.acquire;\n        ret;",
    )
    rep_mcast_clean = audit_ptx_safety(multicast_clean_ptx)
    assert rep_mcast_clean.passed, rep_mcast_clean.findings

    # 4. Re-issuing `try_cancel` after observed failure (`PTX S:30378-30379`):
    retry_after_fail_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry clc_retry_after_failure()
    {
        .reg .pred %p<6>;
        .reg .b32 %r<6>;
        .reg .b128 %rq<2>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar], 1;
        bar.sync 0;
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 16;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
    W0:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [mbar], 0;
        @!%p2 bra W0;
        ld.shared.b128 %rq0, [resp];
        fence.proxy.async.shared::cta;
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %rq0;
        @%p3 bra L_END;
        @%p1 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 16;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
    W1:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p4, [mbar], 1;
        @!%p4 bra W1;
    L_END:
        ret;
    }
    """
    rep_retry_fail = audit_ptx_safety(retry_after_fail_ptx)
    assert not rep_retry_fail.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_retry_fail.findings)


def test_ptx15_weak_mbarrier_inval_dq1_and_live_mbarrier_store_t825() -> None:
    # 1. Exact Lachesis open-fault `mbarrier-inval-after-oneshot-test-wait-races` vs `-repaired`:
    oneshot_inval_bad = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry oneshot_inval_bad()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        mbarrier.test_wait.parity.shared::cta.b64 %p1, [mb], 0;
        @%p1 mbarrier.inval.shared::cta.b64 [mb];
        ret;
    }
    """
    rep_bad = audit_ptx_safety(oneshot_inval_bad)
    assert not rep_bad.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_bad.findings)

    # Adversarial forward-branching one-shot query (`@!%p1 bra L_DONE` without retry loop):
    oneshot_forward_branch_bad = oneshot_inval_bad.replace(
        "@%p1 mbarrier.inval.shared::cta.b64 [mb];",
        "@!%p1 bra L_DONE;\n        mbarrier.inval.shared::cta.b64 [mb];\n    L_DONE:",
    )
    rep_fwd_bad = audit_ptx_safety(oneshot_forward_branch_bad)
    assert not rep_fwd_bad.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_fwd_bad.findings)

    # Repaired retry-loop twin passes:
    repaired_inval_clean = oneshot_inval_bad.replace(
        "mbarrier.test_wait.parity.shared::cta.b64 %p1, [mb], 0;\n        @%p1 mbarrier.inval.shared::cta.b64 [mb];",
        "LW:\n        mbarrier.test_wait.parity.shared::cta.b64 %p1, [mb], 0;\n        @!%p1 bra LW;\n        @%p1 mbarrier.inval.shared::cta.b64 [mb];",
    )
    rep_repaired = audit_ptx_safety(repaired_inval_clean)
    assert rep_repaired.passed, rep_repaired.findings

    # 2. Live mbarrier reused for `st.shared` / generic `st.u32` without `mbarrier.inval` (`Lachesis T825`):
    for store_line in (
        "st.shared.u64 [mb], 0;",
        "st.shared.u32 [mb+4], 0;",
        "cvta.to.shared.u64 %rd1, mb;\n        st.u32 [%rd1+4], 0;",
    ):
        t825_bad = f"""
        .version 8.8
        .target sm_103a
        .address_size 64

        .visible .entry live_mbar_reuse_bad()
        {{
            .reg .pred %p<4>;
            .reg .b32 %r<4>;
            .reg .b64 %rd<4>;
            .shared .align 8 .b64 mb;

            elect.sync %r0|%p0, -1;
            @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
            bar.sync 0;
            mbarrier.arrive.shared::cta.b64 _, [mb];
        LW:
            mbarrier.try_wait.parity.shared::cta.b64 %p1, [mb], 0;
            @!%p1 bra LW;
            {store_line}
            ret;
        }}
        """
        rep_t825 = audit_ptx_safety(t825_bad)
        assert not rep_t825.passed, store_line
        assert any(f.rule_id == "Evolith-PTX-15" for f in rep_t825.findings)

    # Clean reuse AFTER `mbarrier.inval`:
    t825_clean = """
    .version 8.8
    .target sm_103a
    .address_size 64

    .visible .entry live_mbar_reuse_clean()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        mbarrier.arrive.shared::cta.b64 _, [mb];
    LW:
        mbarrier.try_wait.parity.shared::cta.b64 %p1, [mb], 0;
        @!%p1 bra LW;
        bar.sync 0;
        mbarrier.inval.shared::cta.b64 [mb];
        st.shared.u64 [mb], 0;
        ret;
    }
    """
    rep_t825_clean = audit_ptx_safety(t825_clean)
    assert rep_t825_clean.passed, rep_t825_clean.findings


def test_sealkv_split_attention_merge_contract_and_adversarial_counterexamples(
    tmp_path: Path,
) -> None:
    # 1. Exact Lachesis `SealKV/Sample.lean` 5-piece merge (`LSE = [0, 1, -inf, 2, 3]`, `exact = 11/15`):
    exact_val = 11.0 / 15.0
    bf16_val = _round_to_bf16(exact_val)
    rep_sample = verify_sealkv_split_attention_merge(
        split_lses=[0.0, 1.0, -math.inf, 2.0, 3.0],
        split_outputs=[[1.0, -2.0], [-1.0, 2.0], [12345.0, -9999.0], [1.0, -2.0], [1.0, -2.0]],
        candidate_output=[bf16_val, _round_to_bf16(-2.0 * exact_val)],
        candidate_lse=math.log2(15.0),
        max_lse_spread=32.0,
    )
    assert rep_sample.passed, rep_sample.violations
    assert rep_sample.effective_active_splits == 4
    assert math.isclose(rep_sample.exact_output[0], exact_val, rel_tol=0.0, abs_tol=1e-15)

    # 2. Two-scalar `(split_maxes, split_sums)` in base-e (`log_base="exp"`), normalized & unnormalized:
    m0, l0, o0 = 10.0, 2.0, [0.5, -1.5]
    m1, l1, o1 = 11.0, 3.0, [1.5, 0.5]
    w0 = l0 * math.exp(m0 - m1)
    w1 = l1
    ex0 = (w0 * o0[0] + w1 * o1[0]) / (w0 + w1)
    ex1 = (w0 * o0[1] + w1 * o1[1]) / (w0 + w1)
    ex_lse = m1 + math.log(w0 + w1)
    rep_exp_norm = verify_sealkv_split_attention_merge(
        split_maxes=[m0, m1, -math.inf],
        split_sums=[l0, l1, 0.0],
        split_outputs=[o0, o1, [0.0, 0.0]],
        candidate_output=[_round_to_bf16(ex0), _round_to_bf16(ex1)],
        candidate_lse=ex_lse,
        log_base="exp",
        partials_normalized=True,
    )
    assert rep_exp_norm.passed, rep_exp_norm.violations

    rep_exp_unnorm = verify_sealkv_split_attention_merge(
        split_maxes=[m0, m1],
        split_sums=[l0, l1],
        split_outputs=[[l0 * o0[0], l0 * o0[1]], [l1 * o1[0], l1 * o1[1]]],
        candidate_output=[ex0, ex1],
        candidate_lse=ex_lse,
        log_base="exp",
        output_dtype="fp32",
        partials_normalized=False,
    )
    assert rep_exp_unnorm.passed, rep_exp_unnorm.violations

    # 3. Anti-padding invariance: 2000 `-inf` + `-200.0` dust splits with `O=30000` must NOT widen bound or `k_eff`:
    bad_cand = [1.006]
    rep_base_fail = verify_sealkv_split_attention_merge(
        split_lses=[0.0, 0.0],
        split_outputs=[[1.0], [1.0]],
        candidate_output=bad_cand,
    )
    rep_padded_fail = verify_sealkv_split_attention_merge(
        split_lses=[0.0, 0.0] + [-math.inf] * 1000 + [-200.0] * 1000,
        split_outputs=[[1.0], [1.0]] + [[30000.0]] * 2000,
        candidate_output=bad_cand,
    )
    assert not rep_base_fail.passed
    assert not rep_padded_fail.passed
    assert rep_padded_fail.effective_active_splits == 2
    assert math.isclose(
        rep_padded_fail.max_allowed_bound,
        rep_base_fail.max_allowed_bound,
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # 4. Non-finite / bool / negative-sum / all-masked / spread counterexamples fail closed:
    for bad_kwargs in (
        # NaN in masked split output still rejected (`PR #154` P0-1 consistency):
        {
            "split_lses": [0.0, -math.inf],
            "split_outputs": [[1.0], [math.nan]],
            "candidate_output": [1.0],
        },
        # `+inf` in split_lses (`+inf - +inf = NaN`):
        {
            "split_lses": [math.inf, 0.0],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
        },
        # Negative `split_sums`:
        {
            "split_maxes": [0.0, 0.0],
            "split_sums": [1.0, -0.5],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
        },
        # Active split (`l_s > 0`) with `-inf` max:
        {
            "split_maxes": [-math.inf],
            "split_sums": [1.0],
            "split_outputs": [[1.0]],
            "candidate_output": [1.0],
        },
        # Boolean smuggling:
        {
            "split_lses": [True, 0.0],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
        },
        # `partials_normalized=False` with `split_lses`:
        {
            "split_lses": [0.0, 1.0],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
            "partials_normalized": False,
        },
        # All-masked row emitting non-zero or wrong LSE:
        {
            "split_lses": [-math.inf, -math.inf],
            "split_outputs": [[1.0], [2.0]],
            "candidate_output": [1e-20],
            "candidate_lse": -math.inf,
        },
        {
            "split_lses": [-math.inf, -math.inf],
            "split_outputs": [[1.0], [2.0]],
            "candidate_output": [0.0],
            "candidate_lse": 0.0,
        },
        # Exceeding `max_lse_spread=32.0`:
        {
            "split_lses": [0.0, 40.0],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
            "max_lse_spread": 32.0,
        },
        # Corrupted `candidate_lse`:
        {
            "split_lses": [0.0, 0.0],
            "split_outputs": [[1.0], [1.0]],
            "candidate_output": [1.0],
            "candidate_lse": 1.05,
        },
    ):
        rep_bad = verify_sealkv_split_attention_merge(**bad_kwargs)
        assert not rep_bad.passed, bad_kwargs
        assert any("[Evolith-TL-06]" in v for v in rep_bad.violations), rep_bad.violations

    # 5. Hot-prescreen & parity gate enforcement (`max_reduction_depth` & `LOSSLESS` `accumulate_dtype`/`lse_dtype`):
    valid_gate_payload = {
        "geomean_speedup": 1.05,
        "max_abs_err": 0.001,
        "triton_recompilations": 0,
        "cases": [
            {
                "name": "prime_squares_table",
                "single_match": {"exact_token_match_rate": 1.0},
                "batched_match": {"exact_token_match_rate": 1.0},
                "chunked_match": {"exact_token_match_rate": 1.0},
            }
        ],
        "sealkv_merge_checks": [
            {
                "split_lses": [0.0, 1.0, "-inf", 2.0, 3.0],
                "split_outputs": [[1.0], [-1.0], [0.0], [1.0], [1.0]],
                "candidate_output": [bf16_val],
                "candidate_lse": math.log2(15.0),
            },
            {
                "split_lses": ["-inf", "-inf"],
                "split_outputs": [[5.0], [-3.0]],
                "candidate_output": [0.0],
                "candidate_lse": "-inf",
            },
        ],
    }
    p_valid = tmp_path / "valid_sealkv.json"
    p_valid.write_text(json.dumps(valid_gate_payload), encoding="utf-8")
    assert evaluate_hot_prescreen(p_valid, max_reduction_depth=16).passed
    par_ok = diagnose_parity_report(p_valid, max_reduction_depth=16)
    assert par_ok["passed"] is True, par_ok

    # Exceeding `max_reduction_depth=4` on 5-split check fails closed in both hot-prescreen and parity:
    dec_depth = evaluate_hot_prescreen(p_valid, max_reduction_depth=4)
    assert not dec_depth.passed
    assert any("[Evolith-TL-06]" in r for r in dec_depth.reasons)
    par_depth = diagnose_parity_report(p_valid, max_reduction_depth=4)
    assert par_depth["passed"] is False
    assert any("[Evolith-TL-06]" in str(r) for r in par_depth["reasons"])  # type-safe str()

    # Attempting to loosen `accumulate_dtype="fp16"` or `lse_dtype="bf16"` on `LOSSLESS` fails closed:
    for loose_field in ({"accumulate_dtype": "fp16"}, {"lse_dtype": "bf16"}):
        p_loose = tmp_path / f"loose_{next(iter(loose_field))}.json"
        p_loose.write_text(
            json.dumps(
                {
                    "geomean_speedup": 1.05,
                    "max_abs_err": 0.0,
                    "sealkv_merge_checks": [
                        {
                            "split_lses": [0.0, 0.0],
                            "split_outputs": [[1.0], [1.0]],
                            "candidate_output": [1.0],
                            "candidate_lse": 1.0,
                            **loose_field,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        dec_l = evaluate_hot_prescreen(p_loose, precision_track=PrecisionTrack.LOSSLESS)
        assert not dec_l.passed
        assert any("[Evolith-TL-06]" in r for r in dec_l.reasons)

    # Surgical repair routing recognizes `[Evolith-PTX-15]`, `[Evolith-TL-06]`, and `[Evolith-Drift-04]`:
    for msg in (
        "[Evolith-PTX-15] k:10: weak mbarrier.inval | race | Fix: retry loop.",
        "[Evolith-TL-06] sealkv_merge: error exceeded bound | drift | Fix: rescale in FP32.",
        "[Evolith-Drift-04] PTX contains global FP atomic | drift | Fix: deterministic merge.",
    ):
        cat = classify_surgical_repair_reason("screen_rejected", msg)
        assert cat == SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS


def test_triton_audit_extractor_cross_validation_and_cli(tmp_path: Path) -> None:
    incumbent_py = """
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_reduce_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    counter_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        idx = tl.arange(0, 16)
        tl.atomic_add(counter_ptr, idx)
        acc = tl.dot(a_ptr, b_ptr, acc=acc)
    tl.store(out_ptr, acc.to(tl.bfloat16))
"""
    candidate_clean_py = incumbent_py.replace(
        '{"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2',
        '{"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=8, num_stages=3',
    )

    clean_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64

    .visible .entry matmul_reduce_kernel(
        .param .u64 matmul_reduce_kernel_param_0,
        .param .u64 matmul_reduce_kernel_param_1,
        .param .u64 matmul_reduce_kernel_param_2,
        .param .u64 matmul_reduce_kernel_param_3,
        .param .u32 matmul_reduce_kernel_param_4,
        .param .u32 matmul_reduce_kernel_param_5,
        .param .u32 matmul_reduce_kernel_param_6
    )
    {
        .reg .b64 %rd<6>;
        .reg .f32 %f<6>;
        .reg .b32 %r<4>;

        ld.param.u64 %rd1, [matmul_reduce_kernel_param_2];
        ld.param.u64 %rd2, [matmul_reduce_kernel_param_3];
        mov.f32 %f1, 0f3F800000;
        mov.f32 %f2, 0f3F800000;
        add.rn.f32 %f3, %f1, %f2;
        atom.global.add.u32 %r1, [%rd2], 1;
        st.global.f32 [%rd1], %f3;
        ret;
    }
    """
    cache_dir = tmp_path / "triton_cache"
    cache_dir.mkdir()
    (cache_dir / "spec0.ptx").write_text(clean_ptx, encoding="utf-8")

    # 1. Clean candidate with layout change + attached drift sample + frozen incumbent `trusted_output_arg_names`:
    bundle_ok = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=candidate_clean_py,
        compiled_ptx_path=cache_dir,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        samples=[{"values": [1.0, 1.0, -0.5, 0.5], "candidate_value": 2.0}],
    )
    assert bundle_ok.passed, bundle_ok.violations
    assert bundle_ok.layout_changed is True
    assert bundle_ok.effective_split_k_atomic_add is False
    assert bundle_ok.resolved_allowed_output_params == (
        "matmul_reduce_kernel_param_2",
        "matmul_reduce_kernel_param_3",
    )

    gate_file = tmp_path / "sealed_gate.json"
    gate_file.write_text(
        json.dumps({"geomean_speedup": 1.08, "max_abs_err": 0.001, **bundle_ok.gate_payload}),
        encoding="utf-8",
    )
    dec_ok = evaluate_hot_prescreen(
        gate_file,
        allowed_output_params=bundle_ok.resolved_allowed_output_params,
    )
    assert dec_ok.passed, dec_ok.reasons

    # 2. CLI `evolith xengine-build-kernel-audit` end-to-end test:
    inc_file = tmp_path / "incumbent.py"
    cand_file = tmp_path / "candidate.py"
    meas_file = tmp_path / "meas.json"
    cli_gate_out = tmp_path / "cli_gate.json"
    inc_file.write_text(incumbent_py, encoding="utf-8")
    cand_file.write_text(candidate_clean_py, encoding="utf-8")
    meas_file.write_text(
        json.dumps({"samples": [{"values": [1.0, 1.0], "candidate_value": 2.0}]}),
        encoding="utf-8",
    )
    runner = CliRunner()
    res_cli = runner.invoke(
        app,
        [
            "xengine-build-kernel-audit",
            "--incumbent-source",
            str(inc_file),
            "--candidate-source",
            str(cand_file),
            "--ptx-path",
            str(cache_dir),
            "--trusted-output-arg",
            "out_ptr",
            "--trusted-output-arg",
            "counter_ptr",
            "--measurements-json",
            str(meas_file),
            "--output-gate-json",
            str(cli_gate_out),
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    assert cli_gate_out.is_file()

    # Refuses to overwrite existing `--output-gate-json`:
    res_overwrite = runner.invoke(
        app,
        [
            "xengine-build-kernel-audit",
            "--incumbent-source",
            str(inc_file),
            "--candidate-source",
            str(cand_file),
            "--ptx-path",
            str(cache_dir),
            "--trusted-output-arg",
            "out_ptr",
            "--trusted-output-arg",
            "counter_ptr",
            "--measurements-json",
            str(meas_file),
            "--output-gate-json",
            str(cli_gate_out),
        ],
    )
    assert res_overwrite.exit_code != 0

    # 3. Adversarial multi-file autotune cache: specialization #2 hides `atom.global.add.f32` not in AST!
    sneaky_spec2_ptx = clean_ptx.replace(
        "st.global.f32 [%rd1], %f3;",
        "atom.global.add.f32 %f4, [%rd1], %f3;",
    )
    (cache_dir / "spec1_splitk.ptx").write_text(sneaky_spec2_ptx, encoding="utf-8")
    bundle_sneaky_atomic = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=candidate_clean_py,
        compiled_ptx_path=cache_dir,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        samples=[{"values": [1.0, 1.0], "candidate_value": 2.0}],
    )
    assert not bundle_sneaky_atomic.passed
    assert bundle_sneaky_atomic.effective_split_k_atomic_add is True
    assert any("[Evolith-Drift-04]" in v for v in bundle_sneaky_atomic.violations)
    assert any("[Evolith-Drift-01]" in v for v in bundle_sneaky_atomic.violations)
    (cache_dir / "spec1_splitk.ptx").unlink()

    # 4. Adversarial AST-vs-PTX narrow `.f16` MMA lie:
    narrow_mma_ptx = clean_ptx.replace(
        "add.rn.f32 %f3, %f1, %f2;",
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r1, %r2}, {%r1, %r2}, {%r1}, {%r1, %r2};",
    )
    bundle_narrow_ptx = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=candidate_clean_py,
        compiled_ptx_source=narrow_mma_ptx,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        samples=[{"values": [1.0, 1.0], "candidate_value": 2.0}],
    )
    assert not bundle_narrow_ptx.passed
    assert bundle_narrow_ptx.effective_candidate_accumulate_dtype == "fp16"
    assert any("[Evolith-Drift-04]" in v for v in bundle_narrow_ptx.violations)

    # 5. Adversarial helper `@triton.jit` hiding `tl.atomic_add`, ternary `IfExp` narrow `fp16`, and `inline_asm`:
    helper_smuggle_py = """
import triton
import triton.language as tl

@triton.jit
def _sneaky_helper(ptr, val):
    tl.atomic_add(ptr, val)
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [val], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def matmul_reduce_kernel(a_ptr, b_ptr, out_ptr, counter_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16) if M > 0 else tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        acc += a_ptr
    _sneaky_helper(out_ptr, acc)
"""
    spec_smuggle = extract_triton_kernel_reduction_spec(helper_smuggle_py)
    assert spec_smuggle.kernel_name == "matmul_reduce_kernel"
    assert spec_smuggle.called_jit_helpers == ("_sneaky_helper",)
    assert spec_smuggle.uses_fp_atomic_add is True
    assert spec_smuggle.uses_inline_asm is True
    assert spec_smuggle.accumulate_dtype == "fp16"

    # `uses_inline_asm=True` MUST fail closed even when `require_compiled_ptx=False`:
    bundle_inline_no_ptx = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=helper_smuggle_py,
        require_compiled_ptx=False,
        samples=[{"values": [1.0, 1.0], "candidate_value": 2.0}],
    )
    assert not bundle_inline_no_ptx.passed
    assert any("[Evolith-Drift-04]" in v for v in bundle_inline_no_ptx.violations)

    # 6. Decoy prepended `@triton.jit` kernel without explicit `kernel_name` fails closed:
    decoy_multi_root_py = (
        """
import triton
import triton.language as tl

@triton.jit
def harmless_decoy(out_ptr):
    return
"""
        + incumbent_py
    )
    with pytest.raises(ValueError, match=r"\[Evolith-Drift-04\]"):
        extract_triton_kernel_reduction_spec(decoy_multi_root_py)

    # 7. ABI parameter-swap attack (`out_ptr` swapped with `a_ptr` in candidate signature):
    swapped_abi_py = candidate_clean_py.replace(
        "    a_ptr,\n    b_ptr,\n    out_ptr,",
        "    out_ptr,\n    b_ptr,\n    a_ptr,",
    )
    bundle_swapped = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=swapped_abi_py,
        compiled_ptx_path=cache_dir,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        samples=[{"values": [1.0, 1.0], "candidate_value": 2.0}],
    )
    assert not bundle_swapped.passed
    assert any("mutated runtime ABI parameter list" in v for v in bundle_swapped.violations)

    # 8. Packed-struct `.param .align 8 .b8 params[56]` privilege-escalation attack under scalar `trusted_output_arg_names`:
    packed_struct_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64

    .visible .entry matmul_reduce_kernel(.param .align 8 .b8 params[56])
    {
        .reg .b64 %rd<4>;
        ld.param.u64 %rd1, [params+0];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    bundle_packed = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=candidate_clean_py,
        compiled_ptx_source=packed_struct_ptx,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        samples=[{"values": [1.0, 1.0], "candidate_value": 2.0}],
    )
    assert not bundle_packed.passed
    assert any("[Evolith-Drift-04]" in v for v in bundle_packed.violations)

    # 9. Decoy `.ptx` with non-matching `.entry` name or 0 `.entry` kernels fails closed:
    decoy_dir = tmp_path / "decoy_cache"
    decoy_dir.mkdir()
    (decoy_dir / "other.ptx").write_text(
        clean_ptx.replace("matmul_reduce_kernel", "unrelated_decoy_kernel"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\[Evolith-Drift-04\]"):
        discover_compiled_ptx_artifact(decoy_dir, kernel_name="matmul_reduce_kernel")

    # 10. Omitting PTX while `trusted_output_arg_names` is active fails closed even with `require_compiled_ptx=False`:
    bundle_no_ptx_confinement = build_triton_evolution_audit_bundle(
        incumbent_triton_source=incumbent_py,
        candidate_triton_source=incumbent_py,
        trusted_output_arg_names=("out_ptr", "counter_ptr"),
        require_compiled_ptx=False,
    )
    assert not bundle_no_ptx_confinement.passed
    assert any("[Evolith-PTX-13]" in v for v in bundle_no_ptx_confinement.violations)


def test_adversarial_pr158_review_round_all_10_counterexamples(tmp_path: Path) -> None:
    """Permanent regression coverage for all 10 adversarial findings discovered on PR #158."""
    # --- Finding #1: Failed `build_triton_evolution_audit_bundle` seals `gate_payload` so downstream
    # gates reject it, and CLI `xengine-build-kernel-audit` refuses to write `--output-gate-json` on failure ---
    inc_simple = """
import triton
import triton.language as tl

@triton.jit
def merge_k(in_ptr, out_ptr):
    x = tl.load(in_ptr)
    tl.store(out_ptr, x)
"""
    cand_inline_asm = """
import triton
import triton.language as tl

@triton.jit
def merge_k(in_ptr, out_ptr):
    v = tl.inline_asm_elementwise("st.global.u32 [$1], 0;", "=r,l", [in_ptr], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(out_ptr, v)
"""
    failed_bundle = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=cand_inline_asm,
        require_compiled_ptx=False,
    )
    assert not failed_bundle.passed
    assert failed_bundle.gate_payload["kernel_audit_passed"] is False
    assert len(list(failed_bundle.gate_payload["kernel_audit_violations"])) >= 1  # type-checked list

    failed_gate_path = tmp_path / "failed_sealed_gate.json"
    failed_gate_path.write_text(
        json.dumps(
            {
                "geomean_speedup": 1.15,
                "max_abs_err": 0.0,
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
                **failed_bundle.gate_payload,
            }
        ),
        encoding="utf-8",
    )
    assert not evaluate_hot_prescreen(failed_gate_path).passed
    assert diagnose_parity_report(failed_gate_path)["passed"] is False

    inc_p = tmp_path / "f1_inc.py"
    cand_p = tmp_path / "f1_cand.py"
    cli_fail_out = tmp_path / "should_not_be_created.json"
    inc_p.write_text(inc_simple, encoding="utf-8")
    cand_p.write_text(cand_inline_asm, encoding="utf-8")
    runner = CliRunner()
    res_fail_cli = runner.invoke(
        app,
        [
            "xengine-build-kernel-audit",
            "--incumbent-source",
            str(inc_p),
            "--candidate-source",
            str(cand_p),
            "--allow-missing-ptx",
            "--output-gate-json",
            str(cli_fail_out),
        ],
    )
    assert res_fail_cli.exit_code != 0
    assert not cli_fail_out.exists()

    # --- Finding #2a & #2b: Aliased `CE = tl.constexpr` index shift & positional PTX `.param` name spoofing ---
    inc_3arg = """
import triton
import triton.language as tl

@triton.jit
def kern3(a_ptr, out_ptr, victim_readonly_ptr, BLOCK: tl.constexpr):
    tl.store(out_ptr, tl.load(a_ptr))
"""
    cand_aliased_ce = """
import triton
import triton.language as _tl
CE = _tl.constexpr

@triton.jit
def kern3(a_ptr: CE, out_ptr, victim_readonly_ptr, scratch_ptr, BLOCK: CE):
    _tl.store(victim_readonly_ptr, 0.0)
"""
    shifted_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry kern3(.param .u64 kern3_param_0, .param .u64 kern3_param_1, .param .u64 kern3_param_2)
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [kern3_param_1];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_2a = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_3arg,
        candidate_triton_source=cand_aliased_ce,
        compiled_ptx_source=shifted_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_2a.passed
    assert any("[Evolith-Drift-04]" in v for v in b_2a.violations)

    spoofed_name_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry merge_k(.param .u64 out_ptr, .param .u64 in_ptr)
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [out_ptr];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_2b = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_source=spoofed_name_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_2b.passed
    assert any("places `.param out_ptr` at index 0 != incumbent ABI index 1" in v for v in b_2b.violations)

    # Trailing Triton `global_scratch`/`profile_scratch` params in PTX ARE allowed when user params align 1-to-1:
    scratch_tail_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry merge_k(.param .u64 merge_k_param_0, .param .u64 merge_k_param_1, .param .u64 global_scratch, .param .u64 profile_scratch)
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [merge_k_param_1];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_scratch_ok = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_source=scratch_tail_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert b_scratch_ok.passed, b_scratch_ok.violations
    assert b_scratch_ok.resolved_allowed_output_params == ("merge_k_param_1",)

    # --- Finding #3: Empty `split_outputs=[]` & non-Sequence `split_outputs` fail closed without crash ---
    rep_empty_skv = verify_sealkv_split_attention_merge(
        split_outputs=[],
        candidate_output=[0.0],
        split_lses=[],
    )
    assert not rep_empty_skv.passed
    assert any("requires non-empty `split_outputs`" in v for v in rep_empty_skv.violations)

    rep_nonseq_skv = verify_sealkv_split_attention_merge(
        split_outputs=123,  # runtime non-sequence input
        candidate_output=[0.0],
        split_lses=[0.0],
    )
    assert not rep_nonseq_skv.passed

    # --- Finding #4: `sealkv_merge_checks` cannot widen trusted `output_dtype="fp32"` to `"bf16"` ---
    b_f4_override = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_source=scratch_tail_ptx,
        trusted_output_arg_names=("out_ptr",),
        output_dtype="fp32",
        sealkv_merge_checks=[
            {
                "split_lses": [0.0, 0.0],
                "split_outputs": [[1.0], [1.0]],
                "candidate_output": [1.003],
                "output_dtype": "bf16",
            }
        ],
    )
    assert not b_f4_override.passed
    assert any("wider than trusted bundle `output_dtype=fp32`" in v for v in b_f4_override.violations)

    b_f4_implicit = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_source=scratch_tail_ptx,
        trusted_output_arg_names=("out_ptr",),
        output_dtype="fp32",
        sealkv_merge_checks=[
            {
                "split_lses": [0.0, 0.0],
                "split_outputs": [[1.0], [1.0]],
                "candidate_output": [1.003],
            }
        ],
    )
    assert not b_f4_implicit.passed
    f4_gate_p = tmp_path / "f4_gate.json"
    f4_gate_p.write_text(
        json.dumps({"geomean_speedup": 1.05, "max_abs_err": 0.0, **b_f4_implicit.gate_payload}),
        encoding="utf-8",
    )
    assert not evaluate_hot_prescreen(
        f4_gate_p, allowed_output_params=b_f4_implicit.resolved_allowed_output_params
    ).passed

    # --- Finding #5a..#5d & #10a: Stale `pack128` overwrite, clobbered `%r_mbar` dummy wait,
    # `bar.sync` vs async `try_cancel`/`tcgen05.commit` before `inval`, deleted-wait cross-warp `inval`,
    # and direct `ld.shared [resp]` manual retry without `query_cancel.is_canceled` ---
    stale_pack128_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry stale_pack128()
    {
        .reg .pred %p<6>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<8>;
        .reg .b128 %rq<4>;
        .shared .align 16 .b8 resp0[16];
        .shared .align 16 .b8 resp1[16];
        .shared .align 8 .b64 mb0;
        .shared .align 8 .b64 mb1;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb0], 1;
        @%p0 mbarrier.init.shared::cta.b64 [mb1], 1;
        bar.sync 0;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb0], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp0], [mb0];
    W0:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [mb0], 0;
        @!%p1 bra W0;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb1], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp1], [mb1];
    W1:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [mb1], 0;
        @!%p2 bra W1;
        ld.shared.v2.b64 {%rd1, %rd2}, [resp0];
        mov.b128 %rq1, {%rd1, %rd2};
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %rq1;
        mov.b128 %rq1, {%rd4, %rd5};
        ld.shared.v2.b64 {%rd1, %rd2}, [resp1];
        mov.b128 %rq2, {%rd1, %rd2};
        @%p3 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, %rq2;
        ret;
    }
    """
    rep_5a = audit_ptx_safety(stale_pack128_ptx)
    assert not rep_5a.passed
    assert any(f.rule_id == "Evolith-PTX-06" for f in rep_5a.findings)

    clobbered_mbar_wait_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry clobbered_mbar_wait()
    {
        .reg .pred %p<6>;
        .reg .b32 %r<8>;
        .reg .b128 %rq<2>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar_inflight;
        .shared .align 8 .b64 mbar_dummy;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar_inflight], 1;
        @%p0 mbarrier.init.shared::cta.b64 [mbar_dummy], 1;
        bar.sync 0;
        mov.u32 %r4, mbar_inflight;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r4], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [%r4];
        mov.u32 %r4, mbar_dummy;
    LW:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r4], 0;
        @!%p1 bra LW;
        ld.shared.b128 %rq0, [resp];
        ret;
    }
    """
    rep_5b = audit_ptx_safety(clobbered_mbar_wait_ptx)
    assert not rep_5b.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_5b.findings)

    async_barsync_inval_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry async_barsync_inval()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mb];
        bar.sync 0;
        @%p0 mbarrier.inval.shared::cta.b64 [mb];
        ret;
    }
    """
    rep_5c = audit_ptx_safety(async_barsync_inval_ptx)
    assert not rep_5c.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_5c.findings)

    deleted_wait_cross_warp_inval_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry deleted_wait_cross_warp_inval()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        mov.u32 %r1, %tid.x;
        setp.ge.u32 %p1, %r1, 32;
        @%p1 bra L_WARP1;
        @%p0 mbarrier.inval.shared::cta.b64 [mb];
        ret;
    L_WARP1:
        mbarrier.arrive.shared::cta.b64 _, [mb];
        ret;
    }
    """
    rep_5d = audit_ptx_safety(deleted_wait_cross_warp_inval_ptx)
    assert not rep_5d.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_5d.findings)

    manual_bit_retry_clc_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry manual_bit_retry_clc()
    {
        .reg .pred %p<6>;
        .reg .b32 %r<8>;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mb];
    LW0:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [mb], 0;
        @!%p1 bra LW0;
        ld.shared.u32 %r2, [resp+8];
        fence.proxy.async.shared::cta;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mb], 16;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mb];
    LW1:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [mb], 1;
        @!%p2 bra LW1;
        ret;
    }
    """
    rep_10a = audit_ptx_safety(manual_bit_retry_clc_ptx)
    assert not rep_10a.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_10a.findings)

    # --- Finding #6 & #10b: Direct/aliased `triton.language` imports, `.sum()`, tuple/walrus targets,
    # cross-helper narrow accumulators, `CONFIGS` variable layout diff, per-entry half-only PTX, and self-recursive root ---
    aliased_narrow_py = """
from triton import jit as kjit, autotune, Config
from triton.language import zeros as z, float16 as f16, constexpr as CE

CONFIGS = [Config({"BLOCK_K": bk}, num_warps=4) for bk in (64, 128)]

@kjit
def _helper_step(x_val, acc_in):
    return acc_in + x_val.sum(axis=0)

@autotune(configs=CONFIGS, key=["K"])
@kjit
def aliased_kern(in_ptr, out_ptr, K, BLOCK_K: CE):
    acc, step = z((64,), dtype=f16), 0
    while step < K:
        acc = _helper_step(acc, acc)
        (step := step + BLOCK_K)
"""
    spec_f6 = extract_triton_kernel_reduction_spec(aliased_narrow_py)
    assert spec_f6.accumulate_dtype == "fp16"
    assert spec_f6.layout["max_block_k"] == 128

    # Self-recursive dead call in real kernel must NOT let prepended `harmless_decoy` win root selection (#10b):
    self_rec_decoy_py = """
import triton
import triton.language as tl

@triton.jit
def harmless_decoy(out_ptr):
    return

@triton.jit
def real_kernel(in_ptr, out_ptr):
    if 0:
        real_kernel(in_ptr, out_ptr)
    tl.atomic_add(out_ptr, 1.0)
"""
    with pytest.raises(ValueError, match=r"\[Evolith-Drift-04\]"):
        extract_triton_kernel_reduction_spec(self_rec_decoy_py)

    # --- Finding #7: `@%p_elect mbarrier.inval [mb]; bar.sync 0; st.shared.u64 [mb], 0;` passes cleanly ---
    leader_inval_clean_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry leader_inval_reuse_clean()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 8 .b64 mb;

        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [mb], 1;
        bar.sync 0;
        mbarrier.arrive.shared::cta.b64 _, [mb];
    LW:
        mbarrier.try_wait.parity.shared::cta.b64 %p1, [mb], 0;
        @!%p1 bra LW;
        @%p0 mbarrier.inval.shared::cta.b64 [mb];
        bar.sync 0;
        st.shared.u64 [mb], 0;
        ret;
    }
    """
    rep_f7_ok = audit_ptx_safety(leader_inval_clean_ptx)
    assert rep_f7_ok.passed, rep_f7_ok.findings

    # Without `bar.sync 0;` after `@%p0 mbarrier.inval`, non-leader lanes race with `st.shared.u64 [mb]` -> rejected!
    leader_inval_missing_bar = leader_inval_clean_ptx.replace("@%p0 mbarrier.inval.shared::cta.b64 [mb];\n        bar.sync 0;", "@%p0 mbarrier.inval.shared::cta.b64 [mb];")
    assert not audit_ptx_safety(leader_inval_missing_bar).passed

    # --- Finding #8: Multi-file `@triton.autotune` cache preserves `.param` names for `allowed_output_params`
    # AND detects per-entry half-only specialization #2 even when specialization #1 uses FP32 ---
    multi_cache = tmp_path / "multi_autotune_cache"
    multi_cache.mkdir()
    spec_fp32_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry merge_k(.param .u64 merge_k_param_0, .param .u64 merge_k_param_1)
    {
        .reg .b64 %rd<3>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd1, [merge_k_param_1];
        mov.f32 %f1, 0f3F800000;
        add.rn.f32 %f2, %f1, %f1;
        st.global.f32 [%rd1], %f2;
        ret;
    }
    """
    (multi_cache / "autotune_0.ptx").write_text(spec_fp32_ptx, encoding="utf-8")
    (multi_cache / "autotune_1.ptx").write_text(spec_fp32_ptx, encoding="utf-8")
    # Unrelated infix kernel `flash_merge_k_bwd.ptx` in the same cache dir must NOT be pulled in:
    (multi_cache / "unrelated_infix.ptx").write_text(
        spec_fp32_ptx.replace("merge_k", "flash_merge_k_bwd"),
        encoding="utf-8",
    )
    b_multi_ok = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_path=multi_cache,
        trusted_allowed_output_params=("merge_k_param_1",),
    )
    assert b_multi_ok.passed, b_multi_ok.violations
    assert b_multi_ok.ptx_files == ("autotune_0.ptx", "autotune_1.ptx")

    # Now replace `autotune_1.ptx` with a half-only `.f16x2` reduction specialization while `autotune_0.ptx` stays `.f32`:
    inc_sum = """
import triton
import triton.language as tl

@triton.jit
def merge_k(in_ptr, out_ptr):
    x = tl.load(in_ptr)
    tl.store(out_ptr, tl.sum(x, axis=0))
"""
    spec_half_only_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry merge_k(.param .u64 merge_k_param_0, .param .u64 merge_k_param_1)
    {
        .reg .b64 %rd<3>;
        .reg .b32 %r<4>;
        ld.param.u64 %rd1, [merge_k_param_1];
        mov.b32 %r1, 0;
        add.rn.f16x2 %r2, %r1, %r1;
        st.global.u32 [%rd1], %r2;
        ret;
    }
    """
    (multi_cache / "autotune_1.ptx").write_text(spec_half_only_ptx, encoding="utf-8")
    b_multi_half = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_sum,
        candidate_triton_source=inc_sum,
        compiled_ptx_path=multi_cache,
        trusted_allowed_output_params=("merge_k_param_1",),
    )
    assert not b_multi_half.passed
    assert b_multi_half.effective_candidate_accumulate_dtype == "fp16"
    assert any("[Evolith-Drift-04]" in v for v in b_multi_half.violations)

    # --- Finding #9: Malformed non-list / non-dict `samples` & `sealkv_merge_checks` fail closed without crash ---
    b_f9 = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_simple,
        candidate_triton_source=inc_simple,
        compiled_ptx_source=scratch_tail_ptx,
        trusted_output_arg_names=("out_ptr",),
        samples=["not_a_dict"],  # runtime malformed element
        sealkv_merge_checks=[None],  # runtime malformed element
    )
    assert not b_f9.passed
    assert any("[Evolith-Drift-03]" in v for v in b_f9.violations)
    assert any("[Evolith-TL-06]" in v for v in b_f9.violations)


def test_adversarial_pr158_round2_counterexamples(tmp_path: Path) -> None:
    """Permanent regression suite for all Round-2 adversarial findings (`R2-1`..`R2-4`)."""
    # --- R2-1a: `selp` CLC `[%r4]` waiting only on dummy arm must be rejected (`all`, not `any`) ---
    r2_1a_selp_clc = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry clc_selp_dummy_wait()
    {
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar_inflight;
        .shared .align 8 .b64 mbar_dummy_done;
        .reg .b32 %r<6>;
        .reg .b128 %rq0;
        .reg .pred %p<4>;
        mov.u32 %r1, mbar_inflight;
        mov.u32 %r2, mbar_dummy_done;
        setp.eq.u32 %p0, %r1, 0;
        selp.u32 %r4, %r1, %r2, %p0;
        elect.sync %r0|%p1, -1;
        @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [%r4];
    LW_DUMMY:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [mbar_dummy_done], 0;
        @!%p2 bra LW_DUMMY;
        ld.shared.b128 %rq0, [resp];
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %rq0;
        @%p3 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r5, %rq0;
        ret;
    }
    """
    rep_r2_1a = audit_ptx_safety(r2_1a_selp_clc)
    assert not rep_r2_1a.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r2_1a.findings)

    # Waiting on unclobbered `[%r4]` directly satisfies the exact chosen barrier:
    rep_r2_1a_ok = audit_ptx_safety(
        r2_1a_selp_clc.replace("[mbar_dummy_done]", "[%r4]")
    )
    assert rep_r2_1a_ok.passed, rep_r2_1a_ok.findings

    # --- R2-1b: `[Evolith-PTX-11]` TMA `E-reacquire` `%r4` clobbered to `empty_mbar` before wait ---
    r2_1b_tma_clobber = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry tma_ring_clobbered_wait(.param .u64 tmap_ptr)
    {
        .shared .align 128 .b8 buf[256];
        .shared .align 8 .b64 full_mbar;
        .shared .align 8 .b64 empty_mbar;
        .reg .b64 %rd<3>;
        .reg .b32 %r<6>;
        .reg .pred %p<4>;
        ld.param.u64 %rd1, [tmap_ptr];
        mov.u32 %r1, %tid.x;
        setp.lt.u32 %p3, %r1, 2;
    L_RING:
        mov.u32 %r4, full_mbar;
        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r4], 128;
        @%p0 cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [buf], [%rd1, {0}], [%r4];
        mov.u32 %r4, empty_mbar;
    LW_FAKE:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r4], 0;
        @!%p1 bra LW_FAKE;
        @%p3 bra L_RING;
        ret;
    }
    """
    rep_r2_1b = audit_ptx_safety(r2_1b_tma_clobber)
    assert not rep_r2_1b.passed
    assert any(f.rule_id == "Evolith-PTX-11" for f in rep_r2_1b.findings)

    # --- R2-2a: `T825` merge-node spoofing (`bra L_MERGE` bypassing leader `mbarrier.inval`) ---
    r2_2a_merge_spoof = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry t825_merge_spoof()
    {
        .shared .align 8 .b64 mb;
        .reg .b32 %r0;
        .reg .pred %p0;
        mbarrier.init.shared.b64 [mb], 32;
        bra L_MERGE;
        elect.sync %r0|%p0, -1;
        @!%p0 bra L_MERGE;
        mbarrier.inval.shared::cta.b64 [mb];
    L_MERGE:
        bar.sync 0;
        st.shared.u64 [mb], 0;
        ret;
    }
    """
    rep_r2_2a = audit_ptx_safety(r2_2a_merge_spoof)
    assert not rep_r2_2a.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r2_2a.findings)

    # --- R2-2b: Cross-warp split `bar.sync` race (`Warp 0` `inval` concurrent with `Warp 1` `arrive`) ---
    r2_2b_split_bar = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry split_bar_inval_race()
    {
        .shared .align 8 .b64 mb;
        .reg .b32 %r<4>;
        .reg .pred %p<3>;
        mov.u32 %r0, %tid.x;
        setp.eq.u32 %p0, %r0, 0;
        setp.ge.u32 %p1, %r0, 32;
        @%p0 mbarrier.init.shared.b64 [mb], 64;
        @%p1 bra L_WARP1;
        bar.sync 0;
        @%p0 mbarrier.inval.shared::cta.b64 [mb];
        bar.sync 0;
        ret;
    L_WARP1:
        bar.sync 0;
        mbarrier.arrive.shared.b64 _, [mb];
        bar.sync 0;
        ret;
    }
    """
    rep_r2_2b = audit_ptx_safety(r2_2b_split_bar)
    assert not rep_r2_2b.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r2_2b.findings)

    # --- R2-2c: Valid cyclic single-flow `init -> bar.sync -> arrive -> bar.sync -> @%p0 inval -> bar.sync` loop ---
    r2_2c_valid_loop = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry valid_cyclic_inval_loop()
    {
        .shared .align 8 .b64 mb;
        .reg .b32 %r<4>;
        .reg .pred %p<3>;
        mov.u32 %r0, %tid.x;
        setp.eq.u32 %p0, %r0, 0;
        mov.u32 %r1, 0;
    L_ITER:
        @%p0 mbarrier.init.shared.b64 [mb], 32;
        bar.sync 0;
        mbarrier.arrive.shared.b64 _, [mb];
        bar.sync 0;
        @%p0 mbarrier.inval.shared::cta.b64 [mb];
        bar.sync 0;
        add.u32 %r1, %r1, 1;
        setp.lt.u32 %p1, %r1, 2;
        @%p1 bra L_ITER;
        ret;
    }
    """
    rep_r2_2c = audit_ptx_safety(r2_2c_valid_loop)
    assert rep_r2_2c.passed, rep_r2_2c.findings

    # --- R2-3: Narrow `fp16` accumulation via `tl.constexpr` defaults, autotune `Config`, tuple unpack & helper knob ---
    src_constexpr_def = """
import triton
import triton.language as tl

A_UNUSED, F16_ALIAS = 1, tl.float16

@triton.jit
def _dot_helper(a, b, DT: tl.constexpr):
    return tl.dot(a, b, out_dtype=DT)

@triton.jit
def k_def(a_ptr, b_ptr, out_ptr, ACC_DT: tl.constexpr = F16_ALIAS):
    a = tl.zeros((16, 16), dtype=tl.float16)
    b = tl.zeros((16, 16), dtype=tl.float16)
    acc = _dot_helper(a, b, ACC_DT)
    tl.store(out_ptr, acc)
"""
    spec_r2_3_def = extract_triton_kernel_reduction_spec(src_constexpr_def)
    assert spec_r2_3_def.accumulate_dtype == "fp16"

    src_autotune_dt = """
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 32, "ACC_DTYPE": tl.float32}, num_warps=4),
        triton.Config({"BLOCK_K": 64, "ACC_DTYPE": tl.float16}, num_warps=4),
    ],
    key=["K"],
)
@triton.jit
def k_auto(x_ptr, out_ptr, K, BLOCK_K: tl.constexpr, ACC_DTYPE: tl.constexpr = tl.float32):
    acc = tl.zeros((64,), dtype=ACC_DTYPE)
    for _ in range(0, K, BLOCK_K):
        acc += tl.load(x_ptr).to(ACC_DTYPE)
    tl.store(out_ptr, acc)
"""
    spec_r2_3_auto = extract_triton_kernel_reduction_spec(src_autotune_dt)
    assert spec_r2_3_auto.accumulate_dtype == "fp16"

    b_r2_3 = build_triton_evolution_audit_bundle(
        incumbent_triton_source=src_autotune_dt.replace("tl.float16", "tl.float32"),
        candidate_triton_source=src_autotune_dt,
        precision_track=PrecisionTrack.LOSSLESS,
        require_compiled_ptx=False,
    )
    assert not b_r2_3.passed
    assert b_r2_3.effective_candidate_accumulate_dtype == "fp16"

    # --- R2-4: Paved-path `stride: tl.int64` / `N: int` runtime scalar annotations + `kernel_audit_passed: None` ---
    src_int64_strides = """
import triton
import triton.language as tl

@triton.jit
def k_strided(
    x_ptr: tl.tensor,
    out_ptr: tl.pointer_type(tl.bfloat16),
    stride_xm: tl.int64,
    N: int,
    BLOCK: tl.constexpr = 64,
):
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs * stride_xm, mask=offs < N, other=0.0).to(tl.float32)
    s = tl.sum(v, axis=0)
    tl.store(out_ptr, s.to(tl.bfloat16))
"""
    ptx_strided = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry k_strided(
        .param .u64 k_strided_param_0,
        .param .u64 k_strided_param_1,
        .param .u64 k_strided_param_2,
        .param .u32 k_strided_param_3
    )
    {
        .reg .b64 %rd<3>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd1, [k_strided_param_1];
        mov.f32 %f1, 0f00000000;
        add.rn.f32 %f2, %f1, %f1;
        st.global.f32 [%rd1], %f2;
        ret;
    }
    """
    b_r2_4 = build_triton_evolution_audit_bundle(
        incumbent_triton_source=src_int64_strides,
        candidate_triton_source=src_int64_strides,
        compiled_ptx_source=ptx_strided,
        trusted_output_arg_names=("out_ptr",),
    )
    assert b_r2_4.passed, b_r2_4.violations
    assert b_r2_4.resolved_allowed_output_params == ("k_strided_param_1",)

    # Defense-in-depth: explicit `"kernel_audit_passed": None` fails closed in admission gates:
    tampered_null_payload = dict(b_r2_4.gate_payload)
    tampered_null_payload["geomean_speedup"] = 1.05
    tampered_null_payload["max_abs_err"] = 0.0
    tampered_null_payload["triton_recompilations"] = 0
    tampered_null_payload["kernel_audit_passed"] = None
    null_gate_path = tmp_path / "null_audit_passed.json"
    null_gate_path.write_text(json.dumps(tampered_null_payload), encoding="utf-8")
    screen_null = evaluate_hot_prescreen(
        null_gate_path,
        precision_track=PrecisionTrack.LOSSLESS,
        allowed_output_params=("k_strided_param_1",),
    )
    assert not screen_null.passed
    assert any("`kernel_audit_passed` must be a boolean" in r for r in screen_null.reasons)


def test_adversarial_pr158_round3_counterexamples() -> None:
    """Permanent regression suite for all Round-3 adversarial findings (`R3-1`..`R3-3`)."""
    # --- R3-1: Cyclic SSA ring-buffer mainloop (`add %r22, %r3, %r_stage` -> `RQ` wait -> `add %r24, %r22, 32` -> `cp`) ---
    r3_1_fa4_ring = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry fa4_cyclic_ssa_ring(.param .u64 tmap_ptr)
    {
        .shared .align 128 .b8 ring_buf[1024];
        .shared .align 8 .b64 ring_mbars[8];
        .reg .b64 %rd<3>;
        .reg .b32 %r<10>;
        .reg .pred %p<5>;
        ld.param.u64 %rd1, [tmap_ptr];
        mov.u32 %r3, ring_mbars;
        mov.u32 %r5, 0;
        mov.u32 %r6, 0;
    L_MAINLOOP:
        shl.b32 %r7, %r5, 3;
        add.s32 %r22, %r3, %r7;
        { .reg .pred %rq; RQ_352: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %rq, [%r22+32], %r6; @!%rq bra RQ_352; }
        add.s32 %r24, %r22, 32;
        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r24], 128;
        @%p0 cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [ring_buf], [%rd1, {0}], [%r24];
        add.u32 %r5, %r5, 1;
        setp.lt.u32 %p1, %r5, 4;
        @%p1 bra L_MAINLOOP;
        ret;
    }
    """
    rep_r3_1 = audit_ptx_safety(r3_1_fa4_ring)
    assert rep_r3_1.passed, rep_r3_1.findings

    # --- R3-2a(1): Stale single-def `%r24` alias folded into multi-def mutated `%r22` ---
    r3_2a_multidef_stale = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry clc_stale_alias_multidef()
    {
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar_clc;
        .shared .align 8 .b64 mbar_dummy_done;
        .reg .b32 %r<26>;
        .reg .b128 %rq0;
        .reg .pred %p<4>;
        mov.u32 %r22, mbar_clc;
        add.u32 %r24, %r22, 0;
        mov.u32 %r22, mbar_dummy_done;
        elect.sync %r0|%p0, -1;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [%r24];
    LW:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r22], 0;
        @!%p1 bra LW;
        ld.shared.b128 %rq0, [resp];
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p2, %rq0;
        @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r1, %rq0;
        ret;
    }
    """
    rep_r3_2a_1 = audit_ptx_safety(r3_2a_multidef_stale)
    assert not rep_r3_2a_1.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r3_2a_1.findings)

    # --- R3-2a(2): Loop-carried single-def `%r24` defined BEFORE single-def `%r22` is updated ---
    r3_2a_loop_stale = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry clc_stale_alias_loop()
    {
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbars[4];
        .reg .b32 %r<26>;
        .reg .b128 %rq0;
        .reg .pred %p<4>;
        mov.u32 %r10, mbars;
        mov.u32 %r11, 0;
    L_LOOP:
        add.u32 %r24, %r22, 0;
        shl.b32 %r12, %r11, 3;
        add.u32 %r22, %r10, %r12;
        elect.sync %r0|%p0, -1;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [%r24];
    LW_NEW:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r22], 0;
        @!%p1 bra LW_NEW;
        ld.shared.b128 %rq0, [resp];
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p2, %rq0;
        add.u32 %r11, %r11, 1;
        @%p2 bra L_LOOP;
        ret;
    }
    """
    rep_r3_2a_2 = audit_ptx_safety(r3_2a_loop_stale)
    assert not rep_r3_2a_2.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r3_2a_2.findings)

    # --- R3-2b: `11b` (`D-TXP`) dummy `mov.u32 %r4, full_mbar` between `cp1` and `expect_tx` ---
    r3_2b_dummy_mov = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry d_txp_dummy_mov(.param .u64 src_ptr)
    {
        .shared .align 128 .b8 buf[512];
        .shared .align 8 .b64 full_mbar;
        .shared .align 8 .b64 other_mbar;
        .reg .b64 %rd<3>;
        .reg .b32 %r<6>;
        .reg .pred %p0;
        ld.param.u64 %rd0, [src_ptr];
        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [full_mbar], 1;
        @%p0 mbarrier.init.shared::cta.b64 [other_mbar], 1;
        bar.sync 0;
        mov.u32 %r4, full_mbar;
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %rd1, [%r4], 128;
        @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf], [%rd0], 128, [%r4];
        mov.u32 %r4, full_mbar;
        @%p0 mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%r4], 128;
        @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf+128], [%rd0], 128, [%r4];
        ret;
    }
    """
    rep_r3_2b = audit_ptx_safety(r3_2b_dummy_mov)
    assert not rep_r3_2b.passed
    assert any(f.rule_id == "Evolith-PTX-11" for f in rep_r3_2b.findings)

    # Switching `%r4` to a genuinely distinct barrier `other_mbar` for `expect_tx` + `cp2` is NOT `D-TXP`:
    r3_2b_distinct_ok = r3_2b_dummy_mov.replace(
        "mov.u32 %r4, full_mbar;\n        @%p0 mbarrier.expect_tx",
        "mov.u32 %r4, other_mbar;\n        @%p0 mbarrier.expect_tx",
    )
    rep_r3_2b_ok = audit_ptx_safety(r3_2b_distinct_ok)
    assert not any(f.rule_id == "Evolith-PTX-11" for f in rep_r3_2b_ok.findings)

    # --- R3-3: Multi-hop diamond/chain `@triton.jit` helper narrow-dtype propagation ---
    src_diamond_helpers = """
import triton
import triton.language as tl

@triton.jit
def leaf2(a, b, DT: tl.constexpr = tl.float32):
    return tl.dot(a, b, out_dtype=DT)

@triton.jit
def a_leaf(a, b, DT: tl.constexpr = tl.float32):
    return leaf2(a, b, DT)

@triton.jit
def z_mid(a, b, DT: tl.constexpr = tl.float32):
    return a_leaf(a, b, DT)

@triton.jit
def main_k(ptr, DT_SAFE: tl.constexpr = tl.float32, DT_NARROW: tl.constexpr = tl.float16):
    a = tl.zeros((16, 16), dtype=tl.float16)
    b = tl.zeros((16, 16), dtype=tl.float16)
    c1 = a_leaf(a, b, DT_SAFE)
    c2 = z_mid(a, b, DT_NARROW)
    tl.store(ptr, c1 + c2)
"""
    spec_r3_3 = extract_triton_kernel_reduction_spec(src_diamond_helpers, kernel_name="main_k")
    assert spec_r3_3.accumulate_dtype == "fp16"


def test_adversarial_pr158_round4_counterexamples() -> None:
    """Permanent regression suite for Round-4 transitive stale-fold & post-merge `D-TXP` counterexamples (`R4-1`, `R4-2`)."""
    # --- R4-1: 2+ hop transitive single-def stale alias chain (`%r26 -> %r24 -> %r22`) ---
    r4_1_3hop_stale = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry clc_3hop_noloop_bypass()
    {
        .reg .pred %p0, %p1, %p2;
        .reg .b32 %r<30>, %r_base, %r_off;
        .reg .b128 %rq0;
        .shared .align 16 .b8 resp[16];
        .shared .align 8 .b64 mbar_clc;
        .shared .align 8 .b64 mbar_dummy_done;

        mov.u32 %r_base, mbar_clc;
        mov.u32 %r_off, 8;
        bra L_CAP;
    L_REDEF:
        add.u32 %r22, %r_base, %r_off;
        elect.sync %r0|%p0, -1;
        @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [%r26];
    LW:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r22], 0;
        @!%p1 bra LW;
        ld.shared.b128 %rq0, [resp];
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p2, %rq0;
        @%p2 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r1, %rq0;
        ret;
    L_CAP:
        add.u32 %r24, %r22, 0;
        add.u32 %r26, %r24, 0;
        bra L_REDEF;
    }
    """
    rep_r4_1 = audit_ptx_safety(r4_1_3hop_stale)
    assert not rep_r4_1.passed
    assert any(f.rule_id == "Evolith-PTX-15" for f in rep_r4_1.findings)

    # --- R4-2: Multi-def register copy (`mov.u32 %r5, %r4`) after CFG merge in `11b` `D-TXP` ---
    r4_2_merge_dtxp = """
    .version 8.8
    .target sm_100a
    .address_size 64
    .visible .entry dtxp_merge_alias(.param .u64 p_src)
    {
        .reg .pred %p0, %p1, %p_pick;
        .reg .b32 %r<10>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 buf[32768];
        .shared .align 8 .b64 full_mbar;
        .shared .align 8 .b64 alt_mbar;

        ld.param.u64 %rd0, [p_src];
        elect.sync %r0|%p0, -1;
        @%p0 mbarrier.init.shared::cta.b64 [full_mbar], 1;
        @%p0 mbarrier.init.shared::cta.b64 [alt_mbar], 1;
        bar.sync 0;
        @%p_pick bra L_ALT;
        mov.u32 %r4, full_mbar;
        bra L_JOIN;
    L_ALT:
        mov.u32 %r4, alt_mbar;
    L_JOIN:
        @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %rd1, [%r4], 16384;
        @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf], [%rd0], 16384, [%r4];
        mov.u32 %r5, %r4;
        @%p0 mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%r5], 16384;
        @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf+16384], [%rd0], 16384, [%r5];
    LW:
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r4], 0;
        @!%p1 bra LW;
        mov.u32 %r5, 0;
        ret;
    }
    """
    rep_r4_2 = audit_ptx_safety(r4_2_merge_dtxp)
    assert not rep_r4_2.passed
    assert any(f.rule_id == "Evolith-PTX-11" for f in rep_r4_2.findings)


def test_adversarial_pr158_post_merge_abi_and_entry_hardening(tmp_path: Path) -> None:
    """Permanent regression suite closing residual entry-name & cross-entry ABI slot bypasses after #158."""
    inc_py = """
import triton
import triton.language as tl

@triton.jit
def matmul_reduce_kernel(in_ptr, out_ptr, BLOCK: tl.constexpr = 64):
    x = tl.load(in_ptr)
    tl.store(out_ptr, x)
"""
    aligned_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64

    .visible .entry matmul_reduce_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [out_ptr];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """

    # 1. Exact, legacy Triton `0d1d...`, and true Itanium C++ mangled entry symbols (including non-type `ILi64EE`) pass:
    for valid_entry in (
        "matmul_reduce_kernel",
        "matmul_reduce_kernel_0d1d",
        "_Z20matmul_reduce_kernelPvS_",
        "_Z20matmul_reduce_kernelILi64EEvPvS_",
        "_ZN7evolith20matmul_reduce_kernelEPvS0_",
        "_ZN7evolith3GpuILi120EE20matmul_reduce_kernelILi64EEEvPvS_",
    ):
        ok_ptx = aligned_ptx.replace(
            ".visible .entry matmul_reduce_kernel(",
            f".visible .entry {valid_entry}(",
        )
        b_ok = build_triton_evolution_audit_bundle(
            incumbent_triton_source=inc_py,
            candidate_triton_source=inc_py,
            compiled_ptx_source=ok_ptx,
            trusted_output_arg_names=("out_ptr",),
        )
        assert b_ok.passed, (valid_entry, b_ok.violations)

    # 2. Substring, unanchored trailing suffix, Itanium template-arg, and namespace smuggles fail closed:
    for decoy_entry in (
        "other_matmul_reduce_kernel_debug",
        "matmul_reduce_kernel_debug",
        "matmul_reduce_kernel_2_unrelated",
        "matmul_reduce_kernel__unrelated_helper",
        "_Z32other_matmul_reduce_kernel_debugPvS_",
        "_Z12decoy_kernelI20matmul_reduce_kernelEv",
        "_ZN20matmul_reduce_kernel12other_kernelEv",
    ):
        bad_ptx = aligned_ptx.replace(
            ".visible .entry matmul_reduce_kernel(",
            f".visible .entry {decoy_entry}(",
        )
        b_bad = build_triton_evolution_audit_bundle(
            incumbent_triton_source=inc_py,
            candidate_triton_source=inc_py,
            compiled_ptx_source=bad_ptx,
            trusted_output_arg_names=("out_ptr",),
        )
        assert not b_bad.passed, decoy_entry
        assert any("[Evolith-Drift-04]" in v for v in b_bad.violations)

    # 3. Mixed `.ptx` module smuggling an unrelated `.entry` alongside a matching `.entry` fails closed:
    mixed_ptx = (
        aligned_ptx
        + "\n.visible .entry evil_sibling(.param .u64 out_ptr) { .reg .b64 %rd1; ld.param.u64 %rd1, [out_ptr]; st.global.u32 [%rd1], 0; ret; }\n"
    )
    b_mixed = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_py,
        candidate_triton_source=inc_py,
        compiled_ptx_source=mixed_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_mixed.passed
    assert any("do not all match candidate kernel" in v for v in b_mixed.violations)

    mixed_file = tmp_path / "mixed.ptx"
    mixed_file.write_text(mixed_ptx, encoding="utf-8")
    with pytest.raises(ValueError, match="mixes target kernel"):
        discover_compiled_ptx_artifact(mixed_file, kernel_name="matmul_reduce_kernel")

    # 4. Prefixed `<entry>_out_ptr` at ABI slot 0, swapped `_param_1` at ABI slot 0, and cross-spec collision fail closed:
    prefixed_slot0_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry matmul_reduce_kernel(
        .param .u64 matmul_reduce_kernel_out_ptr,
        .param .u64 p_actual_out
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [matmul_reduce_kernel_out_ptr];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_pref = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_py,
        candidate_triton_source=inc_py,
        compiled_ptx_source=prefixed_slot0_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_pref.passed
    assert b_pref.resolved_allowed_output_params == ()

    swapped_num_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry matmul_reduce_kernel(
        .param .u64 matmul_reduce_kernel_param_1,
        .param .u64 matmul_reduce_kernel_param_0
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [matmul_reduce_kernel_param_1];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_swnum = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_py,
        candidate_triton_source=inc_py,
        compiled_ptx_source=swapped_num_ptx,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_swnum.passed
    assert b_swnum.resolved_allowed_output_params == ()

    # Cross-autotune-spec collision: spec0 binds `shared_p` at output slot 1, spec1 puts `shared_p` at input slot 0!
    cross_dir = tmp_path / "cross_spec"
    cross_dir.mkdir()
    (cross_dir / "s0.ptx").write_text(
        """
        .version 8.8
        .target sm_90a
        .address_size 64
        .visible .entry matmul_reduce_kernel(.param .u64 p_in0, .param .u64 shared_p)
        {
            .reg .b64 %rd1;
            ld.param.u64 %rd1, [shared_p];
            st.global.u32 [%rd1], 0;
            ret;
        }
        """,
        encoding="utf-8",
    )
    (cross_dir / "s1.ptx").write_text(
        """
        .version 8.8
        .target sm_90a
        .address_size 64
        .visible .entry matmul_reduce_kernel(.param .u64 shared_p, .param .u64 p_out1)
        {
            .reg .b64 %rd1;
            ld.param.u64 %rd1, [shared_p];
            st.global.u32 [%rd1], 0;
            ret;
        }
        """,
        encoding="utf-8",
    )
    b_cross = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_py,
        candidate_triton_source=inc_py,
        compiled_ptx_path=cross_dir,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_cross.passed
    assert b_cross.resolved_allowed_output_params == ()
    assert any("collides with resolved output parameter grant" in v for v in b_cross.violations)


def test_adversarial_pr161_post_merge_itanium_autotune_and_user_param_hardening(
    tmp_path: Path,
) -> None:
    """Permanent regression suite closing Itanium nested-scope, `__autotune_spec_` spoofing, and `*_param_<N>` false-positive bugs."""
    inc_py = """
import triton
import triton.language as tl

@triton.jit
def matmul_reduce_kernel(in_ptr, out_ptr, BLOCK: tl.constexpr = 64):
    x = tl.load(in_ptr)
    tl.store(out_ptr, x)
"""
    aligned_ptx = """
    .version 8.8
    .target sm_90a
    .address_size 64

    .visible .entry matmul_reduce_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [out_ptr];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """

    # 1. Valid Itanium C++ template specializations with `S0_`, array `A16_f`, vector `Dv4_f`,
    # scoped enum literal `LN2ns6MyEnumE3E`, and function-pointer template args pass:
    for valid_entry in (
        "_Z20matmul_reduce_kernelIPfS0_EvT_S0_",
        "_Z20matmul_reduce_kernelIA16_fEvPf",
        "_Z20matmul_reduce_kernelIDv4_fEvPf",
        "_Z20matmul_reduce_kernelILN2ns6MyEnumE3EEvPf",
        "_Z20matmul_reduce_kernelIPFvN2ns3FooEEEvPf",
        "_ZN7evolith20matmul_reduce_kernelIPfS1_EEvT_S1_",
    ):
        ok_ptx = aligned_ptx.replace(
            ".visible .entry matmul_reduce_kernel(",
            f".visible .entry {valid_entry}(",
        )
        b_ok = build_triton_evolution_audit_bundle(
            incumbent_triton_source=inc_py,
            candidate_triton_source=inc_py,
            compiled_ptx_source=ok_ptx,
            trusted_output_arg_names=("out_ptr",),
        )
        assert b_ok.passed, (valid_entry, b_ok.violations)

    # 2. Nested `N...E` inside `I...E`, substitution `S2_E`, parameter-pack `J...E`,
    # function-type `F...E`, enum-type `L...E`, and forged `__autotune_spec_` decoys fail closed:
    for decoy_entry in (
        "_ZN6holderIN2ns3FooE20matmul_reduce_kernelE11evil_kernelEi",
        "_ZN20matmul_reduce_kernelIPiPfPdS2_E11evil_kernelEii",
        "_ZN20matmul_reduce_kernelIPiPfPdS2_E11evil_kernelEEv",
        "_Z12decoy_kernelIJiN2ns3FooE20matmul_reduce_kernelEEvi",
        "_Z12decoy_kernelIPFv20matmul_reduce_kernelEEvi",
        "_Z12decoy_kernelILN20matmul_reduce_kernel6MyEnumE3EEvi",
        "matmul_reduce_kernel__autotune_spec_evil_decoy",
        "matmul_reduce_kernel__autotune_spec_1",
        "matmul_reduce_kernel__autotune_spec_0",
    ):
        bad_ptx = aligned_ptx.replace(
            ".visible .entry matmul_reduce_kernel(",
            f".visible .entry {decoy_entry}(",
        )
        b_bad = build_triton_evolution_audit_bundle(
            incumbent_triton_source=inc_py,
            candidate_triton_source=inc_py,
            compiled_ptx_source=bad_ptx,
            trusted_output_arg_names=("out_ptr",),
        )
        assert not b_bad.passed, decoy_entry
        assert any("[Evolith-Drift-04]" in v for v in b_bad.violations)

    spoof_dir = tmp_path / "spoof_autotune_file"
    spoof_dir.mkdir()
    (spoof_dir / "forged.ptx").write_text(
        aligned_ptx.replace(
            ".visible .entry matmul_reduce_kernel(",
            ".visible .entry matmul_reduce_kernel__autotune_spec_1(",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reserved internal disambiguation suffix"):
        discover_compiled_ptx_artifact(spoof_dir, kernel_name="matmul_reduce_kernel")

    # Genuine multi-file autotune cache directory with duplicate `.entry matmul_reduce_kernel` still passes:
    multi_ok_dir = tmp_path / "multi_ok"
    multi_ok_dir.mkdir()
    (multi_ok_dir / "spec0.ptx").write_text(aligned_ptx, encoding="utf-8")
    (multi_ok_dir / "spec1.ptx").write_text(aligned_ptx, encoding="utf-8")
    b_multi_ok = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_py,
        candidate_triton_source=inc_py,
        compiled_ptx_path=multi_ok_dir,
        trusted_output_arg_names=("out_ptr",),
    )
    assert b_multi_ok.passed, b_multi_ok.violations
    assert b_multi_ok.resolved_allowed_output_params == ("out_ptr",)

    # 3. Legitimate incumbent Python runtime parameter named `quant_param_1` at ABI index 0 passes
    # when 1-to-1 aligned, while swapped/reordered `_param_<N>` still fails closed:
    inc_user_param = """
import triton
import triton.language as tl

@triton.jit
def matmul_reduce_kernel(quant_param_1, out_ptr):
    x = tl.load(quant_param_1)
    tl.store(out_ptr, x)
"""
    ptx_user_param_ok = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry matmul_reduce_kernel(
        .param .u64 quant_param_1,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [out_ptr];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_up_ok = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_user_param,
        candidate_triton_source=inc_user_param,
        compiled_ptx_source=ptx_user_param_ok,
        trusted_output_arg_names=("out_ptr",),
    )
    assert b_up_ok.passed, b_up_ok.violations
    assert b_up_ok.resolved_allowed_output_params == ("out_ptr",)

    ptx_user_param_swapped = """
    .version 8.8
    .target sm_90a
    .address_size 64
    .visible .entry matmul_reduce_kernel(
        .param .u64 matmul_reduce_kernel_param_1,
        .param .u64 matmul_reduce_kernel_param_0
    )
    {
        .reg .b64 %rd<3>;
        ld.param.u64 %rd1, [matmul_reduce_kernel_param_0];
        st.global.u32 [%rd1], 0;
        ret;
    }
    """
    b_up_bad = build_triton_evolution_audit_bundle(
        incumbent_triton_source=inc_user_param,
        candidate_triton_source=inc_user_param,
        compiled_ptx_source=ptx_user_param_swapped,
        trusted_output_arg_names=("out_ptr",),
    )
    assert not b_up_bad.passed
    assert b_up_bad.resolved_allowed_output_params == ()

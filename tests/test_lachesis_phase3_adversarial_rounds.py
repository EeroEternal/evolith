"""Adversarial review rounds 2-4 & post-merge hardening regression suite for Lachesis Phase 3 (`PTX-15`, `TL-06`, `Drift-04`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolith.core.topology import PrecisionTrack
from evolith.formal import (
    audit_ptx_safety,
    build_triton_evolution_audit_bundle,
    discover_compiled_ptx_artifact,
    extract_triton_kernel_reduction_spec,
)
from evolith.xengine.gates import evaluate_hot_prescreen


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

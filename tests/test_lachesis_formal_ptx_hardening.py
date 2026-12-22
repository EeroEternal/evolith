"""Lachesis-calibrated PTX verification, condition-scaled bounds, factored MoE router & CO epistemology tests."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core import (
    CausalEvidenceKind,
    DistilledFact,
    FactFreshness,
    FactKind,
    HardwareEvidenceAttribution,
    InvalidationFingerprint,
    evaluate_fact_freshness,
    evaluate_setmaxnreg_pool_conservation,
)
from evolith.formal import (
    PtxHazardKind,
    TensorLeanToleranceSpec,
    audit_ptx_safety,
    evaluate_condition_scaled_error_bound,
    verify_factored_moe_router_contract,
)
from evolith.hardware.skill_packs import BUILTIN_SKILL_PACKS
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.task import CandidateStatus
from evolith.xengine.tree_search import (
    SurgicalRepairCategory,
    TreeBranchKind,
    build_surgical_repair_prompt_section,
    classify_surgical_repair_reason,
    select_next_tree_branch,
)


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def test_multidef_64bit_offset_slice_catches_redefined_register_overflow() -> None:
    ptx = """
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry multidef_offset_bug(
        .param .u64 param_out,
        .param .u32 param_stride
    )
    {
        .reg .b32 %r<8>;
        .reg .b64 %rd<8>;
        ld.param.u64 %rd1, [param_out];
        ld.param.u32 %r1, [param_stride];
        mov.u32 %r2, %ctaid.x;

        // Prologue initializes %rd4 safely to 0 (used to blind first-def-only slicers):
        mov.u64 %rd4, 0;

        // Later redefinition computes wrapping 32-bit `row * stride` before widening:
        mul.lo.s32 %r3, %r2, %r1;
        cvt.s64.s32 %rd4, %r3;
        shl.b64 %rd5, %rd4, 1;
        cvta.to.global.u64 %rd6, %rd1;
        add.s64 %rd7, %rd6, %rd5;
        st.global.u16 [%rd7], %r2;
        ret;
    }
    """
    rep = audit_ptx_safety(ptx)
    assert not rep.passed
    assert any(
        f.hazard_kind == PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET
        and "[Evolith-PTX-01]" in f.message
        for f in rep.findings
    )


def test_per_epoch_and_loop_carry_tcgen05_and_proxy_fence_audits() -> None:
    # Prologue has a valid proxy fence & wait::ld, but second epoch / loop omits them
    # AND overwrites a pending tcgen05.ld register (E-tcld-wld) + omits before_thread_sync (E-tc-before):
    buggy_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry fa4_style_second_epoch_hazards()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<8>;
        .shared .align 16 .b8 smem_q[1024];
        .shared .align 8 .b64 mbar[1];

        // Epoch 0: properly fenced & awaited:
        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        fence.proxy.async.shared::cta;
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r4, %r5}, [0];
        tcgen05.wait::ld.sync.aligned;
        tcgen05.fence::before_thread_sync;
        elect.sync %r2|%p1, -1;
        @%p1 mbarrier.arrive.shared.b64 %rd2, [mbar];

        // Epoch 1: unfenced cp.async -> tcgen05.mma + WAR clobber of %r7 + missing before_thread_sync:
        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r6, %r7}, [0];
        mov.b32 %r7, 0;
        tcgen05.wait::ld.sync.aligned;
        @%p1 mbarrier.arrive.shared.b64 %rd3, [mbar];
        ret;
    }
    """
    rep_bad = audit_ptx_safety(buggy_ptx)
    assert not rep_bad.passed
    kinds = {f.hazard_kind for f in rep_bad.findings}
    assert PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE in kinds
    assert PtxHazardKind.TCGEN05_MISSING_WAIT in kinds
    assert PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE in kinds

    # Positive control: repaired Epoch 1 passes cleanly:
    clean_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry fa4_style_repaired()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<8>;
        .shared .align 16 .b8 smem_q[1024];
        .shared .align 8 .b64 mbar[1];

        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        fence.proxy.async.shared::cta;
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r6, %r7}, [0];
        tcgen05.wait::ld.sync.aligned;
        mov.b32 %r7, 0;
        tcgen05.fence::before_thread_sync;
        elect.sync %r2|%p1, -1;
        @%p1 mbarrier.arrive.shared.b64 %rd3, [mbar];
        ret;
    }
    """
    rep_ok = audit_ptx_safety(clean_ptx)
    assert rep_ok.passed, rep_ok.findings


def test_lachesis_tma_store_wait_group_read_bra_uni_clc_and_pdl_hazards() -> None:
    hazards_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry lachesis_silicon_hazards(.param .u64 p_buf)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<8>;
        .reg .b128 %clc_h;
        .shared .align 128 .b8 smem_o[1024];
        .shared .align 8 .b64 mbar[1];

        ld.param.u64 %rd1, [p_buf];
        cvta.to.global.u64 %rd2, %rd1;

        // [Evolith-PTX-04a] Unpredicated 32-lane TMA 4D store (E3-lane0st):
        cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%rd2, {%r1, %r2, %r3, %r4}], [smem_o];

        // [Evolith-PTX-04b] %laneid == 0 predicated TMA store triggers ptxas peel loop (T1385):
        mov.u32 %r5, %laneid;
        setp.eq.u32 %p1, %r5, 0;
        @%p1 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd2, {%r1, %r2}], [smem_o];

        // [Evolith-PTX-05] wait_group.read lacks implicit proxy fence before st.shared (E-px-read):
        cp.async.bulk.wait_group.read 0;
        st.shared.u32 [smem_o], %r1;

        // [Evolith-PTX-06a] bra.uni guarded by lane-divergent %tid.x predicate (T1286):
        mov.u32 %r6, %tid.x;
        setp.lt.u32 %p2, %r6, 16;
        @%p2 bra.uni L_AFTER;
    L_AFTER:

        // [Evolith-PTX-06b] Unpredicated CLC get_first_ctaid (E4-clcpred):
        clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r7, %clc_h;

        // [Evolith-PTX-07] Global read after PDL launch_dependents (T888 / L042):
        griddepcontrol.launch_dependents;
        ld.global.u32 %r8, [%rd2];
        ret;
    }
    """
    rep = audit_ptx_safety(hazards_ptx)
    assert not rep.passed
    kinds = {f.hazard_kind for f in rep.findings}
    assert kinds == {
        PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,
        PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE,
        PtxHazardKind.DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC,
        PtxHazardKind.PDL_POST_TRIGGER_GLOBAL_READ,
    }
    tma_findings = [
        f for f in rep.findings if f.hazard_kind == PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE
    ]
    assert len(tma_findings) == 2

    # Positive control: exact Lachesis idioms pass cleanly:
    repaired_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry lachesis_silicon_repaired(.param .u64 p_buf, .param .u32 p_flag)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<8>;
        .reg .b128 %clc_h;
        .shared .align 128 .b8 smem_o[1024];

        ld.param.u64 %rd1, [p_buf];
        ld.param.u32 %r9, [p_flag];
        cvta.to.global.u64 %rd2, %rd1;

        // Prerequisite global read BEFORE launch_dependents:
        ld.global.u32 %r8, [%rd2];

        // Single-lane TMA store elected via elect.sync:
        elect.sync %r10|%p1, -1;
        @%p1 cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%rd2, {%r1, %r2, %r3, %r4}], [smem_o];

        // Explicit proxy fence after wait_group.read:
        cp.async.bulk.wait_group.read 0;
        fence.proxy.async.shared::cta;
        st.shared.u32 [smem_o], %r8;

        // Warp-uniform bra.uni from kernel .param + zeroed & predicated CLC get_first_ctaid:
        setp.eq.u32 %p2, %r9, 0;
        @%p2 bra.uni L_DONE;
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %clc_h;
        mov.b32 %r7, 0;
        @%p3 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r7, %clc_h;
    L_DONE:
        griddepcontrol.launch_dependents;
        ld.global.nc.u32 %r11, [%rd2];
        ret;
    }
    """
    rep_clean = audit_ptx_safety(repaired_ptx)
    assert rep_clean.passed, rep_clean.findings

    # LLVM NVPTX / CuTe DSL branch-around leader election (`not.pred` + `@%p_skip bra $L_JOIN`)
    # must pass with zero false positives for `mbarrier.init` and `cp.async.bulk.tensor` stores:
    cute_branch_leader_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry cute_branch_around_leader(.param .u64 p_tmap)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_tile[1024];
        .shared .align 8 .b64 mbar[2];

        cvta.param.u64 %rd1, p_tmap;
        elect.sync %r1|%p1, -1;
        not.pred %p2, %p1;
        @%p2 bra $L__JOIN_INIT;
        mov.b32 %r2, 1;
        mbarrier.init.shared.b64 [mbar], %r2;
        mbarrier.init.shared.b64 [mbar+8], %r2;
    $L__JOIN_INIT:
        bar.sync 0;

        elect.sync %r3|%p3, -1;
        not.pred %p4, %p3;
        @%p4 bra $L__JOIN_TMA;
        cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r1, %r2}], [smem_tile];
    $L__JOIN_TMA:
        ret;
    }
    """
    rep_cute = audit_ptx_safety(cute_branch_leader_ptx)
    assert rep_cute.passed, rep_cute.findings


def test_setmaxnreg_pool_deadlock_and_refuse_by_name_cli(tmp_path: Path) -> None:
    # FlashAttention-4 real pool (`512` threads, `.maxnreg 128`, dec 48/80, inc 192: 43,008 <= 65,536):
    fa4_pool = evaluate_setmaxnreg_pool_conservation(
        "fa4_fwd_sm103",
        threads_per_cta=512,
        entry_maxnreg=128,
        inc_targets=(192,),
        dec_targets=(48, 80),
    )
    assert fa4_pool.passed

    # Deadlocking pool (`128*256 + 384*104 = 72,704 > 512*128 = 65,536`, Lachesis T169):
    deadlock_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry deadlocking_warpgroup_regs()
    .reqntid 512, 1, 1
    .maxnreg 128
    {
        setmaxnreg.dec.sync.aligned.u32 104;
        setmaxnreg.inc.sync.aligned.u32 256;
        ret;
    }
    """
    rep_dl = audit_ptx_safety(deadlock_ptx)
    assert not rep_dl.passed
    assert any(
        f.hazard_kind == PtxHazardKind.SETMAXNREG_POOL_OR_DIRECTIVE_HAZARD
        and "72704 > 512*128 = 65536" in f.message
        for f in rep_dl.findings
    )

    # Missing `.maxnreg` directive (`T1353`) + unmodeled `tensormap.replace` + unmarked `add.f32`:
    unmodeled_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry dynamic_tmap_and_unmarked_fp()
    .reqntid 256, 1, 1
    {
        .reg .f32 %f<4>;
        .shared .align 128 .b8 smem_map[128];
        tensormap.replace.tile.global_address.shared::cta.b1024.b64 [smem_map], 0;
        add.f32 %f3, %f1, %f2;
        ret;
    }
    """
    rep_default = audit_ptx_safety(unmodeled_ptx)
    assert rep_default.passed
    assert len(rep_default.unmodeled_constructs) == 1
    assert rep_default.unmarked_fp_rounding_sites == 1

    rep_strict = audit_ptx_safety(
        unmodeled_ptx,
        fail_closed_unmodeled=True,
        require_explicit_fp_rounding=True,
    )
    assert not rep_strict.passed
    assert {f.hazard_kind for f in rep_strict.findings} == {
        PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
        PtxHazardKind.UNMARKED_FLOAT_ROUNDING_CONTRACTION,
    }

    ptx_file = tmp_path / "unmodeled.ptx"
    ptx_file.write_text(unmodeled_ptx, encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "xengine-audit-ptx",
            str(ptx_file),
            "--fail-closed-unmodeled",
            "--require-explicit-fp-rounding",
        ],
    )
    assert res.exit_code == 1
    payload = json.loads(res.stdout)
    assert payload["passed"] is False
    assert payload["ptx_safety"]["unmarked_fp_rounding_sites"] == 1


def test_condition_scaled_error_bound_accepts_b300_cancellation_and_rejects_real_drift() -> None:
    # Reproduce Lachesis DETAILS.md B300 synthetic cancellation witness:
    # Exact attention O = -0.0103, kernel wrote 0.369 (37x naive relative error!),
    # while A = 6177, M = 6200, B = 64, kappa = 16.33 -> within 4% of rigorous IEEE bound!
    weights = (0.5, 0.5)
    values = (6176.9897, -6177.0103)
    b_blocks = 64
    kappa = 16.33
    eps_fa4 = 3.0 * (2.0**-11) + (b_blocks + kappa) * (2.0**-17)
    delta_fa4 = 5.0 * b_blocks * (2.0**-20)

    rep_cancel = evaluate_condition_scaled_error_bound(
        0.369,
        weights,
        values,
        eps_rel_mag=eps_fa4,
        delta_max_val=delta_fa4,
        subnormal_floor=2.0**-25,
        context_label="fa4_b300_cancellation",
    )
    assert rep_cancel.passed
    assert rep_cancel.naive_rel_error_vs_output > 35.0
    assert rep_cancel.bound_utilization < 0.05

    # Negative control: un-cancelled row with genuine accumulator precision loss fails closed:
    rep_bad = evaluate_condition_scaled_error_bound(
        1.05,
        (0.5, 0.5),
        (1.0, 1.0),
        spec_tol=TensorLeanToleranceSpec(dtype="fp16", accumulate_dtype="fp32", reduction_depth=128),
        context_label="fa4_uncancelled_bug",
    )
    assert not rep_bad.passed
    assert rep_bad.diagnostic is not None and "[Evolith-TL-04]" in rep_bad.diagnostic


@given(
    weights=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=16),
    values=st.lists(st.floats(min_value=-256.0, max_value=256.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=16),
    excess=st.floats(min_value=1e-4, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_pbt_condition_scaled_bound_soundness_at_boundary(
    weights: list[float],
    values: list[float],
    excess: float,
) -> None:
    n = min(len(weights), len(values))
    w = weights[:n]
    v = values[:n]
    exact = math.fsum(wi * vi for wi, vi in zip(w, v, strict=True))
    mag = math.fsum(abs(wi * vi) for wi, vi in zip(w, v, strict=True))
    eps = 2.0**-10
    floor = 2.0**-24
    bound = eps * mag + floor

    inside_rep = evaluate_condition_scaled_error_bound(
        exact + 0.5 * bound,
        w,
        v,
        eps_rel_mag=eps,
        delta_max_val=0.0,
        subnormal_floor=floor,
    )
    assert inside_rep.passed

    outside_rep = evaluate_condition_scaled_error_bound(
        exact + bound + excess,
        w,
        v,
        eps_rel_mag=eps,
        delta_max_val=0.0,
        subnormal_floor=floor,
    )
    assert not outside_rep.passed


def test_factored_deepseek_v3_moe_router_contract_handles_approx_ties_and_catches_bugs() -> None:
    # 256 experts, 8 groups of 32, top-4 groups, top-8 experts, top-2 group sum (DeepSeek-V3/V4):
    logits = [-4.0] * 256
    # Populate 5 competitive groups with tight scores:
    hot_experts = [0, 1, 32, 33, 64, 65, 96, 97, 128, 129]
    for idx, e in enumerate(hot_experts):
        logits[e] = 1.0 + 0.05 * (10 - idx)
    # Create an exact tie in exact math between expert 65 and expert 96, then perturb within
    # PTX `tanh.approx` `2^-11` envelope so expert 96 slightly edges expert 65 in the kernel:
    logits[65] = 1.20
    logits[96] = 1.20
    # Tie expert 1 and expert 32 at identical logits (2.0) to test deterministic lower-index tie-break:
    logits[1] = 2.0
    logits[32] = 2.0

    sigmoids = [0.5 * math.tanh(0.5 * x) + 0.5 for x in logits]
    # Perturb expert 96 within legal `2^-13 < 2^-11` approx bound:
    sigmoids[96] += 2.0**-13
    biased = list(sigmoids)

    # Compute compliant selection from the kernel's actual `biased` scores:
    group_sums = []
    for g in range(8):
        ge = sorted(range(32 * g, 32 * (g + 1)), key=lambda i: (biased[i], -i), reverse=True)
        group_sums.append((g, biased[ge[0]] + biased[ge[1]]))
    win_groups = {g for g, _ in sorted(group_sums, key=lambda pair: (pair[1], -pair[0]), reverse=True)[:4]}
    chosen = sorted(
        [e for e in range(256) if (e // 32) in win_groups],
        key=lambda e: (biased[e], -e),
        reverse=True,
    )[:8]
    denom = sum(sigmoids[e] for e in chosen) + 1e-20
    weights = [sigmoids[e] * 2.5 / denom for e in chosen]

    rep_ok = verify_factored_moe_router_contract(
        logits=logits,
        computed_sigmoids=sigmoids,
        computed_biased_scores=biased,
        selected_expert_ids=chosen,
        selected_weights=weights,
        routed_scaling_factor=2.5,
    )
    assert rep_ok.passed, rep_ok.violations
    # Verify tie between expert 1 and expert 32 placed expert 1 ahead of 32:
    assert chosen.index(1) < chosen.index(32)

    # Negative control 1: swapping tied experts (32 before 1) violates lower-index tie-break:
    swapped = list(chosen)
    i1, i32 = swapped.index(1), swapped.index(32)
    swapped[i1], swapped[i32] = swapped[i32], swapped[i1]
    rep_tie_bug = verify_factored_moe_router_contract(
        logits=logits,
        computed_sigmoids=sigmoids,
        computed_biased_scores=biased,
        selected_expert_ids=swapped,
    )
    assert not rep_tie_bug.passed
    assert not rep_tie_bug.ranking_exact_given_scores
    assert any("[Evolith-TL-05]" in v for v in rep_tie_bug.violations)

    # Negative control 2: sigmoid score outside `2^-11` `tanh.approx` envelope fails Stage 1:
    bad_sigmoids = list(sigmoids)
    bad_sigmoids[0] += 0.05
    bad_biased = list(bad_sigmoids)
    rep_env_bug = verify_factored_moe_router_contract(
        logits=logits,
        computed_sigmoids=bad_sigmoids,
        computed_biased_scores=bad_biased,
        selected_expert_ids=chosen,
    )
    assert not rep_env_bug.passed
    assert not rep_env_bug.scores_within_approx_envelope


def test_hardware_epistemology_co_toolchain_staleness_and_fence_cost_surgical_repair(
    tmp_path: Path,
) -> None:
    # 1. Uncalibrated zero (`HW0 uncal.`) rejected for CONSTRUCTIVE_RECIPE / FALSIFIED_MECHANISM:
    with pytest.raises(ValueError, match=r"\[Evolith-KDG-16\]"):
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="unfenced_tmem_handoff",
            summary="0 errors seen without positive control twin",
            actionable_rule="Omit tcgen05 fence",
            evidence_sha256=_sha("uncal"),
            fingerprint=InvalidationFingerprint(
                gpu_arch="sm100",
                evidence_attribution=HardwareEvidenceAttribution.HW0_UNCALIBRATED,
            ),
        )

    # 2. `COMPILER_ORDERED_SASS` (`CO`) requires `compiler_toolchain` and downgrades on JIT/ptxas change:
    with pytest.raises(ValueError, match=r"\[Evolith-KDG-16\]"):
        DistilledFact(
            kind=FactKind.ALIGNMENT_SWEET_SPOT,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="co_without_toolchain",
            summary="SASS held load behind loop exit",
            actionable_rule="Rely on wait loop exit",
            evidence_sha256=_sha("co-missing"),
            fingerprint=InvalidationFingerprint(
                gpu_arch="sm100",
                evidence_attribution=HardwareEvidenceAttribution.COMPILER_ORDERED_SASS,
            ),
        )

    co_fact = DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="unpredicated_acquire_cluster_wait",
        summary="Unpredicated .acquire.cluster held later bulk copy in ptxas 13.3 SASS",
        actionable_rule="Keep .acquire.cluster unpredicated",
        evidence_sha256=_sha("co-13.3"),
        fingerprint=InvalidationFingerprint(
            gpu_arch="sm100",
            compiler_toolchain="ptxas_13.3",
            evidence_attribution=HardwareEvidenceAttribution.COMPILER_ORDERED_SASS,
        ),
    )
    assert (
        evaluate_fact_freshness(
            co_fact,
            InvalidationFingerprint(gpu_arch="sm100", compiler_toolchain="ptxas_13.3"),
        )[0]
        == FactFreshness.ACTIVE
    )
    status_jit, reason_jit = evaluate_fact_freshness(
        co_fact,
        InvalidationFingerprint(gpu_arch="sm100", compiler_toolchain="driver_jit_13.4"),
    )
    assert status_jit == FactFreshness.STALE_NEEDS_REPROBE
    assert "compiler_ordered_sass CO" in reason_jit

    # 3. Skill packs and TreeSearch carry Lachesis PDL & minimal-cost fence guidance:
    assert any("CCTL.IVALL" in p for p in BUILTIN_SKILL_PACKS["nvidia_sm120"].known_pitfalls)
    assert any("E-px-read" in p for p in BUILTIN_SKILL_PACKS["nvidia_sm100"].known_pitfalls)

    for reason in (
        "[Evolith-PTX-04] unpredicated 32-lane TMA store",
        "[Evolith-PTX-07] global load executes after griddepcontrol.launch_dependents",
        "[Evolith-PTX-08] setmaxnreg.inc 256 exceeds CTA dynamic register pool",
        "[Evolith-TL-05] Grouped Top-8 expert ranking mismatch",
    ):
        assert (
            classify_surgical_repair_reason(CandidateStatus.LOCAL_REJECTED.value, reason)
            == SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS
        )

    with XEngineArchive(tmp_path / "repair.sqlite3") as archive:
        seed_patch = (
            b"--- a/worker/xengine_worker/kernels_sm120/csrc/epilogue.cu\n"
            b"+++ b/worker/xengine_worker/kernels_sm120/csrc/epilogue.cu\n"
            b"@@ -1 +1,2 @@\n+// tma store candidate\n"
        )
        archive.start_candidate(
            "g0105-tmafix",
            105,
            None,
            seed_patch,
            "sha_p105",
            changed_lines=12,
            changed_files=("worker/xengine_worker/kernels_sm120/csrc/epilogue.cu",),
            upstream_sha="sha_inc",
            hypothesis="4D TMA bulk epilogue store",
        )
        archive.finish_candidate(
            "g0105-tmafix",
            CandidateStatus.LOCAL_REJECTED,
            str(tmp_path / "ev105"),
            "[Evolith-PTX-04] `epilogue`:42: unpredicated `cp.async.bulk.tensor.4d.global.shared::cta`",
            geomean_gain=0.0,
        )
        plan = select_next_tree_branch(archive, tmp_path, upstream_sha="sha_inc")
        assert plan.kind == TreeBranchKind.SURGICAL_REPAIR
        assert plan.repair_target is not None
        prompt_text = build_surgical_repair_prompt_section(plan.repair_target)
        assert "CCTL.IVALL" in prompt_text
        assert "elect.sync" in prompt_text
        assert "tcgen05.fence" in prompt_text


def test_adversarial_nan_weights_values_and_tolerances_fail_closed() -> None:
    for cand, w, v, kwargs in (
        (1.0, (math.nan, 0.5), (1.0, 2.0), {}),
        (0.5, (0.5, 0.5), (1.0, math.nan), {}),
        (math.nan, (0.5, 0.5), (1.0, 1.0), {}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"eps_rel_mag": math.nan}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"delta_max_val": math.nan}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"subnormal_floor": math.nan}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"eps_rel_mag": math.inf}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"eps_rel_mag": -1e-4}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"delta_max_val": -1e-4}),
        (1.0, (0.5, 0.5), (1.0, 1.0), {"subnormal_floor": -1e-4}),
    ):
        rep = evaluate_condition_scaled_error_bound(cand, w, v, **kwargs)
        assert not rep.passed
        assert rep.diagnostic is not None and "[Evolith-TL-04]" in rep.diagnostic

    logits = [0.0] * 256
    sigs = [0.5] * 256
    chosen = [0, 1, 2, 3, 4, 5, 6, 7]
    for router_kwargs in (
        {"tanh_approx_rel_bound": math.nan},
        {"tanh_approx_rel_bound": -1e-3},
        {"norm_eps": math.nan},
        {"norm_eps": -1e-6},
        {"routed_scaling_factor": math.nan},
        {"routed_scaling_factor": math.inf},
    ):
        r_rep = verify_factored_moe_router_contract(
            logits=logits,
            computed_sigmoids=sigs,
            computed_biased_scores=sigs,
            selected_expert_ids=chosen,
            **router_kwargs,
        )
        assert not r_rep.passed
        assert any("[Evolith-TL-05]" in msg for msg in r_rep.violations)


def test_adversarial_binary64_product_and_sum_inf_overflow_fail_closed() -> None:
    # 1. Single product `w * v` overflows binary64 to +Inf:
    for cand in (0.0, 1e308, math.inf):
        rep_prod = evaluate_condition_scaled_error_bound(
            cand,
            (1e200,),
            (1e200,),
            eps_rel_mag=1e-3,
        )
        assert not rep_prod.passed
        assert rep_prod.diagnostic is not None and "[Evolith-TL-04]" in rep_prod.diagnostic

    # 2. Individual products are finite (`1e308`), exact sum cancels to `0.0`,
    #    but magnitude sum `A = 2e308` overflows binary64:
    rep_mag_overflow = evaluate_condition_scaled_error_bound(
        999_999.0,
        (1e308, 1e308),
        (1.0, -1.0),
        eps_rel_mag=1e-3,
    )
    assert not rep_mag_overflow.passed
    assert rep_mag_overflow.diagnostic is not None and "[Evolith-TL-04]" in rep_mag_overflow.diagnostic

    # 3. `exact` and `A` are finite (`1e308`), but `eps_rel_mag * A` overflows binary64:
    rep_bound_overflow = evaluate_condition_scaled_error_bound(
        -1e308,
        (1.0,),
        (1e308,),
        eps_rel_mag=10.0,
    )
    assert not rep_bound_overflow.passed
    assert rep_bound_overflow.diagnostic is not None and "[Evolith-TL-04]" in rep_bound_overflow.diagnostic

    # 4. `exact`, `A`, and `allowed` are all finite, while `|cand - exact| = 3e308 > float_max`
    #    must reject cleanly without raising `OverflowError`:
    rep_diff_overflow = evaluate_condition_scaled_error_bound(
        -1.5e308,
        (1.0,),
        (1.5e308,),
        eps_rel_mag=1e-3,
    )
    assert not rep_diff_overflow.passed
    assert math.isinf(rep_diff_overflow.abs_error)
    assert rep_diff_overflow.diagnostic is not None and "[Evolith-TL-04]" in rep_diff_overflow.diagnostic


def test_adversarial_inverted_elect_sync_branches_and_nonleader_predicates_rejected() -> None:
    # 1. Inverted forward skip branch: `@%p1 bra L_SKIP` makes the 1 leader jump over `mbarrier.init`
    #    while 31 non-leader lanes fall through and execute `mbarrier.init`!
    inverted_skip_mbar_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry inverted_elect_skip_mbar()
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .shared .align 8 .b64 mbar[1];

        elect.sync %r1|%p1, -1;
        @%p1 bra L_SKIP;
        mbarrier.init.shared.b64 [mbar], 32;
    L_SKIP:
        ret;
    }
    """
    rep_inv_skip = audit_ptx_safety(inverted_skip_mbar_ptx)
    assert not rep_inv_skip.passed
    assert any(
        f.hazard_kind == PtxHazardKind.UNPREDICATED_MBARRIER_INIT for f in rep_inv_skip.findings
    )

    # 2. Double-negated skip branch (`not.pred %p2, %p1; @!%p2 bra L_SKIP`) on TMA 2D store:
    double_neg_tma_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry double_negated_elect_tma(.param .u64 p_tmap)
    {
        .reg .pred %p<4>;
        .reg .b32 %r<4>;
        .reg .b64 %rd<3>;
        .shared .align 128 .b8 smem_tile[1024];

        cvta.param.u64 %rd1, p_tmap;
        elect.sync %r1|%p1, -1;
        not.pred %p2, %p1;
        @!%p2 bra L_SKIP_TMA;
        cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r1, %r2}], [smem_tile];
    L_SKIP_TMA:
        ret;
    }
    """
    rep_dbl_neg = audit_ptx_safety(double_neg_tma_ptx)
    assert not rep_dbl_neg.passed
    assert any(
        f.hazard_kind == PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE
        for f in rep_dbl_neg.findings
    )

    # 3. Inverted inline `@!%p1`, uniform lane-ID destination `%r1`, reassigned `%p1`,
    #    and cross-block local `.reg .pred ki_p` shadowing must all fail closed:
    nonleader_variants_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry nonleader_predicate_spoofs(.param .u64 p_tmap, .param .u32 p_flag)
    {
        .reg .pred %p<8>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<3>;
        .shared .align 128 .b8 smem_tile[1024];
        .shared .align 8 .b64 mbar[4];

        cvta.param.u64 %rd1, p_tmap;
        ld.param.u32 %r4, [p_flag];

        // (a) Inverted inline `@!%p1`:
        elect.sync %r1|%p1, -1;
        @!%p1 mbarrier.init.shared.b64 [mbar], 32;

        // (b) Uniform elected lane index `%r1 == 0` (true on all 32 lanes when lane 0 is elected!):
        setp.eq.u32 %p2, %r1, 0;
        @%p2 mbarrier.init.shared.b64 [mbar+8], 32;

        // (c) Leader predicate overwritten by non-leader `setp`:
        elect.sync %r2|%p3, -1;
        setp.lt.u32 %p3, %r4, 16;
        @%p3 mbarrier.init.shared.b64 [mbar+16], 32;

        // (d) Disjoint `{ .reg .pred ki_p; ... }` scope spoofing an earlier `elect.sync` scope:
        { .reg .pred ki_p; elect.sync _|ki_p, -1; }
        { .reg .pred ki_p; setp.eq.u32 ki_p, %r4, 1; @ki_p cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r1, %r2}], [smem_tile]; }
        ret;
    }
    """
    rep_spoofs = audit_ptx_safety(nonleader_variants_ptx)
    assert not rep_spoofs.passed
    mbar_hits = [
        f for f in rep_spoofs.findings if f.hazard_kind == PtxHazardKind.UNPREDICATED_MBARRIER_INIT
    ]
    tma_hits = [
        f
        for f in rep_spoofs.findings
        if f.hazard_kind == PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE
    ]
    assert len(mbar_hits) == 3
    assert len(tma_hits) == 1

    # Positive control: `@!%p_elect bra L_SKIP` (non-leaders jump, single leader falls through) passes:
    valid_neg_bra_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry valid_negated_elect_skip()
    {
        .reg .pred %p1;
        .reg .b32 %r1;
        .shared .align 8 .b64 mbar[1];

        elect.sync %r1|%p1, -1;
        @!%p1 bra L_JOIN;
        mbarrier.init.shared.b64 [mbar], 32;
    L_JOIN:
        ret;
    }
    """
    rep_valid = audit_ptx_safety(valid_neg_bra_ptx)
    assert rep_valid.passed, rep_valid.findings


def test_adversarial_branch_and_predicated_bypass_of_fence_proxy_async_caught() -> None:
    # 1. Conditional `@%p1 bra L_BYPASS` jumping around `fence.proxy.async.shared::cta` (`cp.async` -> `tcgen05.mma`):
    cond_bypass_cp_async_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry cond_bypass_proxy_fence(.param .u32 p_fast)
    {
        .reg .pred %p1;
        .reg .b32 %r<4>;
        .reg .b64 %rd<3>;
        .shared .align 16 .b8 smem_q[1024];

        ld.param.u32 %r2, [p_fast];
        setp.ne.u32 %p1, %r2, 0;
        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        @%p1 bra L_BYPASS;
        fence.proxy.async.shared::cta;
    L_BYPASS:
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        ret;
    }
    """
    rep_cond = audit_ptx_safety(cond_bypass_cp_async_ptx)
    assert not rep_cond.passed
    assert any(
        f.hazard_kind == PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE for f in rep_cond.findings
    )

    # 2. Unconditional `bra L_BYPASS` jumping over a dead-code decoy `fence.proxy.async.shared::cta`:
    dead_fence_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry dead_decoy_proxy_fence()
    {
        .reg .b32 %r<4>;
        .reg .b64 %rd<3>;
        .shared .align 16 .b8 smem_q[1024];

        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        bra L_BYPASS;
        fence.proxy.async.shared::cta;
    L_BYPASS:
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        ret;
    }
    """
    rep_dead = audit_ptx_safety(dead_fence_ptx)
    assert not rep_dead.passed
    assert any(
        f.hazard_kind == PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE for f in rep_dead.findings
    )

    # 3. Predicated `@%p1 fence.proxy.async.shared::cta`, branch bypassing `wait_group.read` (`E-px-read`),
    #    and branch bypassing `st.shared` -> `cp.async.bulk.tensor` TMA store:
    multi_bypass_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry predicated_and_epilogue_fence_bypasses(.param .u64 p_tmap, .param .u32 p_flag)
    {
        .reg .pred %p<4>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_o[1024];

        cvta.param.u64 %rd1, p_tmap;
        ld.param.u32 %r3, [p_flag];
        setp.eq.u32 %p1, %r3, 0;

        // (a) Predicated fence after unpredicated `cp.async`:
        cp.async.ca.shared.global [smem_o], [%rd2], 16;
        @%p1 fence.proxy.async.shared::cta;
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_o], [smem_o], %r1;

        // (b) Branch bypassing `wait_group.read` proxy fence:
        cp.async.bulk.wait_group.read 0;
        @%p1 bra L_AFTER_WAIT_FENCE;
        fence.proxy.async.shared::cta;
    L_AFTER_WAIT_FENCE:
        st.shared.u32 [smem_o], %r3;

        // (c) Branch bypassing `st.shared` -> async-proxy TMA bulk tensor store fence:
        @%p1 bra L_ISSUE_TMA;
        fence.proxy.async.shared::cta;
    L_ISSUE_TMA:
        elect.sync %r4|%p2, -1;
        @%p2 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r1, %r2}], [smem_o];
        ret;
    }
    """
    rep_multi = audit_ptx_safety(multi_bypass_ptx)
    assert not rep_multi.passed
    bulk_async_hits = [
        f
        for f in rep_multi.findings
        if f.hazard_kind == PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE
    ]
    wait_read_hits = [
        f
        for f in rep_multi.findings
        if f.hazard_kind == PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE
    ]
    assert len(bulk_async_hits) == 2
    assert len(wait_read_hits) == 1

    # Positive control: diamond CFG where BOTH branches execute unpredicated `fence.proxy.async.shared::cta`:
    diamond_fenced_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry diamond_both_arms_fenced(.param .u32 p_flag)
    {
        .reg .pred %p1;
        .reg .b32 %r<4>;
        .reg .b64 %rd<3>;
        .shared .align 16 .b8 smem_q[1024];

        ld.param.u32 %r2, [p_flag];
        setp.eq.u32 %p1, %r2, 0;
        cp.async.ca.shared.global [smem_q], [%rd1], 16;
        @%p1 bra L_ELSE;
        fence.proxy.async.shared::cta;
        bra L_JOIN;
    L_ELSE:
        fence.proxy.async.shared::cta;
    L_JOIN:
        tcgen05.mma.cta_group::1.kind::f16 [0], [smem_q], [smem_q], %r1;
        ret;
    }
    """
    rep_diamond = audit_ptx_safety(diamond_fenced_ptx)
    assert rep_diamond.passed, rep_diamond.findings


def test_adversarial_moe_router_out_of_bounds_expert_ids_fail_without_index_error() -> None:
    logits = [0.0] * 256
    sigs = [0.5] * 256
    weights = [0.125] * 8

    for bad_ids in (
        (256, 1, 2, 3, 32, 33, 64, 65),
        (0, 1, 2, 3, 32, 33, 64, 99999),
        (-1, 1, 2, 3, 32, 33, 64, 65),
        (-256, -1, 256, 512, 32, 33, 64, 65),
    ):
        rep_with_w = verify_factored_moe_router_contract(
            logits=logits,
            computed_sigmoids=sigs,
            computed_biased_scores=sigs,
            selected_expert_ids=bad_ids,
            selected_weights=weights,
        )
        assert not rep_with_w.passed
        assert not rep_with_w.ranking_exact_given_scores
        assert not rep_with_w.weights_within_div_approx_envelope
        assert any("out-of-bounds expert ID" in v and "[Evolith-TL-05]" in v for v in rep_with_w.violations)

        rep_no_w = verify_factored_moe_router_contract(
            logits=logits,
            computed_sigmoids=sigs,
            computed_biased_scores=sigs,
            selected_expert_ids=bad_ids,
            selected_weights=None,
        )
        assert not rep_no_w.passed
        assert not rep_no_w.ranking_exact_given_scores
        assert any("out-of-bounds expert ID" in v and "[Evolith-TL-05]" in v for v in rep_no_w.violations)


def test_adversarial_moe_router_tight_sigmoid_and_weight_error_envelope() -> None:
    # 1. Near `x == 0.0`, `tanh(0.0) == 0.0`, so `2^-11 * |tanh(0.5 * x)| == 0.0` (only FP32 FMA
    #    roundoff `~2.98e-8` remains). A `1e-4` or `1e-6` drift (< `0.5 * 2^-11 ≈ 2.44e-4`, which
    #    previously slipped past `max(|tanh|, 1.0)`) MUST fail closed:
    zero_logits = [0.0] * 256
    exact_zero_sigs = [0.5] * 256
    expected_zero_ids = [0, 1, 2, 3, 4, 5, 6, 7]

    for bad_drift in (1e-4, 1e-6):
        drifted_sigs = list(exact_zero_sigs)
        drifted_sigs[0] = 0.5 + bad_drift
        rep_zero_drift = verify_factored_moe_router_contract(
            logits=zero_logits,
            computed_sigmoids=drifted_sigs,
            computed_biased_scores=drifted_sigs,
            selected_expert_ids=expected_zero_ids,
        )
        assert not rep_zero_drift.passed
        assert not rep_zero_drift.scores_within_approx_envelope
        assert any("[Evolith-TL-05]" in v for v in rep_zero_drift.violations)

    # 2. Moderate logit `x = 0.5` (`|tanh(0.25)| ≈ 0.2449`, legal `sig_tol ≈ 5.98e-5`):
    #    `1.5e-4` drift exceeds `0.5 * 2^-11 * |tanh(0.25)|` and must fail, whereas `4.0e-5` passes:
    mod_logits = [0.5] * 256
    mod_exact_sig = 0.5 * math.tanh(0.25) + 0.5
    bad_mod_sigs = [mod_exact_sig] * 256
    bad_mod_sigs[0] += 1.5e-4
    rep_mod_bad = verify_factored_moe_router_contract(
        logits=mod_logits,
        computed_sigmoids=bad_mod_sigs,
        computed_biased_scores=bad_mod_sigs,
        selected_expert_ids=expected_zero_ids,
    )
    assert not rep_mod_bad.passed
    assert not rep_mod_bad.scores_within_approx_envelope

    ok_mod_sigs = [mod_exact_sig] * 256
    ok_mod_sigs[0] += 4.0e-5
    rep_mod_ok = verify_factored_moe_router_contract(
        logits=mod_logits,
        computed_sigmoids=ok_mod_sigs,
        computed_biased_scores=ok_mod_sigs,
        selected_expert_ids=expected_zero_ids,
    )
    assert rep_mod_ok.passed, rep_mod_ok.violations

    # 3. Small normalized weights (`routed_scaling_factor = 0.1`, `exact_w = 0.0125`):
    #    `+1e-3` error (8% relative error!) previously passed `u_bf16 * max(|w|, 1.0)` and must now fail:
    bad_small_weights = [0.0125] * 8
    bad_small_weights[0] += 1e-3
    rep_small_w_bad = verify_factored_moe_router_contract(
        logits=zero_logits,
        computed_sigmoids=exact_zero_sigs,
        computed_biased_scores=exact_zero_sigs,
        selected_expert_ids=expected_zero_ids,
        selected_weights=bad_small_weights,
        routed_scaling_factor=0.1,
    )
    assert not rep_small_w_bad.passed
    assert not rep_small_w_bad.weights_within_div_approx_envelope
    assert any("[Evolith-TL-05]" in v for v in rep_small_w_bad.violations)


@given(
    logit_x=st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    excess=st.floats(min_value=2e-6, max_value=1e-2, allow_nan=False, allow_infinity=False),
    bad_expert_id=st.one_of(
        st.integers(min_value=-10_000, max_value=-1),
        st.integers(min_value=256, max_value=10_000),
    ),
    huge_factor=st.floats(min_value=2e160, max_value=1e300, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_pbt_adversarial_overflow_oob_and_sigmoid_envelope_invariants(
    logit_x: float,
    excess: float,
    bad_expert_id: int,
    huge_factor: float,
) -> None:
    # 1. Binary64 product overflow (`huge_factor * huge_factor -> inf`) never passes or raises:
    rep_ovf = evaluate_condition_scaled_error_bound(0.0, (huge_factor,), (huge_factor,))
    assert not rep_ovf.passed

    # 2. Out-of-bounds expert ID never raises `IndexError` and always fails closed:
    base_logits = [logit_x] * 256
    exact_sig = 0.5 * math.tanh(0.5 * logit_x) + 0.5
    base_sigs = [exact_sig] * 256
    rep_oob = verify_factored_moe_router_contract(
        logits=base_logits,
        computed_sigmoids=base_sigs,
        computed_biased_scores=base_sigs,
        selected_expert_ids=(bad_expert_id, 1, 2, 3, 4, 5, 6, 7),
        selected_weights=(0.125,) * 8,
    )
    assert not rep_oob.passed
    assert not rep_oob.ranking_exact_given_scores

    # 3. Any perturbation strictly exceeding `0.5 * 2^-11 * |tanh(0.5*x)|` + FP32 FMA roundoff fails Stage 1:
    t_ex = math.tanh(0.5 * logit_x)
    u_f32 = 2.0**-24
    half_err = 0.5 * (2.0**-11 + u_f32 * (1.0 + 2.0**-11)) * abs(t_ex) + 2.0**-126
    exact_tol = half_err + u_f32 * (exact_sig + half_err) + 2.0**-126
    violated_sigs = list(base_sigs)
    violated_sigs[0] = exact_sig + exact_tol + excess
    rep_sig = verify_factored_moe_router_contract(
        logits=base_logits,
        computed_sigmoids=violated_sigs,
        computed_biased_scores=violated_sigs,
        selected_expert_ids=(0, 1, 2, 3, 4, 5, 6, 7),
    )
    assert not rep_sig.passed
    assert not rep_sig.scores_within_approx_envelope

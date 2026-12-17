"""Lachesis-calibrated PTX verification, condition-scaled bounds, factored MoE router & CO epistemology tests."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from hypothesis import given, settings, strategies as st
import pytest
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
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.task import CandidateStatus
from evolith.zstep.tree_search import (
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
            "zstep-audit-ptx",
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

    with ZStepArchive(tmp_path / "repair.sqlite3") as archive:
        seed_patch = (
            b"--- a/worker/zstep_worker/kernels_sm120/csrc/epilogue.cu\n"
            b"+++ b/worker/zstep_worker/kernels_sm120/csrc/epilogue.cu\n"
            b"@@ -1 +1,2 @@\n+// tma store candidate\n"
        )
        archive.start_candidate(
            "g0105-tmafix",
            105,
            None,
            seed_patch,
            "sha_p105",
            changed_lines=12,
            changed_files=("worker/zstep_worker/kernels_sm120/csrc/epilogue.cu",),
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

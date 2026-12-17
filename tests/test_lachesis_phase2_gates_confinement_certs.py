"""Lachesis Phase-2 regression tests: E-reacquire/D-TXP, write confinement, witness certificates, formal surface & zstep Triton drift gates."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from evolith.cli import app
from evolith.core import (
    KvPrefixSpecLedger,
    PrecisionTrack,
    build_protocol_witness_certificate,
    verify_protocol_witness_certificate,
)
from evolith.formal import (
    FORMAL_SURFACE_LEDGER,
    FormalDepartureDirection,
    FormalSurfaceEntry,
    PtxHazardKind,
    audit_formal_surface_completeness,
    audit_ptx_safety,
)
from evolith.zstep.gates import (
    audit_triton_reduction_layout_drift,
    diagnose_parity_report,
    evaluate_hot_prescreen,
)
from evolith.zstep.task import CandidateStatus
from evolith.zstep.tree_search import (
    SurgicalRepairCategory,
    build_surgical_repair_prompt_section,
    classify_surgical_repair_reason,
    SurgicalRepairTarget,
)


def test_ptx_tma_ring_reacquire_and_piecewise_expect_tx_hazards() -> None:
    # 1. Missing `[FULL]` re-acquire in cyclic TMA ring loop (waits only on `[mbar_empty]`):
    missing_reacquire_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry tma_ring_no_full_reacquire(.param .u64 p_tmap, .param .u32 p_iters)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<12>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_ring[16384];
        .shared .align 8 .b64 mbar_full[1];
        .shared .align 8 .b64 mbar_empty[1];

        cvta.param.u64 %rd1, p_tmap;
        ld.param.u32 %r8, [p_iters];
        mov.b32 %r9, 0;
        mov.b32 %r10, 0;

    L_RING:
        { .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared.b64 P1, [mbar_empty], %r10; @P1 bra DONE; bra LAB_WAIT; DONE: }
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_full], 16384;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_ring], [%rd1, {%r2, %r3}], [mbar_full];
        xor.b32 %r10, %r10, 1;
        add.s32 %r9, %r9, 1;
        setp.lt.s32 %p2, %r9, %r8;
        @%p2 bra L_RING;
        ret;
    }
    """
    rep_no_rq = audit_ptx_safety(missing_reacquire_ptx)
    assert not rep_no_rq.passed
    assert any(
        f.hazard_kind == PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD
        and "E-reacquire" in f.message
        for f in rep_no_rq.findings
    )

    # 2. `[FULL]` re-acquire placed inside `elect.sync` single-lane block (31 non-leaders skip it!)
    #    OR bypassed via conditional branch:
    leader_only_reacquire_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry tma_ring_leader_only_reacquire(.param .u64 p_tmap, .param .u32 p_iters)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<12>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_ring[16384];
        .shared .align 8 .b64 mbar_full[1];
        .shared .align 8 .b64 mbar_empty[1];

        cvta.param.u64 %rd1, p_tmap;
        ld.param.u32 %r8, [p_iters];
        mov.b32 %r9, 0;
        mov.b32 %r10, 0;

    L_RING:
        elect.sync %r1|%p1, -1;
        @!%p1 bra L_AFTER_BAD_RQ;
        mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_full], %r10;
    L_AFTER_BAD_RQ:
        { .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared.b64 P1, [mbar_empty], %r10; @P1 bra DONE; bra LAB_WAIT; DONE: }
        @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_full], 16384;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_ring], [%rd1, {%r2, %r3}], [mbar_full];
        bar.warp.sync 0xffffffff;
        xor.b32 %r10, %r10, 1;
        add.s32 %r9, %r9, 1;
        setp.lt.s32 %p2, %r9, %r8;
        @%p2 bra L_RING;
        ret;
    }
    """
    rep_leader_rq = audit_ptx_safety(leader_only_reacquire_ptx)
    assert not rep_leader_rq.passed
    assert any(
        f.hazard_kind == PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD
        for f in rep_leader_rq.findings
    )

    # 3. Piecewise `D-TXP` (`T1318`) split `expect_tx` with a decoy wait on an unrelated barrier:
    split_expect_tx_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry split_expect_tx_with_decoy_wait(.param .u64 p_tmap)
    {
        .reg .pred %p<4>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_a[8192];
        .shared .align 8 .b64 mbar_a[1];
        .shared .align 8 .b64 mbar_decoy[1];

        cvta.param.u64 %rd1, p_tmap;
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_a], 4096;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_a], [%rd1, {%r2, %r3}], [mbar_a];
        mbarrier.try_wait.parity.shared.b64 %p2, [mbar_decoy], 0;
        @%p1 mbarrier.expect_tx.shared.b64 [mbar_a], 4096;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_a+4096], [%rd1, {%r4, %r5}], [mbar_a];
        ret;
    }
    """
    rep_split_tx = audit_ptx_safety(split_expect_tx_ptx)
    assert not rep_split_tx.passed
    assert any(
        f.hazard_kind == PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD
        and "D-TXP" in f.message
        for f in rep_split_tx.findings
    )

    # 4. Positive control: all-lane `[mbar_full]` re-acquire outside `elect.sync` + single 8192B `expect_tx`:
    clean_ring_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry tma_ring_reacquired_clean(.param .u64 p_tmap, .param .u32 p_iters)
    {
        .reg .pred %p<6>;
        .reg .b32 %r<12>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_ring[8192];
        .shared .align 8 .b64 mbar_full[1];
        .shared .align 8 .b64 mbar_empty[1];

        cvta.param.u64 %rd1, p_tmap;
        ld.param.u32 %r8, [p_iters];
        mov.b32 %r9, 0;
        mov.b32 %r10, 0;

    L_RING:
        { .reg .pred %rq; RQ_0: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %rq, [mbar_full], %r10; @!%rq bra RQ_0; }
        { .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared.b64 P1, [mbar_empty], %r10; @P1 bra DONE; bra LAB_WAIT; DONE: }
        elect.sync %r1|%p1, -1;
        @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_full], 8192;
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_ring], [%rd1, {%r2, %r3}], [mbar_full];
        @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_ring+4096], [%rd1, {%r4, %r5}], [mbar_full];
        xor.b32 %r10, %r10, 1;
        add.s32 %r9, %r9, 1;
        setp.lt.s32 %p2, %r9, %r8;
        @%p2 bra L_RING;
        ret;
    }
    """
    rep_clean = audit_ptx_safety(clean_ring_ptx)
    assert rep_clean.passed, rep_clean.findings


def test_ptx_batch_invariance_approx_constant_fold_and_fp_atomics() -> None:
    drift_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry approx_fold_and_splitk_atomic(.param .u64 p_out)
    {
        .reg .f32 %f<6>;
        .reg .b32 %r<4>;
        .reg .b64 %rd<3>;

        ld.param.u64 %rd1, [p_out];
        cvta.to.global.u64 %rd2, %rd1;
        ex2.approx.ftz.f32 %f1, 0f3F800000;
        mov.b32 %r1, 0f40000000;
        rcp.approx.ftz.f32 %r2, %r1;
        atom.global.add.f32 %f3, [%rd2], %f1;
        red.global.add.bf16x2 [%rd2+4], %r2;
        ret;
    }
    """
    rep_obs = audit_ptx_safety(drift_ptx, require_explicit_fp_rounding=False)
    assert rep_obs.passed
    assert rep_obs.constant_folded_approx_sites == 2
    assert rep_obs.nondeterministic_fp_atomic_sites == 2

    rep_inv = audit_ptx_safety(drift_ptx, require_explicit_fp_rounding=True)
    assert not rep_inv.passed
    inv_hits = [
        f
        for f in rep_inv.findings
        if f.hazard_kind == PtxHazardKind.BATCH_INVARIANCE_APPROX_FOLD_OR_FP_ATOMIC
    ]
    assert len(inv_hits) == 4


def test_ptx_static_global_write_confinement_non_vacuity_and_loc_directives() -> None:
    # 1. Valid kernel with `.loc` debug directives (no semicolons!), multi-hop integer offsets,
    #    and a generic-address store to `.shared` — writes ONLY `param_out`:
    confined_ok_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry confined_epilogue(
        .param .u64 param_in,
        .param .u64 param_out,
        .param .u32 param_stride
    )
    {
        .reg .b32 %r<8>;
        .reg .b64 %rd<12>;
        .reg .f32 %f<4>;
        .shared .align 16 .b8 smem_tmp[64];

        ld.param.u64 %rd1, [param_in];
        ld.param.u64 %rd2, [param_out];
        ld.param.u32 %r1, [param_stride];
        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;
        mov.u32 %r2, %tid.x;
        mul.wide.u32 %rd5, %r2, 4;
        add.s64 %rd6, %rd5, 16;
        add.s64 %rd7, %rd3, %rd6;
        add.s64 %rd8, %rd4, %rd6;
        .loc 1 42 5
        ld.global.f32 %f1, [%rd7];
        cvta.shared.u64 %rd9, smem_tmp;
        st.f32 [%rd9], %f1;
        .loc 1 45 5
        st.global.f32 [%rd8], %f1;
        ret;
    }
    """
    rep_ok = audit_ptx_safety(confined_ok_ptx, allowed_output_params=("param_out",))
    assert rep_ok.passed, rep_ok.findings
    assert rep_ok.global_write_roots["confined_epilogue"] == ("param:param_out",)

    # Read-only contract (`allowed_output_params=()`) rejects even `param_out` write:
    rep_ro = audit_ptx_safety(confined_ok_ptx, allowed_output_params=())
    assert not rep_ro.passed
    assert any(
        f.hazard_kind == PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS for f in rep_ro.findings
    )

    # 2. Adversarial write-confinement violations:
    #    - `.loc` right before an unauthorized write to `param_in`,
    #    - generic-address `st.f32` (omitting `.global`) to `param_in`,
    #    - `selp.b64` muxing `param_out` and `param_in`,
    #    - struct-field offset write `[params+16]` when only `params+144` is allowed!
    violating_writes_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .global .align 4 .b8 g_rogue[16];
    .visible .entry rogue_writer(
        .param .u64 param_in,
        .param .u64 param_out,
        .param .align 8 .b8 params[224]
    )
    {
        .reg .pred %p1;
        .reg .b32 %r<4>;
        .reg .b64 %rd<10>;
        .reg .f32 %f1;

        ld.param.u64 %rd1, [param_in];
        ld.param.u64 %rd2, [param_out];
        ld.param.u64 %rd3, [params+16];
        ld.param.u64 %rd4, [params+144];
        cvta.to.global.u64 %rd5, %rd1;
        cvta.to.global.u64 %rd6, %rd2;

        // (a) `.loc` directive before generic-address store (no `.global` token!) into `param_in`:
        .loc 2 99 3
        st.f32 [%rd1], %f1;

        // (b) `selp.b64` muxing allowed `param_out` with read-only `param_in`:
        setp.eq.u32 %p1, %r1, 0;
        selp.b64 %rd7, %rd6, %rd5, %p1;
        st.global.f32 [%rd7], %f1;

        // (c) Struct parameter field `+16` written when only `params+144` is declared output:
        cvta.to.global.u64 %rd8, %rd3;
        st.global.f32 [%rd8], %f1;

        // (d) Direct write to module global symbol `g_rogue`:
        st.global.u32 [g_rogue], %r1;
        ret;
    }
    """
    rep_rogue = audit_ptx_safety(
        violating_writes_ptx,
        allowed_output_params=("param_out", "params+144"),
    )
    assert not rep_rogue.passed
    conf_hits = [
        f
        for f in rep_rogue.findings
        if f.hazard_kind == PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS
    ]
    assert len(conf_hits) == 4

    # 3. Non-vacuity (`[Evolith-PTX-14]`): unconditional infinite loop & zero-entry PTX refusal:
    spin_hang_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry infinite_spin_kernel()
    {
    L_SPIN:
        bra L_SPIN;
    }
    """
    rep_spin = audit_ptx_safety(spin_hang_ptx)
    assert not rep_spin.passed
    assert any(
        f.hazard_kind == PtxHazardKind.VACUOUS_NO_REACHABLE_KERNEL_EXIT for f in rep_spin.findings
    )

    rep_empty_strict = audit_ptx_safety(".version 8.8\n.target sm_103a\n", fail_closed_unmodeled=True)
    assert not rep_empty_strict.passed
    assert any(
        f.hazard_kind == PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT
        for f in rep_empty_strict.findings
    )


def test_search_independent_protocol_witness_certificates_and_formal_surface() -> None:
    # 1. Machine-audited `FORMAL_SURFACE_LEDGER` covers 100% of `PtxHazardKind` + open corners:
    surf = audit_formal_surface_completeness()
    assert surf.passed, surf.violations
    assert set(surf.covered_ptx_hazards) == {h.value for h in PtxHazardKind}
    assert "Evolith-PTX-LB-GAP" in surf.open_corners

    # Removing an entry or removing `open_corner` fails closed with `[Evolith-Surf-01]`:
    incomplete_entries = tuple(
        e for e in FORMAL_SURFACE_LEDGER if e.direction != FormalDepartureDirection.OPEN_CORNER
    )[:5]
    bad_surf = audit_formal_surface_completeness(incomplete_entries)
    assert not bad_surf.passed
    assert any("[Evolith-Surf-01]" in v for v in bad_surf.violations)

    dup_surf = audit_formal_surface_completeness(
        (*FORMAL_SURFACE_LEDGER, FormalSurfaceEntry.model_validate(FORMAL_SURFACE_LEDGER[0].model_dump()))
    )
    assert not dup_surf.passed

    # 2. Search-independent `ProtocolWitnessCertificate` (`Cert.admits` & `Cert.not_safe`):
    kv_actions = (
        "admit_prefill_2pages",
        "promote_completed_prefix",
        "spec_draft_cross_page",
        "spec_reject_cross_page_rewind",
        "cancel_promoted",
    )
    ref_ledger = KvPrefixSpecLedger(total_pages=4, apc_enabled=True)
    for act in kv_actions:
        ref_ledger.step_action(act)
    admit_cert = build_protocol_witness_certificate(
        protocol="kv_prefix_spec",
        claim_kind="admits_safe_run",
        case_name="kv_rewind_retire",
        actions=kv_actions,
        handler_config={"total_pages": 4, "apc_enabled": True},
        expected_final_snapshot=ref_ledger.snapshot(),
    )
    chk_ok = verify_protocol_witness_certificate(admit_cert)
    assert chk_ok.checked, chk_ok.reason
    assert chk_ok.steps_replayed == 5

    # Counterexample certificate (`Cert.not_safe`):
    not_safe_cert = build_protocol_witness_certificate(
        protocol="kv_prefix_spec",
        claim_kind="not_safe_counterexample",
        case_name="mut_no_rewind_trim",
        actions=(
            "admit_prefill_2pages",
            "promote_completed_prefix",
            "spec_draft_cross_page",
            "spec_reject_cross_page_rewind",
        ),
        handler_config={"total_pages": 4, "apc_enabled": True, "trim_kv_on_rewind": False},
        claimed_violated_invariant="INV_PAGE_LEASE_SUM",
    )
    chk_cex = verify_protocol_witness_certificate(not_safe_cert)
    assert chk_cex.checked, chk_cex.reason
    assert chk_cex.observed_violated_invariant == "INV_PAGE_LEASE_SUM"

    # Double-buffer ring guard-rejection certificate:
    ring_guard_cert = build_protocol_witness_certificate(
        protocol="double_buffer_ring",
        claim_kind="not_safe_counterexample",
        case_name="slot_exhaustion_blocked",
        actions=("init_pxb(True, True)", "launch(0)", "launch(1)", "launch(2)"),
        handler_config={"num_slots": 2, "max_inflight": 2},
        claimed_violated_invariant="STEP_REJECTED_BY_GUARD",
    )
    assert verify_protocol_witness_certificate(ring_guard_cert).checked

    # Adversarial certificate spoofs MUST all fail closed:
    tampered = admit_cert.model_copy(update={"actions": ("admit_prefill_2pages",)})
    assert not verify_protocol_witness_certificate(tampered).checked

    empty_cert = build_protocol_witness_certificate(
        protocol="workbench_2pc",
        claim_kind="admits_safe_run",
        case_name="vacuous_empty",
        actions=(),
    )
    assert not verify_protocol_witness_certificate(empty_cert).checked

    weakened_guard_admit = build_protocol_witness_certificate(
        protocol="double_buffer_ring",
        claim_kind="admits_safe_run",
        case_name="spoof_weakened_slot_guard",
        actions=("launch(0)", "launch(1)", "launch(2)"),
        handler_config={"num_slots": 2, "max_inflight": 2, "enforce_slot_wait": False},
    )
    chk_weak = verify_protocol_witness_certificate(weakened_guard_admit)
    assert not chk_weak.checked
    assert chk_weak.reason is not None and "[Evolith-Cert-02]" in chk_weak.reason


def test_zstep_gates_triton_reduction_layout_drift_and_lachesis_contracts(
    tmp_path: Path,
) -> None:
    # 1. Round-6 Triton reduction-layout change (`BLOCK_K: 64 -> 128`, `num_warps: 4 -> 8`)
    #    with FP32 accumulator on cancelling row (`A = 2000`, `exact = 0.0`, `cand = 0.0005`): PASSES!
    benign_reassoc = audit_triton_reduction_layout_drift(
        {
            "incumbent_layout": {"BLOCK_K": 64, "num_warps": 4},
            "candidate_layout": {"BLOCK_K": 128, "num_warps": 8},
            "incumbent_accumulate_dtype": "fp32",
            "candidate_accumulate_dtype": "fp32",
            "output_dtype": "bf16",
            "reduction_depth": 128,
            "samples": [
                {
                    "candidate_value": 0.0005,
                    "weights": [0.5, 0.5],
                    "values": [2000.0, -2000.0],
                }
            ],
        },
        precision_track=PrecisionTrack.LOSSLESS,
    )
    assert benign_reassoc.passed, benign_reassoc.reasons
    assert benign_reassoc.layout_changed

    # 2. Broken Round-6 reduction-layout variants fail closed:
    for bad_payload, expected_tag in (
        # (a) Accumulator narrowed from fp32 to bf16 on LOSSLESS track:
        (
            {
                "incumbent_accumulate_dtype": "fp32",
                "candidate_accumulate_dtype": "bf16",
                "output_dtype": "bf16",
                "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
            },
            "[Evolith-Drift-01]",
        ),
        # (b) Non-deterministic split-K atomic_add enabled under batch invariance:
        (
            {
                "split_k_atomic_add": True,
                "require_batch_invariance": True,
                "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
            },
            "[Evolith-Drift-01]",
        ),
        # (c) Drift far exceeds Higham condition-scaled bound:
        (
            {
                "incumbent_layout": {"BLOCK_K": 64},
                "candidate_layout": {"BLOCK_K": 128},
                "output_dtype": "fp16",
                "samples": [{"candidate_value": 1.25, "values": [0.5, 0.5]}],
            },
            "[Evolith-Drift-02]",
        ),
        # (d) Layout changed with zero samples/drift evidence attached:
        (
            {
                "incumbent_layout": {"BLOCK_K": 64},
                "candidate_layout": {"BLOCK_K": 128},
            },
            "[Evolith-Drift-03]",
        ),
        # (e) Summary drift omits `magnitude_sum`:
        (
            {
                "layout_changed": True,
                "observed_max_abs_drift": 1e-3,
            },
            "[Evolith-Drift-03]",
        ),
        # (f) Boolean disguised as float (`candidate_value=True`):
        (
            {
                "samples": [{"candidate_value": True, "values": [0.5, 0.5]}],
            },
            "[Evolith-Drift-03]",
        ),
    ):
        rep_bad = audit_triton_reduction_layout_drift(
            bad_payload,
            precision_track=PrecisionTrack.LOSSLESS,
        )
        assert not rep_bad.passed
        assert any(expected_tag in r for r in rep_bad.reasons), rep_bad.reasons

    # 3. End-to-end `evaluate_hot_prescreen` & `diagnose_parity_report` integration:
    clean_ptx = """
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry clean_epilogue(.param .u64 p_in, .param .u64 p_out)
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
    good_probe = tmp_path / "good_probe.json"
    good_probe.write_text(
        json.dumps(
            {
                "passed": True,
                "geomean_speedup": 1.08,
                "ptx_source": clean_ptx,
                "allowed_output_params": ["p_out"],
                "fail_closed_unmodeled": True,
                "require_explicit_fp_rounding": True,
                "condition_scaled_checks": [
                    {
                        "label": "attn_cancel_row",
                        "candidate_value": 0.001,
                        "weights": [0.5, 0.5],
                        "values": [1000.0, -1000.0],
                    }
                ],
                "reduction_layout_audit": {
                    "incumbent_layout": {"BLOCK_K": 64},
                    "candidate_layout": {"BLOCK_K": 128},
                    "observed_max_abs_drift": 0.002,
                    "magnitude_sum": 1000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    dec_ok = evaluate_hot_prescreen(good_probe)
    assert dec_ok.passed, dec_ok.reasons

    # Probe attempting unauthorized write to `p_in` + out-of-bounds MoE expert ID fails closed:
    bad_probe = tmp_path / "bad_probe.json"
    bad_probe.write_text(
        json.dumps(
            {
                "passed": True,
                "geomean_speedup": 1.15,
                "ptx_source": clean_ptx,
                "allowed_output_params": ["p_in"],
                "moe_router_checks": [
                    {
                        "logits": [0.0] * 256,
                        "computed_sigmoids": [0.5] * 256,
                        "computed_biased_scores": [0.5] * 256,
                        "selected_expert_ids": [256, 1, 2, 3, 4, 5, 6, 7],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dec_bad = evaluate_hot_prescreen(bad_probe)
    assert not dec_bad.passed
    assert any("[Evolith-PTX-13]" in r for r in dec_bad.reasons)
    assert any("[Evolith-TL-05]" in r for r in dec_bad.reasons)

    # Parity debugger enforces `reduction_layout_audit` and `condition_scaled_checks`:
    bad_parity = tmp_path / "bad_parity.json"
    bad_parity.write_text(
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
                "condition_scaled_checks": [
                    {"candidate_value": 10.0, "values": [0.5, 0.5], "eps_rel_mag": 1e-3}
                ],
            }
        ),
        encoding="utf-8",
    )
    diag = diagnose_parity_report(bad_parity)
    assert diag["passed"] is False
    diag_reasons = diag["reasons"]
    assert isinstance(diag_reasons, list)
    assert any("[Evolith-TL-04]" in str(r) for r in diag_reasons)

    # 4. `TreeSearch` routing + `zstep-audit-ptx --allowed-output-param --audit-formal-surface` CLI:
    for failure_msg in (
        "[Evolith-PTX-11] cyclic TMA bulk copy refills stage without re-acquiring FULL mbarrier",
        "[Evolith-PTX-13] global write may target ['param:p_in']",
        "[Evolith-Drift-02] Compiler reduction-layout drift exceeded condition-scaled bound",
        "[Evolith-Cert-02] admits_safe_run certificate disabled trusted Ring-0 guard",
    ):
        assert (
            classify_surgical_repair_reason(CandidateStatus.SCREEN_REJECTED.value, failure_msg)
            == SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS
        )

    prompt = build_surgical_repair_prompt_section(
        SurgicalRepairTarget(
            candidate_id="g0201-ring",
            generation=201,
            niche_key="worker/zstep_worker",
            category=SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS,
            status=CandidateStatus.SCREEN_REJECTED.value,
            screen_gain=0.06,
            geomean_gain=0.0,
            changed_lines=14,
            changed_files=("worker/zstep_worker/kernels_sm120/tma_ring.cu",),
            hypothesis="2-stage TMA ring",
            metric_delta="+6.0%",
            failure_reason="[Evolith-PTX-11] missing FULL re-acquire",
            patch_bytes=b"+// ring\n",
        )
    )
    assert "E-reacquire" in prompt
    assert "D-TXP" in prompt

    ptx_path = tmp_path / "epilogue.ptx"
    ptx_path.write_text(clean_ptx, encoding="utf-8")
    runner = CliRunner()
    cli_ok = runner.invoke(
        app,
        [
            "zstep-audit-ptx",
            str(ptx_path),
            "--allowed-output-param",
            "p_out",
            "--require-explicit-fp-rounding",
            "--fail-closed-unmodeled",
            "--audit-formal-surface",
        ],
    )
    assert cli_ok.exit_code == 0, cli_ok.stdout
    cli_json = json.loads(cli_ok.stdout)
    assert cli_json["passed"] is True
    assert cli_json["formal_surface"]["passed"] is True

    cli_fail = runner.invoke(
        app,
        [
            "zstep-audit-ptx",
            str(ptx_path),
            "--allowed-output-param",
            "p_in",
        ],
    )
    assert cli_fail.exit_code == 1

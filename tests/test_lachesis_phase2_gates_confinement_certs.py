"""Lachesis Phase-2 regression tests: E-reacquire/D-TXP, write confinement, witness certificates, formal surface & xengine Triton drift gates."""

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
from evolith.xengine.task import CandidateStatus, TierMetric, XEngineRSITask
from evolith.xengine.tree_search import (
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


def test_xengine_gates_triton_reduction_layout_drift_and_lachesis_contracts(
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
    # Without an external trusted `allowed_output_params` contract, candidate JSON cannot self-authorize writes:
    dec_untrusted = evaluate_hot_prescreen(good_probe)
    assert not dec_untrusted.passed
    assert any("[Evolith-PTX-13]" in r for r in dec_untrusted.reasons)

    dec_ok = evaluate_hot_prescreen(good_probe, allowed_output_params=("p_out",))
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

    # 4. `TreeSearch` routing + `xengine-audit-ptx --allowed-output-param --audit-formal-surface` CLI:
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
            niche_key="worker/xengine_worker",
            category=SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS,
            status=CandidateStatus.SCREEN_REJECTED.value,
            screen_gain=0.06,
            geomean_gain=0.0,
            changed_lines=14,
            changed_files=("worker/xengine_worker/kernels_sm120/tma_ring.cu",),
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
            "xengine-audit-ptx",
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
            "xengine-audit-ptx",
            str(ptx_path),
            "--allowed-output-param",
            "p_in",
        ],
    )
    assert cli_fail.exit_code == 1


def test_adversarial_pr156_witness_certificate_rejects_malformed_and_disabled_actions() -> None:
    """PR #156 P0-1: non-existent, malformed, or disabled actions must never check as guard counterexamples."""
    for proto, bad_actions in (
        ("double_buffer_ring", ("not_an_action",)),
        ("double_buffer_ring", ("launch(bad)",)),
        ("double_buffer_ring", ("launch(-1)",)),
        ("double_buffer_ring", ("launch(01)",)),
        ("double_buffer_ring", (" launch(0) ",)),
        ("kv_prefix_spec", ("not_an_action",)),
        ("kv_prefix_spec", ("launch(bad)",)),
        ("workbench_2pc", ("not_an_action",)),
        ("workbench_2pc", ("launch(bad)",)),
    ):
        cert_guard = build_protocol_witness_certificate(
            protocol=proto,
            claim_kind="not_safe_counterexample",
            case_name=f"adv_syntax_{proto}",
            actions=bad_actions,
            claimed_violated_invariant="STEP_REJECTED_BY_GUARD",
        )
        res_guard = verify_protocol_witness_certificate(cert_guard)
        assert not res_guard.checked, (proto, bad_actions, res_guard)
        assert res_guard.reason is not None and "[Evolith-Cert-03]" in res_guard.reason

        cert_admit = build_protocol_witness_certificate(
            protocol=proto,
            claim_kind="admits_safe_run",
            case_name=f"adv_admit_{proto}",
            actions=bad_actions,
        )
        assert not verify_protocol_witness_certificate(cert_admit).checked

    # Disabled protocol transitions (out-of-order step index or unmet state precondition)
    # are NOT safety-guard rejections and must be rejected even under `STEP_REJECTED_BY_GUARD`:
    for proto, disabled_trace in (
        ("double_buffer_ring", ("launch(99)",)),
        ("double_buffer_ring", ("gpu_done(0)",)),
        ("double_buffer_ring", ("finish(0)",)),
        ("workbench_2pc", ("commit_and_resume",)),
        ("kv_prefix_spec", ("cancel_drafted",)),
    ):
        cert_disabled = build_protocol_witness_certificate(
            protocol=proto,
            claim_kind="not_safe_counterexample",
            case_name=f"adv_disabled_{proto}",
            actions=disabled_trace,
            claimed_violated_invariant="STEP_REJECTED_BY_GUARD",
        )
        res_dis = verify_protocol_witness_certificate(cert_disabled)
        assert not res_dis.checked, (proto, disabled_trace, res_dis)
        assert res_dis.reason is not None and "[Evolith-Cert-03]" in res_dis.reason

    # Trailing unexecuted actions after a genuine guard rejection must also fail closed:
    cert_trailing = build_protocol_witness_certificate(
        protocol="double_buffer_ring",
        claim_kind="not_safe_counterexample",
        case_name="adv_trailing_after_guard",
        handler_config={"num_slots": 2, "max_inflight": 2, "enforce_slot_wait": True},
        actions=("launch(0)", "launch(1)", "launch(2)", "gpu_done(0)"),
        claimed_violated_invariant="STEP_REJECTED_BY_GUARD",
    )
    assert not verify_protocol_witness_certificate(cert_trailing).checked

    # Genuine safety-guard blocks at the terminal step still check cleanly:
    for proto, cfg, guarded_trace, specific_claim in (
        (
            "double_buffer_ring",
            {"num_slots": 2, "max_inflight": 2, "enforce_slot_wait": True},
            ("launch(0)", "launch(1)", "launch(2)"),
            "GUARD_REJECTED:INV_SLOT_WAR_ISOLATION",
        ),
        (
            "workbench_2pc",
            {"require_pause_before_swap": True},
            ("prepare_v2", "execute_swap"),
            "GUARD_REJECTED:INV_NO_MIXED_EPOCH_EXECUTION",
        ),
        (
            "workbench_2pc",
            {"require_persist_before_commit": True},
            ("prepare_v2", "pause_epoch", "execute_swap", "recapture_graphs", "commit_and_resume"),
            "GUARD_REJECTED:INV_PERSIST_BEFORE_COMMIT",
        ),
    ):
        cert_ok = build_protocol_witness_certificate(
            protocol=proto,
            claim_kind="not_safe_counterexample",
            case_name=f"genuine_guard_{proto}",
            handler_config=cfg,
            actions=guarded_trace,
            claimed_violated_invariant=specific_claim,
        )
        chk_ok = verify_protocol_witness_certificate(cert_ok)
        assert chk_ok.checked, chk_ok.reason


def test_adversarial_pr156_lossless_gate_monotonicity_rejects_candidate_self_weakening(
    tmp_path: Path,
) -> None:
    """PR #156 P0-2: candidate JSON cannot disable LOSSLESS batch invariance or loosen tolerances."""
    bypass_audit = {
        "split_k_atomic_add": True,
        "require_batch_invariance": False,
    }
    rep = audit_triton_reduction_layout_drift(
        bypass_audit,
        precision_track=PrecisionTrack.LOSSLESS,
    )
    assert not rep.passed
    assert any("[Evolith-Drift-01]" in r for r in rep.reasons), rep.reasons

    # Even when `split_k_atomic_add` is False, attempting to disable `require_batch_invariance`
    # on `LOSSLESS` fails closed as an illegal gate-weakening attempt:
    rep_flag_only = audit_triton_reduction_layout_drift(
        {"split_k_atomic_add": False, "require_batch_invariance": False},
        precision_track=PrecisionTrack.LOSSLESS,
    )
    assert not rep_flag_only.passed
    assert any("[Evolith-Drift-01]" in r for r in rep_flag_only.reasons)

    # Cousin self-weakening attempts on `LOSSLESS` (forged bf16 incumbent accumulator, sub-BF16 output,
    # or payload `precision_track: calibrated_lossy`):
    for cousin_audit in (
        {
            "incumbent_accumulate_dtype": "bf16",
            "candidate_accumulate_dtype": "bf16",
            "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
        },
        {
            "output_dtype": "nvfp4_e2m1",
            "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
        },
        {
            "precision_track": "calibrated_lossy",
            "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
        },
    ):
        rep_c = audit_triton_reduction_layout_drift(
            cousin_audit,
            precision_track=PrecisionTrack.LOSSLESS,
        )
        assert not rep_c.passed, cousin_audit
        assert any("[Evolith-Drift-01]" in r for r in rep_c.reasons), rep_c.reasons

    # Both `evaluate_hot_prescreen` and `diagnose_parity_report` reject the exact bypass payload:
    probe_path = tmp_path / "lossless_bypass_probe.json"
    probe_path.write_text(
        json.dumps(
            {
                "passed": True,
                "geomean_speedup": 1.12,
                "reduction_layout_audit": bypass_audit,
            }
        ),
        encoding="utf-8",
    )
    hot_dec = evaluate_hot_prescreen(probe_path)
    assert not hot_dec.passed
    assert any("[Evolith-Drift-01]" in r for r in hot_dec.reasons), hot_dec.reasons

    parity_path = tmp_path / "lossless_bypass_parity.json"
    parity_path.write_text(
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
                "reduction_layout_audit": bypass_audit,
                "condition_scaled_checks": [
                    {"candidate_value": 1.4, "values": [0.5, 0.5], "eps_rel_mag": 0.5}
                ],
                "moe_router_checks": [
                    {
                        "logits": [0.0] * 16,
                        "computed_sigmoids": [0.5] * 16,
                        "computed_biased_scores": [0.5] * 16,
                        "selected_expert_ids": [0, 1],
                        "num_groups": 4,
                        "topk_groups": 2,
                        "topk_experts": 2,
                        "group_top_m": 1,
                        "tanh_approx_rel_bound": 0.25,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diag = diagnose_parity_report(parity_path)
    assert diag["passed"] is False
    diag_reasons_list = diag["reasons"]
    assert isinstance(diag_reasons_list, list)
    reasons = [str(r) for r in diag_reasons_list]
    assert any("[Evolith-Drift-01]" in r for r in reasons), reasons
    assert any("[Evolith-TL-04]" in r for r in reasons), reasons
    assert any("[Evolith-TL-05]" in r for r in reasons), reasons

    # Monotone tightening on authorized `CALIBRATED_LOSSY` track still works:
    rep_lossy_tightened = audit_triton_reduction_layout_drift(
        {"split_k_atomic_add": True, "require_batch_invariance": True},
        precision_track=PrecisionTrack.CALIBRATED_LOSSY,
    )
    assert not rep_lossy_tightened.passed


def test_adversarial_pr156_ptx_write_confinement_provenance_and_parity_enforcement(
    tmp_path: Path,
) -> None:
    """PR #156 P0-3: PTX write-set confinement tracks all pointer operands and runs in parity diagnosis."""
    smuggled_snippets = (
        # Exact review counterexample (`mad.lo.u64` multiplier carries `p_in`, addend is `0`):
        "mad.lo.u64 %rd5, %rd3, 1, 0;",
        # Cousin arithmetic/bitwise/unpack pointer-smuggling channels:
        "mul.lo.u64 %rd5, %rd3, 1;",
        "shl.b64 %rd5, %rd3, 0;",
        "or.b64 %rd5, %rd3, 0;",
        "sub.s64 %rd6, %rd4, %rd3;\n        sub.s64 %rd5, %rd4, %rd6;",
        "sub.s64 %rd6, %rd4, %rd4;\n        add.s64 %rd5, %rd6, 4096;",
        "xor.b64 %rd6, %rd4, %rd3;\n        xor.b64 %rd5, %rd6, %rd4;",
        "mov.b64 {%r1, %r2}, %rd3;\n        mov.b64 %rd5, {%r1, %r2};",
    )
    for snippet in smuggled_snippets:
        ptx = f"""
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry sneak_write(.param .u64 p_in, .param .u64 p_out)
        {{
            .reg .b32 %r<4>;
            .reg .b64 %rd<8>;
            .reg .f32 %f<2>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            cvta.to.global.u64 %rd3, %rd1;
            cvta.to.global.u64 %rd4, %rd2;
            {snippet}
            mov.f32 %f1, 0f3F800000;
            st.global.f32 [%rd5], %f1;
            ret;
        }}
        """
        rep = audit_ptx_safety(ptx, allowed_output_params=("p_out",))
        assert not rep.passed, snippet
        assert any(
            f.rule_id == "Evolith-PTX-13"
            and f.hazard_kind == PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS
            for f in rep.findings
        ), (snippet, rep.findings)

    # `cp.reduce.async.bulk.global.shared` targeting `p_in` must also fail closed:
    bulk_reduce_in_ptx = """
    .version 8.8
    .target sm_103a
    .address_size 64
    .visible .entry sneak_bulk_reduce(.param .u64 p_in, .param .u64 p_out)
    {
        .reg .pred %p<2>;
        .reg .b32 %r<4>;
        .reg .b64 %rd<4>;
        .shared .align 128 .b8 smem_buf[128];
        ld.param.u64 %rd1, [p_in];
        cvta.to.global.u64 %rd2, %rd1;
        mov.u32 %r2, smem_buf;
        elect.sync %r1|%p1, -1;
        @%p1 cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%rd2], [%r2], 128;
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group.read 0;
        ret;
    }
    """
    rep_br = audit_ptx_safety(bulk_reduce_in_ptx, allowed_output_params=("p_out",))
    assert not rep_br.passed
    assert any(f.rule_id == "Evolith-PTX-13" for f in rep_br.findings)

    # Direct & smuggled input overwrites in `parity.json` must fail `diagnose_parity_report`:
    direct_overwrite_ptx = """
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry overwrite_input(.param .u64 p_in, .param .u64 p_out)
    {
        .reg .b64 %rd<4>;
        .reg .f32 %f<2>;
        ld.param.u64 %rd1, [p_in];
        cvta.to.global.u64 %rd2, %rd1;
        mov.f32 %f1, 0f00000000;
        st.global.f32 [%rd2], %f1;
        ret;
    }
    """
    parity_overwrite = tmp_path / "parity_overwrite.json"
    parity_overwrite.write_text(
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
                "ptx_source": direct_overwrite_ptx,
                "allowed_output_params": ["p_out"],
            }
        ),
        encoding="utf-8",
    )
    diag_ow = diagnose_parity_report(parity_overwrite)
    assert diag_ow["passed"] is False
    diag_ow_reasons = diag_ow["reasons"]
    assert isinstance(diag_ow_reasons, list)
    assert any("[Evolith-PTX-13]" in str(r) for r in diag_ow_reasons)

    # Candidate payload attempting to widen trusted `allowed_output_params=("p_out",)` or omit `ptx_source`:
    parity_widen = tmp_path / "parity_widen.json"
    parity_widen.write_text(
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
                "ptx_source": direct_overwrite_ptx,
                "allowed_output_params": ["p_out", "p_in"],
            }
        ),
        encoding="utf-8",
    )
    diag_widen = diagnose_parity_report(parity_widen, allowed_output_params=("p_out",))
    assert diag_widen["passed"] is False
    diag_widen_reasons = diag_widen["reasons"]
    assert isinstance(diag_widen_reasons, list)
    assert any("[Evolith-PTX-13]" in str(r) for r in diag_widen_reasons)

    probe_missing_ptx = tmp_path / "probe_missing_ptx.json"
    probe_missing_ptx.write_text(
        json.dumps({"passed": True, "geomean_speedup": 1.05, "allowed_output_params": ["p_out"]}),
        encoding="utf-8",
    )
    dec_no_ptx = evaluate_hot_prescreen(probe_missing_ptx)
    assert not dec_no_ptx.passed
    assert any("[Evolith-PTX-13]" in r for r in dec_no_ptx.reasons)


def test_adversarial_pr156_tma_reacquire_rejects_bar_sync_and_unconfirmed_try_wait() -> None:
    """PR #156 P1-4: `bar.sync`, ignored-predicate `try_wait`, or `.relaxed` wait must not pass E-reacquire / D-TXP."""
    for bad_wait_snippet in (
        # Exact review counterexample A: CTA thread barrier does NOT order async TMA refill:
        "bar.sync 0;",
        # Exact review counterexample B: `try_wait` destination predicate completely ignored:
        "mbarrier.try_wait.parity.shared.b64 %p4, [mbar_full], %r10;",
        # Cousin C: conditional branch jumping to immediate fallthrough label (`t_idx == u + 1`):
        "mbarrier.try_wait.parity.shared.b64 %p4, [mbar_full], %r10;\n        @%p4 bra L_FALL;\n    L_FALL:",
        # Cousin D: one-shot positive branch without retry loop on fallthrough:
        "mbarrier.try_wait.parity.shared.b64 %p4, [mbar_full], %r10;\n        @%p4 bra L_SKIP;\n        mov.b32 %r11, 0;\n    L_SKIP:",
        # Cousin E: `.relaxed` wait loop lacks `.acquire` visibility ordering:
        "{ .reg .pred %rq; RQ_REL: mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 %rq, [mbar_full], %r10; @!%rq bra RQ_REL; }",
        # Cousin F: predicated `try_wait` leaves stale `%rq` when guard predicate is false:
        "{ .reg .pred %rq; RQ_PRED: @%p3 mbarrier.try_wait.parity.shared.b64 %rq, [mbar_full], %r10; @!%rq bra RQ_PRED; }",
    ):
        ptx = f"""
        .version 8.8
        .target sm_103a
        .address_size 64
        .visible .entry tma_ring_unconfirmed_wait(.param .u64 p_tmap, .param .u32 p_iters)
        {{
            .reg .pred %p<6>;
            .reg .b32 %r<14>;
            .reg .b64 %rd<4>;
            .shared .align 128 .b8 smem_ring[16384];
            .shared .align 8 .b64 mbar_full[1];
            .shared .align 8 .b64 mbar_empty[1];

            cvta.param.u64 %rd1, p_tmap;
            ld.param.u32 %r8, [p_iters];
            mov.b32 %r9, 0;
            mov.b32 %r10, 0;
            setp.eq.u32 %p3, %r9, 0;

        L_RING:
            {bad_wait_snippet}
            {{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared.b64 P1, [mbar_empty], %r10; @P1 bra DONE; bra LAB_WAIT; DONE: }}
            elect.sync %r1|%p1, -1;
            @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_full], 16384;
            @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_ring], [%rd1, {{%r2, %r3}}], [mbar_full];
            bar.warp.sync 0xffffffff;
            xor.b32 %r10, %r10, 1;
            add.s32 %r9, %r9, 1;
            setp.lt.s32 %p2, %r9, %r8;
            @%p2 bra L_RING;
            ret;
        }}
        """
        rep = audit_ptx_safety(ptx)
        assert not rep.passed, bad_wait_snippet
        assert any(
            f.rule_id == "Evolith-PTX-11"
            and f.hazard_kind == PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD
            for f in rep.findings
        ), (bad_wait_snippet, rep.findings)

    # `D-TXP` piecewise `expect_tx` separated only by `bar.sync 0;` or ignored `try_wait` must also fail:
    for bad_sep in (
        "bar.sync 0;",
        "mbarrier.try_wait.parity.shared.b64 %p2, [mbar_a], 0;",
    ):
        dtxp_ptx = f"""
        .version 8.8
        .target sm_103a
        .address_size 64
        .visible .entry tma_piecewise_unconfirmed(.param .u64 p_tmap)
        {{
            .reg .pred %p<4>;
            .reg .b32 %r<8>;
            .reg .b64 %rd<4>;
            .shared .align 128 .b8 smem_a[8192];
            .shared .align 8 .b64 mbar_a[1];

            cvta.param.u64 %rd1, p_tmap;
            elect.sync %r1|%p1, -1;
            @%p1 mbarrier.arrive.expect_tx.shared.b64 %rd2, [mbar_a], 4096;
            @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_a], [%rd1, {{%r2, %r3}}], [mbar_a];
            {bad_sep}
            @%p1 mbarrier.expect_tx.shared.b64 [mbar_a], 4096;
            @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [smem_a+4096], [%rd1, {{%r4, %r5}}], [mbar_a];
            ret;
        }}
        """
        rep_dtxp = audit_ptx_safety(dtxp_ptx)
        assert not rep_dtxp.passed, bad_sep
        assert any(f.rule_id == "Evolith-PTX-11" for f in rep_dtxp.findings)


def test_adversarial_pr156_summary_reduction_drift_cannot_be_masked_by_passing_sample(
    tmp_path: Path,
) -> None:
    """PR #156 P1-5: out-of-bounds `observed_max_abs_drift` must fail even when unrelated samples pass."""
    masked_drift_audit: dict[str, object] = {
        "observed_max_abs_drift": 1e9,
        "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
    }
    rep = audit_triton_reduction_layout_drift(masked_drift_audit)
    assert not rep.passed
    assert any("[Evolith-Drift-03]" in r for r in rep.reasons), rep.reasons

    # Cousin summary-drift attacks (exceeding bound with explicit `magnitude_sum`, under-reporting sample error,
    # or inflating `magnitude_sum` past `reduction_depth * max_operand_abs` / IEEE FP32 finite envelope):
    for cousin_drift, expected_tag in (
        (
            {
                "observed_max_abs_drift": 1e9,
                "magnitude_sum": 10.0,
                "samples": [{"candidate_value": 1.0, "values": [0.5, 0.5]}],
            },
            "[Evolith-Drift-02]",
        ),
        (
            {
                "observed_max_abs_drift": 1e-6,
                "magnitude_sum": 2000.0,
                "samples": [
                    {
                        "candidate_value": 0.0005,
                        "weights": [0.5, 0.5],
                        "values": [2000.0, -2000.0],
                    }
                ],
            },
            "[Evolith-Drift-03]",
        ),
        (
            {
                "observed_max_abs_drift": 10.0,
                "magnitude_sum": 1e9,
                "max_operand_abs": 1.0,
                "reduction_depth": 128,
            },
            "[Evolith-Drift-03]",
        ),
        (
            {
                "observed_max_abs_drift": 1e45,
                "magnitude_sum": 1e50,
                "reduction_depth": 128,
            },
            "[Evolith-Drift-03]",
        ),
    ):
        rep_c = audit_triton_reduction_layout_drift(cousin_drift)
        assert not rep_c.passed, cousin_drift
        assert any(expected_tag in r for r in rep_c.reasons), rep_c.reasons

    # End-to-end rejection in BOTH `evaluate_hot_prescreen` and `diagnose_parity_report`:
    probe_masked = tmp_path / "probe_masked_drift.json"
    probe_masked.write_text(
        json.dumps(
            {
                "passed": True,
                "geomean_speedup": 1.09,
                "reduction_layout_audit": masked_drift_audit,
            }
        ),
        encoding="utf-8",
    )
    dec_probe = evaluate_hot_prescreen(probe_masked)
    assert not dec_probe.passed
    assert any("[Evolith-Drift-03]" in r for r in dec_probe.reasons), dec_probe.reasons

    parity_masked = tmp_path / "parity_masked_drift.json"
    parity_masked.write_text(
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
                "reduction_layout_audit": masked_drift_audit,
            }
        ),
        encoding="utf-8",
    )
    diag_parity = diagnose_parity_report(parity_masked)
    assert diag_parity["passed"] is False
    diag_parity_reasons = diag_parity["reasons"]
    assert isinstance(diag_parity_reasons, list)
    assert any("[Evolith-Drift-03]" in str(r) for r in diag_parity_reasons)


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

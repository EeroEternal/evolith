"""Tests for TensorLean-inspired PTX symbolic safety, canary parity & proof-attested backports (#81)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.adversarial_parity import (
    AdversarialOpFamily,
    CanaryRegionSlice,
    NumericalPathologyKind,
    build_canary_pattern,
    evaluate_numerical_pathology_outputs,
    generate_adversarial_shape_suite,
    generate_numerical_pathology_cases,
    verify_canary_bytes,
)
from evolith.core.dsl_templates import BUILTIN_KERNEL_DSL_TEMPLATES
from evolith.core.topology import PrecisionTrack
from evolith.formal import (
    FormalViolationError,
    PtxHazardKind,
    TensorLeanFiveTupleSpec,
    TensorLeanToleranceSpec,
    audit_ptx_safety,
    classify_precision_track_from_spec_tol,
    emit_tensorlean_spec_module,
    verify_ring0_spec_immutability,
    verify_tensorlean_proof_bundle,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.backport import BackportTargetEngine, export_verified_kernel_backport
from evolith.xengine.formal_verifier import run_formal_verification
from evolith.xengine.gates import evaluate_hot_prescreen
from evolith.xengine.task import CandidateStatus
from evolith.xengine.tree_search import (
    SurgicalRepairCategory,
    TreeBranchKind,
    build_surgical_repair_prompt_section,
    classify_surgical_repair_reason,
    select_next_tree_branch,
)


SAFE_SM120_PTX = """
.version 8.7
.target sm_120a
.address_size 64

.visible .entry safe_rmsnorm_epilogue(
    .param .u64 param_in_ptr,
    .param .u64 param_out_ptr,
    .param .u32 param_stride
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .shared .align 8 .b64 mbar_buf[1];

    ld.param.u64 %rd1, [param_in_ptr];
    ld.param.u64 %rd2, [param_out_ptr];
    ld.param.u32 %r1, [param_stride];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;

    // Safe intra-CTA 32-bit multiplication (bounded tid.x * 4, NOT unbounded stride):
    mul.lo.s32 %r4, %r3, 4;

    // Safe 64-bit widening BEFORE multiplying row * stride:
    mul.wide.u32 %rd3, %r2, %r1;
    cvt.u64.u32 %rd4, %r4;
    add.s64 %rd5, %rd3, %rd4;
    mul.lo.s64 %rd6, %rd5, 2;

    cvta.to.global.u64 %rd7, %rd1;
    cvta.to.global.u64 %rd8, %rd2;
    add.s64 %rd9, %rd7, %rd6;
    add.s64 %rd10, %rd8, %rd6;

    // Predicated leader mbarrier init + converged loop:
    elect.sync %r5|%p1, -1;
    @%p1 mbarrier.init.shared.b64 [mbar_buf], 32;
    bar.sync 0;

L_TILE_LOOP:
    elect.sync %r6|%p2, -1;
    @%p2 mbarrier.arrive.shared.b64 %rd11, [mbar_buf];
    bar.warp.sync -1;
    setp.lt.u32 %p3, %r3, 0;
    @%p3 bra L_TILE_LOOP;

    ld.global.u16 %r7, [%rd9];
    st.global.u16 [%rd10], %r7;
    ret;
}
"""

BUGGY_32BIT_OFFSET_PTX = """
.version 8.7
.target sm_120a
.address_size 64

.visible .entry buggy_liger_style_row_offset(
    .param .u64 param_out_ptr,
    .param .u32 param_row_stride
)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [param_out_ptr];
    ld.param.u32 %r1, [param_row_stride];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;

    // BUG: 32-bit signed wrapping multiplication `row * row_stride` before 64-bit widening!
    mul.lo.s32 %r4, %r2, %r1;
    add.s32 %r5, %r4, %r3;
    mul.wide.s32 %rd2, %r5, 2;
    cvta.to.global.u64 %rd3, %rd1;
    add.s64 %rd4, %rd3, %rd2;
    st.global.u16 [%rd4], %r3;
    ret;
}
"""

BUGGY_SYNC_HAZARDS_PTX = """
.version 8.7
.target sm_120a
.address_size 64

.visible .entry buggy_fa_and_tilelang_sync()
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b8 smem_tile[1024];
    .shared .align 8 .b64 mbar[1];

    // Hazard 1 (FA-4 #3197): unpredicated mbarrier.init across all lanes
    mbarrier.init.shared.b64 [mbar], 128;

    // Hazard 3a (TileLang #2699/#2703 on sm_120): st.bulk followed by ld.shared without bar.sync
    st.bulk.shared::cta [smem_tile], 128, 0;
    ld.shared.u32 %r1, [smem_tile];

    // Hazard 3b (FA-4 #3260) & Hazard 4 (FA-4 #3261): cp.async + tcgen05 without proxy fence / wait::ld
    cp.async.ca.shared.global [smem_tile], [%rd1], 16;
    tcgen05.mma.cta_group::1.kind::f16 [0], [smem_tile], [smem_tile], %r1;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 %r2, [0];
    mbarrier.arrive.shared.b64 %rd2, [mbar];

    // Hazard 2 (FA-3 deadlock): elect.sync + mbarrier loop with zero bar.warp.sync
L_DEADLOCK_LOOP:
    elect.sync %r3|%p1, -1;
    @%p1 mbarrier.arrive.shared.b64 %rd3, [mbar];
    @%p2 bra L_DEADLOCK_LOOP;
    ret;
}
"""


def test_splitmix64_canary_uniqueness_finiteness_and_neighbor_overwrite() -> None:
    buf = bytearray(build_canary_pattern(1024))
    # Every 8-byte word is position-unique (unlike constant zero/0xAA padding):
    words = [bytes(buf[i : i + 8]) for i in range(0, 1024, 8)]
    assert len(set(words)) == len(words)

    # Every 16-bit lane decodes to finite IEEE FP16 (never NaN/Inf):
    for i in range(0, 1024, 2):
        (val_f16,) = struct.unpack("<e", buf[i : i + 2])
        assert math.isfinite(val_f16) and val_f16 != 0.0

    # Simulate FA-3 `append_kv` neighbor-head layout: 4 heads * 96 BF16 elements (192 B/head)
    # Kernel is supposed to write ONLY Head 1 (`[192:384]`), leaving Head 0 and Heads 2..3 intact.
    kv_arena = bytearray(build_canary_pattern(4 * 192))
    regions = [
        CanaryRegionSlice(region_name="head_0", byte_offset=0, byte_length=192),
        CanaryRegionSlice(region_name="heads_2_3", byte_offset=384, byte_length=384),
    ]
    # Clean write restricted to `D=80` (160 B) inside Head 1 passes:
    kv_arena[192 : 192 + 160] = b"\x00" * 160
    clean_rep = verify_canary_bytes(kv_arena, regions, context_label="append_kv")
    assert clean_rep.passed
    assert clean_rep.checked_canary_bytes == 576

    # Simulate boundary loop spillover into Head 2 (`offset 384..400`):
    kv_arena[384:400] = kv_arena[192:208]
    bad_rep = verify_canary_bytes(kv_arena, regions, context_label="append_kv")
    assert not bad_rep.passed
    assert len(bad_rep.witnesses) == 1
    assert bad_rep.witnesses[0].region_name == "heads_2_3"
    assert bad_rep.witnesses[0].relative_byte_offset == 0
    assert "[Evolith-Canary-01]" in bad_rep.reasons[0]


def test_adversarial_shape_suites_and_online_softmax_neg_inf_pathology() -> None:
    for fam in AdversarialOpFamily:
        cases = generate_adversarial_shape_suite(fam)
        assert len(cases) >= 1

    num_cases = {c.kind: c for c in generate_numerical_pathology_cases(block_size=8)}
    first_neg_inf = num_cases[NumericalPathologyKind.ALL_NEG_INF_FIRST_TILE]

    def _buggy_online_softmax(xs: tuple[float, ...], tile: int = 8) -> list[float]:
        m = -math.inf
        d = 0.0
        for i in range(0, len(xs), tile):
            blk = xs[i : i + tile]
            m_blk = max(blk)
            m_new = max(m, m_blk)
            # Classic Liger #1660 bug: `m - m_new` is `-inf - (-inf) = NaN` on all-`-inf` tile!
            d = d * math.exp(m - m_new) + sum(math.exp(v - m_new) for v in blk)
            m = m_new
        return [math.exp(v - m) / d for v in xs]

    def _safe_online_softmax(xs: tuple[float, ...], tile: int = 8) -> list[float]:
        m = -math.inf
        d = 0.0
        for i in range(0, len(xs), tile):
            blk = xs[i : i + tile]
            m_blk = max(blk)
            m_new = max(m, m_blk)
            if m_new == -math.inf:
                continue
            alpha = 0.0 if m == -math.inf else math.exp(m - m_new)
            d = d * alpha + sum(0.0 if v == -math.inf else math.exp(v - m_new) for v in blk)
            m = m_new
        if m == -math.inf or d == 0.0:
            return [0.0 for _ in xs]
        return [0.0 if v == -math.inf else math.exp(v - m) / d for v in xs]

    ok_bad, msg_bad = evaluate_numerical_pathology_outputs(
        first_neg_inf, _buggy_online_softmax(first_neg_inf.values)
    )
    assert not ok_bad and msg_bad is not None and "[Evolith-Canary-02]" in msg_bad

    for case in num_cases.values():
        if case.kind in {
            NumericalPathologyKind.ALL_NEG_INF_FIRST_TILE,
            NumericalPathologyKind.ALL_NEG_INF_FULL_ROW,
            NumericalPathologyKind.SINGLE_FINITE_AMONG_NEG_INF,
        }:
            ok_good, msg_good = evaluate_numerical_pathology_outputs(
                case, _safe_online_softmax(case.values)
            )
            assert ok_good, msg_good


def test_ptx_safety_verifier_passes_safe_sm120_and_catches_all_hazards(tmp_path: Path) -> None:
    safe_rep = audit_ptx_safety(SAFE_SM120_PTX)
    assert safe_rep.passed, safe_rep.findings
    assert safe_rep.target_arch == "sm_120a"
    assert safe_rep.kernels_audited == ("safe_rmsnorm_epilogue",)

    off_rep = audit_ptx_safety(BUGGY_32BIT_OFFSET_PTX)
    assert not off_rep.passed
    assert len(off_rep.findings) == 1
    assert off_rep.findings[0].hazard_kind == PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET
    assert "[Evolith-PTX-01]" in off_rep.findings[0].message
    assert "witness:" in off_rep.findings[0].witness

    # When host `requires` bounds decode batch <= 512 and stride <= 8192 (`512 * 8192 < 2^31`),
    # Z3 QF_BV proves the 32-bit index is overflow-free (`unsat`):
    bounded_rep = audit_ptx_safety(
        BUGGY_32BIT_OFFSET_PTX, max_row_bound=512, max_stride_bound=8192
    )
    assert bounded_rep.passed, bounded_rep.findings

    sync_rep = audit_ptx_safety(BUGGY_SYNC_HAZARDS_PTX)
    assert not sync_rep.passed
    kinds = {f.hazard_kind for f in sync_rep.findings}
    assert kinds == {
        PtxHazardKind.UNPREDICATED_MBARRIER_INIT,
        PtxHazardKind.ELECT_SYNC_MISSING_WARP_BARRIER,
        PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
        PtxHazardKind.TCGEN05_MISSING_WAIT,
    }

    # Verify wiring into `run_formal_verification` and `evaluate_hot_prescreen`:
    cand_dir = tmp_path / "cand_bad_ptx"
    ptx_dir = cand_dir / "worker/xengine_worker/kernels_sm120/csrc"
    ptx_dir.mkdir(parents=True)
    (ptx_dir / "buggy.ptx").write_text(BUGGY_32BIT_OFFSET_PTX, encoding="utf-8")
    with pytest.raises(FormalViolationError, match="PTX_64BIT_GLOBAL_OFFSET_SAFETY"):
        run_formal_verification(cand_dir)

    probe_json = tmp_path / "hot-probe.json"
    probe_json.write_text(
        json.dumps(
            {
                "passed": True,
                "geomean_speedup": 1.08,
                "ptx_source": BUGGY_32BIT_OFFSET_PTX,
            }
        ),
        encoding="utf-8",
    )
    hot_dec = evaluate_hot_prescreen(probe_json)
    assert not hot_dec.passed
    assert any("[Evolith-PTX-01]" in r for r in hot_dec.reasons)


def test_tensorlean_spec_ring0_immutability_proof_verifier_and_backport_attestation(
    tmp_path: Path,
) -> None:
    tmpl = BUILTIN_KERNEL_DSL_TEMPLATES["sm120_decode_epilogue_triton"]
    inc_spec = TensorLeanFiveTupleSpec(
        spec_id="sm120_rmsnorm",
        in_type_decl="Tensor ℝ [M, N]",
        out_type_decl="Tensor ℝ [M, N]",
        requires_lean="fun _ x => M > 0 ∧ N = 7168",
        spec_math_lean="fun _ x => rmsnorm x 1e-6",
        spec_tol=TensorLeanToleranceSpec(
            dtype="bf16", accumulate_dtype="fp32", max_rel_err=2.0**-7
        ),
    )
    # Specializing `spec_layout_lean` preserves Ring-0 mathematical SHA-256:
    layout_cand = inc_spec.model_copy(update={"spec_layout_lean": "def custom_tile := 256"})
    ok_layout, err_layout = verify_ring0_spec_immutability(inc_spec, layout_cand)
    assert ok_layout and err_layout is None

    # Weakening `spec_tol` or `requires_lean` fails closed under `[Evolith-TL-01]`:
    tampered = inc_spec.model_copy(
        update={"spec_tol": TensorLeanToleranceSpec(dtype="bf16", max_rel_err=0.25)}
    )
    ok_tamp, err_tamp = verify_ring0_spec_immutability(inc_spec, tampered)
    assert not ok_tamp and err_tamp is not None and "[Evolith-TL-01]" in err_tamp

    rendered = emit_tensorlean_spec_module(inc_spec, dsl_template=tmpl)
    assert "import Spec" in rendered
    assert "layout_sm120_decode_epilogue_triton" in rendered
    assert "def spec_sm120_rmsnorm : KernelSpec" in rendered

    # Precision-track classification (`[Evolith-TL-03]`):
    track_bf16, _ = classify_precision_track_from_spec_tol(inc_spec.spec_tol)
    assert track_bf16 == PrecisionTrack.LOSSLESS
    track_fp8, _ = classify_precision_track_from_spec_tol(
        TensorLeanToleranceSpec(dtype="fp8_e4m3", max_rel_err=0.125)
    )
    assert track_fp8 == PrecisionTrack.CALIBRATED_LOSSY

    # Proof bundle verification (`[Evolith-TL-02]`):
    proof_dir = tmp_path / "proof_ok"
    proof_dir.mkdir()
    ptx_file = proof_dir / "kernel.ptx"
    ptx_file.write_text(SAFE_SM120_PTX, encoding="utf-8")
    (proof_dir / "Helper.lean").write_text(
        "import ProofCore\n/- block comment mentioning sorry is harmless -/\ndef helper_ok : Nat := 1\n",
        encoding="utf-8",
    )
    (proof_dir / "Goal.lean").write_text(
        'import ProofCore\nimport Helper\ndef k_ptx := include_str "kernel.ptx"\ntheorem goal_ok : True := trivial\n',
        encoding="utf-8",
    )
    import hashlib

    ptx_sha = hashlib.sha256(ptx_file.read_bytes()).hexdigest()
    rep_ok = verify_tensorlean_proof_bundle(
        proof_dir,
        expected_ptx_sha256=ptx_sha,
        ring0_spec=inc_spec,
    )
    assert rep_ok.passed
    assert rep_ok.assurance_tier == "STATIC_RELEASE_BOUNDARY_VERIFIED"
    assert rep_ok.bound_ptx_sha256["kernel.ptx"] == ptx_sha

    # Tampered proof with `sorry` or mismatched PTX hash fails closed:
    rep_wrong_sha = verify_tensorlean_proof_bundle(proof_dir, expected_ptx_sha256="0" * 64)
    assert not rep_wrong_sha.passed
    assert any("[Evolith-TL-02]" in v for v in rep_wrong_sha.violations)

    bad_proof_dir = tmp_path / "proof_sorry"
    bad_proof_dir.mkdir()
    (bad_proof_dir / "Goal.lean").write_text(
        "import Check\ntheorem cheated : True := by sorry\n",
        encoding="utf-8",
    )
    rep_bad = verify_tensorlean_proof_bundle(bad_proof_dir)
    assert not rep_bad.passed
    assert len(rep_bad.violations) >= 2

    # End-to-end backport export with PTX + TensorLean proof attestation (`[Evolith-BP-02]`):
    ev_dir = tmp_path / "ev_g0099"
    ev_dir.mkdir()
    (ev_dir / "parity.json").write_text(
        json.dumps(
            {
                "precision_track": "lossless",
                "triton_recompilations": 0,
                "cases": [
                    {
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    patch_bytes = (
        b"--- a/worker/xengine_worker/kernels_sm120/csrc/epilogue.cu\n"
        b"+++ b/worker/xengine_worker/kernels_sm120/csrc/epilogue.cu\n"
        b"@@ -1 +1,2 @@\n+// verified epilogue\n"
    )
    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0099-deadbeef",
            99,
            None,
            patch_bytes,
            "sha_p99",
            changed_lines=2,
            changed_files=("worker/xengine_worker/kernels_sm120/csrc/epilogue.cu",),
            upstream_sha="abc1234",
            hypothesis="fused rmsnorm epilogue",
        )
        archive.accept_candidate("g0099-deadbeef", str(ev_dir), 0.058)
        out_bundle_dir = tmp_path / "vllm_bundle"
        bundle = export_verified_kernel_backport(
            archive,
            "g0099-deadbeef",
            target_engine=BackportTargetEngine.VLLM,
            output_dir=out_bundle_dir,
            ptx_path=ptx_file,
            tensorlean_proof_dir=proof_dir,
        )
        ptx_att = bundle.formal_safety_attestation["ptx_safety"]
        tl_att = bundle.formal_safety_attestation["tensorlean_proof"]
        assert isinstance(ptx_att, dict) and ptx_att["passed"] is True
        assert isinstance(tl_att, dict) and tl_att["assurance_tier"] == "STATIC_RELEASE_BOUNDARY_VERIFIED"
        bad_ptx_file = tmp_path / "bad.ptx"
        bad_ptx_file.write_text(BUGGY_32BIT_OFFSET_PTX, encoding="utf-8")
        with pytest.raises(ValueError, match=r"\[Evolith-BP-02\]"):
            export_verified_kernel_backport(
                archive,
                "g0099-deadbeef",
                ptx_path=bad_ptx_file,
            )


def test_witness_guided_surgical_repair_and_cli_audit_ptx(tmp_path: Path) -> None:
    cat = classify_surgical_repair_reason(
        CandidateStatus.LOCAL_REJECTED.value,
        "[Evolith-PTX-01] `buggy_kernel`:18: 32-bit truncating multiplication widened into .global pointer",
        screen_gain=0.0,
    )
    assert cat == SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS

    # Generic token mismatch without PTX/canary witness remains non-repairable:
    assert (
        classify_surgical_repair_reason(
            CandidateStatus.VERIFY_REJECTED.value,
            "exact_token_match_rate=0.75 < 1.0",
            screen_gain=0.08,
        )
        is None
    )

    with XEngineArchive(tmp_path / "tree.sqlite3") as archive:
        seed_patch = (
            b"--- a/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
            b"+++ b/worker/xengine_worker/kernels_sm120/shm_allreduce.py\n"
            b"@@ -1 +1,2 @@\n+# fast rag-tile candidate\n"
        )
        archive.start_candidate(
            "g0042-ptxfix",
            42,
            None,
            seed_patch,
            "sha_p42",
            changed_lines=18,
            changed_files=("worker/xengine_worker/kernels_sm120/shm_allreduce.py",),
            upstream_sha="sha_inc",
            hypothesis="peel tail mask on grouped MoE epilogue",
        )
        archive.finish_candidate(
            "g0042-ptxfix",
            CandidateStatus.SCREEN_REJECTED,
            str(tmp_path / "ev42"),
            (
                "[Evolith-Canary-01] Silent out-of-bounds write detected in `moe_epilogue` "
                "region `trailing_rows[71:135]` at byte +0"
            ),
            geomean_gain=0.094,
        )
        plan = select_next_tree_branch(archive, tmp_path, upstream_sha="sha_inc")
        assert plan.kind == TreeBranchKind.SURGICAL_REPAIR
        assert plan.repair_target is not None
        assert plan.repair_target.category == SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS
        prompt_sec = build_surgical_repair_prompt_section(plan.repair_target)
        assert "[Evolith-Canary-01]" in prompt_sec
        assert "int64_t" in prompt_sec

    runner = CliRunner()
    good_ptx = tmp_path / "good.ptx"
    good_ptx.write_text(SAFE_SM120_PTX, encoding="utf-8")
    res_ok = runner.invoke(
        app,
        [
            "xengine-audit-ptx",
            str(good_ptx),
            "--emit-spec-template",
            "sm120_decode_epilogue_triton",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stdout
    parsed = json.loads(res_ok.stdout)
    assert parsed["passed"] is True
    assert "import Spec" in parsed["emitted_lean4_spec"]

    bad_ptx = tmp_path / "bad.ptx"
    bad_ptx.write_text(BUGGY_SYNC_HAZARDS_PTX, encoding="utf-8")
    res_bad = runner.invoke(app, ["xengine-audit-ptx", str(bad_ptx)])
    assert res_bad.exit_code == 1

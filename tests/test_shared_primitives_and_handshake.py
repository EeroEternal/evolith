"""Tests for Two-Key Shared Operator Primitives (`PrimitiveAlgebraId` x `LayoutSpecializationId`),
symbolic `TensorLean` specs, native-FP8 lossless track, and soft-decoupled `xengine` AST handshake."""

from __future__ import annotations

import json
from pathlib import Path

from evolith.core.topology import PrecisionTrack
from evolith.formal import (
    BUILTIN_LAYOUT_SPECIALIZATIONS,
    BUILTIN_PRIMITIVE_ALGEBRAS,
    classify_precision_track_from_spec_tol,
    emit_tensorlean_spec_module,
    get_primitive_algebra,
    list_specializations_for_primitive,
    verify_tensorlean_proof_bundle,
    verify_xengine_primitive_handshake,
)
from evolith.model_families import get_model_family, list_model_families
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.backport import export_verified_kernel_backport


def test_primitive_algebra_registry_separates_distinct_rmsnorm_and_hc_algebras() -> None:
    # 1. Every registered ModelFamilySpec references valid Ring-0 PrimitiveAlgebraIds
    for mf in list_model_families():
        assert len(mf.primitive_ids) >= 2
        for pid in mf.primitive_ids:
            alg = get_primitive_algebra(pid)
            assert mf.name in alg.compatible_models

    # 2. Gemma unit-offset RMSNorm vs T5 pre-cast BF16 RMSNorm MUST have distinct Ring-0 hashes
    gemma_norm = get_primitive_algebra("norm.rmsnorm_gemma_unit_offset")
    t5_norm = get_primitive_algebra("norm.rmsnorm_t5_bf16_mul")
    assert gemma_norm.ring0_math_sha256 != t5_norm.ring0_math_sha256

    # 3. 4-Stream Hyper-Connections keep 3 separate non-shareable Ring-0 algebras + 1 shared widener
    widen = get_primitive_algebra("hc4.widen_streams_4x")
    mhc = get_primitive_algebra("hc4.mhc_sinkhorn")
    qwen_hc = get_primitive_algebra("hc4.qwen_lowrank_gated")
    ihc = get_primitive_algebra("hc4.ihc_sigmoid")
    assert widen.shareable_kernel is True
    assert mhc.shareable_kernel is False
    assert qwen_hc.shareable_kernel is False
    assert ihc.shareable_kernel is False
    assert len({mhc.ring0_math_sha256, qwen_hc.ring0_math_sha256, ihc.ring0_math_sha256}) == 3

    # 4. Native-FP8 checkpoint primitives classify as `PrecisionTrack.LOSSLESS` (not blocked as lossy!)
    fp8_gemm = get_primitive_algebra("gemm.fp8_e4m3_block128.bf16_out")
    track, reason = classify_precision_track_from_spec_tol(fp8_gemm.tensorlean_spec.spec_tol)
    assert track == PrecisionTrack.LOSSLESS, reason

    # 5. `emit_tensorlean_spec_module` wires `Layout := some layout_<id>` instead of `Layout := none`
    specs = list_specializations_for_primitive(
        "gemm.fp8_e4m3_block128.bf16_out", gpu_arch="sm120"
    )
    assert len(specs) == 1
    lean_mod = emit_tensorlean_spec_module(
        fp8_gemm.tensorlean_spec, dsl_template=specs[0].dsl_template
    )
    assert "Layout := some layout_sm120_fp8_block128_gemm_triton" in lean_mod
    assert "Layout := none" not in lean_mod
    assert len(BUILTIN_LAYOUT_SPECIALIZATIONS) >= 4
    assert len(BUILTIN_PRIMITIVE_ALGEBRAS) >= 12


def test_soft_decoupled_xengine_ast_handshake_and_cross_model_archive_lookup(
    tmp_path: Path,
) -> None:
    xengine_root = tmp_path / "xengine"
    prim_dir = xengine_root / "worker/xengine_worker/kernels_sm120/primitives"
    prim_dir.mkdir(parents=True)

    hy4_reqs = get_model_family("hy_v4_flash").primitive_ids
    manifest_entries = {
        pid: {
            "ring0_math_sha256": get_primitive_algebra(pid).ring0_math_sha256,
            "module": "xengine_worker.kernels_sm120.primitives",
        }
        for pid in hy4_reqs
    }
    (prim_dir / "manifest.py").write_text(
        f"REGISTERED_PRIMITIVES = {repr(manifest_entries)}\n",
        encoding="utf-8",
    )

    rep_ok = verify_xengine_primitive_handshake(
        xengine_root, gpu_arch="sm120", model_family="hy_v4_flash"
    )
    assert rep_ok.passed is True
    assert set(rep_ok.verified_primitives) == set(hy4_reqs)

    # Negative control: Ring-0 math hash drift fails closed with `[Evolith-Prim-02]`!
    bad_entries = dict(manifest_entries)
    bad_entries["norm.rmsnorm_t5_bf16_mul"] = {
        "ring0_math_sha256": "f" * 64,
        "module": "xengine_worker.kernels_sm120.primitives",
    }
    (prim_dir / "manifest.py").write_text(
        f"REGISTERED_PRIMITIVES = {repr(bad_entries)}\n",
        encoding="utf-8",
    )
    rep_bad = verify_xengine_primitive_handshake(
        xengine_root, gpu_arch="sm120", model_family="hy_v4_flash"
    )
    assert rep_bad.passed is False
    assert any("[Evolith-Prim-02]" in m for m in rep_bad.hash_mismatches)

    # Cross-model archive stepping-stone lookup & proof-bound Ring-0 SHA-256 verification:
    ev_dir = tmp_path / "ev_fp8"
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
    proof_dir = ev_dir / "tensorlean-proof"
    proof_dir.mkdir()
    fp8_alg = get_primitive_algebra("gemm.fp8_e4m3_block128.bf16_out")
    (proof_dir / "Spec.lean").write_text(
        f"/- Ring-0 Math SHA-256: `{'0' * 64}` -/\ndef x : Nat := 1\n",
        encoding="utf-8",
    )
    (proof_dir / "Goal.lean").write_text(
        "import ProofCore\nimport Spec\ntheorem ok : True := trivial\n",
        encoding="utf-8",
    )
    bad_tl = verify_tensorlean_proof_bundle(proof_dir, ring0_spec=fp8_alg.tensorlean_spec)
    assert not bad_tl.passed
    assert any("[Evolith-TL-01]" in v for v in bad_tl.violations)

    # Fix Ring-0 hash in `Spec.lean` -> backport succeeds and embeds `primitive_id` + `ring0_math_sha256`
    (proof_dir / "Spec.lean").write_text(
        f"/- Ring-0 Math SHA-256: `{fp8_alg.ring0_math_sha256}` -/\ndef x : Nat := 1\n",
        encoding="utf-8",
    )
    patch = (
        b"--- a/worker/xengine_worker/kernels_sm120/primitives/fp8_block128_gemm.py\n"
        b"+++ b/worker/xengine_worker/kernels_sm120/primitives/fp8_block128_gemm.py\n"
        b"@@ -1 +1,2 @@\n+# tile specialization\n"
    )
    with XEngineArchive(tmp_path / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0101-fp8-win",
            1,
            None,
            patch,
            "sha101",
            evidence_dir=str(ev_dir),
            primitive_id="gemm.fp8_e4m3_block128.bf16_out",
        )
        archive.accept_candidate("g0101-fp8-win", str(ev_dir), 0.082)
        winners = archive.list_accepted_for_primitive("gemm.fp8_e4m3_block128.bf16_out")
        assert len(winners) == 1
        assert winners[0]["candidate_id"] == "g0101-fp8-win"

        bundle = export_verified_kernel_backport(archive, "g0101-fp8-win")
        assert bundle.primitive_id == "gemm.fp8_e4m3_block128.bf16_out"
        assert bundle.ring0_math_sha256 == fp8_alg.ring0_math_sha256
        assert bundle.manifest["primitive_id"] == "gemm.fp8_e4m3_block128.bf16_out"


def test_qwen4_sm120_shared_primitives_capsules_distilled_and_verified() -> None:
    from evolith.core.knowledge_packs import (
        load_knowledge_pack_facts,
        verify_repository_knowledge_packs,
    )

    repo_root = Path(__file__).resolve().parents[1]
    violations = verify_repository_knowledge_packs(repo_root)
    assert not violations, violations

    sm120_facts = load_knowledge_pack_facts(repo_root, hardware_arch="sm120")
    subjects = {f.subject_key for f in sm120_facts}
    assert "qwen4_sm120.grouped_gemma_rmsnorm_4x2048_warps4" in subjects
    assert "qwen4_hc_combine_and_grouped_rmsnorm.warps4_vs_warps8" in subjects
    assert "sm120_shared_primitives.qwen4_tp8_mtp3_handshake" in subjects

    abba_path = (
        repo_root
        / "docs/benchmarks/sm120_6000d_qwen4_20261206/qwen4_cold_abba_mtp3_verify.json"
    )
    abba = json.loads(abba_path.read_text(encoding="utf-8"))
    assert abba["parity"]["spec_none"]["triton_recompilations"] == 0
    assert abba["parity"]["spec_mtp_k3"]["triton_recompilations"] == 0
    assert abba["parity"]["spec_mtp_k3"]["prime_squares_table_exact_match"] == {
        "single": 1.0,
        "batched": 1.0,
        "chunked": 1.0,
    }


"""Engine-agnostic cross-language AST -> Z3 SMT-LIB2 & differential verification kernel."""

from __future__ import annotations

from evolith.formal.diff_harness import (
    ExplicitStateBFSResult,
    explore_explicit_state_bfs,
    find_cpp_compiler,
    shrink_failing_input,
)
from evolith.formal.hy4_contracts import (
    HY4_DEFAULT_DFLY_TARGET_LAYERS,
    HY4_DEFAULT_SWA_PATTERN,
    HY4_FLASH_RING0_SPECS,
    compute_min_safe_swa_ring_pages,
    verify_z3_hy4_dfly2_kv_index_share,
    verify_z3_hy4_dual_pool_swa_conservation,
)
from evolith.formal.ptx_safety import (
    PtxHazardKind,
    PtxSafetyFinding,
    PtxSafetyReport,
    audit_ptx_safety,
)
from evolith.formal.smt import (
    detect_z3_version,
    eval_python_int_ast,
    extract_c_fn_body,
    find_z3_binary,
    run_z3_smt2,
    strip_cpp_comments,
)
from evolith.formal.tensorlean import (
    TensorLeanFiveTupleSpec,
    TensorLeanProofVerificationReport,
    TensorLeanToleranceSpec,
    classify_precision_track_from_spec_tol,
    derive_spec_layout_from_dsl_template,
    emit_tensorlean_spec_module,
    higham_gamma,
    verify_ring0_spec_immutability,
    verify_tensorlean_proof_bundle,
)
from evolith.formal.types import (
    ClauseResult,
    FormalInconclusiveError,
    FormalVerificationError,
    FormalVerificationReport,
    FormalViolationError,
    HistoricalCandidateRow,
    MutantCalibrationRow,
    MutationCalibrationReport,
    TargetFormalManifest,
    TargetInvariantClauseSpec,
    tree_sha256,
)

__all__ = [
    "ClauseResult",
    "ExplicitStateBFSResult",
    "FormalInconclusiveError",
    "FormalVerificationError",
    "FormalVerificationReport",
    "FormalViolationError",
    "HY4_DEFAULT_DFLY_TARGET_LAYERS",
    "HY4_DEFAULT_SWA_PATTERN",
    "HY4_FLASH_RING0_SPECS",
    "HistoricalCandidateRow",
    "MutantCalibrationRow",
    "MutationCalibrationReport",
    "PtxHazardKind",
    "PtxSafetyFinding",
    "PtxSafetyReport",
    "TargetFormalManifest",
    "TargetInvariantClauseSpec",
    "TensorLeanFiveTupleSpec",
    "TensorLeanProofVerificationReport",
    "TensorLeanToleranceSpec",
    "audit_ptx_safety",
    "classify_precision_track_from_spec_tol",
    "compute_min_safe_swa_ring_pages",
    "derive_spec_layout_from_dsl_template",
    "detect_z3_version",
    "emit_tensorlean_spec_module",
    "eval_python_int_ast",
    "explore_explicit_state_bfs",
    "extract_c_fn_body",
    "find_cpp_compiler",
    "find_z3_binary",
    "higham_gamma",
    "run_z3_smt2",
    "shrink_failing_input",
    "strip_cpp_comments",
    "tree_sha256",
    "verify_ring0_spec_immutability",
    "verify_tensorlean_proof_bundle",
    "verify_z3_hy4_dfly2_kv_index_share",
    "verify_z3_hy4_dual_pool_swa_conservation",
]

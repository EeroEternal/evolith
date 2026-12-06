"""Engine-agnostic cross-language AST -> Z3 SMT-LIB2 & differential verification kernel."""

from __future__ import annotations

from evolith.formal.diff_harness import (
    ExplicitStateBFSResult,
    explore_explicit_state_bfs,
    find_cpp_compiler,
    shrink_failing_input,
)
from evolith.formal.smt import (
    detect_z3_version,
    eval_python_int_ast,
    extract_c_fn_body,
    find_z3_binary,
    run_z3_smt2,
    strip_cpp_comments,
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
    "HistoricalCandidateRow",
    "MutantCalibrationRow",
    "MutationCalibrationReport",
    "TargetFormalManifest",
    "TargetInvariantClauseSpec",
    "detect_z3_version",
    "eval_python_int_ast",
    "explore_explicit_state_bfs",
    "extract_c_fn_body",
    "find_cpp_compiler",
    "find_z3_binary",
    "run_z3_smt2",
    "shrink_failing_input",
    "strip_cpp_comments",
    "tree_sha256",
]

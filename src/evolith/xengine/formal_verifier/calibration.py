"""vstack-style Formal Verification & Source-Calibrated Gate for Evolith × xengine.

Implements strict fail-stop (fail-closed) static & SMT verification anchored to
real candidate source files (supporting both split ``csrc/`` files in ``g0013+``
and legacy inline ``_CPP_SOURCE`` / ``_CUDA_SOURCE`` strings in ``g0001``–``g0012``),
plus honest capability boundaries for design-level protocol state machines:

1. ``STATIC_PXB_RING_BYTES_BOUND`` (Exact AST evaluation + consensus check, enforced):
   Evaluates ``HostMappedShmAllReduce._init_pxb_ipc`` directly from Python AST
   with zero silent fallback defaults. Verifies 4 KiB alignment, ``dist.all_gather``
   TP=8 allocation/open consensus before ``self._pxb_enabled = True``, and static
   PXB IPC ring footprint ``<= 180 MiB`` (catching historical ``g0001`` 320.125 MiB
   and ``g0002`` 240.125 MiB Rank-6 OOMs). Note: bounds the static IPC ring buffer
   only, not dynamic model activation allocations.
2. ``Z3_FUSED_AR_3WAY_SOUNDNESS`` (Z3 SMT-LIB2 cross-language proof, enforced):
   Extracts exact guards across Python ``can_fuse_add_rmsnorm`` (``.py``),
   C++ ``launch_shm_v5_[pxb_]allreduce_add_rmsnorm`` (``.cpp``), and CUDA
   ``launch_shm_v5_allreduce_add_rmsnorm_cuda`` + ``launch_shm_v5_allreduce_cuda``
   (``.cu``). Fails closed if any expected function or guard expression cannot be
   parsed. Proves over all valid ``(rows, hidden, blocks, threads, world_size, pxb)``:
   - ``PyCanFuse => CppPrecond`` (catching ``g0004`` / ``g0009`` ``eff_blocks % rows`` drift),
   - ``PyCanFuse => (py_eff_blocks == cu_fused_launch_blocks)``, and
   - ``cu_ar_small_pxb <=> cu_fused_small_pxb`` when dual-grid ``small_pxb`` is active
     on both launchers (catching ``g0010`` ``10240 vs 40960`` ``control`` lockstep crash).
3. ``SM_DOUBLE_BUFFER_RING_MODEL`` & ``SM_KV_PREFIX_SPEC_MODEL`` (Explicit-state BFS,
   ``MODEL_ONLY``, non-gating):
   Reference protocol state machines for async double-buffer slot parity and
   APC/speculative KV page conservation. Explicitly marked ``enforced=False`` and
   ``verdict="MODEL_ONLY"`` because candidate Rust/Python write sites are not yet
   writer-census anchored to state transitions.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

from evolith.formal import (
    ClauseResult,
    FormalInconclusiveError,
    FormalVerificationError,
    FormalVerificationReport,
    FormalViolationError,
    HistoricalCandidateRow,
    MutantCalibrationRow,
    MutationCalibrationReport,
)
from evolith.formal import audit_ptx_safety as _formal_audit_ptx_safety
from evolith.formal import detect_z3_version as _formal_detect_z3_version
from evolith.formal import tree_sha256 as _tree_sha256
from evolith.xengine.cuda_diff import verify_cuda_guard_differential
from evolith.xengine.formal_cross_lang import (
    MAX_SAFE_PP1_TOTAL_PXB_BYTES,
    MAX_SAFE_PP2_TOTAL_PXB_BYTES,
    verify_cpp_guard_differential,
    verify_static_runner_pxb_total_budget,
    verify_z3_cross_lang_swa_pool_safety,
    verify_z3_dspark_bt_cache_horizon,
)
from evolith.xengine.formal_verifier.parsers import (
    _FORMAL_VERIFICATION_CACHE,
    HISTORICAL_CANDIDATE_EXPECTATIONS,
    MAX_SAFE_PXB_HBM_BYTES,
    XENGINE_FORMAL_MANIFEST,
    _formal_cache_enabled,
    _formal_cache_key,
    _parse_cpp_fused_ar_strict,
    _resolve_shm_sources,
    find_z3_binary,
)
from evolith.xengine.formal_verifier.protocol_clauses import (
    model_check_double_buffer_ring,
    model_check_kv_prefix_spec_lifecycle,
    verify_rust_ledger_writer_census,
    verify_xe_ledger_trace_conformance,
)
from evolith.xengine.formal_verifier.shm_clauses import (
    verify_cu_small_lim_branch_parity,
    verify_py_descriptor_differential,
    verify_static_pxb_ring_bytes_bound,
    verify_z3_fused_ar_3way_soundness,
)
from evolith.xengine.sail_guards import (
    verify_decode_graph_sampling_orthogonality,
    verify_sampler_unconditional_full_sort,
)


def _detect_z3_version(z3_bin: str | None) -> str:
    return _formal_detect_z3_version(z3_bin, run_fn=subprocess.run)


def _compute_formal_hashes(
    candidate_dir: Path,
    *,
    max_single_pxb_bytes: int,
    max_pp1_pxb_bytes: int,
    max_pp2_pxb_bytes: int,
    shm_rel_dir: str,
) -> tuple[str, str]:
    contract_sha = XENGINE_FORMAL_MANIFEST.compute_contract_sha256(
        max_single_pxb_bytes=max_single_pxb_bytes,
        max_pp1_pxb_bytes=max_pp1_pxb_bytes,
        max_pp2_pxb_bytes=max_pp2_pxb_bytes,
        shm_rel_dir=shm_rel_dir,
    )

    tree_hasher = hashlib.sha256()
    watched_rels = (
        f"{shm_rel_dir}/shm_allreduce.py",
        f"{shm_rel_dir}/csrc/shm_allreduce.cpp",
        f"{shm_rel_dir}/csrc/shm_allreduce_kernels.cu",
        "worker/xengine_worker/sampler.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
        "crates/xe-server/src/serve.rs",
        "crates/xe-server/src/serve/cli.rs",
        "crates/xe-kv/src/lib.rs",
        "crates/xe-kv/src/ledger.rs",
        "crates/xe-kv/src/prefix_cache.rs",
        "crates/xe-scheduler/src/serving.rs",
        "crates/xe-scheduler/src/serving/tests.rs",
    )
    for rel in watched_rels:
        fp = candidate_dir / rel
        if fp.is_file():
            tree_hasher.update(rel.encode("utf-8") + b"\0")
            tree_hasher.update(fp.read_bytes() + b"\0")
    models_dir = candidate_dir / "worker/xengine_worker/models"
    if models_dir.is_dir():
        for fp in sorted(models_dir.rglob("*.py")):
            rel = fp.relative_to(candidate_dir).as_posix()
            if rel in watched_rels:
                continue
            tree_hasher.update(rel.encode("utf-8") + b"\0")
            tree_hasher.update(fp.read_bytes() + b"\0")
    for ptx_fp in sorted(candidate_dir.rglob("*.ptx")):
        if ptx_fp.is_file():
            rel_ptx = ptx_fp.relative_to(candidate_dir).as_posix()
            tree_hasher.update(rel_ptx.encode("utf-8") + b"\0")
            tree_hasher.update(ptx_fp.read_bytes() + b"\0")
    return contract_sha, tree_hasher.hexdigest()


def _verify_candidate_ptx_clauses(
    candidate_dir: Path,
    *,
    use_z3: bool,
) -> tuple[ClauseResult, ClauseResult]:
    ptx_files = sorted(p for p in candidate_dir.rglob("*.ptx") if p.is_file())
    if not ptx_files:
        return (
            ClauseResult(
                clause_id="PTX_64BIT_GLOBAL_OFFSET_SAFETY",
                pillar="ptx_memory_safety",
                method="ptx_slice_z3_qfbv",
                enforced=False,
                verdict="NOT_APPLICABLE",
                passed=True,
                detail="No compiled `.ptx` artifacts present in candidate tree",
            ),
            ClauseResult(
                clause_id="PTX_MBARRIER_ELECT_SYNC_DISCIPLINE",
                pillar="ptx_concurrency_safety",
                method="ptx_cfg_sync_audit",
                enforced=False,
                verdict="NOT_APPLICABLE",
                passed=True,
                detail="No compiled `.ptx` artifacts present in candidate tree",
            ),
        )
    combined_ptx = "\n".join(
        p.read_text(encoding="utf-8", errors="replace") for p in ptx_files
    )
    rep = _formal_audit_ptx_safety(combined_ptx, use_z3=use_z3)
    return rep.to_clause_results()


def run_formal_verification(
    candidate_dir: Path,
    evidence_dir: Path | None = None,
    *,
    require_z3: bool = False,
    expect_shm_allreduce: bool = False,
    enforce_protocol_models: bool = False,
    diff_timeout_sec: float = 5.0,
    max_single_pxb_bytes: int = MAX_SAFE_PXB_HBM_BYTES,
    max_pp1_pxb_bytes: int = MAX_SAFE_PP1_TOTAL_PXB_BYTES,
    max_pp2_pxb_bytes: int = MAX_SAFE_PP2_TOTAL_PXB_BYTES,
    shm_rel_dir: str = "worker/xengine_worker/kernels_sm120",
) -> FormalVerificationReport:
    """Run fail-stop AST + subprocess-isolated Python/C++/CUDA differential + Z3 + Rust trace verification."""
    z3_bin = find_z3_binary()
    if z3_bin is None and require_z3:
        raise FormalInconclusiveError(
            "Formal verification INCONCLUSIVE: Z3 binary is required (`require_z3=True`) but not found"
        )

    contract_sha, target_tree_sha = _compute_formal_hashes(
        candidate_dir,
        max_single_pxb_bytes=max_single_pxb_bytes,
        max_pp1_pxb_bytes=max_pp1_pxb_bytes,
        max_pp2_pxb_bytes=max_pp2_pxb_bytes,
        shm_rel_dir=shm_rel_dir,
    )
    z3_ver = _detect_z3_version(z3_bin)

    cache_key = _formal_cache_key(
        contract_sha,
        target_tree_sha,
        require_z3=require_z3,
        z3_version=z3_ver,
        expect_shm_allreduce=expect_shm_allreduce,
        enforce_protocol_models=enforce_protocol_models,
    )
    if _formal_cache_enabled() and cache_key in _FORMAL_VERIFICATION_CACHE:
        cached = _FORMAL_VERIFICATION_CACHE[cache_key]
        # Replay the evidence artifact so downstream tooling sees the same output
        # as a fresh run, without re-invoking Z3 / subprocess differentials.
        if evidence_dir is not None:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            (evidence_dir / "formal-verification.json").write_text(
                json.dumps(cached.model_dump(), indent=2),
                encoding="utf-8",
            )
        return cached

    clauses: list[ClauseResult] = []
    shm_py = candidate_dir / f"{shm_rel_dir}/shm_allreduce.py"

    if shm_py.is_file():
        try:
            sources = _resolve_shm_sources(candidate_dir)
        except SyntaxError as exc:
            clauses.append(
                ClauseResult(
                    clause_id="STATIC_PXB_RING_BYTES_BOUND",
                    pillar="Integrity",
                    method="ast_exact_eval",
                    enforced=True,
                    verdict="INCONCLUSIVE_PARSE_ERROR",
                    passed=False,
                    anchored_sites=[f"{shm_rel_dir}/shm_allreduce.py:1"],
                    counterexample=f"SyntaxError in shm_allreduce.py: {exc}",
                )
            )
        else:
            clauses.append(
                verify_static_pxb_ring_bytes_bound(sources, max_hbm_bytes=max_single_pxb_bytes)
            )
            clauses.append(
                verify_py_descriptor_differential(sources, timeout_sec=diff_timeout_sec)
            )
            has_pxb_init = bool(
                sources["shm_cls"] is not None
                and any(
                    isinstance(it, ast.FunctionDef) and it.name == "_init_pxb_ipc"
                    for it in sources["shm_cls"].body
                )
            )
            cpp_spec, cpp_err = _parse_cpp_fused_ar_strict(
                sources["cpp_src"],
                has_pxb_init=has_pxb_init,
                rel_cpp=sources["rel_cpp"],
                line_offset=sources["cpp_line_offset"],
            )
            clauses.append(
                verify_cpp_guard_differential(
                    sources,
                    cpp_spec,
                    cpp_err,
                    clause_cls=ClauseResult,
                    timeout_sec=diff_timeout_sec,
                )
            )
            clauses.append(
                verify_z3_fused_ar_3way_soundness(
                    sources,
                    z3_bin,
                    require_z3=require_z3,
                )
            )
            clauses.append(
                verify_cu_small_lim_branch_parity(
                    sources,
                    clause_cls=ClauseResult,
                )
            )
            clauses.append(
                verify_cuda_guard_differential(
                    sources,
                    clause_cls=ClauseResult,
                    clause_id="DIFF_CUDA_GUARD_EQUIVALENCE",
                    timeout_sec=diff_timeout_sec,
                )
            )
    elif expect_shm_allreduce:
        # Fail-stop: if shm_allreduce.py existed in baseline (or CLI explicitly verifies a xengine tree)
        # and is now missing, NEVER silently pass!
        clauses.append(
            ClauseResult(
                clause_id="STATIC_PXB_RING_BYTES_BOUND",
                pillar="Integrity",
                method="ast_exact_eval",
                enforced=True,
                verdict="INCONCLUSIVE_MISSING_FILE",
                passed=False,
                anchored_sites=[f"{shm_rel_dir}/shm_allreduce.py:1"],
                counterexample=f"Missing expected file {shm_rel_dir}/shm_allreduce.py",
            )
        )

    # Cross-language Rust <-> Python SWA capacity, DSpark BT cache horizon & multi-instance PXB budget
    clauses.append(
        verify_z3_cross_lang_swa_pool_safety(
            candidate_dir,
            z3_bin,
            clause_cls=ClauseResult,
            require_z3=require_z3,
        )
    )
    clauses.append(
        verify_z3_dspark_bt_cache_horizon(
            candidate_dir,
            z3_bin,
            clause_cls=ClauseResult,
            require_z3=require_z3,
        )
    )
    clauses.append(
        verify_static_runner_pxb_total_budget(
            candidate_dir,
            clause_cls=ClauseResult,
            max_pp1_bytes=max_pp1_pxb_bytes,
            max_pp2_bytes=max_pp2_pxb_bytes,
        )
    )

    # Fast (<10ms) static writer-census anchoring Rust XeLedger & scheduler rewind invariants (Issue #60 AN-6a)
    clauses.append(
        verify_rust_ledger_writer_census(
            candidate_dir,
            clause_cls=ClauseResult,
            enforce_protocol_models=enforce_protocol_models,
        )
    )

    # Candidate-anchored Rust XeLedger trace conformance (VS-1 / Issue #38)
    clauses.append(
        verify_xe_ledger_trace_conformance(
            candidate_dir,
            clause_cls=ClauseResult,
            enforce_protocol_models=enforce_protocol_models,
        )
    )

    # Cross-backend (SM120 + 810E SAIL) decode-graph / sampling orthogonality & no-full-sort AST guards
    clauses.append(
        verify_decode_graph_sampling_orthogonality(
            candidate_dir,
            clause_cls=ClauseResult,
        )
    )
    clauses.append(
        verify_sampler_unconditional_full_sort(
            candidate_dir,
            clause_cls=ClauseResult,
        )
    )
    clauses.extend(
        _verify_candidate_ptx_clauses(
            candidate_dir,
            use_z3=(z3_bin is not None),
        )
    )

    # Non-gating protocol design models (explicitly reported as MODEL_ONLY, enforced=False;
    # real enforcement is performed by TRACE_XE_LEDGER_CONFORMANCE against candidate code).
    clauses.append(model_check_double_buffer_ring(enforced=False))
    clauses.append(model_check_kv_prefix_spec_lifecycle(enforced=False))

    enforced_clauses = [c for c in clauses if c.enforced]
    has_violation = any(c.verdict == "VIOLATION" for c in enforced_clauses)
    has_enforced_inconclusive = any(
        c.verdict.startswith("INCONCLUSIVE") for c in enforced_clauses
    )
    has_optional_no_z3 = any(c.verdict == "INCONCLUSIVE_NO_Z3" for c in clauses)
    if not enforced_clauses and not has_optional_no_z3:
        gate_verdict: Literal["CLOSED", "REJECTED", "INCONCLUSIVE", "NOT_APPLICABLE"] = (
            "NOT_APPLICABLE"
        )
    elif has_violation:
        gate_verdict = "REJECTED"
    elif has_enforced_inconclusive or has_optional_no_z3:
        gate_verdict = "INCONCLUSIVE"
    else:
        gate_verdict = "CLOSED"

    weakest_link = (
        "Static PXB bounds check IPC ring bytes only (not dynamic activations); "
        "Python & C++ fused guards are 3000-trial differentially checked against real compiled code, "
        "while CUDA kernel launcher guards are strict AST/regex-extracted; "
        "SM_*_MODEL state machines are non-gating design models."
    )

    violations = [
        f"{c.clause_id} [{c.verdict}] ({c.pillar}): {c.counterexample}"
        for c in enforced_clauses
        if not c.passed
    ]
    report_passed = gate_verdict in ("CLOSED", "NOT_APPLICABLE")
    report = FormalVerificationReport(
        passed=report_passed,
        gate_verdict=gate_verdict,
        contract_sha256=contract_sha,
        target_tree_sha256=target_tree_sha,
        z3_version=z3_ver,
        weakest_link=weakest_link,
        z3_available=z3_bin is not None,
        z3_binary=z3_bin,
        clauses=clauses,
        violations=violations,
    )
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "formal-verification.json").write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
        )
    if violations:
        err_cls = FormalViolationError if gate_verdict == "REJECTED" else FormalInconclusiveError
        raise err_cls(
            f"Formal verification {gate_verdict}: " + "; ".join(violations)
        )
    if _formal_cache_enabled():
        _FORMAL_VERIFICATION_CACHE[cache_key] = report
    return report


def _copy_shm_tree(reference_dir: Path, dst_root: Path) -> None:
    rel_files = (
        "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce.cpp",
        "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu",
    )
    for rel in rel_files:
        src = reference_dir / rel
        if src.is_file():
            dst = dst_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _apply_exact_replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise FormalVerificationError(f"Calibration source pattern {old!r} not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


_FAILURE_CLAUSE_RE = re.compile(
    r"([A-Z0-9_]+)\s+\[(VIOLATION|INCONCLUSIVE_[A-Z0-9_]+|UNVERIFIED_[A-Z0-9_]+)\]"
)


def calibrate_historical_candidates(
    candidates_dir: Path,
    upstream_dir: Path | None = None,
) -> list[HistoricalCandidateRow]:
    """Run ``run_formal_verification(require_z3=True)`` against real historical candidate trees."""
    rows: list[HistoricalCandidateRow] = []
    targets: list[tuple[str, Path, bool, str]] = []
    if upstream_dir is not None and upstream_dir.is_dir():
        targets.append(("upstream", upstream_dir, True, "Current upstream xengine tree"))

    if candidates_dir.is_dir():
        for cand_id, (expected_pass, note) in sorted(HISTORICAL_CANDIDATE_EXPECTATIONS.items()):
            cand_path = candidates_dir / cand_id
            if cand_path.is_dir():
                targets.append((cand_id, cand_path, expected_pass, note))

    for cid, cpath, exp_pass, note in targets:
        try:
            rep = run_formal_verification(cpath, require_z3=True)
            actual_pass = rep.gate_verdict == "CLOSED"
            violated: list[str] = []
            witness: str | None = None
        except FormalVerificationError as exc:
            actual_pass = False
            msg = str(exc)
            violated = [m.group(1) for m in _FAILURE_CLAUSE_RE.finditer(msg)]
            witness = re.sub(r"^Formal verification (?:REJECTED|INCONCLUSIVE|failed):\s*", "", msg)
        rows.append(
            HistoricalCandidateRow(
                candidate_id=cid,
                historical_note=note,
                expected_pass=exp_pass,
                actual_pass=actual_pass,
                matched_expectation=(actual_pass == exp_pass),
                violated_clauses=violated,
                witness=witness,
            )
        )
    return rows


_FORMAL_CALIBRATION_CACHE: dict[tuple[str, str, str], MutationCalibrationReport] = {}


def calibrate_formal_mutations(
    reference_dir: Path,
    *,
    candidates_dir: Path | None = None,
) -> MutationCalibrationReport:
    """
    veriserve / vstack Source-Level & Differential Anti-Vacuity Gate:
    1. Verifies unmutated ``reference_dir`` achieves ``gate_verdict == "CLOSED"``.
    2. Applies 7 REAL source-file edits to copied candidate trees (missing pattern
       raises ``FormalVerificationError`` rather than counting as killed) and verifies
       end-to-end rejection / fail-closed ``INCONCLUSIVE`` on the predicted clause.
    3. When ``candidates_dir`` (or ``reference_dir.parent / 'candidates'``) exists,
       verifies ground-truth agreement across real historical candidate trees.
    """
    if find_z3_binary() is None:
        raise FormalVerificationError(
            "Z3 binary is required to run full formal source-mutation calibration"
        )

    # Process-level memoization: calibration is deterministic given the reference
    # tree, the historical candidates tree, and the Z3 version. Process-local only
    # (no cross-process persistence) to preserve fail-stop semantics.
    calib_z3 = find_z3_binary() or ""
    calib_cache_key = (
        _tree_sha256(reference_dir),
        _tree_sha256(candidates_dir) if candidates_dir is not None else "",
        _detect_z3_version(calib_z3),
    )
    if _formal_cache_enabled() and calib_cache_key in _FORMAL_CALIBRATION_CACHE:
        return _FORMAL_CALIBRATION_CACHE[calib_cache_key]

    base_report = run_formal_verification(reference_dir, require_z3=True)
    baseline_closed = base_report.passed and base_report.gate_verdict == "CLOSED"
    rows: list[MutantCalibrationRow] = []

    rel_py = "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    rel_cpp = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce.cpp"
    rel_cu = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu"
    is_split = (reference_dir / rel_cpp).is_file()

    def _run_source_mutant(
        mutant_id: str,
        expected_clause: str,
        expected_verdict: str,
        mutator: Any,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            mut_root = Path(td) / mutant_id
            _copy_shm_tree(reference_dir, mut_root)
            mutator(mut_root)
            try:
                rep = run_formal_verification(mut_root, require_z3=True)
                violated: list[str] = []
                verdict: str = rep.gate_verdict
                witness = None
                killed = False
            except FormalVerificationError as exc:
                msg = str(exc)
                matches = list(_FAILURE_CLAUSE_RE.finditer(msg))
                violated = [m.group(1) for m in matches]
                matching_verdicts = [m.group(2) for m in matches if m.group(1) == expected_clause]
                verdict = matching_verdicts[0] if matching_verdicts else (matches[0].group(2) if matches else "VIOLATION")
                witness = re.sub(r"^Formal verification (?:REJECTED|INCONCLUSIVE|failed):\s*", "", msg)
                killed = (expected_clause in violated) and (verdict == expected_verdict)
            rows.append(
                MutantCalibrationRow(
                    mutant_id=mutant_id,
                    mutation_kind="real_source_edit",
                    expected_clause=expected_clause,
                    model_verdict=verdict,
                    killed=killed,
                    violated_clauses=violated,
                    witness=witness,
                )
            )

    # M1: Real source edit in shm_allreduce.py -> 4-slot PXB ring (> 180 MiB OOM)
    _run_source_mutant(
        "M1_src_pxb_4slot_hbm_oom",
        "STATIC_PXB_RING_BYTES_BOUND",
        "VIOLATION",
        lambda root: _apply_exact_replace(
            root / rel_py, "NUM_PXB_RING_SLOTS = 2", "NUM_PXB_RING_SLOTS = 4"
        ),
    )

    # M2: Real source edit in shm_allreduce.py -> drop TP=8 all_gather consensus in _init_pxb_ipc
    def _drop_allgather(root: Path) -> None:
        p = root / rel_py
        txt = p.read_text(encoding="utf-8")
        if "dist.all_gather(" not in txt:
            raise FormalVerificationError(f"Calibration source pattern 'dist.all_gather(' not found in {p}")
        p.write_text(txt.replace("dist.all_gather(", "_noop_gather("), encoding="utf-8")

    _run_source_mutant(
        "M2_src_drop_pxb_allgather_consensus",
        "STATIC_PXB_RING_BYTES_BOUND",
        "VIOLATION",
        _drop_allgather,
    )

    # M3: Real source edit in C++ launcher -> g0004/g0009 `blocks % rows == 0` divisibility drift
    _run_source_mutant(
        "M3_src_g0004_cpp_raw_blocks_div",
        "Z3_FUSED_AR_3WAY_SOUNDNESS",
        "VIOLATION",
        lambda root: _apply_exact_replace(
            root / (rel_cpp if is_split else rel_py),
            "eff_blocks % rows == 0",
            "blocks % rows == 0",
        ),
    )

    # M4: Real source edit in Python can_fuse_add_rmsnorm -> omit divisibility guard
    def _drop_py_div(root: Path) -> None:
        p = root / rel_py
        txt = p.read_text(encoding="utf-8")
        new_txt, n = re.subn(
            r"if\s+rows\s*<\s*eff_blocks\s+and\s*\(?\s*eff_blocks\s*%\s*rows\s*\)?\s*!=\s*0:\s*\n\s*return\s+False",
            "pass",
            txt,
            count=1,
        )
        if n != 1:
            raise FormalVerificationError("Could not locate Python divisibility guard for M4")
        p.write_text(new_txt, encoding="utf-8")

    _run_source_mutant(
        "M4_src_drop_py_divisibility_guard",
        "Z3_FUSED_AR_3WAY_SOUNDNESS",
        "VIOLATION",
        _drop_py_div,
    )

    # M5: Real source edit in CUDA launch_shm_v5_allreduce_cuda -> g0010 10240 vs 40960 lockstep drift
    def _inject_g0010_cuda_drift(root: Path) -> None:
        p = root / (rel_cu if is_split else rel_py)
        txt = p.read_text(encoding="utf-8")
        if "small_lim = (pxb_bfp == 1) ? 20480 : 40960;" in txt:
            txt = txt.replace(
                "small_lim = (pxb_bfp == 1) ? 20480 : 40960;",
                "small_lim = (pxb_bfp == 1) ? 20480 : 10240;",
                1,
            )
        else:
            m = re.search(r"(void\s+launch_shm_v5_allreduce_cuda\s*\([^{]*\{.*?num_vecs\s*<=\s*)40960", txt, re.S)
            if m is None:
                raise FormalVerificationError("Could not locate CUDA allreduce 40960 cap for M5")
            txt = txt[: m.start()] + m.group(1) + "10240" + txt[m.end() :]
        p.write_text(txt, encoding="utf-8")

    _run_source_mutant(
        "M5_src_g0010_cuda_ar_10240_lockstep_drift",
        "Z3_FUSED_AR_3WAY_SOUNDNESS",
        "VIOLATION",
        _inject_g0010_cuda_drift,
    )

    # M6: Real source edit -> unmodeled 2 * launch_threads Python change MUST be classified as
    # INCONCLUSIVE_MODEL_MISMATCH (modeling boundary, NOT a false VIOLATION claim against candidate!)
    _run_source_mutant(
        "M6_src_unmodeled_py_2x_inconclusive_mismatch",
        "DIFF_PY_DESCRIPTOR_EQUIVALENCE",
        "INCONCLUSIVE_MODEL_MISMATCH",
        lambda root: _apply_exact_replace(
            root / rel_py,
            "vecs_per_row > 3 * launch_threads",
            "vecs_per_row > 2 * launch_threads",
        ),
    )

    # M7: Real source edit -> opaque dynamic small_pxb guard MUST fail closed as INCONCLUSIVE_PARSE_ERROR
    def _inject_unparseable_guard(root: Path) -> None:
        p = root / rel_py
        txt = p.read_text(encoding="utf-8")
        new_txt, n = re.subn(
            r"small_pxb\s*=\s*self\._pxb_enabled[^\n]+",
            "small_pxb = bool(getattr(self, '_opaque_runtime_hook', False))",
            txt,
            count=1,
        )
        if n != 1:
            raise FormalVerificationError("Could not locate Python small_pxb line for M7")
        p.write_text(new_txt, encoding="utf-8")

    _run_source_mutant(
        "M7_src_fail_stop_inconclusive_parse",
        "Z3_FUSED_AR_3WAY_SOUNDNESS",
        "INCONCLUSIVE_PARSE_ERROR",
        _inject_unparseable_guard,
    )

    # M8: Real C++ source edit -> unmodeled extra TORCH_CHECK(rows != 17) caught by compiled C++ 3000-trial diff
    def _inject_unmodeled_cpp_guard(root: Path) -> None:
        p = root / (rel_cpp if is_split else rel_py)
        txt = p.read_text(encoding="utf-8")
        needle = "const int64_t vecs_per_row = hidden / 8;"
        if needle not in txt:
            raise FormalVerificationError(f"Could not locate `{needle}` in {p} for M8")
        txt = txt.replace(
            needle,
            needle + '\n    TORCH_CHECK(rows != 17, "unmodeled candidate rows!=17 guard");',
            1,
        )
        p.write_text(txt, encoding="utf-8")

    from evolith.xengine.formal_cross_lang import find_cpp_compiler

    if find_cpp_compiler() is not None:
        _run_source_mutant(
            "M8_src_unmodeled_cpp_extra_guard_mismatch",
            "DIFF_CPP_GUARD_EQUIVALENCE",
            "INCONCLUSIVE_MODEL_MISMATCH",
            _inject_unmodeled_cpp_guard,
        )

    # M9: Cross-language Rust <-> Python SWA pool under-reservation (`2 * max_seqs` vs 3-page verify straddle)
    def _inject_swa_under_reservation(root: Path) -> None:
        serve_rs = root / "crates/xe-server/src/serve.rs"
        serve_rs.parent.mkdir(parents=True, exist_ok=True)
        serve_rs.write_text(
            "fn init_swa(args: &ServeArgs) {\n"
            "    let min_active_swa = 2 * args.max_seqs as usize;\n"
            "}\n",
            encoding="utf-8",
        )
        v41_py = root / "worker/xengine_worker/models/deepseek_v41_sm120.py"
        v41_py.parent.mkdir(parents=True, exist_ok=True)
        v41_py.write_text(
            "class _SwaPagePool:\n"
            "    def map_active_windows(self, active_pt, seq_pos_min, seq_pos_max):\n"
            "        for i in range(1):\n"
            "            p_lo = max(0, (int(seq_pos_min[i]) - 127) // 128)\n"
            "            p_hi = min(int(active_pt.shape[1]) - 1, int(seq_pos_max[i]) // 128)\n"
            "        return active_pt, False\n",
            encoding="utf-8",
        )

    _run_source_mutant(
        "M9_src_cross_lang_swa_2x_under_reservation",
        "Z3_CROSS_LANG_SWA_POOL_SAFETY",
        "VIOLATION",
        _inject_swa_under_reservation,
    )

    # M10: DSpark GPU block-table cache column horizon gap (`p_max // 128` vs `(p_max + k) // 128`)
    def _inject_dspark_bt_horizon_gap(root: Path) -> None:
        v41_py = root / "worker/xengine_worker/models/deepseek_v41_sm120.py"
        v41_py.parent.mkdir(parents=True, exist_ok=True)
        v41_py.write_text(
            "class DeepSeekV41StepRunner:\n"
            "    def _matches_gpu_bt_cache(self, bt_key, pt_np, slots_np, c_hi):\n"
            "        return True\n"
            "    def step_verify(self, pt_np, p_max, v_bucket, seq_slots_np):\n"
            "        c_hi = np.minimum(pt_np.shape[1] - 1, p_max // 128)\n"
            "        self._last_verify_bt_sig = (v_bucket, tuple(seq_slots_np))\n",
            encoding="utf-8",
        )
        dsp_py = root / "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py"
        dsp_py.parent.mkdir(parents=True, exist_ok=True)
        dsp_py.write_text(
            "def draft(runner, req_slots, eff_b):\n"
            "    sig_match = getattr(runner, '_last_verify_bt_sig', None) == (eff_b, tuple(req_slots))\n"
            "    bt_cached = bool(sig_match)\n"
            "    return bt_cached\n",
            encoding="utf-8",
        )

    _run_source_mutant(
        "M10_src_dspark_bt_cache_horizon_gap",
        "Z3_DSPARK_BT_CACHE_HORIZON",
        "VIOLATION",
        _inject_dspark_bt_horizon_gap,
    )

    # M11: Multi-instance PXB IPC ring budget overflow on PP=1 (`shm_ar + shm_ar_tbo` > 256 MiB)
    def _inject_dual_pxb_pp1_overflow(root: Path) -> None:
        v41_py = root / "worker/xengine_worker/models/deepseek_v41_sm120.py"
        v41_py.parent.mkdir(parents=True, exist_ok=True)
        v41_py.write_text(
            "class DeepSeekV41StepRunner:\n"
            "    def __init__(self):\n"
            "        ar_max_tokens = 4096\n"
            "        tbo_cap_tokens = 4096\n"
            "        self.shm_ar = HostMappedShmAllReduce(\n"
            "            capacity_elements=ar_max_tokens * 8192,\n"
            "            enable_pxb_p2p=self.p2p_report.pxb_shm_enabled,\n"
            "            pxb_max_elements=ar_max_tokens * 5120,\n"
            "        )\n"
            "        if self.pp_size == 1:\n"
            "            self.shm_ar_tbo = HostMappedShmAllReduce(\n"
            "                capacity_elements=tbo_cap_tokens * 5120,\n"
            "                enable_pxb_p2p=True,\n"
            "                pxb_max_elements=tbo_cap_tokens * 5120,\n"
            "            )\n",
            encoding="utf-8",
        )

    _run_source_mutant(
        "M11_src_runner_dual_pxb_pp1_budget_overflow",
        "STATIC_RUNNER_PXB_TOTAL_BUDGET",
        "VIOLATION",
        _inject_dual_pxb_pp1_overflow,
    )

    # M12: Real source edit -> diverge the pxb_bfp==1 small_lim branch between the
    # fused and AR CUDA launchers. The 3-way soundness clause models only the default
    # (pxb_bfp!=1) cap, so this MUST be caught by CU_SMALL_LIM_BRANCH_PARITY instead.
    # Self-contained: if a launcher uses a literal cap (no small_lim), first rewrite it
    # to a matching small_lim form, then diverge the fused launcher's bfp1 branch.
    def _inject_cuda_bfp1_branch_divergence(root: Path) -> None:
        p = root / (rel_cu if is_split else rel_py)
        txt = p.read_text(encoding="utf-8")
        small_lim_def = "const int64_t small_lim = (pxb_bfp == 1) ? 20480 : 40960;"
        # Ensure both launchers expose a parseable small_lim (inject if missing).
        for fn in ("launch_shm_v5_allreduce_cuda", "launch_shm_v5_allreduce_add_rmsnorm_cuda"):
            fn_block = re.search(
                rf"void\s+{fn}\s*\([^)]*\)\s*\{{[^}}]*num_vecs\s*<=\s*\d+",
                txt,
                re.S,
            )
            if fn_block and "num_vecs <= small_lim" not in fn_block.group(0):
                txt = txt.replace(
                    "num_vecs <= 40960",
                    "num_vecs <= small_lim",
                    1,
                )
                # Insert the small_lim definition right after the function's opening brace.
                txt = re.sub(
                    rf"(void\s+{fn}\s*\([^)]*\)\s*\{{)",
                    r"\1\n    " + small_lim_def,
                    txt,
                    count=1,
                )
        # Now diverge ONLY the fused (first) launcher's pxb_bfp==1 branch.
        new_txt, n = re.subn(
            r"small_lim\s*=\s*\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*20480\s*:\s*40960",
            "small_lim = (pxb_bfp == 1) ? 10240 : 40960",
            txt,
            count=1,
        )
        if n != 1:
            raise FormalVerificationError(
                "Could not inject fused-launcher small_lim pxb_bfp==1 branch for M12"
            )
        p.write_text(new_txt, encoding="utf-8")

    _run_source_mutant(
        "M12_src_cuda_bfp1_branch_divergence",
        "CU_SMALL_LIM_BRANCH_PARITY",
        "VIOLATION",
        _inject_cuda_bfp1_branch_divergence,
    )

    resolved_cands = candidates_dir
    if resolved_cands is None:
        for cand_loc in (reference_dir.parent / "candidates", Path.cwd() / "targets/xengine/candidates"):
            if cand_loc.is_dir():
                resolved_cands = cand_loc
                break
    hist_rows = (
        calibrate_historical_candidates(resolved_cands, reference_dir)
        if resolved_cands is not None and resolved_cands.is_dir()
        else []
    )
    hist_matched = sum(1 for r in hist_rows if r.matched_expectation)

    killed = sum(1 for r in rows if r.killed)
    total = len(rows)
    kill_rate = killed / total if total else 0.0
    hist_ok = (hist_matched == len(hist_rows))
    report = MutationCalibrationReport(
        passed=(baseline_closed and killed == total and hist_ok),
        baseline_passed=baseline_closed,
        total_mutants=total,
        killed_mutants=killed,
        kill_rate=kill_rate,
        rows=rows,
        historical_checked=len(hist_rows),
        historical_matched=hist_matched,
        historical_rows=hist_rows,
    )
    if _formal_cache_enabled():
        _FORMAL_CALIBRATION_CACHE[calib_cache_key] = report
    return report

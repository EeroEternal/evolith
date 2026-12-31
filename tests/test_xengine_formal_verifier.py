from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.formal_verifier import (
    ClauseResult,
    FormalVerificationError,
    calibrate_formal_mutations,
    calibrate_historical_candidates,
    find_z3_binary,
    model_check_double_buffer_ring,
    model_check_kv_prefix_spec_lifecycle,
    run_formal_verification,
)
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, XEngineRSITask


def _write_synthetic_xengine_tree(
    root: Path,
    *,
    inline_csrc: bool = False,
    define_pxb_slot_const: bool = True,
    num_pxb_slots: int = 2,
    py_has_div_guard: bool = True,
    cpp_uses_eff_blocks: bool = True,
    cu_ar_vecs_cap: int = 40960,
    keep_all_gather_consensus: bool = True,
) -> Path:
    py_dir = root / "worker/xengine_worker/kernels_sm120"
    py_dir.mkdir(parents=True, exist_ok=True)
    (root / "worker/xengine_worker/models").mkdir(parents=True, exist_ok=True)
    (root / "worker/xengine_worker/models/deepseek_v41_sm120.py").write_text(
        "class _LaunchedStep:\n    pass\n", encoding="utf-8"
    )

    cpp_div = "eff_blocks % rows == 0" if cpp_uses_eff_blocks else "blocks % rows == 0"
    cpp_div_guard = "eff_blocks" if cpp_uses_eff_blocks else "blocks"
    cpp_code = f"""void launch_shm_v5_pxb_allreduce_add_rmsnorm(int64_t rows, int64_t hidden, int64_t blocks, int64_t my_hbm_ptr, int64_t one_shot_max_vecs, int64_t world_size) {{
    const int64_t vecs_per_row = hidden / 8;
    TORCH_CHECK(vecs_per_row <= 1536, "hidden limit");
    const int64_t eff_blocks =
        (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && rows * vecs_per_row <= 40960) ? 8 : blocks;
    if (rows < {cpp_div_guard}) {{
        TORCH_CHECK({cpp_div}, "divisibility");
    }}
    if (rows * vecs_per_row > one_shot_max_vecs) {{
        TORCH_CHECK(vecs_per_row % world_size == 0, "world_size mod");
    }}
}}
"""

    cu_code = f"""void launch_shm_v5_allreduce_cuda(int64_t num_vecs, int blocks, int my_hbm_ptr) {{
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= {cu_ar_vecs_cap});
    const int launch_blocks = small_pxb ? 8 : blocks;
}}

void launch_shm_v5_allreduce_add_rmsnorm_cuda(int64_t rows, int64_t vecs_per_row, int blocks, int my_hbm_ptr) {{
    const int64_t num_vecs = rows * vecs_per_row;
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= 40960);
    const int launch_blocks = small_pxb ? 8 : blocks;
}}
"""

    div_line = (
        "        if rows < eff_blocks and (eff_blocks % rows) != 0:\n            return False\n"
        if py_has_div_guard
        else ""
    )
    ag_line = (
        "        dist.all_gather(status_list, status_t, group=exchange_group)\n"
        if keep_all_gather_consensus
        else "        pass\n"
    )
    pxb_slot_const_line = f"NUM_PXB_RING_SLOTS = {num_pxb_slots}\n" if define_pxb_slot_const else ""
    slot_sym = "NUM_PXB_RING_SLOTS" if define_pxb_slot_const else "NUM_RING_SLOTS"
    inline_prefix = ""
    if inline_csrc:
        inline_prefix = (
            f'_CPP_SOURCE = r"""\n{cpp_code}\n"""\n\n'
            f'_CUDA_SOURCE = r"""\n{cu_code}\n"""\n\n'
        )
    else:
        cpp_dir = py_dir / "csrc"
        cpp_dir.mkdir(parents=True, exist_ok=True)
        (cpp_dir / "shm_allreduce.cpp").write_text(cpp_code, encoding="utf-8")
        (cpp_dir / "shm_allreduce_kernels.cu").write_text(cu_code, encoding="utf-8")

    (py_dir / "shm_allreduce.py").write_text(
        f"""{inline_prefix}NUM_RING_SLOTS = 4
{pxb_slot_const_line}SHM_V5_HEADER_BYTES = 131072
DEFAULT_ONE_SHOT_MAX_VECS = 4096
DEFAULT_PXB_MAX_ELEMENTS = 4096 * 5120


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class HostMappedShmAllReduce:
    def _init_pxb_ipc(self, exchange_group, pxb_max_elements: int = DEFAULT_PXB_MAX_ELEMENTS):
        aligned_elems = (pxb_max_elements // 8) * 8
        pxb_rank_stride = _align_up(aligned_elems * 2, 4096)
        pxb_slot_stride = 2 * pxb_rank_stride
        small_pxb_stride = 2 * _align_up(40960 * 16, 4096)
        pxb_total_bytes = _align_up(
            SHM_V5_HEADER_BYTES + {slot_sym} * (pxb_slot_stride + small_pxb_stride),
            4096,
        )
{ag_line}        self._pxb_enabled = True

    def can_fuse_add_rmsnorm(self, input):
        rows, hidden = int(input.shape[0]), int(input.shape[1])
        vecs_per_row = hidden // 8
        num_vecs = rows * vecs_per_row
        small_pxb = self._pxb_enabled and 32 <= self.blocks <= 56 and num_vecs <= 40960
        eff_blocks = 8 if small_pxb else self.blocks
        capped_threads = 512 if self.threads > 512 else self.threads
        eff_threads = 256 if small_pxb else capped_threads
        vecs_per_cta = (num_vecs + eff_blocks - 1) // eff_blocks
        launch_threads = 512 if (eff_threads == 256 and (vecs_per_cta > 256 or vecs_per_row > 256)) else eff_threads
        if vecs_per_row > 3 * launch_threads or vecs_per_row > 1536:
            return False
{div_line}        if num_vecs > self.one_shot_max_vecs and (vecs_per_row % self.world_size) != 0:
            return False
        return True

    def close(self):
        pass
""",
        encoding="utf-8",
    )
    return root


def test_explicit_state_models_are_explicitly_non_gating_model_only() -> None:
    ok_ring = model_check_double_buffer_ring()
    assert ok_ring.passed
    assert not ok_ring.enforced
    assert ok_ring.verdict == "MODEL_ONLY"
    assert ok_ring.explored_states > 10

    war_ring = model_check_double_buffer_ring(enforce_slot_wait=False)
    assert not war_ring.passed
    assert war_ring.pillar == "Isolation"
    assert "WAR hazard" in (war_ring.counterexample or "")

    ok_kv = model_check_kv_prefix_spec_lifecycle()
    assert ok_kv.passed
    assert not ok_kv.enforced
    assert ok_kv.verdict == "MODEL_ONLY"
    assert ok_kv.explored_states > 8

    leak_kv = model_check_kv_prefix_spec_lifecycle(trim_kv_leases_on_spec_rewind=False)
    assert not leak_kv.passed
    assert leak_kv.pillar == "Conservation"

    zero_sentinel = model_check_kv_prefix_spec_lifecycle(guard_zero_init_restore_slot=False)
    assert not zero_sentinel.passed
    assert zero_sentinel.pillar == "Isolation"


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_fail_stop_inline_and_split_3way_z3_plus_real_source_mutations(tmp_path: Path) -> None:
    split_tree = _write_synthetic_xengine_tree(tmp_path / "split_clean", inline_csrc=False)
    report = run_formal_verification(split_tree, tmp_path / "ev", require_z3=True)
    assert report.passed
    assert report.gate_verdict == "CLOSED"
    assert "3000-trial" in report.weakest_link
    assert (tmp_path / "ev/formal-verification.json").is_file()
    by_id = {c.clause_id: c for c in report.clauses}
    assert by_id["STATIC_PXB_RING_BYTES_BOUND"].enforced is True
    assert by_id["DIFF_PY_DESCRIPTOR_EQUIVALENCE"].enforced is True
    assert by_id["DIFF_PY_DESCRIPTOR_EQUIVALENCE"].verdict == "CLOSED_DIFF"
    assert by_id["DIFF_PY_DESCRIPTOR_EQUIVALENCE"].explored_states == 3000
    assert by_id["Z3_FUSED_AR_3WAY_SOUNDNESS"].enforced is True
    assert by_id["Z3_FUSED_AR_3WAY_SOUNDNESS"].verdict == "PROVED"
    assert by_id["SM_DOUBLE_BUFFER_RING_MODEL"].enforced is False
    assert by_id["SM_DOUBLE_BUFFER_RING_MODEL"].verdict == "MODEL_ONLY"
    assert by_id["SM_KV_PREFIX_SPEC_MODEL"].enforced is False
    assert by_id["SM_KV_PREFIX_SPEC_MODEL"].verdict == "MODEL_ONLY"

    # Real source-file mutation suite (both split and inline _CPP_SOURCE/_CUDA_SOURCE layouts)
    cal_split = calibrate_formal_mutations(split_tree)
    assert cal_split.passed
    assert cal_split.total_mutants == 12
    assert cal_split.killed_mutants == 12
    assert cal_split.kill_rate == 1.0

    inline_tree = _write_synthetic_xengine_tree(tmp_path / "inline_clean", inline_csrc=True)
    cal_inline = calibrate_formal_mutations(inline_tree)
    assert cal_inline.passed
    assert cal_inline.killed_mutants == 12

    # g0001-class: missing NUM_PXB_RING_SLOTS using 4-slot NUM_RING_SLOTS in inline layout -> REJECTED!
    g0001_like = _write_synthetic_xengine_tree(
        tmp_path / "g0001_inline_oom", inline_csrc=True, define_pxb_slot_const=False
    )
    with pytest.raises(FormalVerificationError, match="Formal verification REJECTED.*STATIC_PXB_RING_BYTES_BOUND"):
        run_formal_verification(g0001_like, require_z3=True)

    # g0004/g0009-class: inline _CPP_SOURCE uses raw `blocks % rows == 0` -> REJECTED!
    g0004_like = _write_synthetic_xengine_tree(
        tmp_path / "g0004_inline_div", inline_csrc=True, cpp_uses_eff_blocks=False
    )
    with pytest.raises(FormalVerificationError, match="Formal verification REJECTED.*Z3_FUSED_AR_3WAY_SOUNDNESS"):
        run_formal_verification(g0004_like, require_z3=True)

    # g0010-class: inline _CUDA_SOURCE has `10240` in AR vs `40960` in Fused -> REJECTED!
    g0010_like = _write_synthetic_xengine_tree(
        tmp_path / "g0010_inline_lockstep", inline_csrc=True, cu_ar_vecs_cap=10240
    )
    with pytest.raises(FormalVerificationError, match="Formal verification REJECTED.*Z3_FUSED_AR_3WAY_SOUNDNESS"):
        run_formal_verification(g0010_like, require_z3=True)

    # Fail-stop INCONCLUSIVE check: missing C++ launcher file MUST fail closed as INCONCLUSIVE!
    broken_missing_cpp = _write_synthetic_xengine_tree(tmp_path / "missing_cpp", inline_csrc=False)
    (broken_missing_cpp / "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce.cpp").unlink()
    with pytest.raises(FormalVerificationError, match="Formal verification INCONCLUSIVE.*INCONCLUSIVE_PARSE_ERROR"):
        run_formal_verification(broken_missing_cpp, require_z3=True)


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_historical_xengine_candidates_ground_truth_if_present() -> None:
    candidates_dir = Path.cwd() / "targets/xengine/candidates"
    upstream_dir = Path.cwd() / "targets/xengine/upstream"
    if not candidates_dir.is_dir() or not upstream_dir.is_dir():
        pytest.skip("Historical xengine candidate trees not present in workspace")

    rows = calibrate_historical_candidates(candidates_dir, upstream_dir)
    assert len(rows) >= 10
    mismatches = [r for r in rows if not r.matched_expectation]
    assert not mismatches, f"Historical calibration mismatches: {mismatches}"

    by_id = {r.candidate_id: r for r in rows}
    for must_fail_oom in ("g0001-03408986", "g0002-a989db09"):
        if must_fail_oom in by_id:
            assert not by_id[must_fail_oom].actual_pass
            assert "STATIC_PXB_RING_BYTES_BOUND" in by_id[must_fail_oom].violated_clauses

    for must_fail_z3 in ("g0004-eac6c3f7", "g0009-9da0950d", "g0010-47b2aec5"):
        if must_fail_z3 in by_id:
            assert not by_id[must_fail_z3].actual_pass
            assert "Z3_FUSED_AR_3WAY_SOUNDNESS" in by_id[must_fail_z3].violated_clauses

    for must_pass in (
        "upstream",
        "g0003-b96b840f",
        "g0008-67b2dd20",
        "g0011-bcaef1a3",
        "g0012-243da173",
        "g0015-7a608d48",
        "g0018-dc4581de",
    ):
        if must_pass in by_id:
            assert by_id[must_pass].actual_pass


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_xengine_loop_blocks_candidate_failing_formal_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)

    class _BuggyWorkspace:
        def __init__(self, task: XEngineRSITask) -> None:
            self.task = task

        def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
            cand = self.task.candidates_dir / candidate_id
            return _write_synthetic_xengine_tree(cand, keep_all_gather_consensus=False)

        def capture_patch(self, candidate_dir: Path) -> bytes:
            return b"diff --git a/shm_allreduce.py b/shm_allreduce.py\n"

        def freeze_source(self, source_dir: Path, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"frozen")
            return destination

    class _NoopProposer:
        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            return (
                'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Drop PXB barrier", '
                '"niche_key": "(plane=l1_kernel,focus=pxb)", "patch_summary": "drop"}'
            )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        propose_only=True,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    statuses = XEngineRSILoop(
        task,
        workspace=_BuggyWorkspace(task),
        archive=archive,
        proposer=_NoopProposer(),
        remote=object(),
    ).run()
    assert statuses == [CandidateStatus.LOCAL_REJECTED]
    cand = archive.list_candidates()[0]
    assert "STATIC_PXB_RING_BYTES_BOUND" in str(cand["failure_reason"])


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_cli_xengine_formal_verify_width_independent(tmp_path: Path) -> None:
    upstream = Path.cwd() / "targets/xengine/upstream"
    target = upstream if upstream.is_dir() else _write_synthetic_xengine_tree(tmp_path / "ref")
    runner = CliRunner()
    for cols in ("80", "160"):
        res = runner.invoke(
            app,
            ["xengine-formal-verify", "--target", str(target), "--calibrate"],
            env={"COLUMNS": cols},
        )
        assert res.exit_code == 0, res.stdout
        assert "z3=ON" in res.stdout
        assert "CLOSED" in res.stdout
        assert "kill_rate=100%" in res.stdout


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_missing_mutation_pattern_errors_and_campaigns_pin_kv_ledger(tmp_path: Path) -> None:
    from evolith.xengine.campaigns import apply_campaign_to_task, resolve_campaign

    # 1. If a source mutation target string is absent (e.g. `NUM_PXB_RING_SLOTS = 2` written as `1 + 1`),
    # calibrate_formal_mutations MUST raise FormalVerificationError rather than counting it as killed!
    alt_tree = _write_synthetic_xengine_tree(tmp_path / "alt_const")
    shm_py = alt_tree / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    shm_py.write_text(
        shm_py.read_text(encoding="utf-8").replace(
            "NUM_PXB_RING_SLOTS = 2", "NUM_PXB_RING_SLOTS = 1 + 1"
        ),
        encoding="utf-8",
    )
    assert run_formal_verification(alt_tree, require_z3=True).gate_verdict == "CLOSED"
    with pytest.raises(FormalVerificationError, match="Calibration source pattern"):
        calibrate_formal_mutations(alt_tree)

    # 2. Campaigns T2-1, T2-3, T2-4 and VS-1 xe_ledger_locked SHA-256 pin XeLedger choke-points
    base_task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "source")
    for alias in ("t2-1", "t2-3", "t2-4"):
        applied = apply_campaign_to_task(base_task, resolve_campaign(alias))
        assert "crates/xe-kv/src/lib.rs" in applied.pinned_spec_files
        assert "crates/xe-kv/src/ledger.rs" in applied.pinned_spec_files
    vs1_applied = apply_campaign_to_task(base_task, resolve_campaign("xe_ledger_locked"))
    assert "crates/xe-kv/src/lib.rs" in vs1_applied.pinned_spec_files
    assert "crates/xe-kv/src/ledger.rs" in vs1_applied.pinned_spec_files
    assert "crates/xe-kv/src/prefix_cache.rs" in vs1_applied.pinned_spec_files

    # 3. expect_shm_allreduce=True fails closed as INCONCLUSIVE_MISSING_FILE if shm_allreduce.py is absent
    empty_worker = tmp_path / "empty_worker"
    (empty_worker / "worker/xengine_worker").mkdir(parents=True)
    with pytest.raises(FormalVerificationError, match="INCONCLUSIVE_MISSING_FILE"):
        run_formal_verification(empty_worker, expect_shm_allreduce=True)

    # Without expect_shm_allreduce, gate_verdict is NOT_APPLICABLE (never contradictory INCONCLUSIVE+passed=True)
    na_report = run_formal_verification(empty_worker, expect_shm_allreduce=False)
    assert na_report.passed is True
    assert na_report.gate_verdict == "NOT_APPLICABLE"


def test_formal_cache_key_distinguishes_expect_shm_allreduce(tmp_path: Path) -> None:
    # P3 fix: a tree lacking shm_allreduce.py yields NOT_APPLICABLE (expect=False) vs
    # INCONCLUSIVE_MISSING_FILE (expect=True). The cache key MUST include
    # expect_shm_allreduce so the second call cannot silently hit the first's verdict
    # and bypass the missing-file fail-stop.
    import evolith.xengine.formal_verifier as fv

    fv._FORMAL_VERIFICATION_CACHE.clear()
    empty_worker = tmp_path / "empty_worker_cache"
    (empty_worker / "worker/xengine_worker").mkdir(parents=True)

    # First call (expect=False) is cacheable and returns NOT_APPLICABLE.
    na_report = fv.run_formal_verification(empty_worker, expect_shm_allreduce=False)
    assert na_report.gate_verdict == "NOT_APPLICABLE"

    # Second call (expect=True) on the SAME tree must NOT hit the NOT_APPLICABLE cache;
    # it must fail closed as INCONCLUSIVE_MISSING_FILE (the correct fail-stop verdict).
    with pytest.raises(FormalVerificationError, match="INCONCLUSIVE_MISSING_FILE"):
        fv.run_formal_verification(empty_worker, expect_shm_allreduce=True)
    fv._FORMAL_VERIFICATION_CACHE.clear()


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_subprocess_timeout_dunder_ban_and_modeling_mismatch_semantics(tmp_path: Path) -> None:
    import time

    # 1. Infinite loop in candidate can_fuse_add_rmsnorm is killed by subprocess timeout -> INCONCLUSIVE_TIMEOUT
    hang_tree = _write_synthetic_xengine_tree(tmp_path / "hang_loop")
    hang_py = hang_tree / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    hang_py.write_text(
        hang_py.read_text(encoding="utf-8").replace(
            "    def can_fuse_add_rmsnorm(self, input):\n",
            "    def can_fuse_add_rmsnorm(self, input):\n        while True:\n            pass\n",
            1,
        ),
        encoding="utf-8",
    )
    t0 = time.monotonic()
    with pytest.raises(
        FormalVerificationError,
        match="Formal verification INCONCLUSIVE.*INCONCLUSIVE_TIMEOUT",
    ):
        run_formal_verification(hang_tree, require_z3=True, diff_timeout_sec=0.4)
    assert (time.monotonic() - t0) < 4.0

    # 2. Dunder attribute sandbox-escape attempt is rejected as INCONCLUSIVE_PARSE_ERROR
    dunder_tree = _write_synthetic_xengine_tree(tmp_path / "dunder_escape")
    dunder_py = dunder_tree / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    dunder_py.write_text(
        dunder_py.read_text(encoding="utf-8").replace(
            "    def can_fuse_add_rmsnorm(self, input):\n",
            "    def can_fuse_add_rmsnorm(self, input):\n        _ = ().__class__\n",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        FormalVerificationError,
        match="Formal verification INCONCLUSIVE.*dunder attribute",
    ):
        run_formal_verification(dunder_tree, require_z3=True)

    # 3. Unmodeled stricter guard (`3 * launch_threads` -> `2 * launch_threads`) is classified as
    # INCONCLUSIVE (INCONCLUSIVE_MODEL_MISMATCH), NOT REJECTED / VIOLATION!
    unmodeled_tree = _write_synthetic_xengine_tree(tmp_path / "unmodeled_2x")
    unmodeled_py = unmodeled_tree / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    unmodeled_py.write_text(
        unmodeled_py.read_text(encoding="utf-8").replace(
            "vecs_per_row > 3 * launch_threads",
            "vecs_per_row > 2 * launch_threads",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(FormalVerificationError) as exc_info:
        run_formal_verification(unmodeled_tree, require_z3=True)
    msg = str(exc_info.value)
    assert msg.startswith("Formal verification INCONCLUSIVE:")
    assert "INCONCLUSIVE_MODEL_MISMATCH" in msg
    assert "not a proven candidate bug" in msg


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_formal_verification_cache_hit_skips_recompute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # P3 (issue #29): process-level cache keyed by (contract_sha, target_tree_sha,
    # require_z3, z3_version). A second call on the same tree must NOT re-invoke Z3 /
    # subprocess differentials. Fail-stop semantics preserved: cache disabled -> recompute.
    import evolith.xengine.formal_verifier as fv

    tree = _write_synthetic_xengine_tree(tmp_path / "cached_tree")
    ev_dir = tmp_path / "evidence"

    # First call populates the cache.
    rep1 = fv.run_formal_verification(tree, evidence_dir=ev_dir, require_z3=True)
    assert (ev_dir / "formal-verification.json").is_file()

    # Count subsequent Z3 SMT proof invocations (`z3 -smt2 -in`); a cache hit
    # must skip re-running the cross-language proof. (`z3 --version` probe is exempt.)
    z3_calls = {"n": 0}
    real_run = fv.subprocess.run

    def _counting_run(*args: object, **kwargs: object) -> object:
        cmd = args[0] if args else kwargs.get("args")
        if (
            isinstance(cmd, (list, tuple))
            and len(cmd) >= 3
            and cmd[0] == fv.find_z3_binary()
            and cmd[1] == "-smt2"
        ):
            z3_calls["n"] += 1
        return real_run(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fv.subprocess, "run", _counting_run)
    rep2 = fv.run_formal_verification(tree, evidence_dir=ev_dir, require_z3=True)

    # Cache hit: identical report, zero new Z3 invocations, evidence replayed.
    assert rep2.contract_sha256 == rep1.contract_sha256
    assert rep2.target_tree_sha256 == rep1.target_tree_sha256
    assert z3_calls["n"] == 0
    assert (ev_dir / "formal-verification.json").is_file()


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_formal_cache_disabled_recomputes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evolith.xengine.formal_verifier as fv

    tree = _write_synthetic_xengine_tree(tmp_path / "nocache_tree")
    fv._FORMAL_VERIFICATION_CACHE.clear()
    monkeypatch.setenv("EVOLITH_FORMAL_CACHE", "0")

    rep1 = fv.run_formal_verification(tree, require_z3=True)
    rep2 = fv.run_formal_verification(tree, require_z3=True)
    # Disabled -> both runs actually execute; report content is still identical.
    assert rep1.target_tree_sha256 == rep2.target_tree_sha256
    fv._FORMAL_VERIFICATION_CACHE.clear()


def _write_small_lim_tree(
    root: Path,
    *,
    ar_bfp1: int,
    fused_bfp1: int,
    ar_cap: int | None = None,
    fused_cap: int | None = None,
) -> Path:
    """Synthetic split csrc tree whose two CUDA launchers gate small_pxb on small_lim.

    ``ar_cap``/``fused_cap`` (when given) override the small_lim gate with a
    *literal* cap (no pxb_bfp branch) to exercise the mixed-cap parity path.
    """
    py_dir = root / "worker/xengine_worker/kernels_sm120"
    csrc = py_dir / "csrc"
    csrc.mkdir(parents=True, exist_ok=True)
    (root / "worker/xengine_worker/models").mkdir(parents=True, exist_ok=True)
    (root / "worker/xengine_worker/models/deepseek_v41_sm120.py").write_text(
        "class _LaunchedStep:\n    pass\n", encoding="utf-8"
    )
    (py_dir / "shm_allreduce.py").write_text(
        "class HostMappedShmAllReduce:\n    pass\n", encoding="utf-8"
    )
    (csrc / "shm_allreduce.cpp").write_text(
        "void launch_shm_v5_allreduce_cuda() {}\n", encoding="utf-8"
    )
    ar_gate = f"num_vecs <= {ar_cap}" if ar_cap is not None else "num_vecs <= small_lim"
    fused_gate = (
        f"num_vecs <= {fused_cap}" if fused_cap is not None else "num_vecs <= small_lim"
    )
    (csrc / "shm_allreduce_kernels.cu").write_text(
        f"""void launch_shm_v5_allreduce_cuda(int64_t num_vecs, int blocks, int my_hbm_ptr, int pxb_bfp) {{
    const int64_t small_lim = (pxb_bfp == 1) ? {ar_bfp1} : 40960;
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && {ar_gate});
    const int launch_blocks = small_pxb ? 8 : blocks;
}}

void launch_shm_v5_allreduce_add_rmsnorm_cuda(int64_t num_vecs, int blocks, int my_hbm_ptr, int pxb_bfp) {{
    const int64_t small_lim = (pxb_bfp == 1) ? {fused_bfp1} : 40960;
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && {fused_gate});
    const int launch_blocks = small_pxb ? 8 : blocks;
}}
""",
        encoding="utf-8",
    )
    return root


@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_cu_small_lim_branch_parity_proved_and_violation(tmp_path: Path) -> None:
    # Phase 1a (issue #29): the two CUDA launchers must agree on BOTH pxb_bfp
    # caps. This is a pure static check (no Z3) and must run even when
    # require_z3=False (e.g. --allow-missing-z3) without false INCONCLUSIVE.
    from evolith.xengine.formal_verifier import verify_cu_small_lim_branch_parity

    rel_cu = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu"

    def _cu_src(sub: str, **kw: int) -> str:
        tree = _write_small_lim_tree(tmp_path / sub, **kw)
        return (tree / rel_cu).read_text(encoding="utf-8")

    def _srcs(cu: str) -> dict[str, Any]:
        return {"rel_cu": rel_cu, "cu_src": cu, "cu_line_offset": 0}

    # 1. Matching small_lim branches -> PASS.
    ok = verify_cu_small_lim_branch_parity(
        _srcs(_cu_src("match", ar_bfp1=20480, fused_bfp1=20480)), clause_cls=ClauseResult
    )
    assert ok.passed and ok.verdict == "PASS"
    # Anchors use precise rel_cu:line (per-launcher), not a single file header.
    assert all(a.startswith(rel_cu + ":") for a in ok.anchored_sites)
    assert len(ok.anchored_sites) == 2

    # 2. Divergent bfp1 branch -> VIOLATION with a branch-divergence witness.
    bad = verify_cu_small_lim_branch_parity(
        _srcs(_cu_src("div", ar_bfp1=20480, fused_bfp1=10240)), clause_cls=ClauseResult
    )
    assert not bad.passed and bad.verdict == "VIOLATION"
    assert "branch divergence" in (bad.counterexample or "")

    # 3. Mixed: fused uses small_lim(20480), AR uses literal 40960. Branch
    # parity requires BOTH to gate on small_lim; a literal-cap launcher needs
    # reachability analysis (out of scope) -> NOT_APPLICABLE (no false PASS/VIOLATION).
    mixed = verify_cu_small_lim_branch_parity(
        _srcs(_cu_src("mixed", ar_bfp1=20480, fused_bfp1=20480, ar_cap=40960)),
        clause_cls=ClauseResult,
    )
    assert mixed.verdict == "NOT_APPLICABLE"

    # 4. Both launchers use literal caps (no small_pxb pxb_bfp branch) -> NOT_APPLICABLE.
    na = verify_cu_small_lim_branch_parity(
        _srcs(
            _cu_src("dual_lit", ar_bfp1=20480, fused_bfp1=20480, ar_cap=40960, fused_cap=40960)
        ),
        clause_cls=ClauseResult,
    )
    assert na.verdict == "NOT_APPLICABLE"


def test_cu_small_lim_parity_runs_under_allow_missing_z3(tmp_path: Path) -> None:
    # Gemini review #36 bug #1: CU_SMALL_LIM_BRANCH_PARITY is a pure static check
    # and must run unconditionally (like STATIC_PXB_RING_BYTES_BOUND), even when
    # require_z3=False (e.g. --allow-missing-z3), returning PASS rather than a
    # false INCONCLUSIVE_NO_Z3 that would fail the whole report.
    from evolith.xengine.formal_verifier import verify_cu_small_lim_branch_parity

    tree = _write_small_lim_tree(tmp_path / "allow_missing", ar_bfp1=20480, fused_bfp1=20480)
    rel_cu = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu"
    cu_src = (tree / rel_cu).read_text(encoding="utf-8")
    sources = {"rel_cu": rel_cu, "cu_src": cu_src, "cu_line_offset": 0}

    # No require_z3 parameter exists (it was removed); the clause is unconditional.
    parity = verify_cu_small_lim_branch_parity(sources, clause_cls=ClauseResult)
    assert parity.verdict == "PASS"
    assert parity.passed is True
    assert "INCONCLUSIVE" not in parity.verdict


def test_cuda_guard_differential_positive_negative_shrink_and_whitelist(tmp_path: Path) -> None:
    # Phase 1b (issue #29): verify DIFF_CUDA_GUARD_EQUIVALENCE actually compiles
    # and compares every row (not vacuous), catches real compiler-vs-descriptor
    # mismatches, monotonically shrinks failing counterexamples, and fails closed
    # on unknown identifiers rather than silently stubbing them to 0.
    from evolith.xengine.cuda_diff import (
        find_host_compiler,
        shrink_failing_input,
        verify_cuda_guard_differential,
    )

    # 1. Pure unit test for monotonic coordinate-descent shrinker.
    seen_trials: list[tuple[int, ...]] = []

    def _div_bug(sample: tuple[int, ...]) -> bool:
        seen_trials.append(sample)
        rows, blocks = sample
        return blocks >= 8 and rows >= 2 and (blocks % rows) != 0

    shrunk = shrink_failing_input((1739, 56), _div_bug, min_vals=(1, 1))
    assert shrunk == (3, 8)
    # Never probes values >= current value at the start.
    assert all(r <= 1739 and b <= 56 for r, b in seen_trials)

    if find_host_compiler() is None:
        pytest.skip("Host C++ compiler not available")

    rel_cu = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu"

    def _run_cu(cu_code: str, *, trials: int = 300) -> ClauseResult:
        sources = {"rel_cu": rel_cu, "cu_src": cu_code, "cu_line_offset": 0}
        return verify_cuda_guard_differential(
            sources,
            clause_cls=ClauseResult,
            clause_id="DIFF_CUDA_GUARD_EQUIVALENCE",
            trials=trials,
            timeout_sec=5.0,
        )

    # 2. Positive: upstream-style asymmetric AR (small_lim + ar_cta_done_ptr + blocks flag_base)
    #    and fused (literal cap + const flag_base) -> CLOSED_DIFF across real 300 rows.
    ok_cu = """
void launch_shm_v5_allreduce_cuda(int64_t num_vecs, int blocks, uintptr_t my_hbm_ptr, int pxb_bfp, uintptr_t ar_cta_done_ptr) {
    const int64_t small_lim = (pxb_bfp == 1) ? 20480 : 40960;
    const bool small_pxb = (ar_cta_done_ptr == 0 && my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= small_lim);
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? blocks : 0;
}

void launch_shm_v5_allreduce_add_rmsnorm_cuda(int64_t num_vecs, int blocks, uintptr_t my_hbm_ptr) {
    const bool small_pxb = (my_hbm_ptr != 0 && blocks == 32 && num_vecs <= 40960);
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? 32 : 0;
}
"""
    r_ok = _run_cu(ok_cu, trials=300)
    assert r_ok.verdict == "CLOSED_DIFF"
    assert r_ok.passed
    assert r_ok.explored_states == 300
    assert "300" in (r_ok.detail or "")

    # 3. Negative + Shrink: extra unmodeled C++ condition `&& (num_vecs % 2 == 0)`
    #    diverges from the regex-extracted descriptor on odd num_vecs inside the
    #    small_pxb window. Must fail as INCONCLUSIVE_MODEL_MISMATCH and shrink to
    #    the exact minimal witness (num_vecs=1, blocks=32, my_hbm=1, pxb_bfp=0, ar_cta_done=0).
    div_cu = """
void launch_shm_v5_allreduce_cuda(int64_t num_vecs, int blocks, uintptr_t my_hbm_ptr, int pxb_bfp) {
    const int64_t small_lim = (pxb_bfp == 1) ? 20480 : 40960;
    const bool small_pxb = (my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= small_lim && (num_vecs % 2 == 0));
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? blocks : 0;
}
"""
    r_div = _run_cu(div_cu, trials=300)
    assert r_div.verdict == "INCONCLUSIVE_MODEL_MISMATCH"
    assert not r_div.passed
    assert "shrunk minimal: (num_vecs=1, blocks=32, my_hbm=1, pxb_bfp=0, ar_cta_done=0)" in (
        r_div.counterexample or ""
    )

    # 4. Fail-closed whitelist: unknown identifier must NEVER be silently stubbed to 0.
    unknown_cu = """
void launch_shm_v5_allreduce_cuda(int64_t num_vecs, int blocks, uintptr_t my_hbm_ptr, int pxb_bfp, int mystery_flag) {
    const int64_t small_lim = (pxb_bfp == 1) ? 20480 : 40960;
    const bool small_pxb = (mystery_flag == 0 && my_hbm_ptr != 0 && blocks >= 32 && blocks <= 56 && num_vecs <= small_lim);
    const int launch_blocks = small_pxb ? 8 : blocks;
    const int flag_base = small_pxb ? blocks : 0;
}
"""
    r_unk = _run_cu(unknown_cu, trials=50)
    assert r_unk.verdict == "INCONCLUSIVE_PARSE_ERROR"
    assert not r_unk.passed
    assert "unmodeled identifier" in (r_unk.counterexample or "")
    assert "mystery_flag" in (r_unk.counterexample or "")


def test_xe_ledger_trace_validation_invariants_and_fail_closed_gate(tmp_path: Path) -> None:
    """Phase 3 (issue #38 / VS-1): candidate-anchored XeLedger trace replay catches every bug mutant."""
    import json

    import evolith.xengine.formal_verifier as fv
    from evolith.core.formal_replay import XE_LEDGER_TRACE_PREFIX, validate_xe_ledger_traces
    from evolith.xengine.formal_verifier import verify_xe_ledger_trace_conformance

    def _ev(
        trace_id: str,
        seq: int,
        action: str,
        *,
        page_id: int | None = None,
        req_id: int | None = None,
        slot: int | None = None,
        generation: int | None = None,
        apc_enabled: bool = True,
        raw_restore_slot: int = -1,
        inflight_slots: int = 0,
        num_slots: int = 2,
        free: int = 4,
        private: int = 0,
        shared: int = 0,
        draining: int = 0,
        quarantined: int = 0,
        capacity: int = 4,
    ) -> str:
        return XE_LEDGER_TRACE_PREFIX + json.dumps(
            {
                "trace_id": trace_id,
                "seq": seq,
                "action": action,
                "page_id": page_id,
                "req_id": req_id,
                "slot": slot,
                "generation": generation,
                "apc_enabled": apc_enabled,
                "raw_restore_slot": raw_restore_slot,
                "inflight_slots": inflight_slots,
                "num_slots": num_slots,
                "free": free,
                "private": private,
                "shared": shared,
                "draining": draining,
                "quarantined": quarantined,
                "capacity": capacity,
            }
        )

    # 1. Valid trace covering cancel_inflight -> draining -> finish_slot -> drained_to_free,
    #    quarantine_page, and restore_slot_guard passes cleanly.
    valid_lines = [
        _ev("t1", 0, "restore_slot_guard", apc_enabled=True, raw_restore_slot=0, free=4),
        _ev("t1", 1, "acquire_slot", slot=0, generation=1, inflight_slots=1, free=4),
        _ev("t1", 2, "allocate_private", page_id=0, req_id=1, inflight_slots=1, free=3, private=1),
        _ev("t1", 3, "bind_fence", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, private=1),
        _ev("t1", 4, "cancel_inflight", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, draining=1),
        _ev("t1", 5, "gpu_done", slot=0, generation=1, inflight_slots=1, free=3, draining=1),
        _ev("t1", 6, "finish_slot", slot=0, generation=1, inflight_slots=0, free=4, draining=0),
        _ev("t1", 7, "drained_to_free", page_id=0, slot=0, generation=1, inflight_slots=0, free=4, draining=0),
        _ev("t1", 8, "allocate_private", page_id=1, req_id=2, free=3, private=1),
        _ev("t1", 9, "quarantine_page", page_id=1, free=3, quarantined=1),
    ]
    res_ok = validate_xe_ledger_traces(valid_lines)
    assert res_ok.passed is True
    assert res_ok.verdict == "CLOSED_TRACE"
    assert res_ok.events_checked == 10

    # 2. Mutant A (VS-1 Drop for BlockLease bug): cancel_inflight returns page to Free instead of Draining.
    mutant_premature_free = list(valid_lines)
    mutant_premature_free[4] = _ev(
        "t1", 4, "cancel_inflight", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=4, draining=0
    )
    res_m1 = validate_xe_ledger_traces(mutant_premature_free)
    assert not res_m1.passed and res_m1.verdict == "VIOLATION"
    assert res_m1.violated_invariant == "INV_NO_PREMATURE_FREE_WHILE_INFLIGHT"

    # 3. Mutant B: another request allocates a Draining page before finish_slot retires fence.
    mutant_reuse = [
        _ev("t2", 0, "acquire_slot", slot=0, generation=1, inflight_slots=1, free=4),
        _ev("t2", 1, "allocate_private", page_id=0, req_id=1, inflight_slots=1, free=3, private=1),
        _ev("t2", 2, "bind_fence", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, private=1),
        _ev("t2", 3, "cancel_inflight", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, draining=1),
        _ev("t2", 4, "allocate_private", page_id=0, req_id=2, inflight_slots=1, free=2, private=1, draining=1),
    ]
    res_m2 = validate_xe_ledger_traces(mutant_reuse, require_witness_coverage=False)
    assert not res_m2.passed and res_m2.verdict == "VIOLATION"
    assert res_m2.violated_invariant == "INV_NO_CROSS_REQUEST_REUSE_BEFORE_FENCE"

    # 4. Mutant C: zero-init restore sentinel collision (apc_enabled=False, raw_restore_slot=0).
    mutant_sentinel = [
        _ev("t3", 0, "restore_slot_guard", apc_enabled=False, raw_restore_slot=0, free=4),
    ]
    res_m3 = validate_xe_ledger_traces(mutant_sentinel, require_witness_coverage=False)
    assert not res_m3.passed and res_m3.verdict == "VIOLATION"
    assert res_m3.violated_invariant == "INV_ZERO_RESTORE_SENTINEL_ISOLATION"

    # 5. Mutant D: quarantined page silently resurrected into allocate_private.
    mutant_quar = [
        _ev("t4", 0, "allocate_private", page_id=1, req_id=1, free=3, private=1),
        _ev("t4", 1, "quarantine_page", page_id=1, free=3, quarantined=1),
        _ev("t4", 2, "allocate_private", page_id=1, req_id=2, free=2, private=1, quarantined=1),
    ]
    res_m4 = validate_xe_ledger_traces(mutant_quar, require_witness_coverage=False)
    assert not res_m4.passed and res_m4.verdict == "VIOLATION"
    assert res_m4.violated_invariant == "INV_QUARANTINE_FINALITY"

    # 6. Anti-vacuity: empty or witness-stripped trace fails closed.
    res_empty = validate_xe_ledger_traces(["no trace lines here"])
    assert not res_empty.passed and res_empty.verdict == "INCONCLUSIVE_VACUOUS_TRACE"

    # 7. Gate fail-closed when enforce_protocol_models=True on missing ledger.rs,
    #    and cache key distinguishes enforce_protocol_models=False vs True.
    fv._FORMAL_VERIFICATION_CACHE.clear()
    empty_tree = tmp_path / "no_ledger_tree"
    (empty_tree / "worker/xengine_worker").mkdir(parents=True)
    na = verify_xe_ledger_trace_conformance(
        empty_tree, clause_cls=ClauseResult, enforce_protocol_models=False
    )
    assert na.verdict == "NOT_APPLICABLE" and na.passed
    missing = verify_xe_ledger_trace_conformance(
        empty_tree, clause_cls=ClauseResult, enforce_protocol_models=True
    )
    assert missing.verdict == "INCONCLUSIVE_MISSING_FILE" and not missing.passed

    rep_off = fv.run_formal_verification(empty_tree, enforce_protocol_models=False)
    assert rep_off.gate_verdict == "NOT_APPLICABLE"
    with pytest.raises(FormalVerificationError, match="INCONCLUSIVE_MISSING_FILE"):
        fv.run_formal_verification(empty_tree, enforce_protocol_models=True)
    fv._FORMAL_VERIFICATION_CACHE.clear()


def test_vs2_scheduler_anchored_xe_ledger_trace_conformance_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json
    import subprocess as _subprocess

    import evolith.xengine.formal_verifier as fv
    from evolith.xengine.formal_verifier import ClauseResult, verify_xe_ledger_trace_conformance

    def _ev(
        trace_id: str,
        seq: int,
        action: str,
        *,
        page_id: int | None = None,
        req_id: int | None = None,
        slot: int | None = None,
        generation: int | None = None,
        apc_enabled: bool = True,
        raw_restore_slot: int = -1,
        inflight_slots: int = 0,
        num_slots: int = 2,
        free: int = 4,
        private: int = 0,
        shared: int = 0,
        draining: int = 0,
        quarantined: int = 0,
        capacity: int = 4,
    ) -> str:
        return "XE_LEDGER_TRACE_JSON:" + _json.dumps(
            {
                "trace_id": trace_id,
                "seq": seq,
                "action": action,
                "page_id": page_id,
                "req_id": req_id,
                "slot": slot,
                "generation": generation,
                "apc_enabled": apc_enabled,
                "raw_restore_slot": raw_restore_slot,
                "inflight_slots": inflight_slots,
                "num_slots": num_slots,
                "free": free,
                "private": private,
                "shared": shared,
                "draining": draining,
                "quarantined": quarantined,
                "capacity": capacity,
            }
        )

    def _valid_trace(tid: str) -> str:
        return "\n".join(
            [
                _ev(tid, 0, "restore_slot_guard", apc_enabled=False, raw_restore_slot=-1, free=4),
                _ev(tid, 1, "acquire_slot", slot=0, generation=1, inflight_slots=1, free=4),
                _ev(tid, 2, "allocate_private", page_id=0, req_id=1, inflight_slots=1, free=3, private=1),
                _ev(tid, 3, "bind_fence", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, private=1),
                _ev(tid, 4, "cancel_inflight", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, draining=1),
                _ev(tid, 5, "gpu_done", slot=0, generation=1, inflight_slots=1, free=3, draining=1),
                _ev(tid, 6, "finish_slot", slot=0, generation=1, inflight_slots=0, free=4, draining=0),
                _ev(tid, 7, "drained_to_free", page_id=0, slot=0, generation=1, inflight_slots=0, free=4, draining=0),
                _ev(tid, 8, "allocate_private", page_id=1, req_id=2, free=3, private=1),
                _ev(tid, 9, "quarantine_page", page_id=1, free=3, quarantined=1),
            ]
        )

    tree = tmp_path / "cand"
    (tree / "crates/xe-kv/src").mkdir(parents=True)
    (tree / "crates/xe-scheduler/src/serving").mkdir(parents=True)
    (tree / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    (tree / "crates/xe-kv/src/ledger.rs").write_text("// ledger\n", encoding="utf-8")
    (tree / "crates/xe-scheduler/src/serving.rs").write_text("// serving v1\n", encoding="utf-8")
    (tree / "crates/xe-scheduler/src/serving/tests.rs").write_text(
        "fn xe_scheduler_emit_ledger_verification_traces() {}\n", encoding="utf-8"
    )

    seen_crates: list[str] = []

    def fake_run_ok(cmd, **kwargs):
        crate = cmd[cmd.index("-p") + 1]
        seen_crates.append(crate)
        return _subprocess.CompletedProcess(
            cmd, 0, stdout=_valid_trace(f"trace_{crate}"), stderr=""
        )

    monkeypatch.setattr(fv.shutil, "which", lambda name: "/usr/bin/cargo" if name == "cargo" else None)
    monkeypatch.setattr(fv.subprocess, "run", fake_run_ok)

    res = verify_xe_ledger_trace_conformance(
        tree, clause_cls=ClauseResult, enforce_protocol_models=True
    )
    assert res.passed and res.verdict == "CLOSED_TRACE"
    assert seen_crates == ["xe-kv", "xe-scheduler"]
    assert "crates/xe-scheduler/src/serving.rs:1" in res.anchored_sites
    assert res.explored_states == 20
    assert "xe-kv+xe-scheduler" in res.detail

    # Cache key MUST change when crates/xe-scheduler/src/serving.rs changes.
    h_kwargs = dict(
        max_single_pxb_bytes=fv.MAX_SAFE_PXB_HBM_BYTES,
        max_pp1_pxb_bytes=fv.MAX_SAFE_PP1_TOTAL_PXB_BYTES,
        max_pp2_pxb_bytes=fv.MAX_SAFE_PP2_TOTAL_PXB_BYTES,
        shm_rel_dir="worker/xengine_worker/kernels_sm120",
    )
    _, sha1 = fv._compute_formal_hashes(tree, **h_kwargs)
    (tree / "crates/xe-scheduler/src/serving.rs").write_text("// serving v2\n", encoding="utf-8")
    _, sha2 = fv._compute_formal_hashes(tree, **h_kwargs)
    assert sha1 != sha2

    # If xe-scheduler emits a violating trace (premature free while in-flight), gate rejects.
    def fake_run_sched_violation(cmd, **kwargs):
        crate = cmd[cmd.index("-p") + 1]
        if crate == "xe-kv":
            return _subprocess.CompletedProcess(cmd, 0, stdout=_valid_trace("kv_ok"), stderr="")
        bad_sched = "\n".join(
            [
                _ev("s_bad", 0, "acquire_slot", slot=0, generation=1, inflight_slots=1, free=4),
                _ev("s_bad", 1, "allocate_private", page_id=0, req_id=1, inflight_slots=1, free=3, private=1),
                _ev("s_bad", 2, "bind_fence", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=3, private=1),
                _ev("s_bad", 3, "cancel_inflight", page_id=0, req_id=1, slot=0, generation=1, inflight_slots=1, free=4, draining=0),
            ]
        )
        return _subprocess.CompletedProcess(cmd, 0, stdout=bad_sched, stderr="")

    monkeypatch.setattr(fv.subprocess, "run", fake_run_sched_violation)
    res_bad = verify_xe_ledger_trace_conformance(
        tree, clause_cls=ClauseResult, enforce_protocol_models=True
    )
    assert not res_bad.passed and res_bad.verdict == "VIOLATION"
    assert "[xe-scheduler]" in str(res_bad.counterexample)
    assert "INV_NO_PREMATURE_FREE_WHILE_INFLIGHT" in str(res_bad.counterexample)


def test_rust_ledger_writer_census_accepts_valid_and_kills_protocol_mutants(
    tmp_path: Path,
) -> None:
    from evolith.xengine.formal_verifier import ClauseResult, verify_rust_ledger_writer_census

    valid_ledger = (
        "fn cancel_private_page(&mut self, pid: i32, req: u64) {\n"
        "    self.pages[pid] = KvPageState::Draining { fence };\n"
        "}\n"
        "fn finish_slot(&mut self, tok: SlotToken) {\n"
        "    if matches!(p, KvPageState::Draining { fence } if fence == tok) { *p = KvPageState::Free; }\n"
        "}\n"
    )
    valid_sched = (
        "fn rewind_rejected_suffix_pages(seq: &mut ActiveSequence, verified_len: usize, ledger: Option<&mut XeLedger>, page_table: &mut ShadowPageTableHandle<'_>) -> Result<()> {\n"
        "    page_table.clear_suffix(slot, needed_pages, seq.page_ids.len());\n"
        "    let prefix_pages = seq.prefix_lease.as_ref().map_or(0, |l| l.block_ids().len());\n"
        "    if let Some(l) = ledger { l.cancel_private_page(pid, seq.request_id as u64)?; }\n"
        "    Ok(())\n"
        "}\n"
    )

    tree = tmp_path / "good"
    (tree / "crates/xe-kv/src").mkdir(parents=True)
    (tree / "crates/xe-scheduler/src").mkdir(parents=True)
    (tree / "crates/xe-kv/src/ledger.rs").write_text(valid_ledger, encoding="utf-8")
    (tree / "crates/xe-scheduler/src/serving.rs").write_text(valid_sched, encoding="utf-8")

    ok = verify_rust_ledger_writer_census(tree, clause_cls=ClauseResult, enforce_protocol_models=True)
    assert ok.enforced is True and ok.passed is True and ok.verdict == "PROVED"

    # Negative control 1: drop KvPageState::Draining in cancel_private_page
    (tree / "crates/xe-kv/src/ledger.rs").write_text(
        valid_ledger.replace("KvPageState::Draining { fence }", "KvPageState::Free"),
        encoding="utf-8",
    )
    bad1 = verify_rust_ledger_writer_census(tree, clause_cls=ClauseResult)
    assert bad1.enforced is True and not bad1.passed and bad1.verdict == "VIOLATION"
    assert "[FV-WC-01]" in str(bad1.counterexample)
    (tree / "crates/xe-kv/src/ledger.rs").write_text(valid_ledger, encoding="utf-8")

    # Negative control 2: drop prefix_lease + cancel_private_page + clear_suffix in serving.rs
    (tree / "crates/xe-scheduler/src/serving.rs").write_text(
        "fn rewind_rejected_suffix_pages() { seq.page_ids.truncate(needed_pages); }\n",
        encoding="utf-8",
    )
    bad2 = verify_rust_ledger_writer_census(tree, clause_cls=ClauseResult)
    assert bad2.enforced is True and not bad2.passed and bad2.verdict == "VIOLATION"
    assert "[FV-WC-04]" in str(bad2.counterexample)
    assert "[FV-WC-05]" in str(bad2.counterexample)
    assert "[FV-WC-06]" in str(bad2.counterexample)



@pytest.mark.skipif(find_z3_binary() is None, reason="z3 binary not installed")
def test_dual_socket_hierarchy_excludes_flat_fusion(tmp_path: Path) -> None:
    tree = _write_synthetic_xengine_tree(tmp_path / "dual_socket")
    source = tree / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    guard = "        if self._dual_socket_hier:\n            return False\n"
    method = "    def can_fuse_add_rmsnorm(self, input):\n"
    candidate = source.read_text().replace(
        method, "    def hierarchical(self):\n        return self._dual_socket_hier\n\n" + method + guard
    )
    source.write_text(candidate)
    run_formal_verification(tree, require_z3=True)
    source.write_text(candidate.replace(guard, ""))
    with pytest.raises(FormalVerificationError, match="dual_socket_hier=True"):
        run_formal_verification(tree, require_z3=True)


def test_py_diff_worker_subprocess_imports_from_current_source_tree() -> None:
    """Isolated `-I` subprocess must resolve `evolith` from `_evolith_src_root()`, even without editable `.pth`."""
    import subprocess
    import sys

    from evolith.xengine.formal_verifier import shm_clauses

    expected_src_root = Path(__file__).resolve().parents[1] / "src"
    expected_init = (expected_src_root / "evolith/xengine/formal_verifier/__init__.py").resolve()
    src_root = shm_clauses._evolith_src_root()
    assert src_root == expected_src_root

    # Strip any pre-existing `evolith` path (such as an editable `.pth` hook) before inserting
    # `src_root`, so an incorrect `parents[N]` depth fails with ModuleNotFoundError rather than
    # being masked by the venv's editable install.
    probe_code = (
        "from pathlib import Path\n"
        "import sys\n"
        "sys.path[:] = [p for p in sys.path if not (Path(p) / 'evolith').exists()]\n"
        f"sys.path.insert(0, {str(src_root)!r})\n"
        "import evolith.xengine.formal_verifier as fv\n"
        "assert hasattr(fv, '_run_py_diff_worker')\n"
        "print(fv.__file__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe_code],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"isolated import probe failed:\n{proc.stderr}"
    assert Path(proc.stdout.strip()).resolve() == expected_init

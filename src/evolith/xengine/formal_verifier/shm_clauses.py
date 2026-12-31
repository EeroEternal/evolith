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
import copy
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from evolith.formal import (
    ClauseResult,
    FormalVerificationError,
    shrink_failing_input,
)
from evolith.formal import eval_python_int_ast as _eval_int_expr
from evolith.formal import extract_c_fn_body as _extract_c_fn_body
from evolith.xengine.formal_verifier.parsers import (
    MAX_SAFE_PXB_HBM_BYTES,
    _parse_cpp_fused_ar_strict,
    _parse_cu_launcher_strict,
    _parse_py_can_fuse_strict,
    _run_z3_smt2,
)


def verify_static_pxb_ring_bytes_bound(
    sources: dict[str, Any],
    *,
    max_hbm_bytes: int = MAX_SAFE_PXB_HBM_BYTES,
) -> ClauseResult:
    rel_py: str = sources["rel_py"]
    shm_cls: ast.ClassDef | None = sources["shm_cls"]
    module_consts: dict[str, int] = sources["module_consts"]
    const_lines: dict[str, int] = sources["const_lines"]

    if shm_cls is None:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel_py}:1"],
            counterexample="HostMappedShmAllReduce class missing in shm_allreduce.py",
        )

    init_pxb_fn: ast.FunctionDef | None = None
    for item in shm_cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == "_init_pxb_ipc":
            init_pxb_fn = item
            break

    if init_pxb_fn is None:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_py}:{shm_cls.lineno}"],
            detail="Non-PXB HostMappedShmAllReduce (_init_pxb_ipc absent)",
        )

    anchors = [f"{rel_py}:{init_pxb_fn.lineno}"]
    if "DEFAULT_PXB_MAX_ELEMENTS" not in module_consts:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=anchors,
            counterexample="DEFAULT_PXB_MAX_ELEMENTS missing or non-constant in shm_allreduce.py",
        )
    anchors.append(f"{rel_py}:{const_lines['DEFAULT_PXB_MAX_ELEMENTS']}")
    if "NUM_PXB_RING_SLOTS" in const_lines:
        anchors.append(f"{rel_py}:{const_lines['NUM_PXB_RING_SLOTS']}")
    elif "NUM_RING_SLOTS" in const_lines:
        anchors.append(f"{rel_py}:{const_lines['NUM_RING_SLOTS']}")

    local_env = dict(module_consts)
    local_env["pxb_max_elements"] = module_consts["DEFAULT_PXB_MAX_ELEMENTS"]
    pxb_total_bytes: int | None = None
    pxb_bytes_line: int | None = None

    for stmt in init_pxb_fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            var_name = stmt.targets[0].id
            val = _eval_int_expr(stmt.value, local_env)
            if val is not None:
                local_env[var_name] = val
                if var_name == "pxb_total_bytes":
                    pxb_total_bytes = val
                    pxb_bytes_line = stmt.lineno
                    break
            elif var_name == "pxb_total_bytes":
                return ClauseResult(
                    clause_id="STATIC_PXB_RING_BYTES_BOUND",
                    pillar="Conservation",
                    method="ast_exact_eval",
                    enforced=True,
                    verdict="INCONCLUSIVE_PARSE_ERROR",
                    passed=False,
                    anchored_sites=[*anchors, f"{rel_py}:{stmt.lineno}"],
                    counterexample="Cannot statically evaluate pxb_total_bytes in _init_pxb_ipc",
                )

    if pxb_total_bytes is None or pxb_bytes_line is None:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=anchors,
            counterexample="pxb_total_bytes assignment not found in _init_pxb_ipc",
        )
    anchors.append(f"{rel_py}:{pxb_bytes_line}")

    # Verify TP=8 dist.all_gather consensus precedes self._pxb_enabled = True
    allgather_lines: list[int] = []
    pxb_enable_line: int | None = None
    for node in ast.walk(init_pxb_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "all_gather"
        ):
            allgather_lines.append(node.lineno)
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
                and t.attr == "_pxb_enabled"
                for t in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            pxb_enable_line = node.lineno

    if not allgather_lines or (pxb_enable_line is not None and min(allgather_lines) > pxb_enable_line):
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Agreement",
            method="ast_exact_eval",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=anchors,
            counterexample=(
                "_init_pxb_ipc sets self._pxb_enabled = True without prior dist.all_gather "
                "TP=8 rank consensus"
            ),
        )
    anchors.append(f"{rel_py}:{min(allgather_lines)}")

    mib = pxb_total_bytes / (1024 * 1024)
    cap_mib = max_hbm_bytes / (1024 * 1024)
    if pxb_total_bytes <= 0 or (pxb_total_bytes % 4096) != 0:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=anchors,
            counterexample=f"pxb_total_bytes={pxb_total_bytes} is non-positive or not 4 KiB page-aligned",
        )
    if pxb_total_bytes > max_hbm_bytes:
        return ClauseResult(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="Conservation",
            method="ast_exact_eval",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=anchors,
            counterexample=(
                f"Static PXB IPC ring = {pxb_total_bytes} bytes ({mib:.3f} MiB) exceeds "
                f"ceiling {max_hbm_bytes} bytes ({cap_mib:.1f} MiB)"
            ),
        )
    return ClauseResult(
        clause_id="STATIC_PXB_RING_BYTES_BOUND",
        pillar="Conservation",
        method="ast_exact_eval",
        enforced=True,
        verdict="PASS",
        passed=True,
        anchored_sites=anchors,
        detail=f"pxb_total_bytes={pxb_total_bytes} ({mib:.3f} MiB <= {cap_mib:.1f} MiB) + all_gather consensus",
    )


# ---------------------------------------------------------------------------
# Clause 2: Seeded Differential Check Against Real Python Function (veriserve)
# ---------------------------------------------------------------------------


class _DummyTensor2D:
    __slots__ = ("ndim", "shape")

    def __init__(self, rows: int, hidden: int) -> None:
        self.ndim = 2
        self.shape = (rows, hidden)


class _DummyShmSelf:
    __slots__ = (
        "_use_shm_v5",
        "_dual_socket_hier",
        "_pxb_enabled",
        "blocks",
        "threads",
        "one_shot_max_vecs",
        "world_size",
    )

    def __init__(
        self,
        *,
        pxb: bool,
        blocks: int,
        threads: int,
        one_shot_max_vecs: int,
        world_size: int = 8,
    ) -> None:
        self._use_shm_v5 = True
        self._dual_socket_hier = False
        self._pxb_enabled = pxb
        self.blocks = blocks
        self.threads = threads
        self.one_shot_max_vecs = one_shot_max_vecs
        self.world_size = world_size


def _eval_py_spec_descriptor(
    py_spec: dict[str, Any],
    *,
    rows: int,
    hidden: int,
    blocks: int,
    threads: int,
    one_shot_max_vecs: int,
    pxb: bool,
    world_size: int = 8,
) -> bool:
    """Pure Python evaluation of the exact SMT-LIB2 ``py_can_fuse`` descriptor."""
    if rows <= 0 or hidden <= 0 or (hidden % 8) != 0:
        return False
    vecs_per_row = hidden // 8
    num_vecs = rows * vecs_per_row
    py_small_pxb = (
        bool(
            pxb
            and py_spec["blocks_lo"] <= blocks <= py_spec["blocks_hi"]
            and num_vecs <= py_spec["small_vecs_cap"]
        )
        if py_spec["has_small_pxb"]
        else False
    )
    py_eff_blocks = py_spec["small_eff_blocks"] if py_small_pxb else blocks
    py_capped_threads = 512 if threads > 512 else threads
    py_eff_threads = 256 if py_small_pxb else py_capped_threads
    py_vecs_per_cta = (num_vecs + py_eff_blocks - 1) // py_eff_blocks
    py_launch_threads = (
        512
        if (py_eff_threads == 256 and (py_vecs_per_cta > 256 or vecs_per_row > 256))
        else py_eff_threads
    )
    if vecs_per_row > 3 * py_launch_threads or vecs_per_row > py_spec["max_vecs_per_row"]:
        return False
    div_var = py_spec["div_var"]
    if div_var == "py_eff_blocks":
        if rows < py_eff_blocks and (py_eff_blocks % rows) != 0:
            return False
    elif div_var == "blocks":
        if rows < blocks and (blocks % rows) != 0:
            return False
    if py_spec["has_world_mod"]:
        if num_vecs > one_shot_max_vecs and (vecs_per_row % world_size) != 0:
            return False
    return True


def _compile_real_can_fuse_fn(shm_cls: ast.ClassDef, rel_py: str) -> tuple[Any | None, str | None]:
    fn_node: ast.FunctionDef | None = None
    for item in shm_cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == "can_fuse_add_rmsnorm":
            fn_node = item
            break
    if fn_node is None:
        return None, f"{rel_py}:{shm_cls.lineno} missing can_fuse_add_rmsnorm"

    fn_copy = copy.deepcopy(fn_node)
    fn_copy.decorator_list = []
    fn_copy.returns = None
    for sub in ast.walk(fn_copy):
        if isinstance(sub, ast.arg):
            sub.annotation = None
        elif isinstance(sub, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return (
                None,
                f"{rel_py}:{fn_node.lineno} forbidden statement `{type(sub).__name__}` inside can_fuse_add_rmsnorm",
            )
        elif isinstance(sub, ast.Attribute) and sub.attr.startswith("__"):
            return (
                None,
                f"{rel_py}:{fn_node.lineno} dunder attribute `{sub.attr}` forbidden inside can_fuse_add_rmsnorm",
            )
        elif isinstance(sub, ast.Name) and sub.id.startswith("__"):
            return (
                None,
                f"{rel_py}:{fn_node.lineno} dunder identifier `{sub.id}` forbidden inside can_fuse_add_rmsnorm",
            )

    mod = ast.Module(body=[fn_copy], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {}
    try:
        code_obj = compile(mod, filename=rel_py, mode="exec")
        exec(code_obj, {"__builtins__": {"int": int, "bool": bool, "min": min, "max": max}}, ns)
    except Exception as exc:
        return None, f"{rel_py}:{fn_node.lineno} failed to compile can_fuse_add_rmsnorm: {exc}"
    return ns.get("can_fuse_add_rmsnorm"), None


def _run_py_diff_worker(
    py_path_str: str,
    rel_py: str,
    py_spec: dict[str, Any],
    trials: int,
    seed: int,
) -> dict[str, Any]:
    """Executed inside an isolated ``python -I`` child process with a hard wall-clock timeout."""
    py_text = Path(py_path_str).read_text(encoding="utf-8")
    tree = ast.parse(py_text, filename=rel_py)
    shm_cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HostMappedShmAllReduce"),
        None,
    )
    if shm_cls is None:
        return {"ok": False, "kind": "parse", "error": "HostMappedShmAllReduce missing"}

    real_fn, fn_err = _compile_real_can_fuse_fn(shm_cls, rel_py)
    if fn_err or real_fn is None:
        return {"ok": False, "kind": "parse", "error": fn_err or "Failed to compile can_fuse_add_rmsnorm"}

    edge_rows = (1, 2, 3, 4, 7, 8, 9, 12, 16, 17, 24, 32, 48, 56, 64, 96, 128, 256, 512, 1024, 4096)
    hiddens = (2048, 4096, 5120, 7168, 8192, 12288, 16384)
    block_choices = (1, 7, 8, 16, 24, 31, 32, 40, 48, 56, 57, 64, 65)
    thread_choices = (128, 256, 512, 1024)
    oneshot_choices = (64, 512, 4096, 16384, 65536)
    pxb_choices = (False, True) if py_spec["has_pxb_init"] else (False,)

    def _eval_one(
        spec_to_test: dict[str, Any],
        rows: int,
        hidden: int,
        blocks: int,
        threads: int,
        one_shot: int,
        pxb: bool,
    ) -> tuple[bool, bool]:
        dummy_self = _DummyShmSelf(
            pxb=pxb,
            blocks=blocks,
            threads=threads,
            one_shot_max_vecs=one_shot,
        )
        dummy_in = _DummyTensor2D(rows, hidden)
        real_out = bool(real_fn(dummy_self, dummy_in))
        desc_out = _eval_py_spec_descriptor(
            spec_to_test,
            rows=rows,
            hidden=hidden,
            blocks=blocks,
            threads=threads,
            one_shot_max_vecs=one_shot,
            pxb=pxb,
        )
        return real_out, desc_out

    def _run_batch(
        spec_to_test: dict[str, Any], n_trials: int, batch_seed: int, *, shrink: bool = False
    ) -> tuple[int, str | None]:
        rng = random.Random(batch_seed)
        mismatches = 0
        first_witness: str | None = None
        first_sample: tuple[int, int, int, int, int, int] | None = None
        for i in range(n_trials):
            rows = edge_rows[i % len(edge_rows)] if (i % 2 == 0) else rng.randint(1, 4096)
            hidden = rng.choice(hiddens)
            blocks = rng.choice(block_choices)
            threads = rng.choice(thread_choices)
            one_shot = rng.choice(oneshot_choices)
            pxb = rng.choice(pxb_choices)
            real_out, desc_out = _eval_one(spec_to_test, rows, hidden, blocks, threads, one_shot, pxb)
            if real_out != desc_out:
                mismatches += 1
                if first_witness is None:
                    first_sample = (rows, hidden // 8, blocks, threads, one_shot, int(pxb))
                    first_witness = (
                        f"trial={i} (rows={rows}, hidden={hidden}, blocks={blocks}, "
                        f"threads={threads}, pxb={pxb}): real_py={real_out} != descriptor={desc_out}"
                    )
        if shrink and first_sample is not None:
            def _is_bad(cand: tuple[int, ...]) -> bool:
                cr, cvpr, cb, ct, cos, cpxb = cand
                r_o, d_o = _eval_one(spec_to_test, cr, cvpr * 8, cb, ct, cos, bool(cpxb))
                return r_o != d_o

            shrunk = shrink_failing_input(
                first_sample,
                _is_bad,
                min_vals=(1, 1, 1, 1, 1, 0),
            )
            first_witness = (
                f"{first_witness}; shrunk minimal: (rows={shrunk[0]}, hidden={shrunk[1] * 8}, "
                f"blocks={shrunk[2]}, threads={shrunk[3]}, one_shot_max_vecs={shrunk[4]}, "
                f"pxb={bool(shrunk[5])})"
            )
        return mismatches, first_witness

    try:
        bad_count, bad_witness = _run_batch(py_spec, trials, seed, shrink=True)
        if any(isinstance(node, ast.Attribute) and node.attr == "_dual_socket_hier" for node in ast.walk(shm_cls)):
            # Hierarchical done flags cannot be consumed by the flat fused epilogue.
            rng = random.Random(seed)
            for i in range(trials):
                rows = edge_rows[i % len(edge_rows)]
                hidden = rng.choice(hiddens)
                comm = _DummyShmSelf(
                    pxb=False,
                    blocks=rng.choice(block_choices),
                    threads=rng.choice(thread_choices),
                    one_shot_max_vecs=rng.choice(oneshot_choices),
                )
                comm._dual_socket_hier = True
                if real_fn(comm, _DummyTensor2D(rows, hidden)):
                    bad_count += 1
                    if bad_witness is None:
                        bad_witness = (
                            f"trial={i} dual_socket_hier=True rows={rows} hidden={hidden} "
                            f"blocks={comm.blocks} threads={comm.threads} one_shot={comm.one_shot_max_vecs}: "
                            "real_py=True != descriptor=False"
                        )
    except Exception as exc:
        return {
            "ok": False,
            "kind": "exec",
            "error": f"Runtime error executing real can_fuse_add_rmsnorm: {exc}",
        }

    if bad_count > 0:
        return {
            "ok": False,
            "kind": "mismatch",
            "bad_count": bad_count,
            "bad_witness": bad_witness,
        }

    pert_vpr = {**py_spec, "max_vecs_per_row": 512 if py_spec["max_vecs_per_row"] != 512 else 1536}
    pert_div = {
        **py_spec,
        "div_var": None if py_spec["div_var"] is not None else "blocks",
    }
    m_vpr, _ = _run_batch(pert_vpr, 300, seed + 1)
    m_div, _ = _run_batch(pert_div, 300, seed + 2)
    return {
        "ok": True,
        "m_vpr": m_vpr,
        "m_div": m_div,
    }


def _evolith_src_root() -> Path:
    """Return the `src/` directory containing this `evolith` package tree."""
    return Path(__file__).resolve().parents[3]


def verify_py_descriptor_differential(
    sources: dict[str, Any],
    *,
    trials: int = 3000,
    seed: int = 20261123,
    timeout_sec: float = 5.0,
) -> ClauseResult:
    """
    veriserve ``diff_test.py`` Gate (Subprocess-Isolated & Timeout-Bounded):
    1. Executes the candidate's REAL ``can_fuse_add_rmsnorm`` Python function inside
       an isolated ``python -I`` subprocess (with dunder/import AST ban and ``timeout_sec``)
       across ``trials`` (default 3,000) seeded configurations.
    2. If the descriptor diverges from real Python behavior, classifies as
       ``INCONCLUSIVE_MODEL_MISMATCH`` (blocking promotion without falsely claiming
       the candidate itself has a bug).
    3. Deliberately perturbs 2 descriptor parameters and requires ``mismatches > 0``
       on both so the differential harness itself cannot pass vacuously.
    """
    rel_py: str = sources["rel_py"]
    shm_cls: ast.ClassDef | None = sources["shm_cls"]
    if shm_cls is None:
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel_py}:1"],
            counterexample="HostMappedShmAllReduce class missing in shm_allreduce.py",
        )

    py_spec, py_err = _parse_py_can_fuse_strict(sources["py_text"], shm_cls, rel_py)
    if py_err or py_spec is None:
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel_py}:{shm_cls.lineno}"],
            counterexample=py_err or "Failed to parse can_fuse_add_rmsnorm descriptor",
        )

    # Pre-check AST dunder/import bans in parent before spawning subprocess
    _, ast_err = _compile_real_can_fuse_fn(shm_cls, rel_py)
    if ast_err is not None:
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            counterexample=ast_err,
        )

    src_root = str(_evolith_src_root())
    payload = json.dumps(
        {
            "py_path": str(sources["py_path"]),
            "rel_py": rel_py,
            "py_spec": py_spec,
            "trials": trials,
            "seed": seed,
        }
    )
    child_code = (
        "import json, sys\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "from evolith.xengine.formal_verifier import _run_py_diff_worker\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "res = _run_py_diff_worker(cfg['py_path'], cfg['rel_py'], cfg['py_spec'], cfg['trials'], cfg['seed'])\n"
        "print(json.dumps(res))\n"
    )
    scrubbed_env = {"PATH": os.environ.get("PATH", "")}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", child_code],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            env=scrubbed_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_TIMEOUT",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            counterexample=(
                f"Candidate can_fuse_add_rmsnorm timed out after {timeout_sec:.1f}s "
                f"in isolated subprocess differential check"
            ),
        )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess error"]
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            counterexample=f"Differential check subprocess failed: {err_tail[0]}",
        )

    out = json.loads(proc.stdout.strip())
    if not out.get("ok"):
        if out.get("kind") == "mismatch":
            bad_count = int(out["bad_count"])
            bad_witness = str(out["bad_witness"])
            return ClauseResult(
                clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
                pillar="Integrity",
                method="seeded_diff_3000",
                enforced=True,
                verdict="INCONCLUSIVE_MODEL_MISMATCH",
                passed=False,
                anchored_sites=[py_spec["anchor"]],
                explored_states=trials,
                counterexample=(
                    f"Verifier modeling mismatch (not a proven candidate bug): extracted SMT "
                    f"descriptor diverged from candidate can_fuse_add_rmsnorm in "
                    f"{bad_count}/{trials} trials; first: {bad_witness}"
                ),
            )
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            counterexample=str(out.get("error", "Differential check failed")),
        )

    m_vpr = int(out["m_vpr"])
    m_div = int(out["m_div"])
    if m_vpr == 0 or m_div == 0:
        return ClauseResult(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="Integrity",
            method="seeded_diff_3000",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            explored_states=trials,
            counterexample=(
                f"Perturbed-descriptor self-check failed to produce mismatches "
                f"(m_vpr={m_vpr}, m_div={m_div})"
            ),
        )

    return ClauseResult(
        clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
        pillar="Integrity",
        method="seeded_diff_3000",
        enforced=True,
        verdict="CLOSED_DIFF",
        passed=True,
        anchored_sites=[py_spec["anchor"]],
        explored_states=trials,
        detail=(
            f"0/{trials} mismatches vs real Python fn (isolated subprocess); "
            f"perturbed descriptor self-check detected ({m_vpr}, {m_div}) mismatches"
        ),
    )


# ---------------------------------------------------------------------------
# Clause 3: 3-Way Cross-Boundary Z3 Soundness (.py + .cpp + .cu)
# ---------------------------------------------------------------------------


def _smt_small_pxb_expr(spec: dict[str, Any]) -> str:
    if not spec["has_small_pxb"]:
        return "false"
    return (
        f"(and pxb (>= blocks {spec['blocks_lo']}) "
        f"(<= blocks {spec['blocks_hi']}) (<= num_vecs {spec['small_vecs_cap']}))"
    )


def verify_z3_fused_ar_3way_soundness(
    sources: dict[str, Any],
    z3_bin: str | None,
    *,
    require_z3: bool = True,
) -> ClauseResult:
    rel_py: str = sources["rel_py"]
    shm_cls: ast.ClassDef | None = sources["shm_cls"]
    if shm_cls is None:
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel_py}:1"],
            counterexample="HostMappedShmAllReduce class missing in shm_allreduce.py",
        )

    py_spec, py_err = _parse_py_can_fuse_strict(sources["py_text"], shm_cls, rel_py)
    if py_err or py_spec is None:
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel_py}:{shm_cls.lineno}"],
            counterexample=py_err or "Failed to parse can_fuse_add_rmsnorm",
        )

    cpp_spec, cpp_err = _parse_cpp_fused_ar_strict(
        sources["cpp_src"],
        has_pxb_init=py_spec["has_pxb_init"],
        rel_cpp=sources["rel_cpp"],
        line_offset=sources["cpp_line_offset"],
    )
    if cpp_err or cpp_spec is None:
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"]],
            counterexample=cpp_err or "Failed to parse C++ launcher",
        )

    cu_fused_spec, cu_fused_err = _parse_cu_launcher_strict(
        sources["cu_src"],
        "launch_shm_v5_allreduce_add_rmsnorm_cuda",
        rel_cu=sources["rel_cu"],
        line_offset=sources["cu_line_offset"],
    )
    if cu_fused_err or cu_fused_spec is None:
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"], cpp_spec["anchor"]],
            counterexample=cu_fused_err or "Failed to parse CUDA fused launcher",
        )

    cu_ar_spec, cu_ar_err = _parse_cu_launcher_strict(
        sources["cu_src"],
        "launch_shm_v5_allreduce_cuda",
        rel_cu=sources["rel_cu"],
        line_offset=sources["cu_line_offset"],
    )
    if cu_ar_err or cu_ar_spec is None:
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[py_spec["anchor"], cpp_spec["anchor"], cu_fused_spec["anchor"]],
            counterexample=cu_ar_err or "Failed to parse CUDA AllReduce launcher",
        )

    anchors = [
        py_spec["anchor"],
        cpp_spec["anchor"],
        cu_fused_spec["anchor"],
        cu_ar_spec["anchor"],
    ]

    if z3_bin is None:
        if require_z3:
            raise FormalVerificationError(
                "Z3 binary is required (`require_z3=True`) for Z3_FUSED_AR_3WAY_SOUNDNESS"
            )
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=False,
            verdict="INCONCLUSIVE_NO_Z3",
            passed=True,
            anchored_sites=anchors,
            detail="Z3 binary not installed; SMT proof inconclusive (require_z3=False)",
        )

    pxb_domain_constraint = "" if py_spec["has_pxb_init"] else "(assert (not pxb))"

    py_small_smt = _smt_small_pxb_expr(py_spec)
    py_eff_smt = (
        f"(ite py_small_pxb {py_spec['small_eff_blocks']} blocks)"
        if py_spec["has_small_pxb"]
        else "blocks"
    )
    py_div_smt = (
        f"(=> (< rows {py_spec['div_var']}) (= (mod {py_spec['div_var']} rows) 0))"
        if py_spec["div_var"] is not None
        else "true"
    )
    py_wmod_smt = (
        "(=> (> num_vecs one_shot_max_vecs) (= (mod vecs_per_row world_size) 0))"
        if py_spec["has_world_mod"]
        else "true"
    )

    cpp_small_smt = _smt_small_pxb_expr(cpp_spec)
    cpp_eff_smt = (
        f"(ite cpp_small_pxb {cpp_spec['small_eff_blocks']} blocks)"
        if cpp_spec["has_small_pxb"]
        else "blocks"
    )
    cpp_div_smt = (
        f"(=> (< rows {cpp_spec['div_var']}) (= (mod {cpp_spec['div_var']} rows) 0))"
        if cpp_spec["div_var"] is not None
        else "true"
    )
    cpp_wmod_smt = (
        "(=> (> num_vecs one_shot_max_vecs) (= (mod vecs_per_row world_size) 0))"
        if cpp_spec["requires_world_mod"]
        else "true"
    )

    cu_fused_small_smt = _smt_small_pxb_expr(cu_fused_spec)
    cu_fused_lb_smt = (
        f"(ite cu_fused_small_pxb {cu_fused_spec['small_launch_blocks']} blocks)"
        if cu_fused_spec["has_small_pxb"]
        else "blocks"
    )
    cu_ar_small_smt = _smt_small_pxb_expr(cu_ar_spec)

    # Once both CUDA launchers implement dual-grid `small_pxb` (`flag_base = small_pxb ? ... : 0`),
    # default `pxb_bfp=0` calls MUST route identical shapes to `control[0..blocks)` vs `control[blocks..blocks+8)`!
    check_dual_lockstep = (
        "(= cu_ar_small_pxb cu_fused_small_pxb)"
        if (cu_ar_spec["has_small_pxb"] and cu_fused_spec["has_small_pxb"])
        else "true"
    )

    smt2 = f"""
(declare-const rows Int)
(declare-const hidden Int)
(declare-const blocks Int)
(declare-const threads Int)
(declare-const world_size Int)
(declare-const one_shot_max_vecs Int)
(declare-const pxb Bool)

; Valid runtime configuration domain on TP=8 SM120
(assert (and (>= rows 1) (<= rows 4096)))
(assert (or (= hidden 2048) (= hidden 4096) (= hidden 5120) (= hidden 7168) (= hidden 8192)))
(assert (and (>= blocks 8) (<= blocks 64)))
(assert (or (= threads 128) (= threads 256) (= threads 512) (= threads 1024)))
(assert (= world_size 8))
(assert (and (>= one_shot_max_vecs 64) (<= one_shot_max_vecs 65536) (= (mod one_shot_max_vecs 8) 0)))
{pxb_domain_constraint}

(define-fun vecs_per_row () Int (div hidden 8))
(define-fun num_vecs () Int (* rows vecs_per_row))

; 1. Python HostMappedShmAllReduce.can_fuse_add_rmsnorm
(define-fun py_small_pxb () Bool {py_small_smt})
(define-fun py_eff_blocks () Int {py_eff_smt})
(define-fun py_capped_threads () Int (ite (> threads 512) 512 threads))
(define-fun py_eff_threads () Int (ite py_small_pxb 256 py_capped_threads))
(define-fun py_vecs_per_cta () Int (div (+ num_vecs (- py_eff_blocks 1)) py_eff_blocks))
(define-fun py_launch_threads () Int
  (ite (and (= py_eff_threads 256) (or (> py_vecs_per_cta 256) (> vecs_per_row 256))) 512 py_eff_threads))

(define-fun py_can_fuse () Bool
  (and (<= vecs_per_row (* 3 py_launch_threads))
       (<= vecs_per_row {py_spec['max_vecs_per_row']})
       {py_div_smt}
       {py_wmod_smt}))

; 2. C++ launch_shm_v5_[pxb_]allreduce_add_rmsnorm TORCH_CHECK preconditions
(define-fun cpp_small_pxb () Bool {cpp_small_smt})
(define-fun cpp_eff_blocks () Int {cpp_eff_smt})
(define-fun cpp_precond () Bool
  (and (<= vecs_per_row {cpp_spec['max_vecs_per_row']})
       {cpp_div_smt}
       {cpp_wmod_smt}))

; 3. CUDA launch_shm_v5_allreduce_add_rmsnorm_cuda & launch_shm_v5_allreduce_cuda
(define-fun cu_fused_small_pxb () Bool {cu_fused_small_smt})
(define-fun cu_fused_launch_blocks () Int {cu_fused_lb_smt})
(define-fun cu_ar_small_pxb () Bool {cu_ar_small_smt})

(define-fun fused_sound () Bool
  (=> py_can_fuse
      (and cpp_precond
           (= py_eff_blocks cu_fused_launch_blocks)
           (=> (< rows cu_fused_launch_blocks) (= (mod cu_fused_launch_blocks rows) 0)))))

(define-fun dual_grid_lockstep () Bool {check_dual_lockstep})

; Negation of 3-way soundness & lockstep equivalence (unsat proves total soundness)
(assert (not (and fused_sound dual_grid_lockstep)))
"""
    status, witness = _run_z3_smt2(
        smt2,
        z3_bin,
        get_value_expr=(
            "(rows hidden blocks threads pxb py_eff_blocks cpp_eff_blocks "
            "cu_fused_launch_blocks cu_ar_small_pxb cu_fused_small_pxb)"
        ),
    )
    if status == "unsat":
        return ClauseResult(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="Integrity",
            method="z3_smt2",
            enforced=True,
            verdict="PROVED",
            passed=True,
            anchored_sites=anchors,
            detail="3-way .py/.cpp/.cu guard implication + dual-grid lockstep proved UNSAT",
        )
    return ClauseResult(
        clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
        pillar="Integrity",
        method="z3_smt2",
        enforced=True,
        verdict="VIOLATION",
        passed=False,
        anchored_sites=anchors,
        counterexample=f"Z3 status={status}: {witness}",
    )


# pxb_bfp == 1 / default small_lim cap branch extraction (shared by the parity clause).
_SMALL_LIM_RE = re.compile(
    r"small_lim\s*=\s*\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*(\d+)\s*:\s*(\d+)\s*;"
)


def _extract_cu_small_lim_branches(
    cu_src: str | None, fn_name: str, *, rel_cu: str, line_offset: int
) -> tuple[int | None, int | None, str | None]:
    """Return (bfp1_cap, bfp0_cap, error) for one CUDA launcher's `small_lim`."""
    if cu_src is None:
        return None, None, f"{rel_cu}:1 missing CUDA launcher source"
    extracted = _extract_c_fn_body(cu_src, fn_name)
    if extracted is None:
        return None, None, f"{rel_cu}:1 missing CUDA function {fn_name}"
    fn_body, rel_line = extracted
    m = _SMALL_LIM_RE.search(fn_body)
    if m is None:
        return None, None, (
            f"{rel_cu}:{line_offset + rel_line} {fn_name} missing parseable "
            "small_lim = (pxb_bfp == 1) ? A : B; definition"
        )
    return int(m.group(1)), int(m.group(2)), None


def verify_cu_small_lim_branch_parity(
    sources: dict[str, Any],
    *,
    clause_cls: type[ClauseResult],
) -> ClauseResult:
    """Enforce that the fused and plain-AR CUDA launchers agree on BOTH `pxb_bfp`
    `small_lim` cap branches.

    The historical `g0010` lockstep crash was a fused-vs-AR cap divergence
    (`10240` vs `40960`). The 3-way soundness clause models only the default
    (`pxb_bfp != 1`) cap; this clause additionally pins the `pxb_bfp == 1`
    branch across both launchers.

    This is a PURE STATIC check (no Z3), so it runs unconditionally
    (`enforced=True`) regardless of `require_z3`. Branch parity is only
    meaningful when BOTH launchers gate `small_pxb` on `num_vecs <= small_lim`
    (so each exposes a `(pxb_bfp==1, pxb_bfp!=1)` cap pair); their pairs must
    match. A launcher that gates on a *literal* cap has no `small_lim` branch,
    and deciding whether that diverges from a `small_lim` peer requires
    reachability analysis (are both launchers ever invoked for the same shape
    at `pxb_bfp==1`?) which is out of scope for a static clause -> NOT_APPLICABLE.
    Fail-closed:
    - a `small_lim` gate whose definition cannot be parsed ->
      `INCONCLUSIVE_PARSE_ERROR` (enforced, not passed);
    - disagreement on either branch -> `VIOLATION`.
    """
    rel_cu: str = sources["rel_cu"]
    cu_off: int = sources["cu_line_offset"]
    cu_src = sources["cu_src"]
    fused_fn = "launch_shm_v5_allreduce_add_rmsnorm_cuda"
    ar_fn = "launch_shm_v5_allreduce_cuda"

    def _extract_body(fn_name: str) -> tuple[str, int]:
        if not cu_src:
            return "", 0
        ext = _extract_c_fn_body(cu_src, fn_name)
        return (ext[0], ext[1]) if ext else ("", 0)

    fused_body, fused_line = _extract_body(fused_fn)
    ar_body, ar_line = _extract_body(ar_fn)

    fused_uses_small_pxb = "small_pxb" in fused_body
    ar_uses_small_pxb = "small_pxb" in ar_body

    # If neither launcher uses small_pxb, there is no pxb_bfp branch to compare.
    if not fused_uses_small_pxb and not ar_uses_small_pxb:
        return clause_cls(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="Integrity",
            method="regex_branch_parity",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail="No CUDA launcher uses small_pxb; pxb_bfp branch parity not applicable",
        )

    # Branch parity is only meaningful when BOTH launchers route small shapes
    # through small_pxb; if only one does, there is no small_pxb-vs-small_pxb
    # lockstep to check here.
    if not (fused_uses_small_pxb and ar_uses_small_pxb):
        return clause_cls(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="Integrity",
            method="regex_branch_parity",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail="Only one CUDA launcher uses small_pxb; no small_pxb lockstep to compare",
        )

    # Branch parity is only meaningful when BOTH launchers route small shapes
    # through a `small_pxb` gate that depends on `small_lim`. If only one does
    # (the other uses a literal cap), deciding whether that is a real lockstep
    # divergence requires reachability semantics (whether both launchers are ever
    # invoked for the same shape at pxb_bfp=1), which is out of scope for this
    # static clause and would false-positive on accepted upstream trees. Such
    # mixed cases are reported as NOT_APPLICABLE with an explanatory detail.
    fused_uses_small_lim = fused_uses_small_pxb and bool(
        re.search(r"\bnum_vecs\s*<=\s*small_lim\b", fused_body)
    )
    ar_uses_small_lim = ar_uses_small_pxb and bool(
        re.search(r"\bnum_vecs\s*<=\s*small_lim\b", ar_body)
    )

    if not (fused_uses_small_lim and ar_uses_small_lim):
        return clause_cls(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="Integrity",
            method="regex_branch_parity",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail=(
                "Branch parity requires BOTH launchers to gate small_pxb on "
                "small_lim; a literal-cap launcher needs reachability analysis "
                "(out of scope for this static clause)"
            ),
        )

    def _effective_caps(
        body: str, fn_name: str, line: int
    ) -> tuple[tuple[int, int] | None, str | None, str]:
        """Both launchers gate on small_lim here; extract (bfp1, bfp0) or error.

        Returns (caps, error, anchor).
        """
        anchor = f"{rel_cu}:{cu_off + line}"
        bfp1, bfp0, err = _extract_cu_small_lim_branches(
            cu_src, fn_name, rel_cu=rel_cu, line_offset=cu_off
        )
        if err is not None or bfp1 is None or bfp0 is None:
            return None, err or f"{fn_name}: unparseable small_lim", anchor
        return (bfp1, bfp0), None, anchor

    fused_caps, fused_err, fused_anchor = _effective_caps(fused_body, fused_fn, fused_line)
    ar_caps, ar_err, ar_anchor = _effective_caps(ar_body, ar_fn, ar_line)

    # Fail closed on parse failure (verifier limitation, not a proven candidate bug).
    if fused_caps is None or ar_caps is None:
        err_fn = fused_err if fused_caps is None else ar_err
        err_anchor = fused_anchor if fused_caps is None else ar_anchor
        return clause_cls(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="Integrity",
            method="regex_branch_parity",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[err_anchor],
            counterexample=f"pxb_bfp branch caps could not be extracted: {err_fn}",
        )

    if fused_caps != ar_caps:
        return clause_cls(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="Integrity",
            method="regex_branch_parity",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=[fused_anchor, ar_anchor],
            counterexample=(
                f"pxb_bfp small_lim branch divergence between CUDA launchers: "
                f"fused(bfp1={fused_caps[0]}, bfp0={fused_caps[1]}) vs "
                f"ar(bfp1={ar_caps[0]}, bfp0={ar_caps[1]})"
            ),
        )

    return clause_cls(
        clause_id="CU_SMALL_LIM_BRANCH_PARITY",
        pillar="Integrity",
        method="regex_branch_parity",
        enforced=True,
        verdict="PASS",
        passed=True,
        anchored_sites=[fused_anchor, ar_anchor],
        detail=(
            f"CUDA launchers agree on pxb_bfp caps "
            f"(fused bfp1={fused_caps[0]}/bfp0={fused_caps[1]}, "
            f"ar bfp1={ar_caps[0]}/bfp0={ar_caps[1]})"
        ),
    )


# ---------------------------------------------------------------------------
# Reference Protocol Models (Explicitly Non-Gating / MODEL_ONLY on Candidate Code)
# ---------------------------------------------------------------------------

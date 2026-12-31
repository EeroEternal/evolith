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
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from evolith.formal import (
    FormalVerificationReport,
    TargetFormalManifest,
    TargetInvariantClauseSpec,
)
from evolith.formal import eval_python_int_ast as _eval_int_expr
from evolith.formal import extract_c_fn_body as _extract_c_fn_body
from evolith.formal import find_z3_binary as _formal_find_z3_binary
from evolith.formal import run_z3_smt2 as _formal_run_z3_smt2

MAX_SAFE_PXB_HBM_BYTES: int = 180 * 1024 * 1024  # 180 MiB static PXB IPC ring ceiling

# Process-level memoization for ``run_formal_verification``. The key captures the
# verification contract (budgets + watched files + clause catalog), the exact
# candidate source tree hash, the Z3 requirement flag, and the resolved Z3 version.
# A candidate tree is read-only during verification, so a hit is semantically
# identical to a re-run. This is intentionally process-local (no cross-process
# persistence) to honor fail-stop: a stale on-disk cache can never silently pass.
# Set ``EVOLITH_FORMAL_CACHE=0`` to disable.
_FORMAL_VERIFICATION_CACHE: dict[tuple[str, str, bool, str, bool, bool], FormalVerificationReport] = {}


def _formal_cache_enabled() -> bool:
    return os.environ.get("EVOLITH_FORMAL_CACHE", "1") != "0"


def _formal_cache_key(
    contract_sha: str,
    target_tree_sha: str,
    *,
    require_z3: bool,
    z3_version: str,
    expect_shm_allreduce: bool = False,
    enforce_protocol_models: bool = False,
) -> tuple[str, str, bool, str, bool, bool]:
    # `expect_shm_allreduce` and `enforce_protocol_models` MUST be part of the key:
    # missing files or trace replay enforcement yield different fail-closed verdicts.
    return (
        contract_sha,
        target_tree_sha,
        require_z3,
        z3_version,
        expect_shm_allreduce,
        enforce_protocol_models,
    )

# Ground-truth outcomes on real historical candidate trees in targets/xengine/candidates/
HISTORICAL_CANDIDATE_EXPECTATIONS: dict[str, tuple[bool, str]] = {
    "g0001-03408986": (False, "Rank 6 OOM: 4-slot PXB ring = 320.125 MiB (> 180 MiB)"),
    "g0002-a989db09": (False, "Rank 6 OOM: 4-slot PXB ring = 240.125 MiB (> 180 MiB)"),
    "g0003-b96b840f": (True, "Accepted (+3.72%): 2-slot PXB ring = 122.625 MiB"),
    "g0004-1363b6ec": (True, "Campaign-1 non-PXB candidate (shm_v5 without _init_pxb_ipc)"),
    "g0004-eac6c3f7": (False, "GPU smoke crash: Python eff_blocks=8 vs C++ raw blocks=32 divisibility"),
    "g0005-6b87fc7b": (False, "Propose-only tree carrying unfixed C++ raw blocks=32 divisibility bug"),
    "g0008-67b2dd20": (True, "Accepted (+5.67%, Campaign-1 non-PXB)"),
    "g0009-9da0950d": (False, "GPU smoke crash: C++ raw blocks=32 divisibility + CUDA 10240 drift"),
    "g0010-47b2aec5": (False, "GPU smoke crash: main lockstep broken (CUDA AR 10240 vs Fused 40960)"),
    "g0011-bcaef1a3": (True, "Accepted (+5.19%): 3-way 40960 small_pxb alignment"),
    "g0012-243da173": (True, "Accepted (+5.93%): 2-slot 162.625 MiB PXB ring"),
    "g0015-7a608d48": (True, "Accepted (+7.76%): 32..56 blocks range aligned across PY/CPP/CU"),
    "g0018-dc4581de": (True, "Accepted (+7.83%): pxb_bfp=0 default 40960 lockstep preserved"),
}


XENGINE_FORMAL_MANIFEST = TargetFormalManifest(
    target_engine="xengine",
    contract_version="evolith-formal-v2",
    clauses=(
        TargetInvariantClauseSpec(
            clause_id="STATIC_PXB_RING_BYTES_BOUND",
            pillar="resource_safety",
            method="python_ast_exact",
            enforced=True,
            watched_paths=("{shm_rel_dir}/shm_allreduce.py",),
        ),
        TargetInvariantClauseSpec(
            clause_id="DIFF_PY_DESCRIPTOR_EQUIVALENCE",
            pillar="cross_lang_differential",
            method="compiled_py_differential",
            enforced=True,
            watched_paths=("{shm_rel_dir}/shm_allreduce.py",),
        ),
        TargetInvariantClauseSpec(
            clause_id="DIFF_CPP_GUARD_EQUIVALENCE",
            pillar="cross_lang_differential",
            method="compiled_cpp_differential",
            enforced=True,
            watched_paths=("{shm_rel_dir}/csrc/shm_allreduce.cpp", "{shm_rel_dir}/shm_allreduce.py"),
        ),
        TargetInvariantClauseSpec(
            clause_id="DIFF_CUDA_GUARD_EQUIVALENCE",
            pillar="cross_lang_differential",
            method="compiled_cuda_host_differential",
            enforced=True,
            watched_paths=("{shm_rel_dir}/csrc/shm_allreduce_kernels.cu", "{shm_rel_dir}/shm_allreduce.py"),
        ),
        TargetInvariantClauseSpec(
            clause_id="Z3_FUSED_AR_3WAY_SOUNDNESS",
            pillar="cross_lang_smt",
            method="z3_smt2",
            enforced=True,
            watched_paths=(
                "{shm_rel_dir}/shm_allreduce.py",
                "{shm_rel_dir}/csrc/shm_allreduce.cpp",
                "{shm_rel_dir}/csrc/shm_allreduce_kernels.cu",
            ),
        ),
        TargetInvariantClauseSpec(
            clause_id="CU_SMALL_LIM_BRANCH_PARITY",
            pillar="cross_lang_differential",
            method="cuda_ast_branch_parity",
            enforced=True,
            watched_paths=("{shm_rel_dir}/csrc/shm_allreduce_kernels.cu",),
        ),
        TargetInvariantClauseSpec(
            clause_id="Z3_CROSS_LANG_SWA_POOL_SAFETY",
            pillar="cross_lang_smt",
            method="z3_smt2",
            enforced=True,
            watched_paths=(
                "crates/xe-server/src/serve.rs",
                "crates/xe-server/src/serve/cli.rs",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
        ),
        TargetInvariantClauseSpec(
            clause_id="Z3_DSPARK_BT_CACHE_HORIZON",
            pillar="cross_lang_smt",
            method="z3_smt2",
            enforced=True,
            watched_paths=(
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
                "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
            ),
        ),
        TargetInvariantClauseSpec(
            clause_id="STATIC_RUNNER_PXB_TOTAL_BUDGET",
            pillar="resource_safety",
            method="python_ast_exact",
            enforced=True,
            watched_paths=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
        ),
        TargetInvariantClauseSpec(
            clause_id="TRACE_XE_LEDGER_CONFORMANCE",
            pillar="protocol_conformance",
            method="rust_writer_census_and_trace",
            enforced=True,
            watched_paths=(
                "crates/xe-kv/src/lib.rs",
                "crates/xe-kv/src/ledger.rs",
                "crates/xe-kv/src/prefix_cache.rs",
                "crates/xe-scheduler/src/serving.rs",
                "crates/xe-scheduler/src/serving/tests.rs",
            ),
        ),
        TargetInvariantClauseSpec(
            clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
            pillar="graph_safety",
            method="python_ast_exact",
            enforced=True,
            watched_paths=(
                "worker/xengine_worker/sampler.py",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
        ),
        TargetInvariantClauseSpec(
            clause_id="STATIC_SAMPLER_NO_UNCONDITIONAL_FULL_SORT",
            pillar="performance_safety",
            method="python_ast_exact",
            enforced=True,
            watched_paths=("worker/xengine_worker/sampler.py",),
        ),
        TargetInvariantClauseSpec(
            clause_id="PTX_64BIT_GLOBAL_OFFSET_SAFETY",
            pillar="ptx_memory_safety",
            method="ptx_slice_z3_qfbv",
            enforced=True,
            watched_paths=("{shm_rel_dir}/csrc",),
        ),
        TargetInvariantClauseSpec(
            clause_id="PTX_MBARRIER_ELECT_SYNC_DISCIPLINE",
            pillar="ptx_concurrency_safety",
            method="ptx_cfg_sync_audit",
            enforced=True,
            watched_paths=("{shm_rel_dir}/csrc",),
        ),
        TargetInvariantClauseSpec(
            clause_id="SM_DOUBLE_BUFFER_RING_MODEL",
            pillar="protocol_model",
            method="explicit_state_bfs",
            enforced=False,
        ),
        TargetInvariantClauseSpec(
            clause_id="SM_KV_PREFIX_SPEC_MODEL",
            pillar="protocol_model",
            method="explicit_state_bfs",
            enforced=False,
        ),
    ),
)


def find_z3_binary() -> str | None:
    return _formal_find_z3_binary(which_fn=shutil.which)


def _run_z3_smt2(
    assertions_smt2: str,
    z3_bin: str,
    *,
    get_value_expr: str = "",
    timeout_sec: float = 5.0,
) -> tuple[str, str]:
    return _formal_run_z3_smt2(
        assertions_smt2,
        z3_bin,
        get_value_expr=get_value_expr,
        timeout_sec=timeout_sec,
        run_fn=subprocess.run,
    )


def _resolve_shm_sources(candidate_dir: Path) -> dict[str, Any]:
    """Resolve ``shm_allreduce.py`` plus split ``csrc/`` or inline ``_CPP_SOURCE``/``_CUDA_SOURCE``."""
    rel_py = "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    py_path = candidate_dir / rel_py
    py_text = py_path.read_text(encoding="utf-8")
    tree = ast.parse(py_text, filename=rel_py)

    module_consts: dict[str, int] = {}
    const_lines: dict[str, int] = {}
    inline_strings: dict[str, tuple[str, int]] = {}

    for node in tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name = node.target.id
            val_node = node.value
        if target_name and val_node is not None:
            int_val = _eval_int_expr(val_node, module_consts)
            if int_val is not None:
                module_consts[target_name] = int_val
                const_lines[target_name] = node.lineno
            elif isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                inline_strings[target_name] = (val_node.value, node.lineno)

    rel_cpp_split = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce.cpp"
    cpp_split_path = candidate_dir / rel_cpp_split
    if cpp_split_path.is_file():
        cpp_src: str | None = cpp_split_path.read_text(encoding="utf-8")
        rel_cpp = rel_cpp_split
        cpp_line_offset = 0
    elif "_CPP_SOURCE" in inline_strings:
        cpp_src, cpp_assign_line = inline_strings["_CPP_SOURCE"]
        rel_cpp = rel_py
        cpp_line_offset = cpp_assign_line - 1
    else:
        cpp_src = None
        rel_cpp = rel_cpp_split
        cpp_line_offset = 0

    rel_cu_split = "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu"
    cu_split_path = candidate_dir / rel_cu_split
    if cu_split_path.is_file():
        cu_src: str | None = cu_split_path.read_text(encoding="utf-8")
        rel_cu = rel_cu_split
        cu_line_offset = 0
    elif "_CUDA_SOURCE" in inline_strings:
        cu_src, cu_assign_line = inline_strings["_CUDA_SOURCE"]
        rel_cu = rel_py
        cu_line_offset = cu_assign_line - 1
    else:
        cu_src = None
        rel_cu = rel_cu_split
        cu_line_offset = 0

    shm_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "HostMappedShmAllReduce":
            shm_cls = node
            break

    return {
        "py_path": py_path,
        "rel_py": rel_py,
        "py_text": py_text,
        "tree": tree,
        "shm_cls": shm_cls,
        "module_consts": module_consts,
        "const_lines": const_lines,
        "cpp_src": cpp_src,
        "rel_cpp": rel_cpp,
        "cpp_line_offset": cpp_line_offset,
        "cu_src": cu_src,
        "rel_cu": rel_cu,
        "cu_line_offset": cu_line_offset,
    }


def _parse_py_can_fuse_strict(py_text: str, shm_cls: ast.ClassDef, rel_py: str) -> tuple[dict[str, Any] | None, str | None]:
    fn_node: ast.FunctionDef | None = None
    has_pxb_init = False
    for item in shm_cls.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "_init_pxb_ipc":
                has_pxb_init = True
            elif item.name == "can_fuse_add_rmsnorm":
                fn_node = item

    if fn_node is None:
        return None, f"{rel_py}:{shm_cls.lineno} missing HostMappedShmAllReduce.can_fuse_add_rmsnorm"

    fn_src = ast.get_source_segment(py_text, fn_node) or ""
    anchor = f"{rel_py}:{fn_node.lineno}"

    m_vpr = re.search(r"launch_threads\s+or\s+vecs_per_row\s*>\s*(\d+)", fn_src)
    if m_vpr is None:
        return None, f"{anchor} cannot parse max vecs_per_row cap in can_fuse_add_rmsnorm"
    max_vecs_per_row = int(m_vpr.group(1))

    has_small_pxb = False
    blocks_lo = -1
    blocks_hi = -1
    small_vecs_cap = -1
    small_eff_blocks = -1

    if "small_pxb" in fn_src or "eff_blocks" in fn_src:
        m_range = re.search(
            r"small_pxb\s*=\s*\(?self\._pxb_enabled\s+and\s+(\d+)\s*<=\s*self\.blocks\s*<=\s*(\d+)\s+and\s+num_vecs\s*<=\s*(\d+)\)?",
            fn_src,
        )
        m_eq = re.search(
            r"small_pxb\s*=\s*\(?self\._pxb_enabled\s+and\s+self\.blocks\s*==\s*(\d+)\s+and\s+num_vecs\s*<=\s*(\d+)\)?",
            fn_src,
        )
        m_eff = re.search(
            r"eff_blocks\s*=\s*(\d+)\s+if\s+small_pxb\s+else\s+self\.blocks",
            fn_src,
        )
        if m_eff is None or (m_range is None and m_eq is None):
            return None, f"{anchor} unparseable small_pxb/eff_blocks expression in can_fuse_add_rmsnorm"
        has_small_pxb = True
        small_eff_blocks = int(m_eff.group(1))
        if m_range is not None:
            blocks_lo = int(m_range.group(1))
            blocks_hi = int(m_range.group(2))
            small_vecs_cap = int(m_range.group(3))
        else:
            assert m_eq is not None
            blocks_lo = int(m_eq.group(1))
            blocks_hi = blocks_lo
            small_vecs_cap = int(m_eq.group(2))

    div_var: str | None = None
    if re.search(r"rows\s*<\s*eff_blocks\s+and\s*\(?\s*eff_blocks\s*%\s*rows\s*\)?\s*!=\s*0", fn_src):
        div_var = "py_eff_blocks"
    elif re.search(r"rows\s*<\s*self\.blocks\s+and\s*\(?\s*self\.blocks\s*%\s*rows\s*\)?\s*!=\s*0", fn_src):
        div_var = "blocks"
    elif re.search(r"%\s*rows\b|\brows\s*%", fn_src):
        return None, f"{anchor} unrecognized rows divisibility guard in can_fuse_add_rmsnorm"

    has_world_mod = bool(
        re.search(
            r"(?:num_vecs|rows\s*\*\s*vecs_per_row)\s*>\s*self\.one_shot_max_vecs\s+and\s*\(?\s*vecs_per_row\s*%\s*self\.world_size\s*\)?\s*!=\s*0",
            fn_src,
        )
    )

    return (
        {
            "anchor": anchor,
            "has_pxb_init": has_pxb_init,
            "has_small_pxb": has_small_pxb,
            "blocks_lo": blocks_lo,
            "blocks_hi": blocks_hi,
            "small_vecs_cap": small_vecs_cap,
            "small_eff_blocks": small_eff_blocks,
            "max_vecs_per_row": max_vecs_per_row,
            "div_var": div_var,
            "has_world_mod": has_world_mod,
        },
        None,
    )


def _parse_cpp_fused_ar_strict(
    cpp_src: str | None,
    *,
    has_pxb_init: bool,
    rel_cpp: str,
    line_offset: int,
) -> tuple[dict[str, Any] | None, str | None]:
    if cpp_src is None:
        return None, f"{rel_cpp}:1 missing C++ AllReduce launcher source"
    fn_name = (
        "launch_shm_v5_pxb_allreduce_add_rmsnorm"
        if has_pxb_init
        else "launch_shm_v5_allreduce_add_rmsnorm"
    )
    extracted = _extract_c_fn_body(cpp_src, fn_name)
    if extracted is None:
        return None, f"{rel_cpp}:1 missing C++ function {fn_name}"
    fn_body, rel_line = extracted
    anchor = f"{rel_cpp}:{line_offset + rel_line}"

    m_vpr = re.search(r"TORCH_CHECK\(\s*vecs_per_row\s*<=\s*(\d+)", fn_body)
    if m_vpr is None:
        return None, f"{anchor} missing TORCH_CHECK(vecs_per_row <= ...) in {fn_name}"
    max_vecs_per_row = int(m_vpr.group(1))

    has_small_pxb = False
    blocks_lo = -1
    blocks_hi = -1
    small_vecs_cap = -1
    small_eff_blocks = -1

    if "eff_blocks" in fn_body:
        m_range = re.search(
            r"eff_blocks\s*=\s*\(\s*my_hbm_ptr\s*!=\s*0\s*&&\s*blocks\s*>=\s*(\d+)\s*&&\s*blocks\s*<=\s*(\d+)\s*&&\s*(?:rows\s*\*\s*vecs_per_row|num_vecs)\s*<=\s*(\d+)\s*\)\s*\?\s*(\d+)\s*:\s*blocks",
            fn_body,
        )
        m_eq = re.search(
            r"eff_blocks\s*=\s*\(\s*my_hbm_ptr\s*!=\s*0\s*&&\s*blocks\s*==\s*(\d+)\s*&&\s*(?:rows\s*\*\s*vecs_per_row|num_vecs)\s*<=\s*(\d+)\s*\)\s*\?\s*(\d+)\s*:\s*blocks",
            fn_body,
        )
        if m_range is None and m_eq is None:
            return None, f"{anchor} unparseable eff_blocks definition in {fn_name}"
        has_small_pxb = True
        if m_range is not None:
            blocks_lo = int(m_range.group(1))
            blocks_hi = int(m_range.group(2))
            small_vecs_cap = int(m_range.group(3))
            small_eff_blocks = int(m_range.group(4))
        else:
            assert m_eq is not None
            blocks_lo = int(m_eq.group(1))
            blocks_hi = blocks_lo
            small_vecs_cap = int(m_eq.group(2))
            small_eff_blocks = int(m_eq.group(3))

    if re.search(r"if\s*\(\s*rows\s*<\s*eff_blocks\s*\)\s*\{\s*TORCH_CHECK\(\s*eff_blocks\s*%\s*rows\s*==\s*0", fn_body):
        div_var: str | None = "cpp_eff_blocks"
    elif re.search(r"if\s*\(\s*rows\s*<\s*blocks\s*\)\s*\{\s*TORCH_CHECK\(\s*blocks\s*%\s*rows\s*==\s*0", fn_body):
        div_var = "blocks"
    elif re.search(r"if\s*\(\s*rows\s*<\s*eff_blocks\s*\)\s*\{\s*TORCH_CHECK\(\s*blocks\s*%\s*rows\s*==\s*0", fn_body):
        div_var = "blocks"
    elif "% rows" in fn_body:
        return None, f"{anchor} unrecognized rows divisibility TORCH_CHECK in {fn_name}"
    else:
        div_var = None

    requires_world_mod = bool(
        re.search(
            r"if\s*\(\s*(?:rows\s*\*\s*vecs_per_row|num_vecs)\s*>\s*one_shot_max_vecs\s*\)\s*\{\s*TORCH_CHECK\(\s*vecs_per_row\s*%\s*world_size\s*==\s*0",
            fn_body,
        )
    )

    return (
        {
            "anchor": anchor,
            "fn_name": fn_name,
            "has_small_pxb": has_small_pxb,
            "blocks_lo": blocks_lo,
            "blocks_hi": blocks_hi,
            "small_vecs_cap": small_vecs_cap,
            "small_eff_blocks": small_eff_blocks,
            "max_vecs_per_row": max_vecs_per_row,
            "div_var": div_var,
            "requires_world_mod": requires_world_mod,
        },
        None,
    )


def _parse_cu_launcher_strict(
    cu_src: str | None,
    fn_name: str,
    *,
    rel_cu: str,
    line_offset: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse ``small_pxb`` and ``launch_blocks`` (under default ``pxb_bfp=0``, ``ar_cta_done_ptr=0``)."""
    if cu_src is None:
        return None, f"{rel_cu}:1 missing CUDA launcher source"
    extracted = _extract_c_fn_body(cu_src, fn_name)
    if extracted is None:
        return None, f"{rel_cu}:1 missing CUDA function {fn_name}"
    fn_body, rel_line = extracted
    anchor = f"{rel_cu}:{line_offset + rel_line}"

    if "small_pxb" not in fn_body and "launch_blocks" not in fn_body:
        return (
            {
                "anchor": anchor,
                "fn_name": fn_name,
                "has_small_pxb": False,
                "blocks_lo": -1,
                "blocks_hi": -1,
                "small_vecs_cap": -1,
                "small_launch_blocks": -1,
            },
            None,
        )

    small_lim_default: int | None = None
    small_lim_bfp1: int | None = None
    m_lim = re.search(
        r"small_lim\s*=\s*\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*(\d+)\s*:\s*(\d+)\s*;",
        fn_body,
    )
    if m_lim is not None:
        # group(1) = pxb_bfp == 1 branch cap; group(2) = pxb_bfp != 1 (default) cap.
        # Both must be modeled: the two CUDA launchers (fused + AR) MUST agree on
        # both branches, or the pxb_bfp=1 path diverges (historical g0010 lockstep
        # crash was a fused-vs-AR cap mismatch).
        small_lim_bfp1 = int(m_lim.group(1))
        small_lim_default = int(m_lim.group(2))

    m_sp_range = re.search(
        r"small_pxb\s*=\s*\(\s*(?:ar_cta_done_ptr\s*==\s*0\s*&&\s*)?my_hbm_ptr\s*!=\s*0\s*&&\s*blocks\s*>=\s*(\d+)\s*&&\s*blocks\s*<=\s*(\d+)\s*&&\s*num_vecs\s*<=\s*(\d+|small_lim)\s*\)\s*;",
        fn_body,
    )
    m_sp_eq = re.search(
        r"small_pxb\s*=\s*\(\s*(?:ar_cta_done_ptr\s*==\s*0\s*&&\s*)?my_hbm_ptr\s*!=\s*0\s*&&\s*blocks\s*==\s*(\d+)\s*&&\s*num_vecs\s*<=\s*(\d+|small_lim)\s*\)\s*;",
        fn_body,
    )
    m_lb = re.search(
        r"launch_blocks\s*=\s*small_pxb\s*\?\s*(\d+)\s*:\s*blocks\s*;",
        fn_body,
    )
    if m_lb is None or (m_sp_range is None and m_sp_eq is None):
        return None, f"{anchor} unparseable small_pxb/launch_blocks in {fn_name}"

    if m_sp_range is not None:
        blocks_lo = int(m_sp_range.group(1))
        blocks_hi = int(m_sp_range.group(2))
        cap_tok = m_sp_range.group(3)
    else:
        assert m_sp_eq is not None
        blocks_lo = int(m_sp_eq.group(1))
        blocks_hi = blocks_lo
        cap_tok = m_sp_eq.group(2)

    if cap_tok == "small_lim":
        if small_lim_default is None:
            return None, f"{anchor} small_lim referenced without parseable definition in {fn_name}"
        small_vecs_cap = small_lim_default
    else:
        small_vecs_cap = int(cap_tok)

    return (
        {
            "anchor": anchor,
            "fn_name": fn_name,
            "has_small_pxb": True,
            "blocks_lo": blocks_lo,
            "blocks_hi": blocks_hi,
            "small_vecs_cap": small_vecs_cap,
            "small_launch_blocks": int(m_lb.group(1)),
            "small_lim_bfp1": small_lim_bfp1,
            "small_lim_bfp0": small_lim_default,
        },
        None,
    )


# ---------------------------------------------------------------------------
# Clause 1: Static PXB Ring Byte Bound & TP=8 Consensus (Exact AST Eval)
# ---------------------------------------------------------------------------

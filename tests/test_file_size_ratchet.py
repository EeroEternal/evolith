# Copyright (c) 2026 evolith Contributors
# SPDX-License-Identifier: MIT

"""Deterministic <1s file-size ratchet guard for Evolith (EeroEternal/evolith#240).

Enforces three invariants across `src/`, `scripts/`, `tools/`, and `tests/`:
1. `[Evolith-Size-01]` Non-grandfathered source files MUST stay `<= 1,500` lines
   and test files MUST stay `<= 2,000` lines.
2. `[Evolith-Size-02]` Grandfathered oversized files in `OVERSIZED_FILE_HIGH_WATER_MARKS`
   MUST NOT grow above their recorded high-water mark (monotonically non-increasing).
3. `[Evolith-Size-03]` Stale allowlist entries (deleted files, caps `<= default cap`,
   or files that have shrunk to `<= default cap`) MUST be removed to tighten the ratchet.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC_MAX_LINES: int = 1500
TEST_MAX_LINES: int = 2000

EXCLUDED_PATH_PARTS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules", "target", "third_party"}
)

SCAN_GLOBS: tuple[str, ...] = (
    "src/**/*.py",
    "scripts/**/*.py",
    "tools/**/*.py",
    "tests/**/*.py",
)

# High-water-mark allowlist for existing oversized files (EeroEternal/evolith#240).
# Values may only shrink or be deleted once a file drops to <= SRC_MAX_LINES / TEST_MAX_LINES.
OVERSIZED_FILE_HIGH_WATER_MARKS: dict[str, int] = {
    "src/evolith/core/formal_replay.py": 1710,
    "src/evolith/core/knowledge_packs.py": 1857,
    "src/evolith/core/promotion_ledger.py": 3309,
    "src/evolith/formal/tensorlean.py": 1643,
    "src/evolith/formal/triton_audit.py": 2426,
    "src/evolith/lab/qwen4_megakernel_worker.py": 3704,
    "src/evolith/workbench/worker_pool.py": 1694,
    "src/evolith/xengine/archive.py": 2085,
    "src/evolith/xengine/formal_verifier.py": 3207,
    "src/evolith/xengine/gates.py": 2999,
    "src/evolith/xengine/graph_ir.py": 2138,
    "src/evolith/xengine/loop.py": 3143,
    "src/evolith/xengine/profiling.py": 2052,
    "tests/test_lachesis_phase2_gates_confinement_certs.py": 2210,
    "tests/test_lachesis_phase3_triton_sealkv_clc.py": 2346,
}


def is_test_source_path(rel_path: str) -> bool:
    return rel_path.startswith("tests/")


def collect_repo_line_counts(repo_root: Path = REPO_ROOT) -> dict[str, int]:
    """Scan all governed Python source/test files under `repo_root` without requiring `.git`."""
    counts: dict[str, int] = {}
    for pattern in SCAN_GLOBS:
        for path in sorted(repo_root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if any(part in EXCLUDED_PATH_PARTS for part in Path(rel).parts):
                continue
            counts[rel] = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    return counts


def scan_file_size_ratchet(
    line_counts: dict[str, int],
    *,
    allowlist: dict[str, int],
    src_max_lines: int = SRC_MAX_LINES,
    test_max_lines: int = TEST_MAX_LINES,
    is_test_path: Callable[[str], bool] = is_test_source_path,
) -> list[str]:
    """Return all file-size ratchet violations with 3-part actionable fix messages."""
    violations: list[str] = []

    for rel_path, actual_lines in sorted(line_counts.items()):
        kind = "test" if is_test_path(rel_path) else "src"
        default_cap = test_max_lines if kind == "test" else src_max_lines
        if rel_path in allowlist:
            hwm = allowlist[rel_path]
            if actual_lines > hwm:
                violations.append(
                    f"[Evolith-Size-02] {rel_path}: {actual_lines} lines exceeds grandfathered "
                    f"high-water mark {hwm} "
                    "| oversized modules must shrink monotonically under evolith#240 "
                    "| Fix: extract cohesive helpers or submodules instead of growing this file "
                    "(never raise its allowlist high-water mark)."
                )
        elif actual_lines > default_cap:
            violations.append(
                f"[Evolith-Size-01] {rel_path}: {actual_lines} lines exceeds {kind} cap "
                f"{default_cap} "
                "| prevents new monolithic modules from accumulating "
                "| Fix: split into focused submodules (re-exporting via `__init__.py` if needed) "
                "so each file stays within the cap."
            )

    for rel_path, hwm in sorted(allowlist.items()):
        kind = "test" if is_test_path(rel_path) else "src"
        default_cap = test_max_lines if kind == "test" else src_max_lines
        if hwm <= default_cap:
            violations.append(
                f"[Evolith-Size-03] {rel_path}: allowlist cap {hwm} <= default {kind} cap "
                f"{default_cap} "
                "| files within the default cap do not belong in the oversized allowlist "
                "| Fix: remove this entry from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )
            continue
        actual_lines = line_counts.get(rel_path)
        if actual_lines is None:
            violations.append(
                f"[Evolith-Size-03] {rel_path}: allowlisted file no longer exists "
                "| stale allowlist entries weaken the ratchet "
                "| Fix: remove this deleted/moved path from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )
        elif actual_lines <= default_cap:
            violations.append(
                f"[Evolith-Size-03] {rel_path}: shrunk to {actual_lines} lines (<= {default_cap}) "
                "| ratchet must tighten permanently once a file drops within cap "
                "| Fix: remove this entry from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )

    return violations


def test_repo_file_sizes_obey_ratchet() -> None:
    line_counts = collect_repo_line_counts(REPO_ROOT)
    assert line_counts, "expected governed Python files under repo root"
    violations = scan_file_size_ratchet(
        line_counts,
        allowlist=OVERSIZED_FILE_HIGH_WATER_MARKS,
    )
    assert not violations, "\n".join(violations)


def test_file_size_ratchet_unit_invariants() -> None:
    allowlist = {
        "src/evolith/xengine/big.py": 2200,
        "tests/test_big.py": 2500,
    }

    # 1) Clean repo and valid shrinkage above cap pass.
    ok_counts = {
        "src/evolith/xengine/small.py": 400,
        "src/evolith/xengine/big.py": 1900,
        "tests/test_small.py": 1999,
        "tests/test_big.py": 2500,
    }
    assert scan_file_size_ratchet(ok_counts, allowlist=allowlist) == []

    # 2) New oversized src/test files fail Size-01.
    v_new = scan_file_size_ratchet(
        {
            **ok_counts,
            "src/evolith/xengine/new_monolith.py": 1501,
            "tests/test_new_monolith.py": 2001,
        },
        allowlist=allowlist,
    )
    assert len(v_new) == 2
    assert all("[Evolith-Size-01]" in msg and "| Fix:" in msg for msg in v_new)

    # 3) Growing a grandfathered file by +1 line fails Size-02.
    v_grow = scan_file_size_ratchet(
        {**ok_counts, "src/evolith/xengine/big.py": 2201},
        allowlist=allowlist,
    )
    assert len(v_grow) == 1
    assert "[Evolith-Size-02]" in v_grow[0]

    # 4) Deleting or shrinking a grandfathered file <= cap fails Size-03 (forces ratchet tightening).
    v_stale = scan_file_size_ratchet(
        {
            "src/evolith/xengine/big.py": 1500,
        },
        allowlist={
            **allowlist,
            "src/evolith/xengine/bad_cap.py": 1400,
        },
    )
    assert len(v_stale) == 3
    assert all("[Evolith-Size-03]" in msg and "| Fix:" in msg for msg in v_stale)

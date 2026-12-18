"""Static AST guardrails for SM120 & 810E SAIL runner performance-invariance contracts.

Enforces cross-backend decode-graph / sampling orthogonality:
- Decode CUDA/PPU Graph eligibility (`use_decode_graph`, `use_short_decode_graph`,
  `use_long_decode_graph`) and direct decode-graph `.replay()` branches MUST NOT
  depend on stochastic sampling or logit-mask flags (`STEP_FLAG_SAMPLING`,
  `STEP_FLAG_LOGIT_MASK`, `is_sampling`, `is_logit_mask`, `need_stochastic_path`,
  or any variable transitively tainted by them).
- Prevents silent 5x-9x Eager Python regressions when `temperature > 0` (first
  observed on 810E `qwen4_exp_sail.py` prior to static `local_logits_buf` capture).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

_SAMPLING_TAINT_SEEDS: frozenset[str] = frozenset(
    {
        "STEP_FLAG_SAMPLING",
        "STEP_FLAG_LOGIT_MASK",
        "is_sampling",
        "is_logit_mask",
        "need_stochastic_path",
        "has_sampling",
        "use_sampling",
    }
)
_DECODE_GRAPH_GATE_VARS: frozenset[str] = frozenset(
    {
        "use_decode_graph",
        "use_short_decode_graph",
        "use_long_decode_graph",
        "can_use_decode_graph",
        "decode_graph_ok",
    }
)


def _referenced_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
    return names


def _body_contains_decode_graph_replay(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "replay"
            ):
                chain = ast.unparse(node.func.value)
                if "decode" in chain or "active_graphs" in chain:
                    return True
    return False


def scan_decode_graph_sampling_orthogonality(
    source: str, rel_path: str
) -> list[tuple[str, str]]:
    """Return list of `(anchor, message)` violations in `source`."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[tuple[str, str]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        tainted: set[str] = set(_SAMPLING_TAINT_SEEDS)
        assign_nodes: list[tuple[str, ast.AST, int]] = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assign_nodes.append((tgt.id, node.value, node.lineno))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.value is not None:
                    assign_nodes.append((node.target.id, node.value, node.lineno))

        changed = True
        while changed:
            changed = False
            for var_name, rhs, _lineno in assign_nodes:
                if var_name in _DECODE_GRAPH_GATE_VARS or var_name in tainted:
                    continue
                if _referenced_names(rhs) & tainted:
                    tainted.add(var_name)
                    changed = True

        for var_name, rhs, lineno in assign_nodes:
            if var_name in _DECODE_GRAPH_GATE_VARS:
                hits = sorted(_referenced_names(rhs) & tainted)
                if hits:
                    violations.append(
                        (
                            f"{rel_path}:{lineno}",
                            f"`{var_name}` depends on sampling/mask flag(s) {hits}; "
                            "keep decode CUDA/PPU Graph active and run stochastic sampling post-replay",
                        )
                    )

        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                hits = sorted(_referenced_names(node.test) & tainted)
                if hits and _body_contains_decode_graph_replay(node.body):
                    violations.append(
                        (
                            f"{rel_path}:{node.lineno}",
                            f"decode graph `.replay()` gated by sampling/mask condition {hits}",
                        )
                    )
    return violations


def verify_decode_graph_sampling_orthogonality(
    candidate_dir: Path,
    *,
    clause_cls: type[Any],
) -> Any:
    """Formal AST clause ensuring SM120 & 810E SAIL runners keep decode graphs orthogonal to sampling."""
    models_dir = candidate_dir / "worker/xengine_worker/models"
    if not models_dir.is_dir():
        return clause_cls(
            clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
            pillar="PerformanceInvariance",
            method="python_ast_taint",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            detail="Candidate tree has no worker/xengine_worker/models directory",
        )

    py_files = sorted(models_dir.rglob("*.py"))
    if not py_files:
        return clause_cls(
            clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
            pillar="PerformanceInvariance",
            method="python_ast_taint",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            detail="No model runner modules found under worker/xengine_worker/models",
        )

    anchored: list[str] = []
    violations: list[tuple[str, str]] = []
    parse_errors: list[str] = []
    for path in py_files:
        rel = path.relative_to(candidate_dir).as_posix()
        try:
            src = path.read_text(encoding="utf-8")
            hits = scan_decode_graph_sampling_orthogonality(src, rel)
        except SyntaxError as exc:
            parse_errors.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        except OSError as exc:
            parse_errors.append(f"{rel}: OSError: {exc}")
            continue
        anchored.append(f"{rel}:1")
        violations.extend(hits)

    if parse_errors:
        return clause_cls(
            clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
            pillar="PerformanceInvariance",
            method="python_ast_taint",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=anchored or ["worker/xengine_worker/models:1"],
            counterexample="; ".join(parse_errors[:3]),
        )

    if violations:
        return clause_cls(
            clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
            pillar="PerformanceInvariance",
            method="python_ast_taint",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=[a for a, _ in violations[:8]],
            explored_states=len(py_files),
            counterexample="; ".join(f"{a}: {msg}" for a, msg in violations[:4]),
        )

    return clause_cls(
        clause_id="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY",
        pillar="PerformanceInvariance",
        method="python_ast_taint",
        enforced=True,
        verdict="PASS",
        passed=True,
        anchored_sites=anchored,
        explored_states=len(py_files),
        detail=(
            f"Verified {len(py_files)} model runner module(s) keep decode CUDA/PPU Graph "
            "replay orthogonal to STEP_FLAG_SAMPLING / STEP_FLAG_LOGIT_MASK"
        ),
    )


_SAMPLER_FASTPATH_HINTS: frozenset[str] = frozenset(
    {
        "no_truncation_hint",
        "max_top_k_hint",
        "skip_sort",
        "use_gumbel_max",
    }
)


def _is_torch_sort_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "sort"
    )


def scan_sampler_unconditional_full_sort(
    source: str, rel_path: str
) -> list[tuple[str, str]]:
    """Verify `torch.sort` in `sample_tp8_logits` is guarded by a fast-path hint.

    Prevents silent regressions where `temperature > 0, top_p = 1.0, top_k <= 0`
    unconditionally sorts the entire 248K vocabulary on every decode step.
    """
    tree = ast.parse(source, filename=rel_path)
    violations: list[tuple[str, str]] = []

    def _visit_stmts(stmts: list[ast.stmt], guarded: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                test_names = _referenced_names(stmt.test)
                branch_guarded = guarded or bool(test_names & _SAMPLER_FASTPATH_HINTS)
                _visit_stmts(stmt.body, branch_guarded)
                _visit_stmts(stmt.orelse, branch_guarded)
                continue
            for sub in ast.walk(stmt):
                if _is_torch_sort_call(sub) and not guarded:
                    lineno = getattr(sub, "lineno", getattr(stmt, "lineno", 1))
                    violations.append(
                        (
                            f"{rel_path}:{lineno}",
                            "unconditional `.sort(...)` in sampler without `no_truncation_hint` "
                            "or `max_top_k_hint` fast-path guard",
                        )
                    )

    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) and fn.name == "sample_tp8_logits":
            _visit_stmts(fn.body, guarded=False)
    return violations


def verify_sampler_unconditional_full_sort(
    candidate_dir: Path,
    *,
    clause_cls: type[Any],
) -> Any:
    """Formal AST clause preventing unconditional full-vocabulary `torch.sort` in `sampler.py`."""
    sampler_path = candidate_dir / "worker/xengine_worker/sampler.py"
    if not sampler_path.is_file():
        return clause_cls(
            clause_id="STATIC_SAMPLER_NO_UNCONDITIONAL_FULL_SORT",
            pillar="PerformanceInvariance",
            method="python_ast_guard",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            detail="Candidate tree has no worker/xengine_worker/sampler.py",
        )

    rel = sampler_path.relative_to(candidate_dir).as_posix()
    try:
        src = sampler_path.read_text(encoding="utf-8")
        violations = scan_sampler_unconditional_full_sort(src, rel)
    except (SyntaxError, OSError) as exc:
        return clause_cls(
            clause_id="STATIC_SAMPLER_NO_UNCONDITIONAL_FULL_SORT",
            pillar="PerformanceInvariance",
            method="python_ast_guard",
            enforced=True,
            verdict="INCONCLUSIVE_PARSE_ERROR",
            passed=False,
            anchored_sites=[f"{rel}:1"],
            counterexample=str(exc),
        )

    if violations:
        return clause_cls(
            clause_id="STATIC_SAMPLER_NO_UNCONDITIONAL_FULL_SORT",
            pillar="PerformanceInvariance",
            method="python_ast_guard",
            enforced=True,
            verdict="VIOLATION",
            passed=False,
            anchored_sites=[a for a, _ in violations[:4]],
            explored_states=1,
            counterexample="; ".join(f"{a}: {msg}" for a, msg in violations[:4]),
        )

    return clause_cls(
        clause_id="STATIC_SAMPLER_NO_UNCONDITIONAL_FULL_SORT",
        pillar="PerformanceInvariance",
        method="python_ast_guard",
        enforced=True,
        verdict="PASS",
        passed=True,
        anchored_sites=[f"{rel}:1"],
        explored_states=1,
        detail=(
            "Verified worker/xengine_worker/sampler.py guards full-vocabulary `.sort(...)` "
            "behind a host-known fast-path hint (`no_truncation_hint` / `max_top_k_hint`)"
        ),
    )

"""Tests for SM120 & 810E SAIL decode-graph/sampling orthogonality and metamorphic trace gates."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

import evolith.xengine.formal_verifier as fv
from evolith.xengine.formal_verifier import ClauseResult, FormalVerificationError
from evolith.xengine.sail_guards import (
    scan_decode_graph_sampling_orthogonality,
    verify_decode_graph_sampling_orthogonality,
)
from evolith.xengine.trace_conformance import TraceConformanceError, verify_trace_conformance


def test_static_decode_graph_sampling_orthogonality_catches_qwen4_bug_and_passes_fixed_tree(
    tmp_path: Path,
) -> None:
    fv._FORMAL_VERIFICATION_CACHE.clear()
    # 1. Empty tree without worker/xengine_worker/models -> NOT_APPLICABLE
    empty_tree = tmp_path / "empty"
    empty_tree.mkdir()
    na = verify_decode_graph_sampling_orthogonality(empty_tree, clause_cls=ClauseResult)
    assert na.verdict == "NOT_APPLICABLE" and na.passed

    # 2. Historical Qwen3.8-Flash-Next regression (not need_stochastic_path) -> VIOLATION
    buggy_tree = tmp_path / "buggy_qwen"
    models_dir = buggy_tree / "worker/xengine_worker/models"
    models_dir.mkdir(parents=True)
    (models_dir / "qwen4_exp_sail.py").write_text(
        textwrap.dedent(
            """
            def launch(self, flags, is_decode, bucket, active_graphs):
                is_sampling = bool(flags & STEP_FLAG_SAMPLING)
                is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
                need_stochastic_path = is_sampling or is_logit_mask
                use_decode_graph = (
                    is_decode
                    and self.decode_graph_enabled
                    and not need_stochastic_path
                    and bucket in active_graphs
                )
                if use_decode_graph:
                    active_graphs[bucket].replay()
            """
        ),
        encoding="utf-8",
    )
    bad = verify_decode_graph_sampling_orthogonality(buggy_tree, clause_cls=ClauseResult)
    assert bad.verdict == "VIOLATION" and not bad.passed
    assert any("qwen4_exp_sail.py:" in a for a in bad.anchored_sites)
    assert "need_stochastic_path" in str(bad.counterexample)

    # Full run_formal_verification MUST reject the buggy runner even on SAIL trees without shm_allreduce.
    with pytest.raises(FormalVerificationError, match="STATIC_DECODE_GRAPH_SAMPLING_ORTHOGONALITY"):
        fv.run_formal_verification(buggy_tree)

    # 3. Transitive alias & direct replay guard -> VIOLATION
    aliased_src = textwrap.dedent(
        """
        def launch(self, flags, bucket):
            s = bool(flags & STEP_FLAG_SAMPLING)
            stoch = s
            if not stoch:
                self.decode_graphs[bucket].replay()
        """
    )
    hits = scan_decode_graph_sampling_orthogonality(aliased_src, "worker/xengine_worker/models/aliased.py")
    assert len(hits) == 1 and "stoch" in hits[0][1]

    # 4. Fixed runner (graph replay stays active, stochastic sampling runs post-replay) -> PASS
    (models_dir / "qwen4_exp_sail.py").write_text(
        textwrap.dedent(
            """
            def launch(self, flags, is_decode, bucket, active_graphs):
                # Comment mentioning `not need_stochastic_path` must not fool AST check
                is_sampling = bool(flags & STEP_FLAG_SAMPLING)
                is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
                need_stochastic_path = is_sampling or is_logit_mask
                use_decode_graph = (
                    is_decode
                    and self.decode_graph_enabled
                    and bucket in active_graphs
                )
                if use_decode_graph:
                    active_graphs[bucket].replay()
                    if need_stochastic_path:
                        self._apply_stochastic_sampling()
            """
        ),
        encoding="utf-8",
    )
    ok = verify_decode_graph_sampling_orthogonality(buggy_tree, clause_cls=ClauseResult)
    assert ok.verdict == "PASS" and ok.passed
    rep = fv.run_formal_verification(buggy_tree)
    assert rep.passed and rep.gate_verdict == "CLOSED"
    fv._FORMAL_VERIFICATION_CACHE.clear()


def test_trace_sampling_graph_metamorphic_clause(tmp_path: Path) -> None:
    def _base_parity() -> dict[str, object]:
        return {
            "triton_recompilations": 0,
            "chunked_schedule": {
                "chunked_prefill_steps": 4,
                "decode_steps_with_partial_prefill": 3,
            },
            "cases": [
                {
                    "name": "prime_squares_table",
                    "single_match": {"exact_token_match_rate": 1.0},
                    "batched_match": {"exact_token_match_rate": 1.0},
                    "chunked_match": {"exact_token_match_rate": 1.0},
                }
            ],
        }

    # 1. Greedy-only trace -> NOT_APPLICABLE (backward compatible)
    p_greedy = tmp_path / "parity_greedy.json"
    p_greedy.write_text(json.dumps(_base_parity()), encoding="utf-8")
    r_greedy = verify_trace_conformance(p_greedy, raise_on_failure=True)
    cl_g = next(c for c in r_greedy.clauses if c.clause_id == "TRACE_SAMPLING_GRAPH_METAMORPHIC")
    assert cl_g.verdict == "NOT_APPLICABLE" and cl_g.passed

    # 2. Sampling preserves 100% decode graph hit rate and zero redundant argmax -> CONFORMANT
    p_ok = tmp_path / "parity_ok.json"
    d_ok = _base_parity()
    d_ok["sampling_exec_audit"] = {
        "greedy_decode_graph_hit_rate": 1.0,
        "sampling_decode_graph_hit_rate": 1.0,
        "redundant_argmax_calls_on_sampling": 0,
    }
    p_ok.write_text(json.dumps(d_ok), encoding="utf-8")
    r_ok = verify_trace_conformance(p_ok, raise_on_failure=True)
    cl_ok = next(c for c in r_ok.clauses if c.clause_id == "TRACE_SAMPLING_GRAPH_METAMORPHIC")
    assert cl_ok.verdict == "CONFORMANT" and cl_ok.passed

    # 3. Temp>0 silently falls back to Eager (0% vs 100% graph hit rate) -> VIOLATION
    p_drop = tmp_path / "parity_drop.json"
    d_drop = _base_parity()
    d_drop["sampling_exec_audit"] = {
        "greedy_decode_graph_hit_rate": 1.0,
        "sampling_decode_graph_hit_rate": 0.0,
        "redundant_argmax_calls_on_sampling": 0,
    }
    p_drop.write_text(json.dumps(d_drop), encoding="utf-8")
    with pytest.raises(TraceConformanceError, match="TRACE_SAMPLING_GRAPH_METAMORPHIC"):
        verify_trace_conformance(p_drop, raise_on_failure=True)

    # 4. Redundant gather_top2 argmax call executed on stochastic sampling step -> VIOLATION
    p_red = tmp_path / "parity_redundant.json"
    d_red = _base_parity()
    d_red["sampling_exec_audit"] = {
        "greedy_decode_graph_hit_rate": 1.0,
        "sampling_decode_graph_hit_rate": 1.0,
        "redundant_argmax_calls_on_sampling": 12,
    }
    p_red.write_text(json.dumps(d_red), encoding="utf-8")
    with pytest.raises(TraceConformanceError, match="Redundant argmax collective calls"):
        verify_trace_conformance(p_red, raise_on_failure=True)


def test_sail_guard_taint_seeds_match_canonical_xengine_contract() -> None:
    """Guard against cross-repo drift between evolith sail_guards and xengine AST guards (Issue #60 AN-4a)."""
    import ast

    from evolith.xengine.sail_guards import _DECODE_GRAPH_GATE_VARS, _SAMPLING_TAINT_SEEDS

    expected_seeds = frozenset(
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
    expected_gates = frozenset(
        {
            "use_decode_graph",
            "use_short_decode_graph",
            "use_long_decode_graph",
            "can_use_decode_graph",
            "decode_graph_ok",
        }
    )
    assert _SAMPLING_TAINT_SEEDS == expected_seeds
    assert _DECODE_GRAPH_GATE_VARS == expected_gates

    sibling_xengine_guard = (
        Path(__file__).resolve().parents[2]
        / "xengine"
        / "worker"
        / "tests"
        / "test_hotpath_ast_guards.py"
    )
    if sibling_xengine_guard.is_file():
        tree = ast.parse(sibling_xengine_guard.read_text(encoding="utf-8"))
        extracted: dict[str, frozenset[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in {"_SAMPLING_TAINT_SEEDS", "_DECODE_GRAPH_GATE_VARS"} and isinstance(
                    node.value, ast.Call
                ) and node.value.args:
                    vals = ast.literal_eval(node.value.args[0])
                    extracted[node.target.id] = frozenset(vals)
        assert extracted.get("_SAMPLING_TAINT_SEEDS") == _SAMPLING_TAINT_SEEDS
        assert extracted.get("_DECODE_GRAPH_GATE_VARS") == _DECODE_GRAPH_GATE_VARS

"""Deterministic Triton / CUDA Compilation Artifact & Reduction-Layout Auto-Extractor (`[Evolith-Drift-04]`).

Bridges Round-6 / Round-7 kernel evolution trials directly into Evolith's Lachesis-grade
admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`) without relying on
hand-authored or candidate-self-reported metadata:

1. **Triton AST Reduction & Schedule Extractor (`extract_triton_kernel_reduction_spec`)**:
   - Parses `@triton.jit` + `@triton.autotune` Python source and follows transitive same-module
     `@triton.jit` helper calls so helper-wrapped `tl.atomic_add`, narrow `tl.dot`/`tl.sum`, or
     `tl.inline_asm_elementwise` cannot hide outside the entrypoint body.
   - Fails closed when `> 1` `@triton.jit` entrypoints exist without an explicit `kernel_name`,
     preventing decoy `@triton.jit` stubs prepended above the real kernel.
2. **Compiled PTX Cache Discovery (`discover_compiled_ptx_artifact`)**:
   - Collects ALL matching `.ptx` specializations (including every `@triton.autotune` variant)
     from a `.ptx` file or Triton cache/build directory, refusing empty, 0-`.entry`, or
     name-mismatched decoy `.ptx` files.
3. **AST-vs-PTX Cross-Validation & Trusted ABI Confinement (`build_triton_evolution_audit_bundle`)**:
   - Cross-checks AST `uses_fp_atomic_add` and `accumulate_dtype` against compiled PTX
     (`.global`/generic FP `atom.*`/`red.*`/`cp.reduce.async.bulk` and `.f16`/`.bf16` MMA or
     half-only arithmetic), failing closed whenever PTX contradicts AST claims.
   - Resolves `trusted_output_arg_names` EXCLUSIVELY against the frozen incumbent ABI signature
     (never the untrusted candidate's parameter order) and rejects candidate ABI parameter swaps.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Sequence
import hashlib
import math
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.topology import PrecisionTrack
from evolith.formal.ptx_safety import (
    PtxModuleSignature,
    PtxSafetyReport,
    audit_ptx_safety,
    format_canonical_output_param_grant,
    inspect_ptx_module_signature,
)
from evolith.formal.tensorlean import (
    TensorLeanToleranceSpec,
    effective_higham_summand_count,
    evaluate_condition_scaled_error_bound,
    verify_sealkv_split_attention_merge,
)

AccumulateDtype = Literal["fp16", "bf16", "fp32", "fp64"]

_DTYPE_WIDTH_ORDER: dict[str, int] = {
    "fp16": 0,
    "bf16": 1,
    "fp32": 2,
    "fp64": 3,
}

_TRITON_DTYPE_ATTR_MAP: dict[str, str] = {
    "float16": "fp16",
    "fp16": "fp16",
    "float8e4nv": "fp16",
    "float8e5": "fp16",
    "float8e4b15": "fp16",
    "float8e4b8": "fp16",
    "float8e5b16": "fp16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "fp32",
    "fp32": "fp32",
    "float64": "fp64",
    "fp64": "fp64",
    "int1": "int",
    "int8": "int",
    "int16": "int",
    "int32": "int",
    "int64": "int",
    "uint8": "int",
    "uint16": "int",
    "uint32": "int",
    "uint64": "int",
}

_LAYOUT_KNOB_NAMES: frozenset[str] = frozenset(
    {
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "BLOCK_D",
        "BLOCK_DMODEL",
        "BLOCK_HEADDIM",
        "BLOCK_SIZE",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "SPLIT_K",
        "NUM_SPLITS",
        "EVEN_K",
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "warp_specialize",
    }
)


class TritonKernelReductionSpec(BaseModel):
    """Static reduction, layout, and ABI metadata extracted from a `@triton.jit` Python kernel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kernel_name: str
    runtime_params: tuple[str, ...]
    constexpr_params: tuple[str, ...]
    called_jit_helpers: tuple[str, ...] = ()
    layout: dict[str, object] = Field(default_factory=dict)
    accumulate_dtype: AccumulateDtype = "fp32"
    uses_fp_atomic_add: bool = False
    uses_inline_asm: bool = False
    has_loop_reduction: bool = False
    reduction_ops: tuple[str, ...] = ()


class CompiledPtxArtifact(BaseModel):
    """Discovered & structurally validated compiled `.ptx` artifact bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ptx_files: tuple[str, ...]
    combined_ptx_source: str
    ptx_sha256: str
    signature: PtxModuleSignature


class KernelEvolutionAuditBundle(BaseModel):
    """End-to-end auto-extracted formal & numerical audit bundle for a kernel evolution trial."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    incumbent_spec: TritonKernelReductionSpec
    candidate_spec: TritonKernelReductionSpec
    ptx_sha256: str | None = None
    ptx_files: tuple[str, ...] = ()
    ptx_safety: PtxSafetyReport | None = None
    resolved_allowed_output_params: tuple[str, ...] | None = None
    layout_changed: bool = False
    effective_candidate_accumulate_dtype: AccumulateDtype = "fp32"
    effective_split_k_atomic_add: bool = False
    max_bound_utilization: float = 0.0
    violations: tuple[str, ...] = ()
    gate_payload: dict[str, object] = Field(default_factory=dict)


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_triton_jit_decorator(dec: ast.AST, jit_aliases: frozenset[str] = frozenset()) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    chain = _attr_chain(target)
    return chain in ({"triton.jit", "jit"} | jit_aliases) or chain.endswith(".jit")


def _is_constexpr_annotation(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    chain = _attr_chain(ann)
    if chain in {"tl.constexpr", "triton.language.constexpr", "constexpr"}:
        return True
    if isinstance(ann, ast.Subscript):
        return _is_constexpr_annotation(ann.value)
    return False


def _literal_ast_value(node: ast.AST) -> int | float | bool | str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool, str)):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _parse_triton_dtype_node(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    chain = _attr_chain(node)
    if chain:
        tail = chain.split(".")[-1]
        if tail in _TRITON_DTYPE_ATTR_MAP:
            return _TRITON_DTYPE_ATTR_MAP[tail]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        key = node.value.strip().lower()
        return _TRITON_DTYPE_ATTR_MAP.get(key)
    return None


def _extract_autotune_configs(fn_node: ast.FunctionDef) -> list[dict[str, object]]:
    configs: list[dict[str, object]] = []
    for dec in fn_node.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        chain = _attr_chain(dec.func)
        if not (chain in {"triton.autotune", "autotune"} or chain.endswith(".autotune")):
            continue
        cfg_list_node: ast.AST | None = None
        for kw in dec.keywords:
            if kw.arg == "configs":
                cfg_list_node = kw.value
                break
        if cfg_list_node is None and dec.args:
            cfg_list_node = dec.args[0]
        if not isinstance(cfg_list_node, (ast.List, ast.Tuple)):
            continue
        for elt in cfg_list_node.elts:
            if not isinstance(elt, ast.Call):
                continue
            c_chain = _attr_chain(elt.func)
            if not (c_chain in {"triton.Config", "Config"} or c_chain.endswith(".Config")):
                continue
            row: dict[str, object] = {}
            if elt.args and isinstance(elt.args[0], ast.Dict):
                for k_node, v_node in zip(elt.args[0].keys, elt.args[0].values, strict=True):
                    if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                        lit = _literal_ast_value(v_node)
                        if lit is not None:
                            row[k_node.value] = lit
            for kw in elt.keywords:
                if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
                    for k_node, v_node in zip(kw.value.keys, kw.value.values, strict=True):
                        if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                            lit = _literal_ast_value(v_node)
                            if lit is not None:
                                row[k_node.value] = lit
                elif kw.arg is not None:
                    lit = _literal_ast_value(kw.value)
                    if lit is not None:
                        row[kw.arg] = lit
            if row:
                configs.append(dict(sorted(row.items())))
    configs.sort(key=lambda d: repr(sorted(d.items())))
    return configs


def _parse_sealkv_float_or_neg_inf(val: object, field_name: str) -> float:
    if isinstance(val, str) and val.strip().lower() in {"-inf", "-infinity"}:
        return -math.inf
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"`{field_name}` must be a float or '-inf'")
    return float(val)


def _parse_sealkv_opt_float_seq(
    val: object,
    field_name: str,
    *,
    allow_neg_inf: bool,
) -> list[float] | None:
    if val is None:
        return None
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise ValueError(f"`{field_name}` must be a list of numbers")
    out: list[float] = []
    for item in val:
        if allow_neg_inf:
            out.append(_parse_sealkv_float_or_neg_inf(item, field_name))
        else:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"`{field_name}` elements must be numbers")
            out.append(float(item))
    return out


def _parse_sealkv_matrix(val: object, field_name: str) -> list[list[float]]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise ValueError(f"`{field_name}` must be a 2D list of numbers")
    rows: list[list[float]] = []
    for row in val:
        parsed = _parse_sealkv_opt_float_seq(row, field_name, allow_neg_inf=False)
        assert parsed is not None
        rows.append(parsed)
    return rows


def _narrower_float_dtype(a: AccumulateDtype, b: str | None) -> AccumulateDtype:
    if b in _DTYPE_WIDTH_ORDER and _DTYPE_WIDTH_ORDER[b] < _DTYPE_WIDTH_ORDER[a]:
        if b == "fp16":
            return "fp16"
        if b == "bf16":
            return "bf16"
        if b == "fp32":
            return "fp32"
        return "fp64"
    return a


def _scan_jit_function_body(
    fn_node: ast.FunctionDef,
    *,
    known_jit_names: frozenset[str],
) -> tuple[
    list[str],
    bool,
    bool,
    bool,
    list[str],
    set[str],
]:
    """Scan a single `@triton.jit` function AST for accumulator dtypes, FP atomics, inline asm, and helper calls."""
    var_dtypes: dict[str, str] = {}
    observed_red_dtypes: list[str] = []
    reduction_ops: list[str] = []
    uses_fp_atomic = False
    uses_inline_asm = False
    has_loop_red = False
    called_helpers: set[str] = set()

    def _infer_expr_dtype(expr: ast.AST | None) -> str | None:
        if expr is None:
            return None
        if isinstance(expr, ast.Name):
            return var_dtypes.get(expr.id)
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, bool) or isinstance(expr.value, int):
                return "int"
            if isinstance(expr.value, float):
                return "fp32"
            return None
        if isinstance(expr, ast.Call):
            c_chain = _attr_chain(expr.func)
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "to":
                if expr.args:
                    dt = _parse_triton_dtype_node(expr.args[0])
                    if dt is not None:
                        return dt
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        dt = _parse_triton_dtype_node(kw.value)
                        if dt is not None:
                            return dt
            if c_chain in {"tl.cast", "triton.language.cast"}:
                if len(expr.args) >= 2:
                    dt = _parse_triton_dtype_node(expr.args[1])
                    if dt is not None:
                        return dt
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        dt = _parse_triton_dtype_node(kw.value)
                        if dt is not None:
                            return dt
            if c_chain in {"tl.zeros", "triton.language.zeros"}:
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        return _parse_triton_dtype_node(kw.value) or "fp32"
                if len(expr.args) >= 2:
                    return _parse_triton_dtype_node(expr.args[1]) or "fp32"
                return "fp32"
            if c_chain in {"tl.full", "triton.language.full"}:
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        return _parse_triton_dtype_node(kw.value)
                if len(expr.args) >= 3:
                    return _parse_triton_dtype_node(expr.args[2])
                if len(expr.args) >= 2:
                    return _infer_expr_dtype(expr.args[1])
            if c_chain in {"tl.arange", "triton.language.arange", "tl.program_id", "triton.language.program_id"}:
                return "int"
            if c_chain in {"tl.dot", "triton.language.dot"}:
                for kw in expr.keywords:
                    if kw.arg in {"out_dtype", "acc_dtype"}:
                        dt = _parse_triton_dtype_node(kw.value)
                        if dt is not None:
                            return dt
                for kw in expr.keywords:
                    if kw.arg == "acc":
                        dt = _infer_expr_dtype(kw.value)
                        if dt is not None:
                            return dt
                if len(expr.args) >= 3:
                    dt = _infer_expr_dtype(expr.args[2])
                    if dt is not None:
                        return dt
                return "fp32"
            if c_chain in {"tl.sum", "triton.language.sum", "tl.reduce", "triton.language.reduce"}:
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        dt = _parse_triton_dtype_node(kw.value)
                        if dt is not None:
                            return dt
                if expr.args:
                    return _infer_expr_dtype(expr.args[0])
        if isinstance(expr, ast.IfExp):
            b_dt = _infer_expr_dtype(expr.body)
            o_dt = _infer_expr_dtype(expr.orelse)
            if b_dt == "int" and o_dt == "int":
                return "int"
            float_arms = [d for d in (b_dt, o_dt) if d in _DTYPE_WIDTH_ORDER]
            if float_arms:
                return min(float_arms, key=lambda d: _DTYPE_WIDTH_ORDER[d])
            return None
        if isinstance(expr, ast.BinOp):
            ldt = _infer_expr_dtype(expr.left)
            rdt = _infer_expr_dtype(expr.right)
            if ldt == "int" and rdt == "int":
                return "int"
            float_dts = [d for d in (ldt, rdt) if d in _DTYPE_WIDTH_ORDER]
            if float_dts:
                return max(float_dts, key=lambda d: _DTYPE_WIDTH_ORDER[d])
        return None

    def _visit_call(call_node: ast.Call) -> None:
        nonlocal uses_fp_atomic, uses_inline_asm
        c_chain = _attr_chain(call_node.func)
        short_name = c_chain.split(".")[-1] if c_chain else ""
        if c_chain in known_jit_names:
            called_helpers.add(c_chain)
        elif short_name in known_jit_names and "." not in c_chain:
            called_helpers.add(short_name)

        if c_chain in {
            "tl.inline_asm_elementwise",
            "triton.language.inline_asm_elementwise",
        } or short_name == "inline_asm_elementwise":
            uses_inline_asm = True

        if c_chain in {"tl.atomic_add", "triton.language.atomic_add"} or short_name == "atomic_add":
            val_node: ast.AST | None = call_node.args[1] if len(call_node.args) >= 2 else None
            for kw in call_node.keywords:
                if kw.arg in {"val", "value"}:
                    val_node = kw.value
                    break
            val_dt = _infer_expr_dtype(val_node)
            # Fail closed: treat any non-provably-integer `tl.atomic_add` as a floating-point atomic reduction:
            if val_dt != "int":
                uses_fp_atomic = True

        if c_chain in {"tl.dot", "triton.language.dot"}:
            reduction_ops.append("tl.dot")
            dot_dt = _infer_expr_dtype(call_node) or "fp32"
            if dot_dt in _DTYPE_WIDTH_ORDER:
                observed_red_dtypes.append(dot_dt)

        if c_chain in {"tl.sum", "triton.language.sum", "tl.reduce", "triton.language.reduce"}:
            op_tag = "tl.sum" if short_name == "sum" else "tl.reduce"
            reduction_ops.append(op_tag)
            red_dt = _infer_expr_dtype(call_node) or "fp32"
            if red_dt in _DTYPE_WIDTH_ORDER:
                observed_red_dtypes.append(red_dt)

    def _walk_expr_calls(expr: ast.AST | None) -> None:
        if expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                _visit_call(sub)

    def _walk_stmts(stmts: Sequence[ast.stmt], *, in_loop: bool) -> None:
        nonlocal has_loop_red
        for st in stmts:
            if isinstance(st, ast.For):
                _walk_expr_calls(st.iter)
                _walk_stmts(st.body, in_loop=True)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.While):
                _walk_expr_calls(st.test)
                _walk_stmts(st.body, in_loop=True)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.If):
                _walk_expr_calls(st.test)
                _walk_stmts(st.body, in_loop=in_loop)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.With):
                for item in st.items:
                    _walk_expr_calls(item.context_expr)
                _walk_stmts(st.body, in_loop=in_loop)
                continue

            for sub in ast.walk(st):
                if isinstance(sub, ast.Call):
                    _visit_call(sub)

            if isinstance(st, ast.Assign):
                rhs_dt = _infer_expr_dtype(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        if in_loop and tgt.id in var_dtypes and var_dtypes[tgt.id] in _DTYPE_WIDTH_ORDER:
                            if any(
                                isinstance(n, ast.Name) and n.id == tgt.id
                                for n in ast.walk(st.value)
                            ):
                                has_loop_red = True
                                observed_red_dtypes.append(var_dtypes[tgt.id])
                        if rhs_dt is not None:
                            if tgt.id in var_dtypes and var_dtypes[tgt.id] in _DTYPE_WIDTH_ORDER and rhs_dt in _DTYPE_WIDTH_ORDER:
                                if _DTYPE_WIDTH_ORDER[rhs_dt] < _DTYPE_WIDTH_ORDER[var_dtypes[tgt.id]]:
                                    var_dtypes[tgt.id] = rhs_dt
                            else:
                                var_dtypes[tgt.id] = rhs_dt
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                rhs_dt = _infer_expr_dtype(st.value)
                if rhs_dt is not None:
                    var_dtypes[st.target.id] = rhs_dt
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                t_name = st.target.id
                if in_loop and isinstance(st.op, (ast.Add, ast.Sub)):
                    has_loop_red = True
                    cur_dt = var_dtypes.get(t_name) or _infer_expr_dtype(st.value)
                    if cur_dt in _DTYPE_WIDTH_ORDER:
                        observed_red_dtypes.append(cur_dt)

    _walk_stmts(fn_node.body, in_loop=False)
    return (
        observed_red_dtypes,
        uses_fp_atomic,
        uses_inline_asm,
        has_loop_red,
        reduction_ops,
        called_helpers,
    )


def extract_triton_kernel_reduction_spec(
    python_source: str,
    *,
    kernel_name: str | None = None,
) -> TritonKernelReductionSpec:
    """Extract canonical ABI, reduction-layout, and accumulator metadata from Triton Python source."""
    if not isinstance(python_source, str) or not python_source.strip():
        raise ValueError(
            "[Evolith-Drift-04] Triton kernel source is empty "
            "| blank Python source cannot attest reduction layout or accumulator dtype "
            "| Fix: provide non-empty `@triton.jit` Python source."
        )
    try:
        tree = ast.parse(python_source)
    except SyntaxError as exc:
        raise ValueError(
            f"[Evolith-Drift-04] Triton kernel Python source failed `ast.parse`: {exc} "
            "| invalid Python syntax | Fix: supply syntactically valid Triton Python source."
        ) from exc

    jit_aliases: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "triton":
            for al in node.names:
                if al.name == "jit":
                    jit_aliases.add(al.asname or al.name)

    jit_funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            _is_triton_jit_decorator(dec, frozenset(jit_aliases)) for dec in node.decorator_list
        ):
            if node.name in jit_funcs:
                raise ValueError(
                    f"[Evolith-Drift-04] Duplicate `@triton.jit` function definition `{node.name}` in module "
                    "| duplicate kernel definitions make AST extraction ambiguous "
                    "| Fix: keep a single `@triton.jit` definition per kernel name."
                )
            jit_funcs[node.name] = node

    if not jit_funcs:
        raise ValueError(
            "[Evolith-Drift-04] Python source contains zero `@triton.jit` functions "
            "| cannot extract Triton reduction layout from non-Triton module "
            "| Fix: decorate the target kernel with `@triton.jit`."
        )

    all_jit_names = frozenset(jit_funcs)
    per_fn_scan: dict[
        str,
        tuple[list[str], bool, bool, bool, list[str], set[str]],
    ] = {
        name: _scan_jit_function_body(fn, known_jit_names=all_jit_names)
        for name, fn in jit_funcs.items()
    }

    if kernel_name is not None:
        if kernel_name not in jit_funcs:
            raise ValueError(
                f"[Evolith-Drift-04] Requested Triton `kernel_name={kernel_name!r}` not found among "
                f"`@triton.jit` functions {sorted(jit_funcs)} "
                "| mismatched kernel entrypoint name "
                "| Fix: pass the exact `@triton.jit` entrypoint function name."
            )
        selected_name = kernel_name
    elif len(jit_funcs) == 1:
        selected_name = next(iter(jit_funcs))
    else:
        # Distinguish helper `@triton.jit` functions called by another `@triton.jit` function;
        # if `> 1` uncalled top-level entrypoints remain, fail closed to prevent decoy stubs!
        called_anywhere: set[str] = set()
        for _fn_n, scan_res in per_fn_scan.items():
            called_anywhere.update(scan_res[5])
        root_entries = [name for name in jit_funcs if name not in called_anywhere]
        if len(root_entries) != 1:
            raise ValueError(
                f"[Evolith-Drift-04] Module defines multiple `@triton.jit` entrypoints {sorted(jit_funcs)} "
                f"(uncalled roots={sorted(root_entries)}) without explicit `kernel_name` "
                "| ambiguous `@triton.jit` entrypoint selection could inspect a decoy stub instead of the launched kernel "
                "| Fix: pass explicit `kernel_name`."
            )
        selected_name = root_entries[0]

    target_fn = jit_funcs[selected_name]

    runtime_params: list[str] = []
    constexpr_params: list[str] = []
    default_knobs: dict[str, object] = {}

    all_args = list(target_fn.args.posonlyargs) + list(target_fn.args.args)
    num_pos_defaults = len(target_fn.args.defaults)
    pos_default_offset = len(all_args) - num_pos_defaults
    for idx, arg in enumerate(all_args):
        is_ce = _is_constexpr_annotation(arg.annotation)
        if is_ce:
            constexpr_params.append(arg.arg)
        else:
            runtime_params.append(arg.arg)
        if idx >= pos_default_offset:
            d_val = _literal_ast_value(target_fn.args.defaults[idx - pos_default_offset])
            if d_val is not None and (is_ce or arg.arg in _LAYOUT_KNOB_NAMES):
                default_knobs[arg.arg] = d_val

    for kw_arg, kw_def in zip(target_fn.args.kwonlyargs, target_fn.args.kw_defaults, strict=True):
        is_ce = _is_constexpr_annotation(kw_arg.annotation)
        if is_ce:
            constexpr_params.append(kw_arg.arg)
        else:
            runtime_params.append(kw_arg.arg)
        if kw_def is not None:
            d_val = _literal_ast_value(kw_def)
            if d_val is not None and (is_ce or kw_arg.arg in _LAYOUT_KNOB_NAMES):
                default_knobs[kw_arg.arg] = d_val

    autotune_configs = _extract_autotune_configs(target_fn)

    # Transitive closure across same-module `@triton.jit` helper calls:
    visited_fns: list[str] = []
    queue_fns: deque[str] = deque([selected_name])
    seen_fns: set[str] = {selected_name}
    while queue_fns:
        cur_fn = queue_fns.popleft()
        visited_fns.append(cur_fn)
        for callee in sorted(per_fn_scan[cur_fn][5]):
            if callee in jit_funcs and callee not in seen_fns:
                seen_fns.add(callee)
                queue_fns.append(callee)

    acc_dtype: AccumulateDtype = "fp32"
    all_red_dtypes: list[str] = []
    uses_fp_atomic = False
    uses_inline_asm = False
    has_loop_red = False
    red_ops: list[str] = []
    for fn_n in visited_fns:
        r_dts, fp_at, inl_asm, loop_r, r_ops, _ = per_fn_scan[fn_n]
        all_red_dtypes.extend(r_dts)
        uses_fp_atomic = uses_fp_atomic or fp_at
        uses_inline_asm = uses_inline_asm or inl_asm
        has_loop_red = has_loop_red or loop_r
        red_ops.extend(r_ops)

    if all_red_dtypes and all(d == "fp64" for d in all_red_dtypes):
        acc_dtype = "fp64"
    else:
        for dt in all_red_dtypes:
            acc_dtype = _narrower_float_dtype(acc_dtype, dt)

    block_k_vals: list[int] = []
    num_warps_vals: set[int] = set()
    num_stages_vals: set[int] = set()
    has_split_k = False
    for cfg in (autotune_configs or [default_knobs]):
        for bk_key in ("BLOCK_K", "BLOCK_SIZE_K", "BLOCK_D", "BLOCK_HEADDIM"):
            v = cfg.get(bk_key)
            if isinstance(v, int) and not isinstance(v, bool):
                block_k_vals.append(v)
        for sk_key in ("SPLIT_K", "NUM_SPLITS"):
            v = cfg.get(sk_key)
            if isinstance(v, int) and not isinstance(v, bool) and v > 1:
                has_split_k = True
        nw = cfg.get("num_warps")
        if isinstance(nw, int) and not isinstance(nw, bool):
            num_warps_vals.add(nw)
        ns = cfg.get("num_stages")
        if isinstance(ns, int) and not isinstance(ns, bool):
            num_stages_vals.add(ns)

    layout_summary: dict[str, object] = {
        "constexpr_params": list(constexpr_params),
        "default_knobs": dict(sorted(default_knobs.items())),
        "autotune_configs": autotune_configs,
        "max_block_k": max(block_k_vals) if block_k_vals else None,
        "num_warps": sorted(num_warps_vals),
        "num_stages": sorted(num_stages_vals),
        "has_split_k": has_split_k,
    }

    return TritonKernelReductionSpec(
        kernel_name=selected_name,
        runtime_params=tuple(runtime_params),
        constexpr_params=tuple(constexpr_params),
        called_jit_helpers=tuple(fn for fn in visited_fns if fn != selected_name),
        layout=layout_summary,
        accumulate_dtype=acc_dtype,
        uses_fp_atomic_add=uses_fp_atomic,
        uses_inline_asm=uses_inline_asm,
        has_loop_reduction=has_loop_red,
        reduction_ops=tuple(dict.fromkeys(red_ops)),
    )


def _entry_name_matches_kernel(entry_name: str, kernel_name: str) -> bool:
    if entry_name == kernel_name:
        return True
    pattern = re.compile(rf"(?:^|_|[0-9]){re.escape(kernel_name)}(?:$|_)")
    return pattern.search(entry_name) is not None


def discover_compiled_ptx_artifact(
    artifact_path: Path,
    *,
    kernel_name: str | None = None,
) -> CompiledPtxArtifact:
    """Discover and validate compiled `.ptx` file(s) from a path or Triton cache directory."""
    if not artifact_path.exists():
        raise ValueError(
            f"[Evolith-Drift-04] Compiled PTX artifact path `{artifact_path}` does not exist "
            "| missing compiled PTX artifact "
            "| Fix: compile the candidate kernel and pass a valid `.ptx` file or Triton cache directory."
        )

    if artifact_path.is_file():
        candidate_files = [artifact_path]
    else:
        candidate_files = sorted(p for p in artifact_path.rglob("*.ptx") if p.is_file())

    if not candidate_files:
        raise ValueError(
            f"[Evolith-Drift-04] Directory `{artifact_path}` contains zero `.ptx` files "
            "| empty Triton/CUDA build cache cannot certify PTX safety "
            "| Fix: ensure `.ptx` emission is enabled in the kernel build/cache directory."
        )

    matched_files: list[Path] = []
    matched_texts: list[str] = []
    all_seen_entries: list[str] = []
    for pf in candidate_files:
        txt = pf.read_text(encoding="utf-8", errors="replace")
        if not txt.strip():
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` is empty "
                "| blank `.ptx` artifact fails closed | Fix: remove truncated `.ptx` files."
            )
        sig = inspect_ptx_module_signature(txt)
        if not sig.entry_params:
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` contains zero `.entry` kernels "
                "| header-only or comment-only `.ptx` files cannot satisfy PTX safety or write confinement (`PR #156` P0-3) "
                "| Fix: emit complete `.ptx` modules containing `.entry` kernel definitions."
            )
        entries = list(sig.entry_params)
        all_seen_entries.extend(entries)
        if kernel_name is None or any(_entry_name_matches_kernel(en, kernel_name) for en in entries):
            if kernel_name is not None and not all(
                _entry_name_matches_kernel(en, kernel_name) for en in entries
            ):
                # Audit the full module anyway so no sibling `.entry` inside the same file escapes audit:
                pass
            matched_files.append(pf)
            matched_texts.append(txt)

    if not matched_files:
        raise ValueError(
            f"[Evolith-Drift-04] Zero `.ptx` files under `{artifact_path}` match `kernel_name={kernel_name!r}` "
            f"(discovered `.entry` kernels: {sorted(set(all_seen_entries))}) "
            "| decoy or unrelated `.ptx` artifacts cannot certify the candidate kernel "
            "| Fix: compile and supply the `.ptx` corresponding to `kernel_name`."
        )

    # Disambiguate duplicate `.entry` names across multiple autotune specialization `.ptx` files
    # so every autotune specialization's `.entry` body is preserved and audited independently:
    disambiguated_chunks: list[str] = []
    seen_entry_counts: dict[str, int] = {}
    hasher = hashlib.sha256()
    for pf, txt in zip(matched_files, matched_texts, strict=True):
        raw_bytes = txt.encode("utf-8")
        hasher.update(pf.name.encode("utf-8") + b"\0" + raw_bytes + b"\0")
        sig_single = inspect_ptx_module_signature(txt)
        chunk = txt
        if len(matched_files) > 1:
            for en in sig_single.entry_params:
                idx = seen_entry_counts.get(en, 0)
                seen_entry_counts[en] = idx + 1
                if idx > 0:
                    suffixed = f"{en}__autotune_spec_{idx}"
                    chunk = re.sub(
                        rf"(\.entry\s+){re.escape(en)}(\s*\()",
                        rf"\g<1>{suffixed}\2",
                        chunk,
                    )
                    for p_name in sig_single.entry_params[en]:
                        if p_name.startswith(f"{en}_"):
                            new_p = f"{suffixed}_{p_name[len(en) + 1:]}"
                            chunk = re.sub(
                                rf"\b{re.escape(p_name)}\b",
                                new_p,
                                chunk,
                            )
        disambiguated_chunks.append(chunk)

    combined_ptx = "\n\n".join(disambiguated_chunks)
    combined_sig = inspect_ptx_module_signature(combined_ptx)
    return CompiledPtxArtifact(
        ptx_files=tuple(p.name for p in matched_files),
        combined_ptx_source=combined_ptx,
        ptx_sha256=hasher.hexdigest(),
        signature=combined_sig,
    )


def _resolve_trusted_output_params_from_incumbent_abi(
    *,
    incumbent_spec: TritonKernelReductionSpec,
    candidate_spec: TritonKernelReductionSpec,
    ptx_sig: PtxModuleSignature | None,
    trusted_allowed_output_params: Sequence[str] | None,
    trusted_output_arg_names: Sequence[str] | None,
    violations: list[str],
) -> tuple[str, ...] | None:
    """Resolve canonical writable PTX `.param` names strictly from trusted task config / frozen incumbent ABI."""
    resolved: set[str] = set()
    if trusted_allowed_output_params is not None:
        for p in trusted_allowed_output_params:
            if not isinstance(p, str) or not p.strip():
                violations.append(
                    "[Evolith-PTX-13] `trusted_allowed_output_params` contains an empty/non-string entry "
                    "| malformed trusted write-confinement whitelist "
                    "| Fix: pass non-empty PTX `.param` grants."
                )
            else:
                resolved.add(format_canonical_output_param_grant(p))

    if trusted_output_arg_names is not None:
        if not trusted_output_arg_names:
            violations.append(
                "[Evolith-PTX-13] `trusted_output_arg_names` is empty "
                "| empty output argument list authorizes zero global writes "
                "| Fix: specify the incumbent's writable pointer argument name(s) (e.g. `('out_ptr',)`)."
            )
        inc_rt = incumbent_spec.runtime_params
        cand_rt = candidate_spec.runtime_params
        for arg_raw in trusted_output_arg_names:
            arg_name = str(arg_raw).strip()
            if arg_name not in inc_rt:
                violations.append(
                    f"[Evolith-Drift-04] Trusted output argument `{arg_name}` is not a runtime parameter "
                    f"of frozen incumbent `{incumbent_spec.kernel_name}` ({list(inc_rt)}) "
                    "| output write-set grants must bind to the frozen incumbent ABI signature "
                    "| Fix: pass exact runtime pointer parameter names from the incumbent kernel."
                )
                continue
            pos_idx = inc_rt.index(arg_name)
            if pos_idx >= len(cand_rt) or cand_rt[pos_idx] != arg_name:
                violations.append(
                    f"[Evolith-Drift-04] Candidate `{candidate_spec.kernel_name}` mutated or reordered "
                    f"ABI runtime parameter `{arg_name}` at index {pos_idx} "
                    f"(incumbent={list(inc_rt)}, candidate={list(cand_rt)}) "
                    "| reordering or renaming ABI pointer arguments could redirect output grants onto read-only inputs "
                    "| Fix: preserve the frozen incumbent runtime parameter order in `@triton.jit`."
                )
                continue
            if ptx_sig is None or not ptx_sig.entry_params:
                resolved.add(format_canonical_output_param_grant(arg_name))
                continue
            for en, e_params in ptx_sig.entry_params.items():
                if not _entry_name_matches_kernel(en.split("__autotune_spec_", 1)[0], candidate_spec.kernel_name):
                    continue
                agg_params = set(ptx_sig.entry_aggregate_params.get(en, ()))
                if arg_name in e_params and arg_name not in agg_params:
                    resolved.add(format_canonical_output_param_grant(arg_name))
                elif len(e_params) >= len(inc_rt) and pos_idx < len(e_params) and e_params[pos_idx] not in agg_params:
                    resolved.add(format_canonical_output_param_grant(e_params[pos_idx]))
                else:
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX `.entry {en}` signature `{list(e_params)}` "
                        f"(aggregate_structs={sorted(agg_params)}) cannot safely bind scalar pointer argument "
                        f"`{arg_name}` at incumbent ABI index {pos_idx}/{len(inc_rt)} "
                        "| mapping a scalar pointer grant onto a packed byte-array struct or compressed `.entry` parameter list could over-authorize sibling input fields "
                        "| Fix: pass explicit struct-field `trusted_allowed_output_params` (e.g. `('params+8',)`) or compile 1-to-1 scalar `.param` entries."
                    )

    if trusted_allowed_output_params is None and trusted_output_arg_names is None:
        return None
    return tuple(sorted(resolved))


def build_triton_evolution_audit_bundle(
    *,
    incumbent_triton_source: str,
    candidate_triton_source: str,
    compiled_ptx_path: Path | None = None,
    compiled_ptx_source: str | None = None,
    kernel_name: str | None = None,
    output_dtype: str = "bf16",
    reduction_depth: int | None = None,
    samples: Sequence[dict[str, object]] | None = None,
    observed_max_abs_drift: float | None = None,
    magnitude_sum: float | None = None,
    sealkv_merge_checks: Sequence[dict[str, object]] | None = None,
    trusted_allowed_output_params: Sequence[str] | None = None,
    trusted_output_arg_names: Sequence[str] | None = None,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    require_batch_invariance: bool | None = None,
    require_compiled_ptx: bool = True,
    fail_closed_unmodeled: bool = False,
    require_explicit_fp_rounding: bool = False,
    max_reduction_depth: int = 8192,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
) -> KernelEvolutionAuditBundle:
    """Auto-extract, cross-validate, and seal a Lachesis-grade audit bundle for a Triton evolution candidate."""
    if isinstance(max_reduction_depth, bool) or not isinstance(max_reduction_depth, int) or max_reduction_depth < 1:
        raise ValueError("`max_reduction_depth` must be an integer >= 1")
    if compiled_ptx_path is not None and compiled_ptx_source is not None:
        raise ValueError("Pass at most one of `compiled_ptx_path` or `compiled_ptx_source`")

    inc_spec = extract_triton_kernel_reduction_spec(incumbent_triton_source, kernel_name=kernel_name)
    cand_spec = extract_triton_kernel_reduction_spec(
        candidate_triton_source,
        kernel_name=kernel_name or inc_spec.kernel_name,
    )

    violations: list[str] = []
    ptx_artifact: CompiledPtxArtifact | None = None
    if compiled_ptx_path is not None:
        try:
            ptx_artifact = discover_compiled_ptx_artifact(
                compiled_ptx_path,
                kernel_name=cand_spec.kernel_name,
            )
        except ValueError as exc:
            violations.append(str(exc))
    elif compiled_ptx_source is not None:
        if not isinstance(compiled_ptx_source, str) or not compiled_ptx_source.strip():
            violations.append(
                "[Evolith-Drift-04] `compiled_ptx_source` is empty "
                "| blank PTX text cannot be certified SAFE | Fix: supply non-empty compiled `.ptx` text."
            )
        else:
            sig = inspect_ptx_module_signature(compiled_ptx_source)
            if not sig.entry_params:
                violations.append(
                    "[Evolith-Drift-04] `compiled_ptx_source` contains zero `.entry` kernels "
                    "| comment-only or header-only PTX fails closed (`PR #156` P0-3) "
                    "| Fix: attach compiled `.ptx` with `.entry` kernel definitions."
                )
            elif not any(
                _entry_name_matches_kernel(en, cand_spec.kernel_name) for en in sig.entry_params
            ):
                violations.append(
                    f"[Evolith-Drift-04] `compiled_ptx_source` `.entry` names {sorted(sig.entry_params)} "
                    f"do not match candidate kernel `{cand_spec.kernel_name}` "
                    "| unrelated decoy `.entry` PTX cannot certify the candidate kernel "
                    "| Fix: attach compiled PTX emitted from the candidate `@triton.jit` kernel."
                )
            else:
                ptx_artifact = CompiledPtxArtifact(
                    ptx_files=("<inline_ptx>",),
                    combined_ptx_source=compiled_ptx_source,
                    ptx_sha256=hashlib.sha256(compiled_ptx_source.encode("utf-8")).hexdigest(),
                    signature=sig,
                )

    if ptx_artifact is None and (require_compiled_ptx or cand_spec.uses_inline_asm):
        why_ptx = (
            "candidate invokes `tl.inline_asm_elementwise` whose raw PTX instructions are opaque to Python AST"
            if cand_spec.uses_inline_asm
            else "`require_compiled_ptx=True` mandates compiled PTX safety & write-confinement verification"
        )
        violations.append(
            f"[Evolith-Drift-04] Missing valid compiled `.ptx` artifact for `{cand_spec.kernel_name}` "
            f"| {why_ptx} "
            "| Fix: compile the Triton kernel and pass `compiled_ptx_path` (cache dir or `.ptx` file)."
        )

    eff_split_k_atomic = cand_spec.uses_fp_atomic_add
    eff_cand_acc: AccumulateDtype = cand_spec.accumulate_dtype

    if ptx_artifact is not None:
        psig = ptx_artifact.signature
        if psig.has_global_fp_atomic:
            eff_split_k_atomic = True
            if not cand_spec.uses_fp_atomic_add:
                violations.append(
                    f"[Evolith-Drift-04] Compiled PTX for `{cand_spec.kernel_name}` contains global/generic "
                    f"floating-point atomic/reduction instruction(s) {list(psig.global_fp_atomic_instructions[:2])} "
                    "not declared via `tl.atomic_add` in Triton AST "
                    "| inline PTX or compiler lowering introduced non-deterministic cross-CTA FP atomics "
                    "| Fix: eliminate global FP `atom.*`/`red.*` and use deterministic two-stage reductions."
                )
        for nm_dt in psig.narrow_mma_accum_dtypes:
            prev_acc = eff_cand_acc
            eff_cand_acc = _narrower_float_dtype(eff_cand_acc, nm_dt)
            if _DTYPE_WIDTH_ORDER[eff_cand_acc] < _DTYPE_WIDTH_ORDER[cand_spec.accumulate_dtype] and prev_acc != eff_cand_acc:
                violations.append(
                    f"[Evolith-Drift-04] Compiled PTX for `{cand_spec.kernel_name}` executes `{nm_dt}`-accumulator "
                    f"TensorCore MMA while Triton AST appeared to use `{cand_spec.accumulate_dtype}` "
                    "| compiled PTX narrow MMA overrides AST accumulator assumptions "
                    "| Fix: accumulate TensorCore MMA into `.f32` (`out_dtype=tl.float32`)."
                )
        if (
            (cand_spec.reduction_ops or cand_spec.has_loop_reduction)
            and psig.has_half_precision_arith_ops
            and not psig.has_fp32_or_fp64_accum_ops
            and _DTYPE_WIDTH_ORDER[eff_cand_acc] >= _DTYPE_WIDTH_ORDER["fp32"]
        ):
            eff_cand_acc = "fp16"
            violations.append(
                f"[Evolith-Drift-04] Compiled PTX for `{cand_spec.kernel_name}` contains half-precision arithmetic "
                "with zero `.f32`/`.f64` accumulation instructions despite AST reduction operations "
                "| reduction lowered entirely to half-precision without FP32 accumulation "
                "| Fix: promote reduction operands to `tl.float32` before `tl.sum` / loop accumulation."
            )

    resolved_out_params = _resolve_trusted_output_params_from_incumbent_abi(
        incumbent_spec=inc_spec,
        candidate_spec=cand_spec,
        ptx_sig=ptx_artifact.signature if ptx_artifact is not None else None,
        trusted_allowed_output_params=trusted_allowed_output_params,
        trusted_output_arg_names=trusted_output_arg_names,
        violations=violations,
    )

    ptx_report: PtxSafetyReport | None = None
    if ptx_artifact is not None:
        ptx_report = audit_ptx_safety(
            ptx_artifact.combined_ptx_source,
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
            allowed_output_params=resolved_out_params,
        )
        if not ptx_report.passed:
            violations.extend(f.message for f in ptx_report.findings)
        has_global_writes = any(bool(r) for r in ptx_report.global_write_roots.values())
        if resolved_out_params is None and has_global_writes:
            observed_roots = sorted(
                {r for roots in ptx_report.global_write_roots.values() for r in roots}
            )
            violations.append(
                f"[Evolith-PTX-13] Compiled PTX for `{cand_spec.kernel_name}` performs `.global` writes "
                f"({observed_roots}) without `trusted_allowed_output_params` or `trusted_output_arg_names` "
                "| omitting external trusted output confinement leaves read-only input tensors unprotected (`AGENTS.md`) "
                "| Fix: bind `trusted_output_arg_names` (from frozen incumbent) or `trusted_allowed_output_params`."
            )
    elif resolved_out_params is not None:
        violations.append(
            f"[Evolith-PTX-13] Write-confinement contract `{list(resolved_out_params)}` "
            "requires compiled `.ptx` (`ptx_source` cannot be omitted when output confinement is active) "
            "| cannot certify global write-set confinement without compiled PTX (`PR #156` P0-3) "
            "| Fix: compile and supply `compiled_ptx_path` or `compiled_ptx_source`."
        )

    layout_changed = inc_spec.layout != cand_spec.layout
    inferred_depth = reduction_depth
    if inferred_depth is None:
        cand_bk = cand_spec.layout.get("max_block_k")
        inferred_depth = (
            int(cand_bk)
            if isinstance(cand_bk, int) and not isinstance(cand_bk, bool) and cand_bk >= 1
            else min(128, max_reduction_depth)
        )

    if isinstance(inferred_depth, bool) or not isinstance(inferred_depth, int) or inferred_depth < 1:
        violations.append(
            f"[Evolith-Drift-03] Invalid `reduction_depth={inferred_depth!r}` "
            "| reduction depth must be a positive integer | Fix: pass integer `reduction_depth >= 1`."
        )
        eff_depth = min(128, max_reduction_depth)
    else:
        if inferred_depth > max_reduction_depth:
            violations.append(
                f"[Evolith-Drift-01] `reduction_depth={inferred_depth}` exceeds trusted "
                f"`max_reduction_depth={max_reduction_depth}` "
                "| candidates cannot inflate `BLOCK_K` / `reduction_depth` past trusted ceiling to widen Higham `gamma_k` bounds "
                f"| Fix: keep `reduction_depth <= {max_reduction_depth}`."
            )
        eff_depth = min(inferred_depth, max_reduction_depth)

    out_dt_clean = str(output_dtype).strip().lower()
    eff_batch_inv = (precision_track == PrecisionTrack.LOSSLESS) or bool(require_batch_invariance)

    if precision_track == PrecisionTrack.LOSSLESS:
        min_req_width = max(_DTYPE_WIDTH_ORDER[inc_spec.accumulate_dtype], _DTYPE_WIDTH_ORDER["fp32"])
        if _DTYPE_WIDTH_ORDER[eff_cand_acc] < min_req_width:
            violations.append(
                f"[Evolith-Drift-01] Candidate `{cand_spec.kernel_name}` accumulator `{eff_cand_acc}` "
                f"is narrower than `LOSSLESS` requirement (`incumbent={inc_spec.accumulate_dtype}`, min `fp32`) "
                "| narrow accumulation amplifies rounding drift superlinearly with reduction depth "
                "| Fix: keep `tl.dot`/`tl.sum`/loop accumulators in `tl.float32`."
            )
        if out_dt_clean in {"fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1", "tf32"}:
            violations.append(
                f"[Evolith-Drift-01] Lossy `output_dtype={out_dt_clean}` is forbidden on `PrecisionTrack.LOSSLESS` "
                "| sub-BF16 storage requires `PrecisionTrack.CALIBRATED_LOSSY` "
                "| Fix: use `{bf16, fp16, fp32}` output dtype on `LOSSLESS`."
            )

    if eff_split_k_atomic and eff_batch_inv:
        violations.append(
            f"[Evolith-Drift-01] Candidate `{cand_spec.kernel_name}` uses non-deterministic cross-CTA "
            "floating-point `atomic_add` under batch-invariant / `LOSSLESS` contract "
            "| CTA wave scheduling alters floating-point summation order across batch sizes "
            "| Fix: replace `tl.atomic_add` split-K with fixed partial buffers + deterministic SealKV/tree merge."
        )

    max_util = 0.0
    max_sample_err: float | None = None
    tol_accum = "fp32" if eff_cand_acc == "fp64" else eff_cand_acc
    tol_spec: TensorLeanToleranceSpec | None = None
    try:
        tol_spec = TensorLeanToleranceSpec.model_validate(
            {
                "dtype": out_dt_clean,
                "accumulate_dtype": tol_accum,
                "reduction_depth": eff_depth,
            }
        )
    except ValueError as exc:
        violations.append(
            f"[Evolith-Drift-03] Invalid `output_dtype={out_dt_clean}`: {exc} "
            "| unsupported output format | Fix: pass a valid `TensorLeanToleranceSpec` dtype."
        )

    if samples is not None:
        if not samples:
            violations.append(
                "[Evolith-Drift-03] `samples` must be non-empty when provided "
                "| empty sample list cannot certify layout drift | Fix: attach >=1 reduction sample."
            )
        elif tol_spec is not None:
            acc_u = {"fp64": 2.0**-53, "fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}[
                eff_cand_acc
            ]
            for idx, sample in enumerate(samples):
                raw_cv = sample.get("candidate_value")
                raw_vals = sample.get("values")
                raw_w = sample.get("weights")
                if (
                    isinstance(raw_cv, bool)
                    or not isinstance(raw_cv, (int, float))
                    or not isinstance(raw_vals, list)
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_vals)
                ):
                    violations.append(
                        f"[Evolith-Drift-03] Malformed `samples[{idx}]` in audit bundle "
                        "| non-numeric sample values | Fix: pass numeric `candidate_value` and `values`."
                    )
                    continue
                vals_f = [float(v) for v in raw_vals]
                if len(vals_f) > max_reduction_depth:
                    violations.append(
                        f"[Evolith-Drift-01] `samples[{idx}]` length `{len(vals_f)}` exceeds "
                        f"`max_reduction_depth={max_reduction_depth}` "
                        "| zero-padding cannot widen Higham `gamma_k` bounds (`AGENTS.md`) "
                        f"| Fix: keep sample length `<= {max_reduction_depth}`."
                    )
                    continue
                if raw_w is not None:
                    if not isinstance(raw_w, list) or any(
                        isinstance(w, bool) or not isinstance(w, (int, float)) for w in raw_w
                    ):
                        violations.append(
                            f"[Evolith-Drift-03] Malformed `samples[{idx}].weights` "
                            "| non-numeric sample weights | Fix: pass numeric `weights` matching `values`."
                        )
                        continue
                    weights_f = [float(w) for w in raw_w]
                else:
                    weights_f = [1.0] * len(vals_f)
                active_k = effective_higham_summand_count(weights_f, vals_f, unit_roundoff=acc_u)
                if sample.get("reduction_depth") is not None:
                    raw_sd = sample.get("reduction_depth")
                    if isinstance(raw_sd, bool) or not isinstance(raw_sd, int) or raw_sd < 1:
                        violations.append(
                            f"[Evolith-Drift-03] Invalid `samples[{idx}].reduction_depth={raw_sd!r}` "
                            "| sample reduction depth must be integer >= 1 | Fix: omit or pass valid integer."
                        )
                        continue
                    if raw_sd > active_k or raw_sd > max_reduction_depth:
                        violations.append(
                            f"[Evolith-Drift-01] `samples[{idx}].reduction_depth={raw_sd}` exceeds "
                            f"effective summand count `{active_k}` / trusted ceiling `{max_reduction_depth}` "
                            "| phantom sample reduction depth cannot widen Higham `gamma_k` bounds "
                            "| Fix: match sample `reduction_depth` to non-zero summands."
                        )
                        continue
                s_rep = evaluate_condition_scaled_error_bound(
                    float(raw_cv),
                    weights_f,
                    vals_f,
                    spec_tol=tol_spec.model_copy(update={"reduction_depth": active_k}),
                    context_label=f"triton_bundle_sample[{idx}]",
                )
                max_util = max(max_util, s_rep.bound_utilization)
                max_sample_err = (
                    s_rep.abs_error if max_sample_err is None else max(max_sample_err, s_rep.abs_error)
                )
                if not s_rep.passed:
                    violations.append(
                        f"[Evolith-Drift-02] Reduction sample {idx} exceeded condition-scaled bound: {s_rep.diagnostic}"
                    )

    if observed_max_abs_drift is not None:
        if (
            isinstance(observed_max_abs_drift, bool)
            or not isinstance(observed_max_abs_drift, (int, float))
            or not math.isfinite(float(observed_max_abs_drift))
            or float(observed_max_abs_drift) < 0.0
        ):
            violations.append(
                f"[Evolith-Drift-03] Invalid `observed_max_abs_drift={observed_max_abs_drift!r}` "
                "| summary drift must be finite and >= 0.0 | Fix: supply finite non-negative drift."
            )
        elif magnitude_sum is None or isinstance(magnitude_sum, bool) or not isinstance(magnitude_sum, (int, float)) or not math.isfinite(float(magnitude_sum)) or float(magnitude_sum) < 0.0:
            violations.append(
                "[Evolith-Drift-03] `observed_max_abs_drift` requires finite non-negative `magnitude_sum` "
                "| unbounded summary drift cannot be masked by unrelated samples (`PR #156` P1-5) "
                "| Fix: supply `magnitude_sum = sum(|w_j * v_j|)` for the worst-case drift element."
            )
        elif tol_spec is not None:
            obs_f = float(observed_max_abs_drift)
            mag_f = float(magnitude_sum)
            if max_sample_err is not None and obs_f + 1e-12 < max_sample_err:
                violations.append(
                    f"[Evolith-Drift-03] `observed_max_abs_drift={obs_f:.6g}` < attached sample error `{max_sample_err:.6g}` "
                    "| summary drift must upper-bound all sample errors | Fix: report global max drift."
                )
            sum_rep = evaluate_condition_scaled_error_bound(
                obs_f,
                (0.5, -0.5),
                (mag_f, mag_f),
                spec_tol=tol_spec,
                context_label="triton_bundle_summary",
            )
            max_util = max(max_util, sum_rep.bound_utilization)
            if not sum_rep.passed:
                violations.append(
                    f"[Evolith-Drift-02] Summary drift `{obs_f:.6g}` exceeded envelope: {sum_rep.diagnostic}"
                )

    if layout_changed and samples is None and observed_max_abs_drift is None:
        violations.append(
            "[Evolith-Drift-03] Triton reduction layout changed (`incumbent_layout != candidate_layout`) "
            "with zero `samples` or `(observed_max_abs_drift, magnitude_sum)` measurements attached "
            "| tile/warp/stage layout edits alter FP reduction associativity (Round-6 drift hazard) "
            "| Fix: attach `samples` or `(observed_max_abs_drift, magnitude_sum)` when modifying reduction layout."
        )

    if sealkv_merge_checks is not None:
        if not sealkv_merge_checks:
            violations.append(
                "[Evolith-TL-06] `sealkv_merge_checks` must be non-empty when provided "
                "| empty SealKV check list | Fix: pass >=1 split-KV merge check object."
            )
        for idx, skv in enumerate(sealkv_merge_checks):
            raw_so = skv.get("split_outputs")
            raw_co = skv.get("candidate_output")
            if not isinstance(raw_so, Sequence) or isinstance(raw_so, (str, bytes)):
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].split_outputs` must be a 2D list "
                    "| malformed SealKV check | Fix: pass 2D float matrix `split_outputs`."
                )
                continue
            if len(raw_so) > max_reduction_depth:
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` split count `{len(raw_so)}` exceeds "
                    f"`max_reduction_depth={max_reduction_depth}` "
                    "| phantom split padding cannot widen `SealKV` bounds "
                    f"| Fix: keep split count `<= {max_reduction_depth}`."
                )
                continue
            acc_skv = str(skv.get("accumulate_dtype", "fp32")).strip().lower()
            lse_skv = str(skv.get("lse_dtype", "fp32")).strip().lower()
            if precision_track == PrecisionTrack.LOSSLESS and (
                acc_skv != "fp32" or lse_skv != "fp32"
            ):
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` declared `accumulate_dtype={acc_skv}` / "
                    f"`lse_dtype={lse_skv}` on `LOSSLESS` "
                    "| split-KV online rescaling and LSE output require `fp32` on `LOSSLESS` "
                    "| Fix: keep `accumulate_dtype='fp32'` and `lse_dtype='fp32'`."
                )
                continue
            out_skv = str(skv.get("output_dtype", out_dt_clean)).strip().lower()
            lb_skv = str(skv.get("log_base", "exp2")).strip().lower()
            if (
                out_skv not in {"bf16", "fp16", "fp32"}
                or acc_skv not in {"fp32", "fp16", "bf16"}
                or lse_skv not in {"fp32", "bf16", "fp16"}
                or lb_skv not in {"exp2", "exp"}
            ):
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` has invalid dtype or `log_base` "
                    "| unsupported SealKV dtype/base | Fix: use `{'bf16','fp16','fp32'}` and `log_base` in `{'exp2','exp'}`."
                )
                continue
            part_norm = skv.get("partials_normalized", True)
            if not isinstance(part_norm, bool):
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].partials_normalized` must be a boolean "
                    "| invalid SealKV normalization flag | Fix: pass `true` or `false`."
                )
                continue
            raw_spread = skv.get("max_lse_spread")
            if raw_spread is not None and (
                isinstance(raw_spread, bool) or not isinstance(raw_spread, (int, float))
            ):
                violations.append(
                    f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].max_lse_spread` must be a number "
                    "| invalid `max_lse_spread` | Fix: pass finite non-negative float or omit."
                )
                continue
            try:
                so_mat = _parse_sealkv_matrix(raw_so, "split_outputs")
                co_seq = _parse_sealkv_opt_float_seq(raw_co, "candidate_output", allow_neg_inf=False)
                if co_seq is None:
                    raise ValueError("`candidate_output` is required")
                lses_seq = _parse_sealkv_opt_float_seq(
                    skv.get("split_lses"), "split_lses", allow_neg_inf=True
                )
                maxes_seq = _parse_sealkv_opt_float_seq(
                    skv.get("split_maxes"), "split_maxes", allow_neg_inf=True
                )
                sums_seq = _parse_sealkv_opt_float_seq(
                    skv.get("split_sums"), "split_sums", allow_neg_inf=False
                )
                raw_clse = skv.get("candidate_lse")
                cand_lse_val = (
                    _parse_sealkv_float_or_neg_inf(raw_clse, "candidate_lse")
                    if raw_clse is not None
                    else None
                )
            except ValueError as exc:
                violations.append(
                    f"[Evolith-TL-06] Malformed `sealkv_merge_checks[{idx}]`: {exc} "
                    "| invalid SealKV check payload | Fix: supply numeric split arrays."
                )
                continue
            skv_rep = verify_sealkv_split_attention_merge(
                split_outputs=so_mat,
                candidate_output=co_seq,
                split_lses=lses_seq,
                split_maxes=maxes_seq,
                split_sums=sums_seq,
                candidate_lse=cand_lse_val,
                log_base="exp2" if lb_skv == "exp2" else "exp",
                output_dtype="bf16" if out_skv == "bf16" else ("fp16" if out_skv == "fp16" else "fp32"),
                accumulate_dtype="fp32" if acc_skv == "fp32" else ("fp16" if acc_skv == "fp16" else "bf16"),
                lse_dtype="fp32" if lse_skv == "fp32" else ("bf16" if lse_skv == "bf16" else "fp16"),
                partials_normalized=part_norm,
                max_lse_spread=float(raw_spread) if raw_spread is not None else None,
                context_label=str(skv.get("label") or f"bundle_sealkv[{idx}]"),
            )
            max_util = max(max_util, skv_rep.max_bound_utilization)
            if not skv_rep.passed:
                violations.extend(skv_rep.violations)

    reduction_audit_dict: dict[str, object] = {
        "incumbent_layout": inc_spec.layout,
        "candidate_layout": cand_spec.layout,
        "layout_changed": layout_changed,
        "incumbent_accumulate_dtype": inc_spec.accumulate_dtype,
        "candidate_accumulate_dtype": eff_cand_acc,
        "output_dtype": out_dt_clean,
        "split_k_atomic_add": eff_split_k_atomic,
        "require_batch_invariance": eff_batch_inv,
        "reduction_depth": inferred_depth,
    }
    if samples is not None:
        reduction_audit_dict["samples"] = [dict(s) for s in samples]
    if observed_max_abs_drift is not None:
        reduction_audit_dict["observed_max_abs_drift"] = observed_max_abs_drift
    if magnitude_sum is not None:
        reduction_audit_dict["magnitude_sum"] = magnitude_sum

    gate_payload: dict[str, object] = {
        "fail_closed_unmodeled": fail_closed_unmodeled,
        "require_explicit_fp_rounding": require_explicit_fp_rounding,
        "reduction_layout_audit": reduction_audit_dict,
    }
    if ptx_artifact is not None:
        gate_payload["ptx_source"] = ptx_artifact.combined_ptx_source
    if sealkv_merge_checks is not None:
        gate_payload["sealkv_merge_checks"] = [dict(c) for c in sealkv_merge_checks]

    return KernelEvolutionAuditBundle(
        passed=(len(violations) == 0),
        incumbent_spec=inc_spec,
        candidate_spec=cand_spec,
        ptx_sha256=ptx_artifact.ptx_sha256 if ptx_artifact is not None else None,
        ptx_files=ptx_artifact.ptx_files if ptx_artifact is not None else (),
        ptx_safety=ptx_report,
        resolved_allowed_output_params=resolved_out_params,
        layout_changed=layout_changed,
        effective_candidate_accumulate_dtype=eff_cand_acc,
        effective_split_k_atomic_add=eff_split_k_atomic,
        max_bound_utilization=max_util,
        violations=tuple(violations),
        gate_payload=gate_payload,
    )

"""Deterministic Triton / CUDA Compilation Artifact & Reduction-Layout Auto-Extractor (`[Evolith-Drift-04]`).

Bridges Round-6 / Round-7 kernel evolution trials directly into Evolith's Lachesis-grade
admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`) without relying on
hand-authored or candidate-self-reported metadata:

1. **Triton AST Reduction & Schedule Extractor (`extract_triton_kernel_reduction_spec`)**:
   - Parses `@triton.jit` + `@triton.autotune` Python source (resolving module-level `tl` / `constexpr` /
     `Config` aliases, `CONFIGS` lists & list comprehensions, `.sum()` tensor methods, `Tuple`/`NamedExpr`
     assignments, and caller-to-helper argument dtype propagation across transitive `@triton.jit` callees).
   - Fails closed when `> 1` uncalled `@triton.jit` roots exist without an explicit `kernel_name`
     (ignoring self-recursive edges so dead self-calls cannot hide a kernel from root detection).
2. **Compiled PTX Cache Discovery (`discover_compiled_ptx_artifact`)**:
   - Collects ALL matching `.ptx` specializations (including every `@triton.autotune` variant)
     from a `.ptx` file or Triton cache/build directory, disambiguating `.entry` names while
     preserving `.param` identifiers intact for `allowed_output_params` confinement.
3. **AST-vs-PTX Cross-Validation, Sealed `gate_payload` & Trusted ABI Confinement (`build_triton_evolution_audit_bundle`)**:
   - Cross-checks AST `uses_fp_atomic_add` and `accumulate_dtype` against compiled PTX per `.entry`
     (global/generic FP `atom.*`/`red.*`/`cp.reduce.async.bulk`, narrow MMA accumulators, and
     per-entry half-only arithmetic), failing closed whenever PTX contradicts AST claims.
   - Resolves `trusted_output_arg_names` EXCLUSIVELY against the frozen incumbent ABI signature
     (requiring `cand_rt == inc_rt`, 1-to-1 non-aggregate PTX `.param` arity, and exact positional
     correspondence to block `.param` name-spoofing and `tl.constexpr` shift attacks).
   - Seals `"kernel_audit_passed"` and `"kernel_audit_violations"` directly inside `gate_payload`
     so downstream admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`,
     `evaluate_candidate`) reject failed audit bundles unconditionally.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections import deque
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.topology import PrecisionTrack
from evolith.formal.adam import verify_adam_checks
from evolith.formal.fa4 import verify_fa4_row_checks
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

_OUTPUT_ROUNDOFF_ORDER: dict[str, float] = {
    "fp32": 2.0**-24,
    "fp16": 2.0**-11,
    "bf16": 2.0**-8,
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

_KNOWN_TL_OPS: frozenset[str] = frozenset(
    {
        "zeros",
        "full",
        "cast",
        "arange",
        "program_id",
        "dot",
        "dot_scaled",
        "sum",
        "reduce",
        "cumsum",
        "atomic_add",
        "inline_asm_elementwise",
    }
)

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


@dataclass
class _TritonModuleEnv:
    triton_mod_aliases: set[str] = field(default_factory=lambda: {"triton"})
    tl_mod_aliases: set[str] = field(default_factory=lambda: {"tl", "triton.language"})
    jit_aliases: set[str] = field(default_factory=lambda: {"jit", "triton.jit"})
    autotune_aliases: set[str] = field(default_factory=lambda: {"autotune", "triton.autotune"})
    config_aliases: set[str] = field(default_factory=lambda: {"Config", "triton.Config"})
    constexpr_aliases: set[str] = field(
        default_factory=lambda: {"constexpr", "tl.constexpr", "triton.language.constexpr"}
    )
    tl_op_aliases: dict[str, str] = field(default_factory=dict)
    tl_dtype_aliases: dict[str, str] = field(default_factory=dict)
    module_consts: dict[str, ast.AST] = field(default_factory=dict)


class TritonKernelReductionSpec(BaseModel):
    """Static reduction, layout, and ABI metadata extracted from a `@triton.jit` Python kernel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kernel_name: str
    runtime_params: tuple[str, ...]
    constexpr_params: tuple[str, ...]
    unrecognized_param_annotations: tuple[str, ...] = ()
    has_varargs_or_kwargs: bool = False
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


def _build_triton_module_env(tree: ast.Module) -> _TritonModuleEnv:
    env = _TritonModuleEnv()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                bound = al.asname or al.name
                if al.name == "triton":
                    env.triton_mod_aliases.add(bound)
                    env.jit_aliases.add(f"{bound}.jit")
                    env.autotune_aliases.add(f"{bound}.autotune")
                    env.config_aliases.add(f"{bound}.Config")
                    env.tl_mod_aliases.add(f"{bound}.language")
                    env.constexpr_aliases.add(f"{bound}.language.constexpr")
                elif al.name == "triton.language":
                    env.tl_mod_aliases.add(bound)
                    env.constexpr_aliases.add(f"{bound}.constexpr")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "triton":
                for al in node.names:
                    bound = al.asname or al.name
                    if al.name == "jit":
                        env.jit_aliases.add(bound)
                    elif al.name == "autotune":
                        env.autotune_aliases.add(bound)
                    elif al.name == "Config":
                        env.config_aliases.add(bound)
                    elif al.name == "language":
                        env.tl_mod_aliases.add(bound)
                        env.constexpr_aliases.add(f"{bound}.constexpr")
            elif node.module.startswith("triton.language"):
                for al in node.names:
                    bound = al.asname or al.name
                    if al.name == "constexpr":
                        env.constexpr_aliases.add(bound)
                    elif al.name in _KNOWN_TL_OPS:
                        env.tl_op_aliases[bound] = al.name
                    elif al.name in _TRITON_DTYPE_ATTR_MAP:
                        env.tl_dtype_aliases[bound] = _TRITON_DTYPE_ATTR_MAP[al.name]

    def _bind_module_assign_pair(lhs_node: ast.AST, rhs_node: ast.AST) -> None:
        if isinstance(lhs_node, ast.Name):
            lhs = lhs_node.id
            env.module_consts[lhs] = rhs_node
            rhs_chain = _attr_chain(rhs_node)
            if rhs_chain:
                if rhs_chain in env.tl_mod_aliases:
                    env.tl_mod_aliases.add(lhs)
                    env.constexpr_aliases.add(f"{lhs}.constexpr")
                elif rhs_chain in env.triton_mod_aliases:
                    env.triton_mod_aliases.add(lhs)
                    env.jit_aliases.add(f"{lhs}.jit")
                    env.autotune_aliases.add(f"{lhs}.autotune")
                    env.config_aliases.add(f"{lhs}.Config")
                elif rhs_chain in env.constexpr_aliases or any(
                    rhs_chain == f"{m}.constexpr" for m in env.tl_mod_aliases
                ):
                    env.constexpr_aliases.add(lhs)
                elif rhs_chain in env.jit_aliases:
                    env.jit_aliases.add(lhs)
                elif rhs_chain in env.autotune_aliases:
                    env.autotune_aliases.add(lhs)
                elif rhs_chain in env.config_aliases:
                    env.config_aliases.add(lhs)
                else:
                    dt = _parse_triton_dtype_node(rhs_node, env)
                    if dt is not None:
                        env.tl_dtype_aliases[lhs] = dt
                    op_match = _resolve_tl_op_name(rhs_chain, env)
                    if op_match is not None:
                        env.tl_op_aliases[lhs] = op_match
        elif (
            isinstance(lhs_node, (ast.Tuple, ast.List))
            and isinstance(rhs_node, (ast.Tuple, ast.List))
            and len(lhs_node.elts) == len(rhs_node.elts)
        ):
            for l_el, r_el in zip(lhs_node.elts, rhs_node.elts, strict=True):
                _bind_module_assign_pair(l_el, r_el)

    # Second pass over module-level assignments (`CE = tl.constexpr`, `A, F16 = 1, tl.float16`, `CONFIGS = [...]`):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _bind_module_assign_pair(tgt, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _bind_module_assign_pair(node.target, node.value)
    return env


def _resolve_tl_op_name(chain: str, env: _TritonModuleEnv) -> str | None:
    if not chain:
        return None
    if chain in env.tl_op_aliases:
        return env.tl_op_aliases[chain]
    for mod in env.tl_mod_aliases:
        prefix = f"{mod}."
        if chain.startswith(prefix):
            rest = chain[len(prefix) :]
            tail = rest.split(".")[-1]
            if tail in _KNOWN_TL_OPS:
                return tail
    return None


def _is_triton_jit_decorator(dec: ast.AST, env: _TritonModuleEnv) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    chain = _attr_chain(target)
    return chain in env.jit_aliases or chain.endswith(".jit")


def _classify_param_annotation(
    ann: ast.AST | None,
    env: _TritonModuleEnv,
) -> Literal["none", "constexpr", "runtime", "unknown"]:
    if ann is None:
        return "none"
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            parsed_ann = ast.parse(ann.value.strip(), mode="eval").body
        except SyntaxError:
            return "unknown"
        if isinstance(parsed_ann, ast.Constant):
            return "unknown"
        return _classify_param_annotation(parsed_ann, env)
    chain = _attr_chain(ann)
    if chain in env.constexpr_aliases or any(
        chain == f"{m}.constexpr" for m in env.tl_mod_aliases
    ):
        return "constexpr"
    if isinstance(ann, ast.Subscript):
        base_kind = _classify_param_annotation(ann.value, env)
        return "constexpr" if base_kind == "constexpr" else "unknown"
    if not isinstance(ann, ast.Constant) and _parse_triton_dtype_node(ann, env) is not None:
        return "runtime"
    if chain in {"int", "float", "bool"} and chain not in env.module_consts:
        return "runtime"
    if any(chain == f"{m}.tensor" for m in env.tl_mod_aliases):
        return "runtime"
    if isinstance(ann, ast.Call):
        c_chain = _attr_chain(ann.func)
        if any(c_chain == f"{m}.pointer_type" for m in env.tl_mod_aliases):
            return "runtime"
    return "unknown"


def _literal_ast_value(
    node: ast.AST,
    local_bindings: dict[str, int | float | bool | str] | None = None,
) -> int | float | bool | str | None:
    if isinstance(node, ast.Name) and local_bindings is not None and node.id in local_bindings:
        return local_bindings[node.id]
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


def _parse_triton_dtype_node(
    node: ast.AST | None,
    env: _TritonModuleEnv,
    local_dtype_aliases: dict[str, str] | None = None,
) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Name) and local_dtype_aliases is not None and node.id in local_dtype_aliases:
        return local_dtype_aliases[node.id]
    chain = _attr_chain(node)
    if chain:
        if chain in env.tl_dtype_aliases:
            return env.tl_dtype_aliases[chain]
        for mod in env.tl_mod_aliases:
            if chain.startswith(f"{mod}."):
                tail = chain.split(".")[-1]
                if tail in _TRITON_DTYPE_ATTR_MAP:
                    return _TRITON_DTYPE_ATTR_MAP[tail]
        tail = chain.split(".")[-1]
        if tail in _TRITON_DTYPE_ATTR_MAP and ("." in chain or tail in env.tl_dtype_aliases):
            return _TRITON_DTYPE_ATTR_MAP[tail]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        key = node.value.strip().lower()
        return _TRITON_DTYPE_ATTR_MAP.get(key)
    return None


def _parse_single_config_call(
    elt: ast.AST,
    env: _TritonModuleEnv,
    local_bindings: dict[str, int | float | bool | str] | None = None,
    local_dtype_bindings: dict[str, str] | None = None,
) -> tuple[dict[str, object], dict[str, str]] | None:
    if not isinstance(elt, ast.Call):
        return None
    c_chain = _attr_chain(elt.func)
    if not (c_chain in env.config_aliases or c_chain.endswith(".Config")):
        return None
    row: dict[str, object] = {}
    dtype_knobs: dict[str, str] = {}

    def _record_cfg_kv(key: str, val_node: ast.AST) -> None:
        if not isinstance(val_node, ast.Constant):
            dt = _parse_triton_dtype_node(val_node, env, local_dtype_bindings)
            if dt is not None:
                row[key] = dt
                dtype_knobs[key] = dt
                return
        lit = _literal_ast_value(val_node, local_bindings)
        if lit is not None:
            row[key] = lit
            if isinstance(lit, str) and lit in _DTYPE_WIDTH_ORDER:
                dtype_knobs[key] = lit

    if elt.args and isinstance(elt.args[0], ast.Dict):
        for k_node, v_node in zip(elt.args[0].keys, elt.args[0].values, strict=True):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and v_node is not None:
                _record_cfg_kv(k_node.value, v_node)
    for kw in elt.keywords:
        if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
            for k_node, v_node in zip(kw.value.keys, kw.value.values, strict=True):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and v_node is not None:
                    _record_cfg_kv(k_node.value, v_node)
        elif kw.arg is not None:
            _record_cfg_kv(kw.arg, kw.value)
    return (dict(sorted(row.items())), dtype_knobs) if row else None


def _expand_config_collection_node(
    cfg_node: ast.AST,
    env: _TritonModuleEnv,
    visited_vars: set[str],
) -> tuple[list[dict[str, object]], list[str], list[dict[str, str]]]:
    """Expand `[triton.Config(...)]`, module `CONFIGS` references, and simple `ListComp`s."""
    configs: list[dict[str, object]] = []
    opaque_fingerprints: list[str] = []
    config_dtypes: list[dict[str, str]] = []

    if isinstance(cfg_node, ast.Name):
        if cfg_node.id not in visited_vars and cfg_node.id in env.module_consts:
            return _expand_config_collection_node(
                env.module_consts[cfg_node.id],
                env,
                visited_vars | {cfg_node.id},
            )
        opaque_fingerprints.append(ast.dump(cfg_node, include_attributes=False))
        return configs, opaque_fingerprints, config_dtypes

    if isinstance(cfg_node, (ast.List, ast.Tuple)):
        for elt in cfg_node.elts:
            parsed = _parse_single_config_call(elt, env)
            if parsed is not None:
                configs.append(parsed[0])
                config_dtypes.append(parsed[1])
            else:
                opaque_fingerprints.append(ast.dump(elt, include_attributes=False))
        return configs, opaque_fingerprints, config_dtypes

    if isinstance(cfg_node, ast.ListComp) and len(cfg_node.generators) == 1:
        gen = cfg_node.generators[0]
        iter_node: ast.AST = gen.iter
        if isinstance(iter_node, ast.Name) and iter_node.id in env.module_consts:
            iter_node = env.module_consts[iter_node.id]
        if isinstance(iter_node, (ast.List, ast.Tuple)) and not gen.ifs:
            expanded_all = True
            for item_node in iter_node.elts:
                bindings: dict[str, int | float | bool | str] = {}
                dt_bindings: dict[str, str] = {}
                if isinstance(gen.target, ast.Name):
                    dt_item = (
                        _parse_triton_dtype_node(item_node, env)
                        if not isinstance(item_node, ast.Constant)
                        else None
                    )
                    lit = _literal_ast_value(item_node)
                    if dt_item is not None:
                        dt_bindings[gen.target.id] = dt_item
                        bindings[gen.target.id] = dt_item
                    elif lit is not None:
                        bindings[gen.target.id] = lit
                    else:
                        expanded_all = False
                elif isinstance(gen.target, ast.Tuple) and isinstance(item_node, (ast.Tuple, ast.List)) and len(gen.target.elts) == len(item_node.elts):
                    for t_el, v_el in zip(gen.target.elts, item_node.elts, strict=True):
                        dt_el = (
                            _parse_triton_dtype_node(v_el, env)
                            if not isinstance(v_el, ast.Constant)
                            else None
                        )
                        lit = _literal_ast_value(v_el)
                        if isinstance(t_el, ast.Name) and dt_el is not None:
                            dt_bindings[t_el.id] = dt_el
                            bindings[t_el.id] = dt_el
                        elif isinstance(t_el, ast.Name) and lit is not None:
                            bindings[t_el.id] = lit
                        else:
                            expanded_all = False
                else:
                    expanded_all = False
                parsed = (
                    _parse_single_config_call(cfg_node.elt, env, bindings, dt_bindings)
                    if bindings
                    else None
                )
                if parsed is not None:
                    configs.append(parsed[0])
                    config_dtypes.append(parsed[1])
                else:
                    expanded_all = False
            if not expanded_all:
                opaque_fingerprints.append(ast.dump(cfg_node, include_attributes=False))
            return configs, opaque_fingerprints, config_dtypes

    opaque_fingerprints.append(ast.dump(cfg_node, include_attributes=False))
    return configs, opaque_fingerprints, config_dtypes


def _extract_autotune_configs(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    env: _TritonModuleEnv,
) -> tuple[list[dict[str, object]], list[str], list[dict[str, str]]]:
    configs: list[dict[str, object]] = []
    opaque: list[str] = []
    cfg_dtypes: list[dict[str, str]] = []
    for dec in fn_node.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        chain = _attr_chain(dec.func)
        if not (chain in env.autotune_aliases or chain.endswith(".autotune")):
            continue
        cfg_list_node: ast.AST | None = None
        for kw in dec.keywords:
            if kw.arg == "configs":
                cfg_list_node = kw.value
                break
        if cfg_list_node is None and dec.args:
            cfg_list_node = dec.args[0]
        if cfg_list_node is not None:
            c_rows, c_op, c_dts = _expand_config_collection_node(cfg_list_node, env, set())
            configs.extend(c_rows)
            opaque.extend(c_op)
            cfg_dtypes.extend(c_dts)
    configs.sort(key=lambda d: repr(sorted(d.items())))
    return configs, opaque, cfg_dtypes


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


def _extract_function_default_dtype_aliases(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    env: _TritonModuleEnv,
) -> dict[str, str]:
    out: dict[str, str] = {}
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    offset = len(pos_args) - len(fn_node.args.defaults)
    for idx, arg in enumerate(pos_args):
        if idx >= offset:
            def_node = fn_node.args.defaults[idx - offset]
            if not isinstance(def_node, ast.Constant):
                dt = _parse_triton_dtype_node(def_node, env)
                if dt is not None:
                    out[arg.arg] = dt
    for kw_arg, kw_def in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults, strict=True):
        if kw_def is not None and not isinstance(kw_def, ast.Constant):
            dt = _parse_triton_dtype_node(kw_def, env)
            if dt is not None:
                out[kw_arg.arg] = dt
    return out


def _merge_narrower_dtype_map(dst: dict[str, str], src: dict[str, str]) -> bool:
    changed = False
    for k, v in src.items():
        if k not in dst:
            dst[k] = v
            changed = True
        elif (
            dst[k] in _DTYPE_WIDTH_ORDER
            and v in _DTYPE_WIDTH_ORDER
            and _DTYPE_WIDTH_ORDER[v] < _DTYPE_WIDTH_ORDER[dst[k]]
        ):
            dst[k] = v
            changed = True
    return changed


def _scan_jit_function_body(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    env: _TritonModuleEnv,
    known_jit_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    seed_var_dtypes: dict[str, str] | None = None,
    seed_dtype_aliases: dict[str, str] | None = None,
) -> tuple[
    list[str],
    bool,
    bool,
    bool,
    list[str],
    set[str],
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
]:
    """Scan a `@triton.jit` function AST for accumulator dtypes, FP atomics, inline asm, and helper calls."""
    var_dtypes: dict[str, str] = dict(seed_var_dtypes or {})
    local_dtype_aliases: dict[str, str] = dict(seed_dtype_aliases or {})
    observed_red_dtypes: list[str] = []
    reduction_ops: list[str] = []
    uses_fp_atomic = False
    uses_inline_asm = False
    has_loop_red = False
    called_helpers: set[str] = set()
    callee_arg_dtypes: dict[str, dict[str, str]] = {}
    callee_dtype_aliases: dict[str, dict[str, str]] = {}

    def _record_var_dtype(name: str, dt: str | None) -> None:
        if dt is None:
            return
        if name in var_dtypes and var_dtypes[name] in _DTYPE_WIDTH_ORDER and dt in _DTYPE_WIDTH_ORDER:
            if _DTYPE_WIDTH_ORDER[dt] < _DTYPE_WIDTH_ORDER[var_dtypes[name]]:
                var_dtypes[name] = dt
        else:
            var_dtypes[name] = dt

    def _record_local_dtype_alias(name: str, dt: str | None) -> None:
        if dt is None:
            return
        if (
            name in local_dtype_aliases
            and local_dtype_aliases[name] in _DTYPE_WIDTH_ORDER
            and dt in _DTYPE_WIDTH_ORDER
        ):
            if _DTYPE_WIDTH_ORDER[dt] < _DTYPE_WIDTH_ORDER[local_dtype_aliases[name]]:
                local_dtype_aliases[name] = dt
        else:
            local_dtype_aliases[name] = dt

    def _parse_dt(node: ast.AST | None) -> str | None:
        return _parse_triton_dtype_node(node, env, local_dtype_aliases)

    def _infer_expr_dtype(expr: ast.AST | None) -> str | None:
        if expr is None:
            return None
        if isinstance(expr, ast.NamedExpr):
            return _infer_expr_dtype(expr.value)
        if isinstance(expr, ast.Name):
            return (
                var_dtypes.get(expr.id)
                or local_dtype_aliases.get(expr.id)
                or env.tl_dtype_aliases.get(expr.id)
            )
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, bool) or isinstance(expr.value, int):
                return "int"
            if isinstance(expr.value, float):
                return "fp32"
            return None
        if isinstance(expr, ast.IfExp):
            b_dt = _infer_expr_dtype(expr.body)
            o_dt = _infer_expr_dtype(expr.orelse)
            if b_dt == "int" and o_dt == "int":
                return "int"
            float_arms = [d for d in (b_dt, o_dt) if d in _DTYPE_WIDTH_ORDER]
            if float_arms:
                return min(float_arms, key=lambda d: _DTYPE_WIDTH_ORDER[d])
            return None
        if isinstance(expr, ast.Call):
            c_chain = _attr_chain(expr.func)
            tl_op = _resolve_tl_op_name(c_chain, env)
            if isinstance(expr.func, ast.Attribute):
                if expr.func.attr == "to":
                    if expr.args:
                        dt = _parse_dt(expr.args[0])
                        if dt is not None:
                            return dt
                    for kw in expr.keywords:
                        if kw.arg == "dtype":
                            dt = _parse_dt(kw.value)
                            if dt is not None:
                                return dt
                elif expr.func.attr in {"sum", "cumsum"} and tl_op is None:
                    for kw in expr.keywords:
                        if kw.arg == "dtype":
                            dt = _parse_dt(kw.value)
                            if dt is not None:
                                return dt
                    return _infer_expr_dtype(expr.func.value)
            if tl_op == "cast":
                if len(expr.args) >= 2:
                    dt = _parse_dt(expr.args[1])
                    if dt is not None:
                        return dt
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        dt = _parse_dt(kw.value)
                        if dt is not None:
                            return dt
            if tl_op == "zeros":
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        return _parse_dt(kw.value) or "fp32"
                if len(expr.args) >= 2:
                    return _parse_dt(expr.args[1]) or "fp32"
                return "fp32"
            if tl_op == "full":
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        return _parse_dt(kw.value)
                if len(expr.args) >= 3:
                    return _parse_dt(expr.args[2])
                if len(expr.args) >= 2:
                    return _infer_expr_dtype(expr.args[1])
            if tl_op in {"arange", "program_id"}:
                return "int"
            if tl_op in {"dot", "dot_scaled"}:
                for kw in expr.keywords:
                    if kw.arg in {"out_dtype", "acc_dtype"}:
                        dt = _parse_dt(kw.value)
                        if dt is not None:
                            return dt
                for kw in expr.keywords:
                    if kw.arg == "acc":
                        dt = _infer_expr_dtype(kw.value)
                        if dt is not None:
                            return dt
                acc_pos = 4 if tl_op == "dot_scaled" else 2
                if len(expr.args) > acc_pos:
                    dt = _infer_expr_dtype(expr.args[acc_pos])
                    if dt is not None:
                        return dt
                return "fp32"
            if tl_op in {"sum", "reduce", "cumsum"}:
                for kw in expr.keywords:
                    if kw.arg == "dtype":
                        dt = _parse_dt(kw.value)
                        if dt is not None:
                            return dt
                if expr.args:
                    return _infer_expr_dtype(expr.args[0])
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
        tl_op = _resolve_tl_op_name(c_chain, env)

        callee_name: str | None = None
        if c_chain in known_jit_funcs:
            callee_name = c_chain
        elif short_name in known_jit_funcs and "." not in c_chain:
            callee_name = short_name
        if callee_name is not None:
            called_helpers.add(callee_name)
            callee_fn = known_jit_funcs[callee_name]
            c_params = [a.arg for a in (*callee_fn.args.posonlyargs, *callee_fn.args.args)]
            c_map = callee_arg_dtypes.setdefault(callee_name, {})
            c_dt_map = callee_dtype_aliases.setdefault(callee_name, {})

            def _bind_callee_arg(param_n: str, arg_expr: ast.AST) -> None:
                is_tensor_var = isinstance(arg_expr, ast.Name) and arg_expr.id in var_dtypes
                sym_dt = (
                    _parse_dt(arg_expr)
                    if (not is_tensor_var and not isinstance(arg_expr, ast.Constant))
                    else None
                )
                if sym_dt is not None:
                    _merge_narrower_dtype_map(c_dt_map, {param_n: sym_dt})
                    return
                adt = _infer_expr_dtype(arg_expr)
                if adt is not None:
                    _merge_narrower_dtype_map(c_map, {param_n: adt})

            for pos_i, arg_expr in enumerate(call_node.args):
                if pos_i < len(c_params):
                    _bind_callee_arg(c_params[pos_i], arg_expr)
            for kw in call_node.keywords:
                if kw.arg is not None:
                    _bind_callee_arg(kw.arg, kw.value)

        if tl_op == "inline_asm_elementwise" or short_name == "inline_asm_elementwise":
            uses_inline_asm = True

        if tl_op == "atomic_add" or short_name == "atomic_add":
            val_node: ast.AST | None = call_node.args[1] if len(call_node.args) >= 2 else None
            for kw in call_node.keywords:
                if kw.arg in {"val", "value"}:
                    val_node = kw.value
                    break
            val_dt = _infer_expr_dtype(val_node)
            if val_dt != "int":
                uses_fp_atomic = True

        if tl_op in {"dot", "dot_scaled"}:
            reduction_ops.append(f"tl.{tl_op}")
            dot_dt = _infer_expr_dtype(call_node) or "fp32"
            if dot_dt in _DTYPE_WIDTH_ORDER:
                observed_red_dtypes.append(dot_dt)
        elif tl_op in {"sum", "reduce", "cumsum"}:
            reduction_ops.append(f"tl.{tl_op}")
            red_dt = _infer_expr_dtype(call_node) or "fp32"
            if red_dt in _DTYPE_WIDTH_ORDER:
                observed_red_dtypes.append(red_dt)
        elif isinstance(call_node.func, ast.Attribute) and call_node.func.attr in {"sum", "cumsum"}:
            reduction_ops.append(f"tensor.{call_node.func.attr}")
            red_dt = _infer_expr_dtype(call_node) or "fp32"
            if red_dt in _DTYPE_WIDTH_ORDER:
                observed_red_dtypes.append(red_dt)

    def _assign_target_value(tgt: ast.AST, val_expr: ast.AST, *, in_loop: bool) -> None:
        nonlocal has_loop_red
        if isinstance(tgt, ast.Name):
            if not isinstance(val_expr, ast.Constant):
                sym_dt = _parse_dt(val_expr)
                if sym_dt is not None:
                    _record_local_dtype_alias(tgt.id, sym_dt)
            rhs_dt = _infer_expr_dtype(val_expr)
            if in_loop and tgt.id in var_dtypes and var_dtypes[tgt.id] in _DTYPE_WIDTH_ORDER:
                if any(isinstance(n, ast.Name) and n.id == tgt.id for n in ast.walk(val_expr)):
                    has_loop_red = True
                    observed_red_dtypes.append(var_dtypes[tgt.id])
            _record_var_dtype(tgt.id, rhs_dt)
        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val_expr, (ast.Tuple, ast.List)):
            if len(tgt.elts) == len(val_expr.elts):
                for t_el, v_el in zip(tgt.elts, val_expr.elts, strict=True):
                    _assign_target_value(t_el, v_el, in_loop=in_loop)

    def _walk_expr_nodes(expr: ast.AST | None, *, in_loop: bool) -> None:
        nonlocal has_loop_red
        if expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                t_id = sub.target.id
                if not isinstance(sub.value, ast.Constant):
                    sym_dt = _parse_dt(sub.value)
                    if sym_dt is not None:
                        _record_local_dtype_alias(t_id, sym_dt)
                rhs_dt = _infer_expr_dtype(sub.value)
                if in_loop and t_id in var_dtypes and var_dtypes[t_id] in _DTYPE_WIDTH_ORDER:
                    if any(isinstance(n, ast.Name) and n.id == t_id for n in ast.walk(sub.value)):
                        has_loop_red = True
                        observed_red_dtypes.append(var_dtypes[t_id])
                _record_var_dtype(t_id, rhs_dt)
            if isinstance(sub, ast.Call):
                _visit_call(sub)

    def _walk_stmts(stmts: Sequence[ast.stmt], *, in_loop: bool) -> None:
        nonlocal has_loop_red
        for st in stmts:
            if isinstance(st, ast.For):
                _walk_expr_nodes(st.iter, in_loop=in_loop)
                _walk_stmts(st.body, in_loop=True)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.While):
                _walk_expr_nodes(st.test, in_loop=True)
                _walk_stmts(st.body, in_loop=True)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.If):
                _walk_expr_nodes(st.test, in_loop=in_loop)
                _walk_stmts(st.body, in_loop=in_loop)
                _walk_stmts(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, ast.With):
                for item in st.items:
                    _walk_expr_nodes(item.context_expr, in_loop=in_loop)
                _walk_stmts(st.body, in_loop=in_loop)
                continue

            _walk_expr_nodes(st, in_loop=in_loop)

            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    _assign_target_value(tgt, st.value, in_loop=in_loop)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                _assign_target_value(st.target, st.value, in_loop=in_loop)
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
        callee_arg_dtypes,
        callee_dtype_aliases,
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

    env = _build_triton_module_env(tree)

    jit_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            _is_triton_jit_decorator(dec, env) for dec in node.decorator_list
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

    initial_scans = {
        name: _scan_jit_function_body(fn, env=env, known_jit_funcs=jit_funcs)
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
        # Exclude self-edges (`c != fn_n`) so a dead self-call cannot hide a kernel from `root_entries`:
        called_anywhere: set[str] = set()
        for fn_n, scan_res in initial_scans.items():
            called_anywhere.update(c for c in scan_res[5] if c != fn_n)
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
    unrecognized_anns: list[str] = []
    default_knobs: dict[str, object] = {}
    has_varargs_or_kwargs = (
        target_fn.args.vararg is not None or target_fn.args.kwarg is not None
    )

    all_args = list(target_fn.args.posonlyargs) + list(target_fn.args.args)
    num_pos_defaults = len(target_fn.args.defaults)
    pos_default_offset = len(all_args) - num_pos_defaults
    for idx, arg in enumerate(all_args):
        ann_kind = _classify_param_annotation(arg.annotation, env)
        if ann_kind == "constexpr":
            constexpr_params.append(arg.arg)
        else:
            runtime_params.append(arg.arg)
            if ann_kind == "unknown":
                unrecognized_anns.append(arg.arg)
        if idx >= pos_default_offset:
            def_node = target_fn.args.defaults[idx - pos_default_offset]
            d_val = _literal_ast_value(def_node)
            d_dt = _parse_triton_dtype_node(def_node, env) if not isinstance(def_node, ast.Constant) else None
            if d_val is not None and (ann_kind == "constexpr" or arg.arg in _LAYOUT_KNOB_NAMES):
                default_knobs[arg.arg] = d_val
            elif d_dt is not None and ann_kind == "constexpr":
                default_knobs[arg.arg] = d_dt

    for kw_arg, kw_def in zip(target_fn.args.kwonlyargs, target_fn.args.kw_defaults, strict=True):
        ann_kind = _classify_param_annotation(kw_arg.annotation, env)
        if ann_kind == "constexpr":
            constexpr_params.append(kw_arg.arg)
        else:
            runtime_params.append(kw_arg.arg)
            if ann_kind == "unknown":
                unrecognized_anns.append(kw_arg.arg)
        if kw_def is not None:
            d_val = _literal_ast_value(kw_def)
            d_dt = _parse_triton_dtype_node(kw_def, env) if not isinstance(kw_def, ast.Constant) else None
            if d_val is not None and (ann_kind == "constexpr" or kw_arg.arg in _LAYOUT_KNOB_NAMES):
                default_knobs[kw_arg.arg] = d_val
            elif d_dt is not None and ann_kind == "constexpr":
                default_knobs[kw_arg.arg] = d_dt

    autotune_configs, opaque_autotune_ast, autotune_dtype_maps = _extract_autotune_configs(target_fn, env)

    root_dtype_seed: dict[str, str] = {}
    target_def_dtypes = _extract_function_default_dtype_aliases(target_fn, env)
    for k_def, v_def in target_def_dtypes.items():
        if not autotune_configs or any(k_def not in cfg for cfg in autotune_configs):
            _merge_narrower_dtype_map(root_dtype_seed, {k_def: v_def})
    for cfg_dt_map in autotune_dtype_maps:
        _merge_narrower_dtype_map(root_dtype_seed, cfg_dt_map)

    # Transitive closure across same-module `@triton.jit` helpers with caller->callee arg & dtype-knob propagation:
    helper_seeds: dict[str, dict[str, str]] = {selected_name: {}}
    helper_dtype_seeds: dict[str, dict[str, str]] = {
        fn_n: _extract_function_default_dtype_aliases(fn_obj, env)
        for fn_n, fn_obj in jit_funcs.items()
    }
    _merge_narrower_dtype_map(helper_dtype_seeds.setdefault(selected_name, {}), root_dtype_seed)

    final_scans: dict[
        str,
        tuple[
            list[str],
            bool,
            bool,
            bool,
            list[str],
            set[str],
            dict[str, dict[str, str]],
            dict[str, dict[str, str]],
        ],
    ] = {}
    visited_fns: list[str] = []
    queue_fns: deque[str] = deque([selected_name])
    seen_fns: set[str] = {selected_name}
    while queue_fns:
        cur_fn = queue_fns.popleft()
        visited_fns.append(cur_fn)
        cur_scan = _scan_jit_function_body(
            jit_funcs[cur_fn],
            env=env,
            known_jit_funcs=jit_funcs,
            seed_var_dtypes=helper_seeds.get(cur_fn),
            seed_dtype_aliases=helper_dtype_seeds.get(cur_fn),
        )
        final_scans[cur_fn] = cur_scan
        all_callees = set(cur_scan[6]) | set(cur_scan[7])
        for callee in sorted(all_callees):
            dst_seed = helper_seeds.setdefault(callee, {})
            dst_dt_seed = helper_dtype_seeds.setdefault(callee, {})
            changed_var = _merge_narrower_dtype_map(dst_seed, cur_scan[6].get(callee, {}))
            changed_dt = _merge_narrower_dtype_map(dst_dt_seed, cur_scan[7].get(callee, {}))
            if callee in jit_funcs and (changed_var or changed_dt):
                if callee not in seen_fns or callee not in queue_fns:
                    seen_fns.add(callee)
                    queue_fns.append(callee)
        for callee in sorted(cur_scan[5]):
            if callee in jit_funcs and callee not in seen_fns:
                seen_fns.add(callee)
                queue_fns.append(callee)

    visited_fns = list(dict.fromkeys(visited_fns))

    acc_dtype: AccumulateDtype = "fp32"
    all_red_dtypes: list[str] = []
    uses_fp_atomic = False
    uses_inline_asm = False
    has_loop_red = False
    red_ops: list[str] = []
    for fn_n in visited_fns:
        r_dts, fp_at, inl_asm, loop_r, r_ops, _, _, _ = final_scans[fn_n]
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
    if opaque_autotune_ast:
        layout_summary["opaque_autotune_ast"] = opaque_autotune_ast

    return TritonKernelReductionSpec(
        kernel_name=selected_name,
        runtime_params=tuple(runtime_params),
        constexpr_params=tuple(constexpr_params),
        unrecognized_param_annotations=tuple(unrecognized_anns),
        has_varargs_or_kwargs=has_varargs_or_kwargs,
        called_jit_helpers=tuple(fn for fn in visited_fns if fn != selected_name),
        layout=layout_summary,
        accumulate_dtype=acc_dtype,
        uses_fp_atomic_add=uses_fp_atomic,
        uses_inline_asm=uses_inline_asm,
        has_loop_reduction=has_loop_red,
        reduction_ops=tuple(dict.fromkeys(red_ops)),
    )


_TRITON_LEGACY_SPEC_RE = re.compile(r"^0d[0-9cde_]*$")
_NUMBERED_PARAM_SUFFIX_RE = re.compile(r"(?:^|_)param_(\d+)$")
_INTERNAL_AUTOTUNE_SUFFIX_RE = re.compile(r"^(?P<base>.+)__autotune_spec_(?P<idx>[1-9]\d*)$")


def _consume_itanium_source_name(symbol: str, pos: int) -> tuple[str, int] | None:
    """Parse an Itanium `<source-name>` (`<positive-length><identifier>`) starting at `pos`."""
    n = len(symbol)
    if pos >= n or not symbol[pos].isdigit() or symbol[pos] == "0":
        return None
    start = pos
    while pos < n and symbol[pos].isdigit():
        pos += 1
    seg_len = int(symbol[start:pos])
    if seg_len <= 0 or pos + seg_len > n:
        return None
    seg = symbol[pos : pos + seg_len]
    if not all(c.isalnum() or c in "_$" for c in seg):
        return None
    return seg, pos + seg_len


def _step_itanium_token(symbol: str, idx: int, depth: int) -> tuple[int, int] | None:
    """Advance one token in an Itanium C++ ABI `<type>` / `<template-arg>`, tracking `... E` scope depth."""
    n = len(symbol)
    ch = symbol[idx]
    if ch == "E":
        if depth <= 0:
            return None
        return idx + 1, depth - 1
    if ch in ("I", "N", "J", "X", "F", "Z"):
        return idx + 1, depth + 1
    if ch == "D":
        if idx + 1 >= n:
            return None
        nxt = symbol[idx + 1]
        if nxt in ("t", "T"):
            return idx + 2, depth + 1
        if nxt == "v":
            j = idx + 2
            if j < n and symbol[j].isdigit():
                while j < n and symbol[j].isdigit():
                    j += 1
                if j >= n or symbol[j] != "_":
                    return None
                return j + 1, depth
            if j < n and symbol[j] == "_":
                return j + 1, depth
            return j, depth
        if nxt == "F":
            j = idx + 2
            start = j
            while j < n and symbol[j].isdigit():
                j += 1
            if j == start or j >= n:
                return None
            if symbol[j] == "_" or symbol[j].isalpha():
                return j + 1, depth
            return None
        return idx + 2, depth
    if ch == "S":
        if idx + 1 >= n:
            return None
        nxt = symbol[idx + 1]
        if nxt in "tasbiod_":
            return idx + 2, depth
        j = idx + 1
        while j < n and (symbol[j].isdigit() or ("A" <= symbol[j] <= "Z")):
            j += 1
        if j == idx + 1 or j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch == "T":
        j = idx + 1
        while j < n and symbol[j].isdigit():
            j += 1
        if j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch == "A":
        j = idx + 1
        if j < n and symbol[j].isdigit():
            while j < n and symbol[j].isdigit():
                j += 1
            if j >= n or symbol[j] != "_":
                return None
            return j + 1, depth
        if j < n and symbol[j] == "_":
            return j + 1, depth
        return j, depth
    if ch == "L":
        j = idx + 1
        if j >= n:
            return None
        if symbol[j : j + 2] == "_Z":
            return j, depth + 1
        if symbol[j] == "N":
            after_n = _skip_itanium_e_scope(symbol, j)
            if after_n is None:
                return None
            j = after_n
        elif symbol[j].isdigit():
            after_id = _consume_itanium_source_name(symbol, j)
            if after_id is None:
                return None
            j = after_id[1]
            if j < n and symbol[j] == "I":
                after_tpl = _skip_itanium_e_scope(symbol, j)
                if after_tpl is None:
                    return None
                j = after_tpl
        elif symbol[j] == "S":
            st = _step_itanium_token(symbol, j, depth)
            if st is None:
                return None
            j = st[0]
        elif symbol[j : j + 2] == "Dn":
            j += 2
        else:
            j += 1
        end_lit = symbol.find("E", j)
        if end_lit < 0:
            return None
        if not all(c.isalnum() or c in "_-" for c in symbol[j:end_lit]):
            return None
        return end_lit + 1, depth
    if ch == "f" and symbol[idx : idx + 2] == "fp":
        j = idx + 2
        while j < n and symbol[j] in "rVK":
            j += 1
        while j < n and symbol[j].isdigit():
            j += 1
        if j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch.isdigit():
        res = _consume_itanium_source_name(symbol, idx)
        if res is None:
            return None
        return res[1], depth
    if not (ch.isalnum() or ch in "_$"):
        return None
    return idx + 1, depth


def _skip_itanium_e_scope(symbol: str, pos: int) -> int | None:
    """Advance past a balanced `... E` Itanium scope (`I...E`, `N...E`, etc.), or None if malformed."""
    n = len(symbol)
    if pos >= n:
        return None
    st = _step_itanium_token(symbol, pos, 0)
    if st is None or st[1] != 1:
        return None
    idx, depth = st
    while idx < n and depth > 0:
        st = _step_itanium_token(symbol, idx, depth)
        if st is None:
            return None
        idx, depth = st
    return idx if depth == 0 else None


def _validate_itanium_bare_function_tail(symbol: str, pos: int) -> bool:
    """Verify `<bare-function-type>` tail has >=1 token and balanced `... E` scopes with no extra `E`."""
    n = len(symbol)
    if pos >= n:
        return False
    idx = pos
    depth = 0
    while idx < n:
        st = _step_itanium_token(symbol, idx, depth)
        if st is None:
            return False
        idx, depth = st
    return depth == 0


def _demangle_itanium_kernel_basename(symbol: str) -> str | None:
    """Extract the exact unqualified function identifier from an Itanium C++ ABI `_Z...` `.entry` symbol."""
    if not symbol.startswith("_Z") or len(symbol) < 4:
        return None
    n = len(symbol)
    if symbol.startswith("_ZN"):
        pos = 3
        while pos < n and symbol[pos] in "rVK":
            pos += 1
        segments: list[str] = []
        if pos < n and symbol[pos : pos + 2] == "St":
            segments.append("std")
            pos += 2
        while pos < n and symbol[pos] != "E":
            if symbol[pos] == "S" and not segments:
                st = _step_itanium_token(symbol, pos, 0)
                if st is None or st[1] != 0:
                    return None
                segments.append("<subst>")
                pos = st[0]
                if pos < n and symbol[pos] == "I":
                    after_tpl = _skip_itanium_e_scope(symbol, pos)
                    if after_tpl is None:
                        return None
                    pos = after_tpl
                continue
            src = _consume_itanium_source_name(symbol, pos)
            if src is None:
                return None
            seg, pos = src
            segments.append(seg)
            if pos < n and symbol[pos] == "I":
                after_tpl = _skip_itanium_e_scope(symbol, pos)
                if after_tpl is None:
                    return None
                pos = after_tpl
        if pos >= n or symbol[pos] != "E" or not segments or segments[-1] == "<subst>":
            return None
        pos += 1
        while pos < n and symbol[pos] in "rVKRO":
            pos += 1
        if not _validate_itanium_bare_function_tail(symbol, pos):
            return None
        return segments[-1]

    src = _consume_itanium_source_name(symbol, 2)
    if src is None:
        return None
    fn_name, pos = src
    if pos < n and symbol[pos] == "I":
        after_tpl = _skip_itanium_e_scope(symbol, pos)
        if after_tpl is None:
            return None
        pos = after_tpl
    if not _validate_itanium_bare_function_tail(symbol, pos):
        return None
    return fn_name


def _strip_internal_autotune_suffix(
    entry_name: str,
    *,
    allow_internal_autotune_suffix: bool,
) -> str | None:
    if "__autotune_spec_" not in entry_name:
        return entry_name
    if not allow_internal_autotune_suffix:
        return None
    m = _INTERNAL_AUTOTUNE_SUFFIX_RE.fullmatch(entry_name)
    if m is None or "__autotune_spec_" in m.group("base"):
        return None
    return m.group("base")


def _entry_name_matches_kernel(
    entry_name: str,
    kernel_name: str,
    *,
    allow_internal_autotune_suffix: bool = False,
) -> bool:
    if not entry_name or not kernel_name:
        return False
    base_entry = _strip_internal_autotune_suffix(
        entry_name,
        allow_internal_autotune_suffix=allow_internal_autotune_suffix,
    )
    if base_entry is None:
        return False
    if base_entry == kernel_name:
        return True
    prefix = f"{kernel_name}_"
    if base_entry.startswith(prefix):
        suffix = base_entry[len(prefix) :]
        if _TRITON_LEGACY_SPEC_RE.fullmatch(suffix) is not None:
            return True
    return _demangle_itanium_kernel_basename(base_entry) == kernel_name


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
        reserved_entries = [en for en in entries if "__autotune_spec_" in en]
        if reserved_entries:
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` contains reserved internal "
                f"disambiguation suffix `__autotune_spec_` in `.entry` {reserved_entries} "
                "| external `.ptx` artifacts cannot forge internal multi-specialization tags "
                "| Fix: emit unmodified compiler `.entry` identifiers without `__autotune_spec_`."
            )
        all_seen_entries.extend(entries)
        if kernel_name is None:
            matched_files.append(pf)
            matched_texts.append(txt)
        else:
            matching_entries = [en for en in entries if _entry_name_matches_kernel(en, kernel_name)]
            if matching_entries:
                unrelated = [en for en in entries if not _entry_name_matches_kernel(en, kernel_name)]
                if unrelated:
                    raise ValueError(
                        f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` mixes target kernel `{kernel_name}` "
                        f"with unrelated `.entry` kernel(s) {unrelated} "
                        "| mixed `.entry` modules could smuggle unverified or name-colliding kernels into a single artifact "
                        "| Fix: emit dedicated `.ptx` modules containing only `.entry` specializations for `kernel_name`."
                    )
                matched_files.append(pf)
                matched_texts.append(txt)

    if not matched_files:
        raise ValueError(
            f"[Evolith-Drift-04] Zero `.ptx` files under `{artifact_path}` match `kernel_name={kernel_name!r}` "
            f"(discovered `.entry` kernels: {sorted(set(all_seen_entries))}) "
            "| decoy or unrelated `.ptx` artifacts cannot certify the candidate kernel "
            "| Fix: compile and supply the `.ptx` corresponding to `kernel_name`."
        )

    # Disambiguate duplicate `.entry <name>(` headers across multiple autotune specialization `.ptx` files
    # WITHOUT renaming `.param` identifiers (since `_extract_ptx_kernels` scopes `.param` names per `.entry`,
    # preserving exact compatibility with `XEngineRSITask.allowed_output_params`, `PR #158` Finding #8):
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
        disambiguated_chunks.append(chunk)

    combined_ptx = "\n\n".join(disambiguated_chunks)
    combined_sig = inspect_ptx_module_signature(combined_ptx)
    return CompiledPtxArtifact(
        ptx_files=tuple(p.name for p in matched_files),
        combined_ptx_source=combined_ptx,
        ptx_sha256=hasher.hexdigest(),
        signature=combined_sig,
    )


def _is_triton_trailing_scratch_param(param_name: str) -> bool:
    return param_name in {"global_scratch", "profile_scratch"} or param_name.endswith(
        ("_global_scratch", "_profile_scratch")
    )


def _strip_triton_trailing_scratch_params(params: tuple[str, ...]) -> tuple[str, ...]:
    end = len(params)
    while end > 0 and _is_triton_trailing_scratch_param(params[end - 1]):
        end -= 1
    return params[:end]


def _resolve_trusted_output_params_from_incumbent_abi(
    *,
    incumbent_spec: TritonKernelReductionSpec,
    candidate_spec: TritonKernelReductionSpec,
    ptx_sig: PtxModuleSignature | None,
    trusted_allowed_output_params: Sequence[str] | None,
    trusted_output_arg_names: Sequence[str] | None,
    violations: list[str],
    allow_internal_autotune_suffix: bool = False,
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
        if incumbent_spec.has_varargs_or_kwargs or candidate_spec.has_varargs_or_kwargs:
            violations.append(
                "[Evolith-Drift-04] `@triton.jit` kernel uses `*args` or `**kwargs` under `trusted_output_arg_names` "
                "| variadic signatures make positional ABI `.param` mapping ambiguous "
                "| Fix: declare explicit positional parameters or pass `trusted_allowed_output_params`."
            )
            return tuple(sorted(resolved))
        if incumbent_spec.unrecognized_param_annotations or candidate_spec.unrecognized_param_annotations:
            bad_anns = sorted(
                set(incumbent_spec.unrecognized_param_annotations)
                | set(candidate_spec.unrecognized_param_annotations)
            )
            violations.append(
                f"[Evolith-Drift-04] Unrecognized parameter annotation(s) on {bad_anns} under `trusted_output_arg_names` "
                "| opaque annotations could alias `tl.constexpr` and shift compiled PTX `.param` indices "
                "| Fix: annotate compile-time constants explicitly with `tl.constexpr` and omit opaque runtime annotations."
            )
            return tuple(sorted(resolved))

        inc_rt = incumbent_spec.runtime_params
        cand_rt = candidate_spec.runtime_params
        if cand_rt != inc_rt:
            violations.append(
                f"[Evolith-Drift-04] Candidate `{candidate_spec.kernel_name}` mutated runtime ABI parameter list "
                f"(incumbent={list(inc_rt)}, candidate={list(cand_rt)}) "
                "| inserting, deleting, renaming, or reordering runtime parameters shifts positional PTX `.param` grants "
                "| Fix: preserve the exact frozen incumbent runtime parameter tuple in `@triton.jit`."
            )
            return tuple(sorted(resolved))

        inc_rt_set = set(inc_rt)
        abi_positions_to_bind: list[tuple[int, str]] = []
        abi_intact = True
        for arg_raw in trusted_output_arg_names:
            arg_name = str(arg_raw).strip()
            if arg_name not in inc_rt_set:
                violations.append(
                    f"[Evolith-Drift-04] Trusted output argument `{arg_name}` is not a runtime parameter "
                    f"of frozen incumbent `{incumbent_spec.kernel_name}` ({list(inc_rt)}) "
                    "| output write-set grants must bind to the frozen incumbent ABI signature "
                    "| Fix: pass exact runtime pointer parameter names from the incumbent kernel."
                )
                abi_intact = False
                continue
            abi_positions_to_bind.append((inc_rt.index(arg_name), arg_name))

        if abi_intact and abi_positions_to_bind and ptx_sig is not None and ptx_sig.entry_params:
            valid_out_positions = {pos for pos, _ in abi_positions_to_bind}
            entry_grants: set[str] = set()
            ptx_abi_valid = True

            for en, raw_e_params in ptx_sig.entry_params.items():
                en_base = _strip_internal_autotune_suffix(
                    en,
                    allow_internal_autotune_suffix=allow_internal_autotune_suffix,
                )
                if en_base is None or not _entry_name_matches_kernel(
                    en,
                    candidate_spec.kernel_name,
                    allow_internal_autotune_suffix=allow_internal_autotune_suffix,
                ):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX contains unrelated `.entry {en}` while binding "
                        f"ABI output parameters for `{candidate_spec.kernel_name}` "
                        "| unrelated `.entry` definitions cannot share module-wide output parameter grants "
                        "| Fix: supply compiled `.ptx` containing only `.entry` specializations of the candidate kernel."
                    )
                    ptx_abi_valid = False
                    continue
                if len(set(raw_e_params)) != len(raw_e_params):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX `.entry {en}` contains duplicate `.param` names `{list(raw_e_params)}` "
                        "| duplicate PTX parameter identifiers make write-confinement binding ambiguous "
                        "| Fix: emit unique `.param` identifiers per ABI slot."
                    )
                    ptx_abi_valid = False
                    continue

                agg_params = set(ptx_sig.entry_aggregate_params.get(en, ()))
                user_e_params = _strip_triton_trailing_scratch_params(raw_e_params)
                if len(user_e_params) != len(inc_rt):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX `.entry {en}` user `.param` count ({len(user_e_params)}: "
                        f"{list(user_e_params)}) != frozen incumbent runtime parameter count ({len(inc_rt)}: {list(inc_rt)}) "
                        "| elided `stride == 1` constants or packed struct `.param` layouts shift positional indices "
                        "| Fix: pass explicit `trusted_allowed_output_params` matching the compiled `.entry` `.param` names."
                    )
                    ptx_abi_valid = False
                    continue

                entry_prefixes = (f"{en}_", f"{en_base}_")
                all_source_aligned = all(
                    p_tok == inc_rt[j] or any(p_tok == f"{ep}{inc_rt[j]}" for ep in entry_prefixes)
                    for j, p_tok in enumerate(user_e_params)
                )
                for idx, p_name in enumerate(user_e_params):
                    if not all_source_aligned:
                        m_num = _NUMBERED_PARAM_SUFFIX_RE.search(p_name)
                        if m_num is not None and int(m_num.group(1)) != idx:
                            violations.append(
                                f"[Evolith-Drift-04] Compiled PTX `.entry {en}` places numbered `.param {p_name}` "
                                f"at index {idx} != expected ABI index {int(m_num.group(1))} "
                                "| reordered `_param_<N>` identifiers cannot redirect positional output grants "
                                "| Fix: keep PTX `.entry` parameter positions aligned 1-to-1 with the incumbent signature."
                            )
                            ptx_abi_valid = False

                    matched_src: str | None = None
                    if p_name in inc_rt_set:
                        matched_src = p_name
                    else:
                        for ep in entry_prefixes:
                            if p_name.startswith(ep) and p_name[len(ep) :] in inc_rt_set:
                                matched_src = p_name[len(ep) :]
                                break
                    if matched_src is not None and inc_rt[idx] != matched_src:
                        exp_idx = inc_rt.index(matched_src)
                        violations.append(
                            f"[Evolith-Drift-04] Compiled PTX `.entry {en}` places `.param {p_name}` at index "
                            f"{idx} != incumbent ABI index {exp_idx} "
                            "| PTX `.param` name spoofing at a mismatched positional slot would authorize writes to a caller input argument "
                            "| Fix: keep PTX `.entry` parameter positions aligned 1-to-1 with the incumbent signature."
                        )
                        ptx_abi_valid = False

                for pos_idx, _arg_name in abi_positions_to_bind:
                    target_param = user_e_params[pos_idx]
                    if target_param in agg_params:
                        violations.append(
                            f"[Evolith-Drift-04] Compiled PTX `.entry {en}` `.param {target_param}` is an aggregate byte-array struct "
                            "| mapping a scalar pointer grant onto an aggregate struct could over-authorize sibling input fields "
                            "| Fix: pass explicit struct-field `trusted_allowed_output_params` (e.g. `('params+8',)`)."
                        )
                        ptx_abi_valid = False
                        continue
                    entry_grants.add(format_canonical_output_param_grant(target_param))

            if ptx_abi_valid and entry_grants:
                for en, raw_e_params in ptx_sig.entry_params.items():
                    for idx, p_name in enumerate(raw_e_params):
                        canon_p = format_canonical_output_param_grant(p_name)
                        if idx not in valid_out_positions and canon_p in entry_grants:
                            violations.append(
                                f"[Evolith-Drift-04] Compiled PTX `.entry {en}` non-output ABI slot {idx} "
                                f"(`{p_name}`) collides with resolved output parameter grant `{canon_p}` "
                                "| cross-entry parameter-name collision could authorize writes to a read-only input slot "
                                "| Fix: use distinct parameter names per `.entry` ABI slot."
                            )
                            ptx_abi_valid = False

            if ptx_abi_valid:
                resolved.update(entry_grants)
            else:
                resolved.clear()
        elif not abi_intact:
            resolved.clear()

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
    adam_checks: list[dict[str, object]] | None = None,
    fa4_row_checks: list[dict[str, object]] | None = None,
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
            elif not all(
                _entry_name_matches_kernel(en, cand_spec.kernel_name) for en in sig.entry_params
            ):
                violations.append(
                    f"[Evolith-Drift-04] `compiled_ptx_source` `.entry` names {sorted(sig.entry_params)} "
                    f"do not all match candidate kernel `{cand_spec.kernel_name}` "
                    "| unrelated or mixed decoy `.entry` PTX cannot certify the candidate kernel "
                    "| Fix: attach compiled PTX emitted exclusively from the candidate `@triton.jit` kernel."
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
        # Per-entry half-only arithmetic check (so an FP32 specialization cannot mask a half-only specialization):
        if (
            psig.half_only_entries
            and (cand_spec.reduction_ops or cand_spec.has_loop_reduction)
            and _DTYPE_WIDTH_ORDER[eff_cand_acc] >= _DTYPE_WIDTH_ORDER["fp32"]
        ):
            eff_cand_acc = "fp16"
            violations.append(
                f"[Evolith-Drift-04] Compiled PTX entry/specialization(s) {list(psig.half_only_entries)} "
                f"for `{cand_spec.kernel_name}` execute half-precision arithmetic with zero `.f32`/`.f64` "
                "accumulation instructions despite AST reduction operations "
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
        allow_internal_autotune_suffix=(
            ptx_artifact is not None
            and len(ptx_artifact.ptx_files) > 1
            and ptx_artifact.ptx_files != ("<inline_ptx>",)
        ),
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

    serialized_samples: list[dict[str, object]] | None = None
    if samples is not None:
        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence) or len(samples) == 0:
            violations.append(
                "[Evolith-Drift-03] `samples` must be a non-empty list of sample objects when provided "
                "| empty or non-list `samples` cannot certify layout drift | Fix: attach >=1 reduction sample dict."
            )
        else:
            serialized_samples = []
            acc_u = {"fp64": 2.0**-53, "fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}[
                eff_cand_acc
            ]
            for idx, sample in enumerate(samples):
                if not isinstance(sample, dict):
                    violations.append(
                        f"[Evolith-Drift-03] `samples[{idx}]` must be a JSON object "
                        "| malformed reduction sample entry | Fix: pass `{candidate_value, values, weights?}`."
                    )
                    continue
                serialized_samples.append(dict(sample))
                if tol_spec is None:
                    continue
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
                    if (
                        not isinstance(raw_w, list)
                        or len(raw_w) != len(vals_f)
                        or any(isinstance(w, bool) or not isinstance(w, (int, float)) for w in raw_w)
                    ):
                        violations.append(
                            f"[Evolith-Drift-03] Malformed `samples[{idx}].weights` "
                            "| non-numeric or length-mismatched sample weights | Fix: pass numeric `weights` matching `values`."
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
        elif (
            magnitude_sum is None
            or isinstance(magnitude_sum, bool)
            or not isinstance(magnitude_sum, (int, float))
            or not math.isfinite(float(magnitude_sum))
            or float(magnitude_sum) < 0.0
        ):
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
            if eff_cand_acc != "fp64" and mag_f > eff_depth * 3.4028235e38:
                violations.append(
                    f"[Evolith-Drift-03] Summary `magnitude_sum={mag_f:.6g}` exceeds IEEE FP32 finite summand envelope "
                    f"(`reduction_depth * FLT_MAX`) for `{eff_cand_acc}` accumulator "
                    "| impossible finite FP32 magnitude sum cannot justify out-of-bounds summary drift "
                    "| Fix: record genuine FP32/BF16/FP16 magnitude sum `sum(|w_j * v_j|)`."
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

    serialized_sealkv: list[dict[str, object]] | None = None
    if sealkv_merge_checks is not None:
        if (
            isinstance(sealkv_merge_checks, (str, bytes))
            or not isinstance(sealkv_merge_checks, Sequence)
            or len(sealkv_merge_checks) == 0
        ):
            violations.append(
                "[Evolith-TL-06] `sealkv_merge_checks` must be a non-empty list of objects when provided "
                "| empty or non-list `sealkv_merge_checks` | Fix: pass >=1 split-KV merge check dict."
            )
        else:
            serialized_sealkv = []
            for idx, skv in enumerate(sealkv_merge_checks):
                if not isinstance(skv, dict):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` must be a JSON object "
                        "| malformed SealKV check entry | Fix: pass `{split_outputs, candidate_output, ...}`."
                    )
                    continue
                out_skv = str(skv.get("output_dtype", out_dt_clean)).strip().lower()
                stamped_entry = dict(skv)
                stamped_entry["output_dtype"] = out_skv
                serialized_sealkv.append(stamped_entry)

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
                if (
                    out_dt_clean in _OUTPUT_ROUNDOFF_ORDER
                    and _OUTPUT_ROUNDOFF_ORDER[out_skv] > _OUTPUT_ROUNDOFF_ORDER[out_dt_clean]
                ):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` declared `output_dtype={out_skv}` "
                        f"wider than trusted bundle `output_dtype={out_dt_clean}` "
                        "| candidates cannot override `output_dtype` to loosen `SealKV` rounding tolerances (`AGENTS.md`) "
                        f"| Fix: match `sealkv_merge_checks` `output_dtype` to `{out_dt_clean}` (or tighter)."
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
                    co_seq = _parse_sealkv_opt_float_seq(
                        raw_co, "candidate_output", allow_neg_inf=False
                    )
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
    if serialized_samples is not None:
        reduction_audit_dict["samples"] = serialized_samples
    if observed_max_abs_drift is not None:
        reduction_audit_dict["observed_max_abs_drift"] = observed_max_abs_drift
    if magnitude_sum is not None:
        reduction_audit_dict["magnitude_sum"] = magnitude_sum

    serialized_adam = None
    if adam_checks is not None:
        adam = verify_adam_checks(adam_checks)
        if out_dt_clean != "fp32":
            violations.append("[Evolith-TL-11] FusedAdam requires FP32 | incompatible storage | Fix: use fp32.")
        elif adam.passed:
            serialized_adam = deepcopy(adam_checks)
        violations.extend(adam.violations)
        max_util = max(max_util, adam.max_bound_utilization)

    serialized_fa4 = None
    if fa4_row_checks is not None:
        fa4 = verify_fa4_row_checks(
            fa4_row_checks, output_dtype=out_dt_clean, max_reduction_depth=max_reduction_depth
        )
        if fa4.passed:
            serialized_fa4 = deepcopy(fa4_row_checks)
        violations.extend(fa4.violations)
        max_util = max(max_util, fa4.max_bound_utilization)

    passed_all = len(violations) == 0
    gate_payload: dict[str, object] = {
        "kernel_audit_passed": passed_all,
        "kernel_audit_violations": list(violations),
        "fail_closed_unmodeled": fail_closed_unmodeled,
        "require_explicit_fp_rounding": require_explicit_fp_rounding,
        "reduction_layout_audit": reduction_audit_dict,
    }
    if ptx_artifact is not None:
        gate_payload["ptx_source"] = ptx_artifact.combined_ptx_source
    if serialized_adam is not None:
        gate_payload["adam_checks"] = serialized_adam
    if serialized_fa4 is not None:
        gate_payload["fa4_row_checks"] = serialized_fa4
    if serialized_sealkv is not None:
        gate_payload["sealkv_merge_checks"] = serialized_sealkv

    return KernelEvolutionAuditBundle(
        passed=passed_all,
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

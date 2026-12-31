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
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.formal.ptx_safety import (
    PtxModuleSignature,
    PtxSafetyReport,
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
    if chain in env.constexpr_aliases or any(chain == f"{m}.constexpr" for m in env.tl_mod_aliases):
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
    if (
        isinstance(node, ast.Name)
        and local_dtype_aliases is not None
        and node.id in local_dtype_aliases
    ):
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
            if (
                isinstance(k_node, ast.Constant)
                and isinstance(k_node.value, str)
                and v_node is not None
            ):
                _record_cfg_kv(k_node.value, v_node)
    for kw in elt.keywords:
        if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
            for k_node, v_node in zip(kw.value.keys, kw.value.values, strict=True):
                if (
                    isinstance(k_node, ast.Constant)
                    and isinstance(k_node.value, str)
                    and v_node is not None
                ):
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
                elif (
                    isinstance(gen.target, ast.Tuple)
                    and isinstance(item_node, (ast.Tuple, ast.List))
                    and len(gen.target.elts) == len(item_node.elts)
                ):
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
        if (
            name in var_dtypes
            and var_dtypes[name] in _DTYPE_WIDTH_ORDER
            and dt in _DTYPE_WIDTH_ORDER
        ):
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
    has_varargs_or_kwargs = target_fn.args.vararg is not None or target_fn.args.kwarg is not None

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
            d_dt = (
                _parse_triton_dtype_node(def_node, env)
                if not isinstance(def_node, ast.Constant)
                else None
            )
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
            d_dt = (
                _parse_triton_dtype_node(kw_def, env)
                if not isinstance(kw_def, ast.Constant)
                else None
            )
            if d_val is not None and (ann_kind == "constexpr" or kw_arg.arg in _LAYOUT_KNOB_NAMES):
                default_knobs[kw_arg.arg] = d_val
            elif d_dt is not None and ann_kind == "constexpr":
                default_knobs[kw_arg.arg] = d_dt

    autotune_configs, opaque_autotune_ast, autotune_dtype_maps = _extract_autotune_configs(
        target_fn, env
    )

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
    for cfg in autotune_configs or [default_knobs]:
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

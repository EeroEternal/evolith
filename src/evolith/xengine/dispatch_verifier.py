from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field


class DispatchVerificationError(RuntimeError):
    pass


class DispatchVerificationReport(BaseModel):
    passed: bool
    checked_pairs: int = 0
    verified_selectors: list[str] = Field(default_factory=list)
    verified_thresholds: dict[str, object] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)


_SAFE_BUILTINS: dict[str, object] = {
    "ValueError": ValueError,
    "min": min,
    "max": max,
    "len": len,
    "range": range,
    "int": int,
    "tuple": tuple,
    "list": list,
    "sorted": sorted,
    "abs": abs,
}

_BUCKET_CONST_NAMES = frozenset(
    {
        "DECODE_GRAPH_BUCKETS",
        "DSV41_DECODE_BUCKETS",
        "_DSV41_DECODE_BUCKETS",
    }
)
_SELECTOR_FN_NAMES = frozenset(
    {
        "select_decode_bucket",
        "_select_decode_bucket",
        "select_dsv41_decode_bucket",
    }
)
_ENV_INT_ALLOWED_PARAMS = frozenset({"name", "default", "environ"})
_DELEGATED_FROM_ENV_ALLOWED_KWARGS = frozenset({"environ", "current_env", "strict_source"})
_PURE_MAPPING_READ_METHODS = frozenset({"get", "keys", "values", "items", "copy"})
_PURE_ENV_READER_CALLS = frozenset(
    {
        "_parse_int",
        "_flag",
        "env_int",
        "env_flag",
        "env_float",
        "env_optional_int",
        "dict",
        "from_env",
    }
)
_FORBIDDEN_DYNAMIC_CALLS = frozenset(
    {
        "setattr",
        "delattr",
        "exec",
        "eval",
        "locals",
        "globals",
        "vars",
        "compile",
        "__import__",
        "__setattr__",
    }
)


def _typed_value_key(value: object) -> tuple[type, object]:
    """Distinguish Python `bool` (`True`/`False`) from `int` (`1`/`0`)."""
    return (type(value), value)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _collect_bound_names(
    node: ast.AST,
    *,
    skip_nested_defs: bool = False,
    include_imports: bool = True,
) -> list[str]:
    """Collect every identifier bound or deleted by `node` (assignments, unpacking, walrus, etc.)."""
    bound: list[str] = []

    def _visit(cur: ast.AST, *, is_root: bool) -> None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not is_root or skip_nested_defs:
                bound.append(cur.name)
            if skip_nested_defs:
                return
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            bound.append(cur.id)
        elif isinstance(cur, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and cur.name:
            bound.append(cur.name)
        elif isinstance(cur, ast.MatchMapping) and cur.rest:
            bound.append(cur.rest)
        elif include_imports and isinstance(cur, (ast.Import, ast.ImportFrom)):
            bound.extend(alias.asname or alias.name.split(".")[0] for alias in cur.names)
        elif isinstance(cur, (ast.Global, ast.Nonlocal)):
            bound.extend(cur.names)
        for child in ast.iter_child_nodes(cur):
            _visit(child, is_root=False)

    _visit(node, is_root=True)
    return bound


def _extract_literal_assigns_from_body(
    body: list[ast.stmt], target_names: set[str] | frozenset[str]
) -> tuple[dict[str, object], list[str]]:
    found: dict[str, object] = {}
    unparseable: set[str] = set()

    def _mark_bad(name: str) -> None:
        found.pop(name, None)
        unparseable.add(name)

    for stmt in body:
        targets: list[str] = []
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
            value_node = stmt.value
        else:
            for name in _collect_bound_names(stmt, skip_nested_defs=True, include_imports=False):
                if name in target_names:
                    _mark_bad(name)
            continue

        if value_node is not None:
            for leaked in _collect_bound_names(value_node, skip_nested_defs=True):
                if leaked in target_names:
                    _mark_bad(leaked)
        for name in targets:
            if name not in target_names or name in unparseable:
                continue
            if value_node is None:
                _mark_bad(name)
                continue
            try:
                found[name] = ast.literal_eval(value_node)
            except (ValueError, SyntaxError):
                _mark_bad(name)
    return found, sorted(unparseable)


def _extract_literal_assigns(
    tree: ast.Module, target_names: set[str] | frozenset[str]
) -> tuple[dict[str, object], list[str]]:
    return _extract_literal_assigns_from_body(tree.body, target_names)


def _extract_class_field_literal_assigns(
    tree: ast.Module,
    class_names: frozenset[str],
    target_names: frozenset[str],
) -> tuple[dict[str, object], list[str]]:
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in class_names]
    if len(classes) > 1:
        return {}, sorted(target_names)
    found: dict[str, object] = {}
    unparseable: set[str] = set()
    for cls_node in classes:
        cls_found, cls_bad = _extract_literal_assigns_from_body(cls_node.body, target_names)
        found.update(cls_found)
        unparseable.update(cls_bad)

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name in class_names:
            continue
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Name)
                and node.value.id in class_names
                and node.attr in target_names
            ):
                found.pop(node.attr, None)
                unparseable.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and _call_name(node) in {"setattr", "delattr", "__setattr__"}
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in class_names
            ):
                try:
                    attr_val = ast.literal_eval(node.args[1])
                except (ValueError, SyntaxError):
                    unparseable.update(target_names)
                    for name in target_names:
                        found.pop(name, None)
                else:
                    if isinstance(attr_val, str) and attr_val in target_names:
                        found.pop(attr_val, None)
                        unparseable.add(attr_val)
    return found, sorted(unparseable)


@dataclass(frozen=True)
class _EnvIntCallInfo:
    matched: bool
    default_val: object | None = None
    parseable: bool = False
    env_arg: ast.AST | None = None
    fn_name: str = ""
    use_name_kwarg: bool = False
    use_default_kwarg: bool = False
    use_environ_kwarg: bool = False
    error: str | None = None


def _parse_env_int_call(call: ast.Call, env_var: str) -> _EnvIntCallInfo:
    """Strictly parse `_parse_int`/`env_int` calls; reject any extra/unknown args or kwargs."""
    if not isinstance(call.func, ast.Name) or call.func.id not in {"_parse_int", "env_int"}:
        return _EnvIntCallInfo(matched=False)
    fn_name = call.func.id
    mentions_var = any(isinstance(n, ast.Constant) and n.value == env_var for n in ast.walk(call))

    if any(isinstance(a, ast.Starred) for a in call.args) or any(
        kw.arg is None for kw in call.keywords
    ):
        return _EnvIntCallInfo(
            matched=mentions_var,
            fn_name=fn_name,
            error="starred *args/**kwargs not allowed in env int call",
        )

    pos_names = ("name", "default", "environ")
    bound: dict[str, tuple[ast.AST, bool]] = {}
    extra_args = False
    for idx, arg in enumerate(call.args):
        if idx >= len(pos_names):
            extra_args = True
        else:
            bound[pos_names[idx]] = (arg, False)
    for kw in call.keywords:
        assert kw.arg is not None
        if kw.arg not in _ENV_INT_ALLOWED_PARAMS or kw.arg in bound:
            extra_args = True
        else:
            bound[kw.arg] = (kw.value, True)

    name_entry = bound.get("name")
    if name_entry is None:
        return _EnvIntCallInfo(
            matched=mentions_var,
            fn_name=fn_name,
            error="missing or unsupported arguments in env int call",
        )
    try:
        key_val = ast.literal_eval(name_entry[0])
    except (ValueError, SyntaxError):
        return _EnvIntCallInfo(matched=False)
    if key_val != env_var:
        return _EnvIntCallInfo(matched=False)

    if extra_args or "default" not in bound or "environ" not in bound:
        return _EnvIntCallInfo(
            matched=True,
            fn_name=fn_name,
            error=(
                f"{fn_name}() must take only (name, default, environ) without extra "
                "positional or keyword arguments"
            ),
        )
    default_node, use_default_kwarg = bound["default"]
    env_node, use_environ_kwarg = bound["environ"]
    try:
        default_val = ast.literal_eval(default_node)
    except (ValueError, SyntaxError):
        return _EnvIntCallInfo(
            matched=True,
            fn_name=fn_name,
            env_arg=env_node,
            error="default argument is not a static literal",
        )
    return _EnvIntCallInfo(
        matched=True,
        default_val=default_val,
        parseable=True,
        env_arg=env_node,
        fn_name=fn_name,
        use_name_kwarg=name_entry[1],
        use_default_kwarg=use_default_kwarg,
        use_environ_kwarg=use_environ_kwarg,
    )


def _is_os_environ_expr(expr: ast.AST) -> bool:
    return (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "os"
        and expr.attr == "environ"
    )


def _is_clean_env_expr(expr: ast.AST, clean_env_vars: set[str]) -> bool:
    """Return True iff `expr` provably equals caller `environ` when caller passes `{}`."""
    if isinstance(expr, ast.Name):
        return expr.id in clean_env_vars
    if isinstance(expr, ast.IfExp) and isinstance(expr.test, ast.Compare):
        cmp = expr.test
        if (
            isinstance(cmp.left, ast.Name)
            and cmp.left.id in clean_env_vars
            and len(cmp.ops) == 1
            and len(cmp.comparators) == 1
            and isinstance(cmp.comparators[0], ast.Constant)
            and cmp.comparators[0].value is None
        ):
            var = cmp.left.id
            if (
                isinstance(cmp.ops[0], ast.Is)
                and _is_os_environ_expr(expr.body)
                and isinstance(expr.orelse, ast.Name)
                and expr.orelse.id == var
            ):
                return True
            if (
                isinstance(cmp.ops[0], ast.IsNot)
                and isinstance(expr.body, ast.Name)
                and expr.body.id == var
                and _is_os_environ_expr(expr.orelse)
            ):
                return True
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "dict"
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], ast.Name)
        and expr.args[0].id in clean_env_vars
    )


def _is_proven_falsy_when_empty_env(expr: ast.AST, clean_env_vars: set[str]) -> bool:
    """Return True iff `expr` is provably falsy when caller passes `environ={}`."""
    if isinstance(expr, ast.Dict) and not expr.keys and not expr.values:
        return True
    if isinstance(expr, ast.Constant) and expr.value in ("", None, False, 0):
        return True
    cur: ast.AST = expr
    while (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr in {"strip", "lower", "upper"}
        and not cur.args
        and not cur.keywords
    ):
        cur = cur.func.value
    return (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr == "get"
        and isinstance(cur.func.value, ast.Name)
        and cur.func.value.id in clean_env_vars
        and not cur.keywords
        and len(cur.args) in (1, 2)
        and isinstance(cur.args[0], ast.Constant)
        and isinstance(cur.args[0].value, str)
        and (
            len(cur.args) == 1
            or (isinstance(cur.args[1], ast.Constant) and cur.args[1].value in ("", None))
        )
    )


def _expr_exposes_vars(expr: ast.AST, watched: set[str]) -> set[str]:
    """Return watched vars whose mutable reference may be exposed by evaluating `expr`."""
    if isinstance(expr, ast.Name):
        return {expr.id} if expr.id in watched else set()
    if isinstance(expr, (ast.NamedExpr, ast.Starred, ast.Subscript)):
        return _expr_exposes_vars(expr.value, watched)
    if isinstance(expr, ast.IfExp):
        return _expr_exposes_vars(expr.body, watched) | _expr_exposes_vars(expr.orelse, watched)
    if isinstance(expr, ast.BoolOp):
        return set().union(*(_expr_exposes_vars(v, watched) for v in expr.values))
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*(_expr_exposes_vars(e, watched) for e in expr.elts))
    if isinstance(expr, ast.Dict):
        nodes = [n for n in expr.keys if n is not None] + list(expr.values)
        return set().union(*(_expr_exposes_vars(n, watched) for n in nodes))
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            if (
                expr.func.attr in _PURE_MAPPING_READ_METHODS
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id in watched
            ):
                return set()
            if (
                expr.func.attr in {"strip", "lower", "upper"}
                and not expr.args
                and not expr.keywords
            ):
                return _expr_exposes_vars(expr.func.value, watched)
        nodes = list(expr.args) + [kw.value for kw in expr.keywords]
        return set().union(*(_expr_exposes_vars(n, watched) for n in nodes))
    return set()


def _find_mutated_vars(node: ast.AST, watched: set[str]) -> tuple[set[str], bool]:
    """Return `(mutated_watched_vars, os_environ_mutated)` for live mutations inside `node`."""
    mutated: set[str] = set()
    os_env_mutated = False
    for cur in ast.walk(node):
        if isinstance(cur, ast.Subscript) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            mutated |= _expr_exposes_vars(cur.value, watched)
            os_env_mutated |= _is_os_environ_expr(cur.value)
        elif isinstance(cur, ast.AugAssign):
            if isinstance(cur.target, ast.Name) and cur.target.id in watched:
                mutated.add(cur.target.id)
            elif isinstance(cur.target, ast.Subscript):
                mutated |= _expr_exposes_vars(cur.target.value, watched)
                os_env_mutated |= _is_os_environ_expr(cur.target.value)
            else:
                os_env_mutated |= _is_os_environ_expr(cur.target)
        elif isinstance(cur, ast.Attribute) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            mutated |= _expr_exposes_vars(cur.value, watched)
        elif isinstance(cur, ast.Call):
            is_pure_read = (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr in _PURE_MAPPING_READ_METHODS
                and isinstance(cur.func.value, ast.Name)
                and cur.func.value.id in watched
            )
            if (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr not in _PURE_MAPPING_READ_METHODS
            ):
                mutated |= _expr_exposes_vars(cur.func.value, watched)
                os_env_mutated |= _is_os_environ_expr(cur.func.value)
            if not is_pure_read and _call_name(cur) not in _PURE_ENV_READER_CALLS:
                for val in list(cur.args) + [kw.value for kw in cur.keywords]:
                    mutated |= _expr_exposes_vars(val, watched)
    return mutated, os_env_mutated


def _resolve_env_int_helper(
    tree: ast.Module,
    *,
    file_path: Path,
    candidate_dir: Path,
    helper_name: str,
) -> tuple[Path | None, str | None, str | None]:
    """Resolve `helper_name` to a single unambiguous undecorated synchronous `FunctionDef`."""
    bindings = [
        stmt
        for stmt in tree.body
        if helper_name in _collect_bound_names(stmt, skip_nested_defs=True, include_imports=True)
    ]
    if not bindings:
        return None, None, f"helper `{helper_name}` is not defined or resolvable in this module"
    if len(bindings) > 1:
        return None, None, f"helper `{helper_name}` has multiple/shadowed bindings in this module"
    only = bindings[0]
    if isinstance(only, ast.FunctionDef):
        if only.decorator_list:
            return None, None, f"helper `{helper_name}` has decorators that cannot be verified"
        return file_path, helper_name, None
    if (
        isinstance(only, ast.ImportFrom)
        and only.level == 0
        and only.module
        and only.module.startswith("xengine_worker.")
    ):
        alias = next((a for a in only.names if (a.asname or a.name) == helper_name), None)
        if alias is not None and alias.name != "*":
            mod_file = (candidate_dir / "worker" / Path(*only.module.split("."))).with_suffix(".py")
            if mod_file.is_file():
                mod_tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
                target_defs = [
                    s
                    for s in mod_tree.body
                    if alias.name in _collect_bound_names(s, skip_nested_defs=True)
                ]
                if (
                    len(target_defs) == 1
                    and isinstance(target_defs[0], ast.FunctionDef)
                    and not target_defs[0].decorator_list
                ):
                    return mod_file, alias.name, None
    return None, None, f"helper `{helper_name}` is not a single local or workspace-resolvable function"


def _evaluate_env_int_helper_in_subprocess(
    *,
    helper_file: Path,
    helper_fn_name: str,
    env_var: str,
    call_info: _EnvIntCallInfo,
    label: str,
    timeout_sec: float = 5.0,
) -> tuple[bool, object | None, list[str]]:
    """Verify helper signature `(name, default, environ)` and evaluate it on the actual default."""
    actual_default = call_info.default_val
    if type(actual_default) not in (int, bool, str, float, type(None)):
        return False, None, [
            f"[Evolith-Dispatch-02] {label}: {call_info.fn_name}() default {actual_default!r} "
            "is not an integer literal | Fix: pass an integer literal in [1, 4096]."
        ]
    payload = json.dumps(
        {
            "file_path": str(helper_file),
            "fn_name": helper_fn_name,
            "call_name": call_info.fn_name,
            "env_var": env_var,
            "actual_default": actual_default,
            "actual_default_is_exact_int": type(actual_default) is int,
            "use_name_kwarg": call_info.use_name_kwarg,
            "use_default_kwarg": call_info.use_default_kwarg,
            "use_environ_kwarg": call_info.use_environ_kwarg,
            "label": label,
        }
    )
    src_root = str(Path(__file__).resolve().parents[2])
    code = (
        "import ast, json, sys, types\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "from pathlib import Path\n"
        "from evolith.xengine.dispatch_verifier import (\n"
        "    _ENV_INT_ALLOWED_PARAMS, _FORBIDDEN_DYNAMIC_CALLS, _SAFE_BUILTINS\n"
        ")\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "tree = ast.parse(Path(cfg['file_path']).read_text(encoding='utf-8'))\n"
        "matches = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == cfg['fn_name']]\n"
        "if len(matches) != 1 or not isinstance(matches[0], ast.FunctionDef) or matches[0].decorator_list:\n"
        "    raise ValueError('helper must be a single undecorated synchronous function')\n"
        "fn_node = matches[0]\n"
        "all_params = [a.arg for a in fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs]\n"
        "if fn_node.args.vararg or fn_node.args.kwarg or set(all_params) != _ENV_INT_ALLOWED_PARAMS or len(all_params) != 3:\n"
        "    raise ValueError('helper signature must take only (name, default, environ)')\n"
        "for d in list(fn_node.args.defaults) + [d for d in fn_node.args.kw_defaults if d is not None]:\n"
        "    if not isinstance(ast.literal_eval(d), (type(None), bool, int, float, str, tuple)):\n"
        "        raise ValueError('mutable default argument forbidden in env int helper')\n"
        "stripped = ast.FunctionDef(name=fn_node.name, args=fn_node.args, body=fn_node.body, decorator_list=[], returns=None, type_comment=None, type_params=[])\n"
        "for child in ast.walk(stripped):\n"
        "    if isinstance(child, ast.arg):\n"
        "        child.annotation = None\n"
        "    elif isinstance(child, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):\n"
        "        raise ValueError('import/global/nonlocal forbidden in env int helper')\n"
        "    elif (isinstance(child, ast.Attribute) and child.attr.startswith('__')) or (isinstance(child, ast.Name) and child.id.startswith('__')):\n"
        "        raise ValueError('dunder forbidden in env int helper')\n"
        "    elif isinstance(child, ast.Call):\n"
        "        cname = child.func.id if isinstance(child.func, ast.Name) else (child.func.attr if isinstance(child.func, ast.Attribute) else '')\n"
        "        if cname in _FORBIDDEN_DYNAMIC_CALLS:\n"
        "            raise ValueError(f'forbidden dynamic call {cname!r}')\n"
        "mod = ast.Module(body=[stripped], type_ignores=[])\n"
        "ast.fix_missing_locations(mod)\n"
        "fake_os = types.SimpleNamespace(environ={})\n"
        "ns = {'__builtins__': dict(_SAFE_BUILTINS), 'os': fake_os}\n"
        "exec(compile(mod, filename='<env_int_helper>', mode='exec'), ns)\n"
        "fn = ns[cfg['fn_name']]\n"
        "def _invoke(val, env_obj):\n"
        "    args, kwargs = [], {}\n"
        "    (kwargs.__setitem__('name', cfg['env_var']) if cfg['use_name_kwarg'] else args.append(cfg['env_var']))\n"
        "    (kwargs.__setitem__('default', val) if cfg['use_default_kwarg'] else args.append(val))\n"
        "    (kwargs.__setitem__('environ', env_obj) if cfg['use_environ_kwarg'] else args.append(env_obj))\n"
        "    return fn(*args, **kwargs)\n"
        "errs, actual = [], cfg['actual_default']\n"
        "g_dict, g_proxy, g_os = _invoke(actual, {}), _invoke(actual, types.MappingProxyType({})), _invoke(actual, fake_os.environ)\n"
        "if not (type(g_proxy) is type(g_dict) and g_proxy == g_dict and type(g_os) is type(g_dict) and g_os == g_dict):\n"
        "    errs.append(f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}() inconsistent across empty mappings ({g_dict!r}, {g_proxy!r}, {g_os!r})\")\n"
        "if type(g_dict) is not int or (cfg['actual_default_is_exact_int'] and g_dict != actual):\n"
        "    errs.append(f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}({cfg['env_var']!r}, {actual!r}, environ={{}}) returned {g_dict!r} (type={type(g_dict).__name__}) instead of {actual!r}\")\n"
        "for s in [s for s in (1, 13, 37) if not (cfg['actual_default_is_exact_int'] and s == actual)]:\n"
        "    for env_obj in ({}, types.MappingProxyType({})):\n"
        "        gs = _invoke(s, env_obj)\n"
        "        if type(gs) is not int or gs != s:\n"
        "            errs.append(f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}({cfg['env_var']!r}, {s}, environ={{}}) returned {gs!r} (type={type(gs).__name__}) instead of {s}\")\n"
        "            break\n"
        "prim = type(g_dict) in (int, bool, str, float, type(None))\n"
        "print(json.dumps({'primitive_ok': prim, 'exact_int': type(g_dict) is int, 'value': g_dict if prim else repr(g_dict), 'errs': errs}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            env={"PATH": os.environ.get("PATH", "")},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, None, [f"[Evolith-Dispatch-01] {label}: {call_info.fn_name}() timed out"]
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess error"]
        return False, None, [
            f"[Evolith-Dispatch-01] {label}: {call_info.fn_name}() failed isolated verification ({detail[0]})"
        ]
    out = json.loads(proc.stdout.strip())
    errs = list(out.get("errs", []))
    if not out.get("primitive_ok"):
        return False, None, errs
    val = out["value"]
    if isinstance(val, int) and not isinstance(val, bool) and not out.get("exact_int"):
        return False, None, errs
    return True, val, errs


def _validate_mega_gate_value(value: object, label: str, violations: list[str]) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 4096):
        violations.append(
            f"[Evolith-Dispatch-02] {label}={value!r} outside valid [1, 4096] | "
            "mega_gate_min_tokens must be a positive integer in [1, 4096] | "
            "Fix: set an integer literal in [1, 4096]."
        )


def _extract_from_env_delegated_env_arg(call: ast.Call) -> ast.AST | None:
    """Strictly allow only `(environ, *, current_env=..., strict_source=...)` on delegated `from_env`."""
    if (
        len(call.args) > 1
        or any(isinstance(a, ast.Starred) for a in call.args)
        or any(kw.arg not in _DELEGATED_FROM_ENV_ALLOWED_KWARGS for kw in call.keywords)
    ):
        return None
    env_arg: ast.AST | None = call.args[0] if call.args else None
    seen_kwargs: set[str] = set()
    for kw in call.keywords:
        assert kw.arg is not None
        if kw.arg in seen_kwargs:
            return None
        seen_kwargs.add(kw.arg)
        if kw.arg == "environ":
            if env_arg is not None:
                return None
            env_arg = kw.value
    return env_arg


def _verify_from_env_mega_gate_default(
    tree: ast.Module,
    *,
    file_path: Path,
    candidate_dir: Path,
    class_names: frozenset[str],
    file_label: str,
    class_default: object | None,
    has_class_default: bool,
    delegated_defaults: dict[str, object],
    violations: list[str],
) -> tuple[bool, object | None]:
    """Fail-closed static verification of `from_env()`'s `mega_gate_min_tokens` default."""
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in class_names]
    if not classes:
        return False, None
    if len(classes) > 1:
        violations.append(f"[Evolith-Dispatch-01] {file_label}: multiple class definitions for {sorted(class_names)}")
        return True, None
    cls_node = classes[0]

    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in {
            "__init__",
            "__post_init__",
            "__new__",
        }:
            if any(
                (isinstance(n, ast.Constant) and n.value == "mega_gate_min_tokens")
                or (isinstance(n, ast.Attribute) and n.attr == "mega_gate_min_tokens")
                or (isinstance(n, ast.Call) and _call_name(n) in _FORBIDDEN_DYNAMIC_CALLS)
                for n in ast.walk(stmt)
            ):
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: {stmt.name}() may override mega_gate_min_tokens at runtime"
                )

    from_env_fns = [
        s for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == "from_env"
    ]
    if not from_env_fns:
        return False, None
    if (
        len(from_env_fns) > 1
        or isinstance(from_env_fns[0], ast.AsyncFunctionDef)
        or any(not (isinstance(d, ast.Name) and d.id == "classmethod") for d in from_env_fns[0].decorator_list)
    ):
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: from_env() must be a single synchronous @classmethod"
        )
        return True, None
    fn_node = from_env_fns[0]

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and _call_name(node) in _FORBIDDEN_DYNAMIC_CALLS:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() calls dynamic helper `{_call_name(node)}`"
            )

    eval_cache: dict[tuple[str, tuple[type, object], bool, bool, bool], tuple[bool, object | None]] = {}

    def _eval_env_int_call(info: _EnvIntCallInfo) -> tuple[bool, object | None]:
        key = (
            info.fn_name,
            _typed_value_key(info.default_val),
            info.use_name_kwarg,
            info.use_default_kwarg,
            info.use_environ_kwarg,
        )
        if key in eval_cache:
            return eval_cache[key]
        helper_file, helper_fn, err = _resolve_env_int_helper(
            tree, file_path=file_path, candidate_dir=candidate_dir, helper_name=info.fn_name
        )
        if err is not None or helper_file is None or helper_fn is None:
            violations.append(f"[Evolith-Dispatch-01] {file_label}: cannot verify {info.fn_name}() ({err})")
            eval_cache[key] = (False, None)
            return False, None
        ok, val, errs = _evaluate_env_int_helper_in_subprocess(
            helper_file=helper_file,
            helper_fn_name=helper_fn,
            env_var="XENGINE_MEGA_GATE_MIN_TOKENS",
            call_info=info,
            label=file_label,
        )
        violations.extend(errs)
        eval_cache[key] = (ok, val)
        return ok, val

    # 1. Inspect every _parse_int / env_int("XENGINE_MEGA_GATE_MIN_TOKENS", ...) call in from_env().
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        info = _parse_env_int_call(node, "XENGINE_MEGA_GATE_MIN_TOKENS")
        if not info.matched:
            continue
        if not info.parseable:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() XENGINE_MEGA_GATE_MIN_TOKENS call "
                f"cannot be verified ({info.error or 'non-literal default'}) | "
                "Fix: call _parse_int/env_int with exact (name, <int_literal>, environ=env)."
            )
        else:
            _validate_mega_gate_value(
                info.default_val, f"{file_label}: from_env() XENGINE_MEGA_GATE_MIN_TOKENS default", violations
            )
            _eval_env_int_call(info)

    # 2. Count all bindings/deletions across fn_node (params, unpacking, walrus, loops, imports, del).
    bound_counts: dict[str, int] = {}
    all_params = (
        fn_node.args.posonlyargs
        + fn_node.args.args
        + fn_node.args.kwonlyargs
        + ([fn_node.args.vararg] if fn_node.args.vararg else [])
        + ([fn_node.args.kwarg] if fn_node.args.kwarg else [])
    )
    for name in [a.arg for a in all_params] + _collect_bound_names(fn_node):
        bound_counts[name] = bound_counts.get(name, 0) + 1

    # 3. Trace clean empty-env provenance (`environ == {}`) over top-level statements of from_env().
    pos_args = fn_node.args.posonlyargs + fn_node.args.args
    clean_env_vars: set[str] = set()
    if len(pos_args) >= 2:
        default_start = len(pos_args) - len(fn_node.args.defaults)
        if 1 < default_start:
            clean_env_vars.add(pos_args[1].arg)
        else:
            env_default = fn_node.args.defaults[1 - default_start]
            if isinstance(env_default, ast.Constant) and env_default.value is None:
                clean_env_vars.add(pos_args[1].arg)

    falsy_vars: set[str] = set()
    mg_single_value: object | None = None
    mg_single_valid = False
    delegated_vars: dict[str, str] = {}
    mutated_delegated: set[str] = set()
    returns_with_env: list[tuple[ast.Return, set[str]]] = []

    for stmt in fn_node.body:
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Name)
            and stmt.test.id in falsy_vars
            and not stmt.orelse
        ):
            returns_with_env.extend((s, set()) for s in ast.walk(stmt) if isinstance(s, ast.Return))
            continue

        mutated, os_env_mutated = _find_mutated_vars(stmt, clean_env_vars | falsy_vars)
        if os_env_mutated or (mutated & clean_env_vars):
            clean_env_vars.clear()
        falsy_vars.difference_update(mutated)
        for cur in ast.walk(stmt):
            if (
                isinstance(cur, ast.Attribute)
                and isinstance(cur.ctx, (ast.Store, ast.Del))
                and isinstance(cur.value, ast.Name)
                and cur.value.id in delegated_vars
            ):
                mutated_delegated.add(cur.value.id)

        target_name: str | None = None
        rhs: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name, rhs = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target_name, rhs = stmt.target.id, stmt.value

        if target_name is None or rhs is None:
            for b in _collect_bound_names(stmt):
                clean_env_vars.discard(b)
                falsy_vars.discard(b)
            returns_with_env.extend(
                (s, set(clean_env_vars)) for s in ast.walk(stmt) if isinstance(s, ast.Return)
            )
            continue

        for rhs_bound in _collect_bound_names(rhs):
            clean_env_vars.discard(rhs_bound)
            falsy_vars.discard(rhs_bound)

        if target_name == "mega_gate_min_tokens":
            clean_env_vars.discard(target_name)
            falsy_vars.discard(target_name)
            if isinstance(rhs, ast.Call):
                info = _parse_env_int_call(rhs, "XENGINE_MEGA_GATE_MIN_TOKENS")
                if info.matched and info.parseable:
                    if isinstance(info.env_arg, ast.Name) and info.env_arg.id in clean_env_vars:
                        ok, val = _eval_env_int_call(info)
                        if ok:
                            mg_single_value, mg_single_valid = val, True
                    else:
                        violations.append(
                            f"[Evolith-Dispatch-01] {file_label}: from_env() passes a modified or "
                            "unverified environ mapping to _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', ...)"
                        )
            else:
                try:
                    mg_single_value, mg_single_valid = ast.literal_eval(rhs), True
                except (ValueError, SyntaxError):
                    pass
        elif (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Attribute)
            and isinstance(rhs.func.value, ast.Name)
            and rhs.func.value.id == "Sm120RuntimeConfig"
            and rhs.func.attr == "from_env"
        ):
            clean_env_vars.discard(target_name)
            falsy_vars.discard(target_name)
            env_arg = _extract_from_env_delegated_env_arg(rhs)
            if isinstance(env_arg, ast.Name) and env_arg.id in clean_env_vars:
                delegated_vars[target_name] = "Sm120RuntimeConfig"
            else:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes a modified or "
                    "unverified environ mapping or extra args to Sm120RuntimeConfig.from_env(...)"
                )
        elif _is_clean_env_expr(rhs, clean_env_vars):
            clean_env_vars.add(target_name)
            falsy_vars.discard(target_name)
        elif _is_proven_falsy_when_empty_env(rhs, clean_env_vars):
            falsy_vars.add(target_name)
            clean_env_vars.discard(target_name)
        else:
            clean_env_vars.discard(target_name)
            falsy_vars.discard(target_name)

    # 4. Verify every `return` statement in from_env().
    if not returns_with_env:
        violations.append(f"[Evolith-Dispatch-01] {file_label}: from_env() has no return statement")
        return True, None

    returned_values: list[object] = []
    valid_ctors = {"cls"} | set(class_names)
    for ret, env_at_ret in returns_with_env:
        if not isinstance(ret.value, ast.Call) or not (
            isinstance(ret.value.func, ast.Name) and ret.value.func.id in valid_ctors
        ):
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() returns non-constructor expression"
            )
            continue
        has_star_kwargs = any(kw.arg is None for kw in ret.value.keywords)
        mg_kw = next((kw for kw in ret.value.keywords if kw.arg == "mega_gate_min_tokens"), None)
        if mg_kw is None:
            if has_star_kwargs:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() unpacks **kwargs without explicit mega_gate_min_tokens"
                )
            elif ret.value.args:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes positional args without explicit mega_gate_min_tokens"
                )
            elif has_class_default:
                returned_values.append(class_default)
            else:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() omits mega_gate_min_tokens with unresolved class default"
                )
            continue

        val_node = mg_kw.value
        if isinstance(val_node, ast.Name) and val_node.id == "mega_gate_min_tokens":
            if not mg_single_valid or bound_counts.get("mega_gate_min_tokens", 0) != 1:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() local mega_gate_min_tokens "
                    "cannot be statically proven (reassigned, destructured, or unverified env mapping)"
                )
            else:
                returned_values.append(mg_single_value)
        elif (
            isinstance(val_node, ast.Attribute)
            and isinstance(val_node.value, ast.Name)
            and val_node.attr == "mega_gate_min_tokens"
            and val_node.value.id in delegated_vars
            and val_node.value.id not in mutated_delegated
            and bound_counts.get(val_node.value.id, 0) == 1
            and delegated_vars[val_node.value.id] in delegated_defaults
        ):
            returned_values.append(delegated_defaults[delegated_vars[val_node.value.id]])
        elif isinstance(val_node, ast.Call):
            info = _parse_env_int_call(val_node, "XENGINE_MEGA_GATE_MIN_TOKENS")
            if info.matched and info.parseable and isinstance(info.env_arg, ast.Name) and info.env_arg.id in env_at_ret:
                ok, val = _eval_env_int_call(info)
                if ok:
                    returned_values.append(val)
            else:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes unverified call for mega_gate_min_tokens"
                )
        else:
            try:
                returned_values.append(ast.literal_eval(val_node))
            except (ValueError, SyntaxError):
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes non-literal mega_gate_min_tokens"
                )

    if not returned_values:
        return True, None
    for rv in returned_values:
        _validate_mega_gate_value(rv, f"{file_label}: from_env() mega_gate_min_tokens", violations)
    unique_by_key: dict[tuple[type, object], object] = {}
    for rv in returned_values:
        unique_by_key.setdefault(_typed_value_key(rv), rv)
    unique_vals = list(unique_by_key.values())
    if len(unique_vals) > 1:
        violations.append(
            f"[Evolith-Dispatch-02] {file_label}: from_env() returns inconsistent mega_gate_min_tokens defaults {unique_vals!r}"
        )
    resolved = unique_vals[0]
    if has_class_default and _typed_value_key(resolved) != _typed_value_key(class_default):
        violations.append(
            f"[Evolith-Dispatch-02] {file_label}: class field default mega_gate_min_tokens={class_default!r} "
            f"diverges from from_env() runtime default {resolved!r} | "
            "Fix: keep class default and from_env() default identical and in [1, 4096]."
        )
    return True, resolved


def _compile_isolated_selector(
    tree: ast.Module, fn_name: str, constants: dict[str, object]
) -> Callable[[int, int], object] | None:
    fn_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ),
        None,
    )
    if fn_node is None:
        return None
    stripped = ast.FunctionDef(
        name=fn_node.name,
        args=fn_node.args,
        body=fn_node.body,
        decorator_list=[],
        returns=None,
        type_comment=None,
        type_params=[],
    )
    for child in ast.walk(stripped):
        if isinstance(child, ast.arg):
            child.annotation = None
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            raise ValueError(f"Import forbidden inside selector `{fn_name}`")
        elif isinstance(child, ast.Attribute) and child.attr.startswith("__"):
            raise ValueError(
                f"Dunder attribute `{child.attr}` forbidden inside selector `{fn_name}`"
            )
        elif isinstance(child, ast.Name) and child.id.startswith("__"):
            raise ValueError(
                f"Dunder identifier `{child.id}` forbidden inside selector `{fn_name}`"
            )
    mod = ast.Module(body=[stripped], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {"__builtins__": dict(_SAFE_BUILTINS), **constants}
    exec(compile(mod, filename=f"<dispatch:{fn_name}>", mode="exec"), ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        return None

    def _selector(num_seqs: int, max_bucket: int) -> object:
        return fn(num_seqs, max_bucket)

    return _selector


def verify_bucket_selector_exhaustively(
    selector: Callable[[int, int], object],
    ladder: tuple[int, ...],
    label: str,
    max_cap: int = 128,
) -> tuple[int, list[str]]:
    """
    Exhaustively proves Total Coverage, Bounds Soundness, Monotonicity, Idempotence,
    and Captured-Graph Membership over the complete integer domain `max_bucket in 1..=128`
    x `num_seqs in 0..=max_bucket+1` (modeled on vstack VS-008 dispatch table verification).
    """
    violations: list[str] = []
    checked = 0
    if not ladder or any(not isinstance(b, int) or b <= 0 for b in ladder):
        return 0, [f"{label}: bucket ladder `{ladder}` must be a non-empty tuple of positive ints"]
    if list(ladder) != sorted(set(ladder)):
        violations.append(f"{label}: bucket ladder `{ladder}` must be strictly increasing without duplicates")

    for max_b in range(1, max_cap + 1):
        captured = {b for b in ladder if b <= max_b} | {max_b}
        for out_of_range in (0, -1, max_b + 1):
            checked += 1
            try:
                got = selector(out_of_range, max_b)
                violations.append(
                    f"{label}({out_of_range}, {max_b}) returned {got} instead of raising ValueError"
                )
                if len(violations) >= 5:
                    return checked, violations
            except ValueError:
                pass
            except Exception as exc:
                violations.append(
                    f"{label}({out_of_range}, {max_b}) raised unexpected {type(exc).__name__}: {exc}"
                )
                return checked, violations

        prev_b = 0
        for n in range(1, max_b + 1):
            checked += 1
            try:
                b = selector(n, max_b)
            except Exception as exc:
                violations.append(f"{label}({n}, {max_b}) failed: {type(exc).__name__}: {exc}")
                return checked, violations
            if not isinstance(b, int) or isinstance(b, bool):
                violations.append(f"{label}({n}, {max_b}) returned non-int `{b!r}`")
                return checked, violations
            if not (n <= b <= max_b):
                violations.append(
                    f"{label}({n}, {max_b}) = {b} violates bounds `{n} <= bucket <= {max_b}`"
                )
                return checked, violations
            if b not in captured:
                violations.append(
                    f"{label}({n}, {max_b}) = {b} is not in captured graph set {sorted(captured)}"
                )
                return checked, violations
            if b < prev_b:
                violations.append(
                    f"{label} non-monotonic at max_b={max_b}: f({n - 1})={prev_b} > f({n})={b}"
                )
                return checked, violations
            if selector(b, max_b) != b:
                violations.append(
                    f"{label} non-idempotent at max_b={max_b}: f(f({n})) = f({b}) != {b}"
                )
                return checked, violations
            prev_b = b

    return checked, violations


def _verify_selector_in_subprocess(
    file_path: Path,
    fn_name: str,
    ladder: tuple[int, ...],
    consts: dict[str, object],
    label: str,
    timeout_sec: float = 5.0,
) -> tuple[int, list[str]] | None:
    payload = json.dumps(
        {
            "file_path": str(file_path),
            "fn_name": fn_name,
            "ladder": list(ladder),
            "consts": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in consts.items()
                if isinstance(v, (int, float, str, bool, list, tuple))
            },
            "label": label,
        }
    )
    src_root = str(Path(__file__).resolve().parents[2])
    code = (
        "import ast, json, sys\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "from pathlib import Path\n"
        "from evolith.xengine.dispatch_verifier import (\n"
        "    _compile_isolated_selector,\n"
        "    verify_bucket_selector_exhaustively,\n"
        ")\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "tree = ast.parse(Path(cfg['file_path']).read_text(encoding='utf-8'))\n"
        "consts = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg['consts'].items()}\n"
        "fn = _compile_isolated_selector(tree, cfg['fn_name'], consts)\n"
        "if fn is None:\n"
        "    print(json.dumps({'present': False}))\n"
        "else:\n"
        "    pairs, errs = verify_bucket_selector_exhaustively(fn, tuple(cfg['ladder']), cfg['label'])\n"
        "    print(json.dumps({'present': True, 'pairs': pairs, 'errs': errs}))\n"
    )
    scrubbed_env = {"PATH": os.environ.get("PATH", "")}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            env=scrubbed_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0, [f"{label} timed out after {timeout_sec:.1f}s during exhaustive verification"]
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess error"]
        return 0, [f"{label} crashed during verification: {detail[0]}"]
    out = json.loads(proc.stdout.strip())
    if not out.get("present"):
        return None
    return int(out["pairs"]), list(out["errs"])


def run_dispatch_verification(
    candidate_dir: Path,
    evidence_dir: Path | None = None,
) -> DispatchVerificationReport:
    """
    Statically & exhaustively verifies SM120 decode bucket selectors and hybrid
    AllReduce/MegaGate/Cutlass dispatch thresholds inside `candidate_dir`.
    No-ops cleanly when synthetic test workspaces do not contain xengine Python files.
    """
    violations: list[str] = []
    verified_selectors: list[str] = []
    verified_thresholds: dict[str, object] = {}
    checked_pairs = 0

    base_ladder: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    for rel_path in (
        "worker/xengine_worker/shm_bridge.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
    ):
        file_path = candidate_dir / rel_path
        if not file_path.is_file():
            continue
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=rel_path)
        consts, bad_bucket_consts = _extract_literal_assigns(
            tree, _BUCKET_CONST_NAMES | {"MAX_DECODE_GRAPH_SEQS"}
        )
        for bad_name in bad_bucket_consts:
            violations.append(
                f"[Evolith-Dispatch-01] {rel_path}: {bad_name} uses non-literal expression | "
                "Fix: assign a static literal tuple/int so dispatch verification stays sound."
            )
        ladder_obj = (
            consts.get("DSV41_DECODE_BUCKETS")
            or consts.get("_DSV41_DECODE_BUCKETS")
            or consts.get("DECODE_GRAPH_BUCKETS")
        )
        if isinstance(ladder_obj, (tuple, list)):
            ladder = tuple(int(x) for x in ladder_obj)
            if rel_path.endswith("shm_bridge.py"):
                base_ladder = ladder
            verified_thresholds[f"{rel_path}:ladder"] = list(ladder)
            if not ladder or any(b <= 0 for b in ladder) or list(ladder) != sorted(set(ladder)):
                violations.append(
                    f"{rel_path}: bucket ladder `{ladder}` must be strictly increasing positive ints"
                )
        else:
            ladder = base_ladder

        consts_with_default = {"DECODE_GRAPH_BUCKETS": base_ladder, **consts}
        found_in_file = 0
        for fn_name in sorted(_SELECTOR_FN_NAMES):
            sub_res = _verify_selector_in_subprocess(
                file_path,
                fn_name,
                ladder,
                consts_with_default,
                f"{rel_path}:{fn_name}",
            )
            if sub_res is None:
                continue
            found_in_file += 1
            pairs, errs = sub_res
            checked_pairs += pairs
            verified_selectors.append(f"{rel_path}:{fn_name}")
            violations.extend(errs)
        if rel_path.endswith("shm_bridge.py") and "DECODE_GRAPH_BUCKETS" in consts and found_in_file == 0:
            violations.append(
                f"{rel_path}: expected bucket selector function (`select_decode_bucket`) is missing"
            )

    b12x_path = candidate_dir / "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py"
    if b12x_path.is_file():
        b12x_tree = ast.parse(b12x_path.read_text(encoding="utf-8"), filename=str(b12x_path))
        b12x_consts, b12x_unparseable = _extract_literal_assigns(
            b12x_tree,
            {"DEFAULT_MEGA_GATE_MIN_TOKENS", "_CUTLASS_LARGE_M_THRESHOLDS"},
        )
        for bad_name in b12x_unparseable:
            violations.append(
                f"[Evolith-Dispatch-01] dsv41_native_ops.py: {bad_name} uses non-literal expression | "
                "Fix: assign a static literal value."
            )
        if "DEFAULT_MEGA_GATE_MIN_TOKENS" in b12x_consts:
            mg = b12x_consts["DEFAULT_MEGA_GATE_MIN_TOKENS"]
            verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] = mg
            _validate_mega_gate_value(
                mg, "dsv41_native_ops.py: DEFAULT_MEGA_GATE_MIN_TOKENS", violations
            )
        if "_CUTLASS_LARGE_M_THRESHOLDS" in b12x_consts:
            ct = b12x_consts["_CUTLASS_LARGE_M_THRESHOLDS"]
            if isinstance(ct, dict):
                verified_thresholds["_CUTLASS_LARGE_M_THRESHOLDS"] = {
                    f"{k}": v for k, v in ct.items()
                }
                for shape_key, thresh in ct.items():
                    if not isinstance(thresh, int) or isinstance(thresh, bool) or not (16 <= thresh <= 65536):
                        violations.append(
                            f"dsv41_native_ops.py: _CUTLASS_LARGE_M_THRESHOLDS[{shape_key!r}]={thresh!r} outside [16, 65536]"
                        )

    # XEngine modularized SM120 runtime config (PR #135 / #142): mega_gate_min_tokens moved
    # from dsv41_native_ops.py into Sm120RuntimeConfig (sm120_config.py) / WorkerRuntimeConfig
    # (env_config.py). Fail closed on non-literal definitions AND validate actual from_env()
    # runtime defaults so class/from_env drift or out-of-range defaults cannot slip through.
    delegated_from_env_defaults: dict[str, object] = {}
    sm120_from_env_unverified = False
    for cfg_rel, cls_name in (
        ("worker/xengine_worker/sm120_config.py", "Sm120RuntimeConfig"),
        ("worker/xengine_worker/env_config.py", "WorkerRuntimeConfig"),
    ):
        cfg_path = candidate_dir / cfg_rel
        if not cfg_path.is_file():
            continue
        cfg_label = Path(cfg_rel).name
        cfg_tree = ast.parse(cfg_path.read_text(encoding="utf-8"), filename=str(cfg_path))
        cfg_fields, cfg_unparseable = _extract_class_field_literal_assigns(
            cfg_tree,
            frozenset({cls_name}),
            frozenset({"mega_gate_min_tokens"}),
        )
        for bad_name in cfg_unparseable:
            violations.append(
                f"[Evolith-Dispatch-01] {cfg_label}: {bad_name} uses non-literal expression | "
                "Fix: assign a static integer literal in [1, 4096]."
            )
        has_cls_mg = "mega_gate_min_tokens" in cfg_fields
        cls_mg = cfg_fields.get("mega_gate_min_tokens")
        if has_cls_mg:
            if not sm120_from_env_unverified:
                verified_thresholds.setdefault("DEFAULT_MEGA_GATE_MIN_TOKENS", cls_mg)
            verified_thresholds[f"{cfg_label}:mega_gate_min_tokens"] = cls_mg
            _validate_mega_gate_value(
                cls_mg, f"{cfg_label}: mega_gate_min_tokens", violations
            )

        has_from_env, from_env_mg = _verify_from_env_mega_gate_default(
            cfg_tree,
            file_path=cfg_path,
            candidate_dir=candidate_dir,
            class_names=frozenset({cls_name}),
            file_label=cfg_label,
            class_default=cls_mg,
            has_class_default=has_cls_mg,
            delegated_defaults=delegated_from_env_defaults,
            violations=violations,
        )
        if has_from_env:
            if from_env_mg is not None:
                delegated_from_env_defaults[cls_name] = from_env_mg
                verified_thresholds[f"{cfg_label}:from_env.mega_gate_min_tokens"] = from_env_mg
                if cls_name == "Sm120RuntimeConfig" or (
                    not sm120_from_env_unverified
                    and "DEFAULT_MEGA_GATE_MIN_TOKENS" not in verified_thresholds
                ):
                    verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] = from_env_mg
            elif cls_name == "Sm120RuntimeConfig":
                sm120_from_env_unverified = True
                verified_thresholds.pop("DEFAULT_MEGA_GATE_MIN_TOKENS", None)

    shm_ar_path = candidate_dir / "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    if shm_ar_path.is_file():
        ar_tree = ast.parse(shm_ar_path.read_text(encoding="utf-8"), filename=str(shm_ar_path))
        ar_consts, ar_unparseable = _extract_literal_assigns(
            ar_tree, {"DEFAULT_ONE_SHOT_MAX_VECS"}
        )
        for bad_name in ar_unparseable:
            violations.append(
                f"[Evolith-Dispatch-01] shm_allreduce.py: {bad_name} uses non-literal expression | "
                "Fix: assign a static integer literal in [64, 65536] divisible by 8."
            )
        if "DEFAULT_ONE_SHOT_MAX_VECS" in ar_consts:
            vecs = ar_consts["DEFAULT_ONE_SHOT_MAX_VECS"]
            verified_thresholds["DEFAULT_ONE_SHOT_MAX_VECS"] = vecs
            if (
                not isinstance(vecs, int)
                or isinstance(vecs, bool)
                or not (64 <= vecs <= 65536)
                or vecs % 8 != 0
            ):
                violations.append(
                    f"shm_allreduce.py: DEFAULT_ONE_SHOT_MAX_VECS={vecs!r} must be in [64, 65536] and divisible by 8"
                )

    report = DispatchVerificationReport(
        passed=not violations,
        checked_pairs=checked_pairs,
        verified_selectors=verified_selectors,
        verified_thresholds=verified_thresholds,
        violations=violations,
    )
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "dispatch-verification.json").write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
        )
    if violations:
        raise DispatchVerificationError(
            "Dispatch verification failed: " + "; ".join(violations)
        )
    return report

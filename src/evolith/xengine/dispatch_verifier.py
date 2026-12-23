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


def _collect_bound_names_in_node(
    node: ast.AST,
    *,
    skip_nested_defs: bool = False,
    include_imports: bool = True,
) -> list[str]:
    """Collect every identifier bound or deleted by `node` (assignments, unpacking, walrus, etc.)."""
    bound: list[str] = []

    def _visit(cur: ast.AST, *, is_root: bool) -> None:
        if isinstance(
            cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            if not is_root or skip_nested_defs:
                bound.append(cur.name)
            if skip_nested_defs:
                return
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            bound.append(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and cur.name is not None:
            bound.append(cur.name)
        elif isinstance(cur, (ast.MatchAs, ast.MatchStar)) and cur.name is not None:
            bound.append(cur.name)
        elif isinstance(cur, ast.MatchMapping) and cur.rest is not None:
            bound.append(cur.rest)
        elif include_imports and isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                bound.append(alias.asname or alias.name.split(".")[0])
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
    for stmt in body:
        if isinstance(stmt, ast.Assign) and all(
            isinstance(t, ast.Name) for t in stmt.targets
        ):
            for leaked in _collect_bound_names_in_node(stmt.value, skip_nested_defs=True):
                if leaked in target_names:
                    found.pop(leaked, None)
                    unparseable.add(leaked)
            for target in stmt.targets:
                assert isinstance(target, ast.Name)
                if target.id not in target_names:
                    continue
                if target.id in unparseable:
                    continue
                try:
                    found[target.id] = ast.literal_eval(stmt.value)
                except (ValueError, SyntaxError):
                    found.pop(target.id, None)
                    unparseable.add(target.id)
            continue

        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None:
                for leaked in _collect_bound_names_in_node(stmt.value, skip_nested_defs=True):
                    if leaked in target_names:
                        found.pop(leaked, None)
                        unparseable.add(leaked)
            name = stmt.target.id
            if name not in target_names or name in unparseable:
                continue
            if stmt.value is None:
                found.pop(name, None)
                unparseable.add(name)
            else:
                try:
                    found[name] = ast.literal_eval(stmt.value)
                except (ValueError, SyntaxError):
                    found.pop(name, None)
                    unparseable.add(name)
            continue

        for bound_name in _collect_bound_names_in_node(
            stmt, skip_nested_defs=True, include_imports=False
        ):
            if bound_name in target_names:
                found.pop(bound_name, None)
                unparseable.add(bound_name)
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
    found: dict[str, object] = {}
    unparseable: set[str] = set()
    matched_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in class_names
    ]
    if len(matched_classes) > 1:
        return {}, sorted(target_names)
    for cls_node in matched_classes:
        cls_found, cls_unparseable = _extract_literal_assigns_from_body(
            cls_node.body, target_names
        )
        found.update(cls_found)
        unparseable.update(cls_unparseable)

    # Also detect post-class module-level attribute overrides like `Sm120RuntimeConfig.mega_gate_min_tokens = ...`.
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
            elif isinstance(node, ast.Call) and _call_name(node) in {"setattr", "delattr", "__setattr__"}:
                if (
                    len(node.args) >= 2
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


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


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


def _parse_env_int_call(call: ast.Call, env_var: str) -> _EnvIntCallInfo:
    """Parse a direct `_parse_int`/`env_int` call targeting `env_var`."""
    if not isinstance(call.func, ast.Name):
        return _EnvIntCallInfo(matched=False)
    fn_name = call.func.id
    if fn_name not in {"_parse_int", "env_int"}:
        return _EnvIntCallInfo(matched=False)
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        kw.arg is None for kw in call.keywords
    ):
        for node in ast.walk(call):
            if isinstance(node, ast.Constant) and node.value == env_var:
                return _EnvIntCallInfo(matched=True, parseable=False, fn_name=fn_name)
        return _EnvIntCallInfo(matched=False)

    use_name_kwarg = False
    name_node: ast.AST | None = call.args[0] if call.args else None
    if name_node is None:
        for kw in call.keywords:
            if kw.arg == "name":
                name_node = kw.value
                use_name_kwarg = True
                break
    if name_node is None:
        return _EnvIntCallInfo(matched=False)
    try:
        key_val = ast.literal_eval(name_node)
    except (ValueError, SyntaxError):
        return _EnvIntCallInfo(matched=False)
    if key_val != env_var:
        return _EnvIntCallInfo(matched=False)

    use_default_kwarg = False
    default_node: ast.AST | None = call.args[1] if len(call.args) >= 2 else None
    if default_node is None:
        for kw in call.keywords:
            if kw.arg == "default":
                default_node = kw.value
                use_default_kwarg = True
                break
    use_environ_kwarg = False
    env_node: ast.AST | None = call.args[2] if len(call.args) >= 3 else None
    if env_node is None:
        for kw in call.keywords:
            if kw.arg == "environ":
                env_node = kw.value
                use_environ_kwarg = True
                break
    if default_node is None:
        return _EnvIntCallInfo(
            matched=True,
            default_val=None,
            parseable=False,
            env_arg=env_node,
            fn_name=fn_name,
            use_name_kwarg=use_name_kwarg,
            use_default_kwarg=use_default_kwarg,
            use_environ_kwarg=use_environ_kwarg,
        )
    try:
        return _EnvIntCallInfo(
            matched=True,
            default_val=ast.literal_eval(default_node),
            parseable=True,
            env_arg=env_node,
            fn_name=fn_name,
            use_name_kwarg=use_name_kwarg,
            use_default_kwarg=use_default_kwarg,
            use_environ_kwarg=use_environ_kwarg,
        )
    except (ValueError, SyntaxError):
        return _EnvIntCallInfo(
            matched=True,
            default_val=None,
            parseable=False,
            env_arg=env_node,
            fn_name=fn_name,
            use_name_kwarg=use_name_kwarg,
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
    """Return True iff `expr` provably evaluates to an unmodified empty env when caller passes `{}`."""
    if isinstance(expr, ast.Name):
        return expr.id in clean_env_vars
    if isinstance(expr, ast.IfExp):
        # Pattern 1: `os.environ if environ is None else environ`
        if (
            _is_os_environ_expr(expr.body)
            and isinstance(expr.orelse, ast.Name)
            and expr.orelse.id in clean_env_vars
            and isinstance(expr.test, ast.Compare)
            and isinstance(expr.test.left, ast.Name)
            and expr.test.left.id == expr.orelse.id
            and len(expr.test.ops) == 1
            and isinstance(expr.test.ops[0], ast.Is)
            and len(expr.test.comparators) == 1
            and isinstance(expr.test.comparators[0], ast.Constant)
            and expr.test.comparators[0].value is None
        ):
            return True
        # Pattern 2: `environ if environ is not None else os.environ`
        if (
            isinstance(expr.body, ast.Name)
            and expr.body.id in clean_env_vars
            and _is_os_environ_expr(expr.orelse)
            and isinstance(expr.test, ast.Compare)
            and isinstance(expr.test.left, ast.Name)
            and expr.test.left.id == expr.body.id
            and len(expr.test.ops) == 1
            and isinstance(expr.test.ops[0], ast.IsNot)
            and len(expr.test.comparators) == 1
            and isinstance(expr.test.comparators[0], ast.Constant)
            and expr.test.comparators[0].value is None
        ):
            return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "dict"
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], ast.Name)
        and expr.args[0].id in clean_env_vars
    ):
        return True
    return False


def _is_proven_falsy_when_empty_env(expr: ast.AST, clean_env_vars: set[str]) -> bool:
    """Return True iff `expr` is provably falsy when caller passes `environ={}`."""
    if isinstance(expr, ast.Dict) and not expr.keys and not expr.values:
        return True
    if isinstance(expr, ast.Constant) and expr.value in ("", None, False, 0):
        return True
    # Unwrap pure string normalizers `.strip()` / `.lower()` / `.upper()`.
    cur: ast.AST = expr
    while (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr in {"strip", "lower", "upper"}
        and not cur.args
        and not cur.keywords
    ):
        cur = cur.func.value
    # Match `<clean_env>.get("<key>")` or `<clean_env>.get("<key>", "")` / `None`.
    if (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr == "get"
        and isinstance(cur.func.value, ast.Name)
        and cur.func.value.id in clean_env_vars
        and not cur.keywords
        and len(cur.args) in (1, 2)
        and isinstance(cur.args[0], ast.Constant)
        and isinstance(cur.args[0].value, str)
    ):
        if len(cur.args) == 1:
            return True
        default_arg = cur.args[1]
        if isinstance(default_arg, ast.Constant) and default_arg.value in ("", None):
            return True
    return False


def _expr_exposes_vars(expr: ast.AST, watched: set[str]) -> set[str]:
    """Return watched vars whose mutable reference may be exposed by evaluating `expr`."""
    if isinstance(expr, ast.Name):
        return {expr.id} if expr.id in watched else set()
    if isinstance(expr, ast.NamedExpr):
        return _expr_exposes_vars(expr.value, watched)
    if isinstance(expr, ast.IfExp):
        return _expr_exposes_vars(expr.body, watched) | _expr_exposes_vars(expr.orelse, watched)
    if isinstance(expr, ast.BoolOp):
        exposed: set[str] = set()
        for v in expr.values:
            exposed |= _expr_exposes_vars(v, watched)
        return exposed
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        exposed = set()
        for elt in expr.elts:
            exposed |= _expr_exposes_vars(elt, watched)
        return exposed
    if isinstance(expr, ast.Dict):
        exposed = set()
        for k in expr.keys:
            if k is not None:
                exposed |= _expr_exposes_vars(k, watched)
        for v in expr.values:
            exposed |= _expr_exposes_vars(v, watched)
        return exposed
    if isinstance(expr, ast.Starred):
        return _expr_exposes_vars(expr.value, watched)
    if isinstance(expr, ast.Subscript):
        return _expr_exposes_vars(expr.value, watched)
    if isinstance(expr, ast.Compare):
        return set()
    if isinstance(expr, ast.Call):
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _PURE_MAPPING_READ_METHODS
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in watched
        ):
            return set()
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in {"strip", "lower", "upper"}
            and not expr.args
            and not expr.keywords
        ):
            return _expr_exposes_vars(expr.func.value, watched)
        exposed = set()
        for arg in expr.args:
            exposed |= _expr_exposes_vars(arg, watched)
        for kw in expr.keywords:
            exposed |= _expr_exposes_vars(kw.value, watched)
        return exposed
    return set()


def _find_mutated_vars_in_node(
    node: ast.AST,
    watched: set[str],
    *,
    check_unknown_call_args: bool = False,
) -> tuple[set[str], bool]:
    """Return `(mutated_watched_vars, os_environ_mutated)` for live mutations inside `node`."""
    mutated: set[str] = set()
    os_env_mutated = False
    for cur in ast.walk(node):
        if isinstance(cur, ast.Subscript) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            mutated |= _expr_exposes_vars(cur.value, watched)
            if _is_os_environ_expr(cur.value):
                os_env_mutated = True
        elif isinstance(cur, ast.AugAssign):
            if isinstance(cur.target, ast.Name) and cur.target.id in watched:
                mutated.add(cur.target.id)
            elif isinstance(cur.target, ast.Subscript):
                mutated |= _expr_exposes_vars(cur.target.value, watched)
                if _is_os_environ_expr(cur.target.value):
                    os_env_mutated = True
            elif _is_os_environ_expr(cur.target):
                os_env_mutated = True
        elif isinstance(cur, ast.Attribute) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            mutated |= _expr_exposes_vars(cur.value, watched)
        elif isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Attribute):
                if cur.func.attr not in _PURE_MAPPING_READ_METHODS:
                    mutated |= _expr_exposes_vars(cur.func.value, watched)
                    if _is_os_environ_expr(cur.func.value):
                        os_env_mutated = True
            if check_unknown_call_args:
                is_pure_method = (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr in _PURE_MAPPING_READ_METHODS
                    and isinstance(cur.func.value, ast.Name)
                    and cur.func.value.id in watched
                )
                if not is_pure_method and _call_name(cur) not in _PURE_ENV_READER_CALLS:
                    for arg in cur.args:
                        mutated |= _expr_exposes_vars(arg, watched)
                    for kw in cur.keywords:
                        mutated |= _expr_exposes_vars(kw.value, watched)
    return mutated, os_env_mutated


def _resolve_env_int_helper(
    tree: ast.Module,
    *,
    file_path: Path,
    candidate_dir: Path,
    helper_name: str,
) -> tuple[Path | None, str | None, str | None]:
    """Resolve `helper_name` to a single unambiguous undecorated synchronous `FunctionDef`."""
    bindings: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == helper_name:
            bindings.append(stmt)
        elif isinstance(stmt, ast.ImportFrom):
            if any((alias.asname or alias.name) == helper_name for alias in stmt.names):
                bindings.append(stmt)
        elif isinstance(stmt, ast.Import):
            if any((alias.asname or alias.name.split(".")[0]) == helper_name for alias in stmt.names):
                bindings.append(stmt)
        else:
            if helper_name in _collect_bound_names_in_node(
                stmt, skip_nested_defs=True, include_imports=False
            ):
                bindings.append(stmt)

    if len(bindings) == 0:
        return (
            None,
            None,
            f"helper `{helper_name}` is not defined or resolvable in this module",
        )
    if len(bindings) > 1:
        return (
            None,
            None,
            f"helper `{helper_name}` has multiple/shadowed bindings in this module",
        )

    only = bindings[0]
    if isinstance(only, ast.FunctionDef):
        if only.decorator_list:
            return None, None, f"helper `{helper_name}` has decorators that cannot be statically verified"
        return file_path, helper_name, None

    if isinstance(only, ast.ImportFrom) and only.level == 0 and only.module:
        if only.module.startswith("xengine_worker."):
            alias = next(
                (a for a in only.names if (a.asname or a.name) == helper_name),
                None,
            )
            if alias is not None and alias.name != "*":
                mod_file = (
                    candidate_dir / "worker" / Path(*only.module.split("."))
                ).with_suffix(".py")
                if mod_file.is_file():
                    mod_tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
                    # Verify the imported target is itself a single undecorated FunctionDef.
                    target_bindings: list[ast.stmt] = []
                    for stmt in mod_tree.body:
                        if (
                            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and stmt.name == alias.name
                        ):
                            target_bindings.append(stmt)
                        elif alias.name in _collect_bound_names_in_node(
                            stmt, skip_nested_defs=True, include_imports=True
                        ):
                            target_bindings.append(stmt)
                    if (
                        len(target_bindings) == 1
                        and isinstance(target_bindings[0], ast.FunctionDef)
                        and not target_bindings[0].decorator_list
                    ):
                        return mod_file, alias.name, None
                    return (
                        None,
                        None,
                        f"imported helper `{only.module}.{alias.name}` is not a single undecorated function",
                    )

    return (
        None,
        None,
        f"helper `{helper_name}` is not a single local or workspace-resolvable function",
    )


def _evaluate_env_int_helper_in_subprocess(
    *,
    helper_file: Path,
    helper_fn_name: str,
    env_var: str,
    call_info: _EnvIntCallInfo,
    label: str,
    timeout_sec: float = 5.0,
) -> tuple[bool, object | None, list[str]]:
    """Evaluate resolved `_parse_int`/`env_int` on the actual configured default and sentinels."""
    actual_default = call_info.default_val
    if type(actual_default) not in (int, bool, str, float, type(None)):
        return (
            False,
            None,
            [
                f"[Evolith-Dispatch-02] {label}: {call_info.fn_name}() default {actual_default!r} "
                "is not an integer literal | Fix: pass an integer literal in [1, 4096]."
            ],
        )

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
        "from evolith.xengine.dispatch_verifier import _FORBIDDEN_DYNAMIC_CALLS, _SAFE_BUILTINS\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "tree = ast.parse(Path(cfg['file_path']).read_text(encoding='utf-8'))\n"
        "matches = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == cfg['fn_name']]\n"
        "if len(matches) != 1 or not isinstance(matches[0], ast.FunctionDef) or matches[0].decorator_list:\n"
        "    raise ValueError('helper must be a single undecorated synchronous function')\n"
        "fn_node = matches[0]\n"
        "for default_node in list(fn_node.args.defaults) + [d for d in fn_node.args.kw_defaults if d is not None]:\n"
        "    val = ast.literal_eval(default_node)\n"
        "    if not isinstance(val, (type(None), bool, int, float, str, tuple)):\n"
        "        raise ValueError('mutable default argument forbidden in env int helper')\n"
        "stripped = ast.FunctionDef(\n"
        "    name=fn_node.name, args=fn_node.args, body=fn_node.body,\n"
        "    decorator_list=[], returns=None, type_comment=None, type_params=[],\n"
        ")\n"
        "for child in ast.walk(stripped):\n"
        "    if isinstance(child, ast.arg):\n"
        "        child.annotation = None\n"
        "    elif isinstance(child, (ast.Import, ast.ImportFrom)):\n"
        "        raise ValueError('import forbidden in env int helper')\n"
        "    elif isinstance(child, (ast.Global, ast.Nonlocal)):\n"
        "        raise ValueError('global/nonlocal forbidden in env int helper')\n"
        "    elif isinstance(child, ast.Attribute) and child.attr.startswith('__'):\n"
        "        raise ValueError('dunder attribute forbidden in env int helper')\n"
        "    elif isinstance(child, ast.Name) and child.id.startswith('__'):\n"
        "        raise ValueError('dunder name forbidden in env int helper')\n"
        "    elif isinstance(child, ast.Call):\n"
        "        cname = child.func.id if isinstance(child.func, ast.Name) else (child.func.attr if isinstance(child.func, ast.Attribute) else '')\n"
        "        if cname in _FORBIDDEN_DYNAMIC_CALLS:\n"
        "            raise ValueError(f'forbidden dynamic call {cname!r} in env int helper')\n"
        "mod = ast.Module(body=[stripped], type_ignores=[])\n"
        "ast.fix_missing_locations(mod)\n"
        "fake_os = types.SimpleNamespace(environ={})\n"
        "ns = {'__builtins__': dict(_SAFE_BUILTINS), 'os': fake_os}\n"
        "exec(compile(mod, filename='<env_int_helper>', mode='exec'), ns)\n"
        "fn = ns[cfg['fn_name']]\n"
        "def _invoke(default_val, env_obj):\n"
        "    args = []\n"
        "    kwargs = {}\n"
        "    if cfg['use_name_kwarg']:\n"
        "        kwargs['name'] = cfg['env_var']\n"
        "    else:\n"
        "        args.append(cfg['env_var'])\n"
        "    if cfg['use_default_kwarg']:\n"
        "        kwargs['default'] = default_val\n"
        "    else:\n"
        "        args.append(default_val)\n"
        "    if cfg['use_environ_kwarg']:\n"
        "        kwargs['environ'] = env_obj\n"
        "    else:\n"
        "        args.append(env_obj)\n"
        "    return fn(*args, **kwargs)\n"
        "errs = []\n"
        "actual_default = cfg['actual_default']\n"
        "got_dict = _invoke(actual_default, {})\n"
        "got_proxy = _invoke(actual_default, types.MappingProxyType({}))\n"
        "got_os = _invoke(actual_default, fake_os.environ)\n"
        "if not (type(got_proxy) is type(got_dict) and got_proxy == got_dict and type(got_os) is type(got_dict) and got_os == got_dict):\n"
        "    errs.append(\n"
        "        f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}({cfg['env_var']!r}, {actual_default!r}, ...) \"\n"
        "        f\"returned inconsistent values across empty mappings ({got_dict!r}, {got_proxy!r}, {got_os!r}) | \"\n"
        "        \"Fix: return `default` consistently for any empty mapping.\"\n"
        "    )\n"
        "if type(got_dict) is not int or (cfg['actual_default_is_exact_int'] and got_dict != actual_default):\n"
        "    errs.append(\n"
        "        f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}({cfg['env_var']!r}, {actual_default!r}, environ={{}}) \"\n"
        "        f\"returned {got_dict!r} (type={type(got_dict).__name__}) instead of {actual_default!r} | \"\n"
        "        \"Fix: return `default` unmodified as an exact int when the env var is unset.\"\n"
        "    )\n"
        "sentinels = [s for s in (1, 13, 37) if not (cfg['actual_default_is_exact_int'] and s == actual_default)]\n"
        "for sentinel in sentinels:\n"
        "    for env_obj in ({}, types.MappingProxyType({})):\n"
        "        got_s = _invoke(sentinel, env_obj)\n"
        "        if type(got_s) is not int or got_s != sentinel:\n"
        "            errs.append(\n"
        "                f\"[Evolith-Dispatch-02] {cfg['label']}: {cfg['call_name']}({cfg['env_var']!r}, {sentinel}, environ={{}}) \"\n"
        "                f\"returned {got_s!r} (type={type(got_s).__name__}) instead of {sentinel} | \"\n"
        "                \"Fix: return `default` unmodified as an exact int when the env var is unset.\"\n"
        "            )\n"
        "            break\n"
        "primitive_ok = type(got_dict) in (int, bool, str, float, type(None))\n"
        "print(json.dumps({\n"
        "    'primitive_ok': primitive_ok,\n"
        "    'exact_int': type(got_dict) is int,\n"
        "    'value': got_dict if primitive_ok else repr(got_dict),\n"
        "    'type_name': type(got_dict).__name__,\n"
        "    'errs': errs,\n"
        "}))\n"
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
        return (
            False,
            None,
            [
                f"[Evolith-Dispatch-01] {label}: {call_info.fn_name}() timed out during verification | "
                "Fix: keep env int parser side-effect-free."
            ],
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess error"]
        return (
            False,
            None,
            [
                f"[Evolith-Dispatch-01] {label}: {call_info.fn_name}() failed isolated verification ({detail[0]}) | "
                "Fix: keep env int parser pure and return `default` when unset."
            ],
        )
    out = json.loads(proc.stdout.strip())
    errs = list(out.get("errs", []))
    if not out.get("primitive_ok"):
        return False, None, errs
    val = out["value"]
    # Reject int subclasses (e.g. `class SneakyInt(int)`) whose JSON representation looks like int.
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
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        kw.arg is None for kw in call.keywords
    ):
        return None
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "environ":
            return kw.value
    return None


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
    """Statically verify the actual `from_env()` default for `mega_gate_min_tokens` (fail-closed)."""
    matched_classes = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in class_names
    ]
    if not matched_classes:
        return False, None
    if len(matched_classes) > 1:
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: multiple class definitions for {sorted(class_names)} | "
            "Fix: keep a single canonical runtime config class."
        )
        return True, None
    cls_node = matched_classes[0]

    # Guard against __init__/__post_init__/__new__ mutating mega_gate_min_tokens after construction.
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in {
            "__init__",
            "__post_init__",
            "__new__",
        }:
            for node in ast.walk(stmt):
                if (
                    (isinstance(node, ast.Constant) and node.value == "mega_gate_min_tokens")
                    or (isinstance(node, ast.Attribute) and node.attr == "mega_gate_min_tokens")
                    or (isinstance(node, ast.Call) and _call_name(node) in _FORBIDDEN_DYNAMIC_CALLS)
                ):
                    violations.append(
                        f"[Evolith-Dispatch-01] {file_label}: {stmt.name}() may override "
                        "mega_gate_min_tokens at runtime | "
                        "Fix: keep mega_gate_min_tokens immutable from class/from_env defaults."
                    )
                    break

    from_env_fns = [
        stmt
        for stmt in cls_node.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "from_env"
    ]
    if not from_env_fns:
        return False, None
    if len(from_env_fns) > 1 or isinstance(from_env_fns[0], ast.AsyncFunctionDef):
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: from_env() must be a single synchronous method | "
            "Fix: keep one canonical @classmethod def from_env(...)."
        )
        return True, None
    fn_node = from_env_fns[0]
    if any(
        not (isinstance(dec, ast.Name) and dec.id == "classmethod")
        for dec in fn_node.decorator_list
    ):
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: from_env() has unexpected decorator that "
            "cannot be statically verified | Fix: decorate from_env() only with @classmethod."
        )
        return True, None

    # Reject dynamic escape hatches (setattr/exec/eval/locals/globals/etc.) inside from_env().
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and _call_name(node) in _FORBIDDEN_DYNAMIC_CALLS:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() calls dynamic helper "
                f"`{_call_name(node)}` which prevents static verification | "
                "Fix: remove dynamic mutation/evaluation calls from from_env()."
            )

    # 1. Inspect every _parse_int / env_int("XENGINE_MEGA_GATE_MIN_TOKENS", ...) call in from_env(),
    #    resolve its implementation, and directly evaluate it on the actual configured default.
    helper_eval_cache: dict[
        tuple[str, tuple[type, object], bool, bool, bool], tuple[bool, object | None]
    ] = {}

    def _eval_env_int_call(info: _EnvIntCallInfo) -> tuple[bool, object | None]:
        cache_key = (
            info.fn_name,
            _typed_value_key(info.default_val),
            info.use_name_kwarg,
            info.use_default_kwarg,
            info.use_environ_kwarg,
        )
        if cache_key in helper_eval_cache:
            return helper_eval_cache[cache_key]
        helper_file, helper_fn_name, resolve_err = _resolve_env_int_helper(
            tree,
            file_path=file_path,
            candidate_dir=candidate_dir,
            helper_name=info.fn_name,
        )
        if resolve_err is not None or helper_file is None or helper_fn_name is None:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: cannot verify {info.fn_name}() "
                f"({resolve_err or 'unresolved'}) | "
                "Fix: define a single undecorated `_parse_int`/`env_int` function in this module "
                "or import it from `xengine_worker.*`."
            )
            helper_eval_cache[cache_key] = (False, None)
            return False, None
        eval_ok, eval_val, eval_errs = _evaluate_env_int_helper_in_subprocess(
            helper_file=helper_file,
            helper_fn_name=helper_fn_name,
            env_var="XENGINE_MEGA_GATE_MIN_TOKENS",
            call_info=info,
            label=file_label,
        )
        violations.extend(eval_errs)
        helper_eval_cache[cache_key] = (eval_ok, eval_val)
        return eval_ok, eval_val

    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        call_info = _parse_env_int_call(node, "XENGINE_MEGA_GATE_MIN_TOKENS")
        if not call_info.matched:
            continue
        if not call_info.parseable:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() default for "
                "XENGINE_MEGA_GATE_MIN_TOKENS is not a static literal | "
                "Fix: pass an integer literal in [1, 4096] to _parse_int/env_int."
            )
        else:
            _validate_mega_gate_value(
                call_info.default_val,
                f"{file_label}: from_env() XENGINE_MEGA_GATE_MIN_TOKENS default",
                violations,
            )
            _eval_env_int_call(call_info)

    # 2. Count EVERY binding/deletion of every identifier across the entire from_env() body
    #    (including tuple/list/starred unpacking, walrus `:=`, for/with/except/match, del, params).
    all_bound_counts: dict[str, int] = {}
    all_param_names = [
        arg.arg
        for arg in (
            fn_node.args.posonlyargs
            + fn_node.args.args
            + fn_node.args.kwonlyargs
            + ([fn_node.args.vararg] if fn_node.args.vararg is not None else [])
            + ([fn_node.args.kwarg] if fn_node.args.kwarg is not None else [])
        )
    ]
    for pname in all_param_names:
        all_bound_counts[pname] = all_bound_counts.get(pname, 0) + 1
    for bname in _collect_bound_names_in_node(fn_node, skip_nested_defs=False):
        all_bound_counts[bname] = all_bound_counts.get(bname, 0) + 1

    # 3. Sequentially trace proven-clean empty-env provenance (`environ == {}`) through top-level
    #    statements of from_env(), capturing single direct bindings to `mega_gate_min_tokens`
    #    and delegated `Sm120RuntimeConfig.from_env(...)` calls.
    pos_args = fn_node.args.posonlyargs + fn_node.args.args
    clean_env_vars: set[str] = set()
    if len(pos_args) >= 2:
        env_param = pos_args[1].arg
        defaults = fn_node.args.defaults
        default_start = len(pos_args) - len(defaults)
        env_default_ok = True
        if 1 >= default_start:
            env_default_node = defaults[1 - default_start]
            if not (isinstance(env_default_node, ast.Constant) and env_default_node.value is None):
                env_default_ok = False
        if env_default_ok:
            clean_env_vars.add(env_param)

    falsy_vars: set[str] = set()
    mg_single_value: object | None = None
    mg_single_valid = False
    delegated_vars: dict[str, str] = {}
    mutated_delegated_vars: set[str] = set()
    returns_with_env_state: list[tuple[ast.Return, set[str]]] = []

    def _invalidate_for_live_node(live_node: ast.AST) -> None:
        watched = clean_env_vars | falsy_vars
        mutated, os_env_mutated = _find_mutated_vars_in_node(
            live_node, watched, check_unknown_call_args=True
        )
        if os_env_mutated or (mutated & clean_env_vars):
            clean_env_vars.clear()
        falsy_vars.difference_update(mutated)
        # Track attribute mutations on any delegated config variable.
        for cur in ast.walk(live_node):
            if (
                isinstance(cur, ast.Attribute)
                and isinstance(cur.ctx, (ast.Store, ast.Del))
                and isinstance(cur.value, ast.Name)
                and cur.value.id in delegated_vars
            ):
                mutated_delegated_vars.add(cur.value.id)

    for stmt in fn_node.body:
        # Dead branch when caller passes `environ == {}`: `if <proven_falsy_var>:` with no `else`.
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Name)
            and stmt.test.id in falsy_vars
            and not stmt.orelse
        ):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Return):
                    returns_with_env_state.append((sub, set()))
            continue

        _invalidate_for_live_node(stmt)

        simple_target: str | None = None
        simple_value: ast.AST | None = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            simple_target = stmt.targets[0].id
            simple_value = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            simple_target = stmt.target.id
            simple_value = stmt.value

        if simple_target is not None and simple_value is not None:
            # Invalidate any other variable bound inside RHS (e.g. walrus `:=`).
            for rhs_bound in _collect_bound_names_in_node(simple_value, skip_nested_defs=False):
                clean_env_vars.discard(rhs_bound)
                falsy_vars.discard(rhs_bound)

            if simple_target == "mega_gate_min_tokens":
                clean_env_vars.discard(simple_target)
                falsy_vars.discard(simple_target)
                if isinstance(simple_value, ast.Call):
                    call_info = _parse_env_int_call(
                        simple_value, "XENGINE_MEGA_GATE_MIN_TOKENS"
                    )
                    if call_info.matched and call_info.parseable:
                        if isinstance(call_info.env_arg, ast.Name) and call_info.env_arg.id in clean_env_vars:
                            eval_ok, eval_val = _eval_env_int_call(call_info)
                            if eval_ok:
                                mg_single_value = eval_val
                                mg_single_valid = True
                        else:
                            violations.append(
                                f"[Evolith-Dispatch-01] {file_label}: from_env() passes a modified or "
                                "unverified environ mapping to _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', ...) | "
                                "Fix: pass the unmodified environ mapping (with policy overrides guarded by an empty-by-default check)."
                            )
                else:
                    try:
                        mg_single_value = ast.literal_eval(simple_value)
                        mg_single_valid = True
                    except (ValueError, SyntaxError):
                        pass
            elif (
                isinstance(simple_value, ast.Call)
                and isinstance(simple_value.func, ast.Attribute)
                and isinstance(simple_value.func.value, ast.Name)
                and simple_value.func.value.id == "Sm120RuntimeConfig"
                and simple_value.func.attr == "from_env"
            ):
                clean_env_vars.discard(simple_target)
                falsy_vars.discard(simple_target)
                call_env_arg = _extract_from_env_delegated_env_arg(simple_value)
                if isinstance(call_env_arg, ast.Name) and call_env_arg.id in clean_env_vars:
                    delegated_vars[simple_target] = "Sm120RuntimeConfig"
                else:
                    violations.append(
                        f"[Evolith-Dispatch-01] {file_label}: from_env() passes a modified or "
                        "unverified environ mapping to Sm120RuntimeConfig.from_env(...) | "
                        "Fix: forward the unmodified environ mapping."
                    )
            elif _is_clean_env_expr(simple_value, clean_env_vars):
                clean_env_vars.add(simple_target)
                falsy_vars.discard(simple_target)
            elif _is_proven_falsy_when_empty_env(simple_value, clean_env_vars):
                falsy_vars.add(simple_target)
                clean_env_vars.discard(simple_target)
            else:
                clean_env_vars.discard(simple_target)
                falsy_vars.discard(simple_target)
        else:
            # Non-simple top-level statement (compound stmt, tuple unpacking, augassign, return, etc.).
            for bound_name in _collect_bound_names_in_node(stmt, skip_nested_defs=False):
                clean_env_vars.discard(bound_name)
                falsy_vars.discard(bound_name)
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Return):
                    returns_with_env_state.append((sub, set(clean_env_vars)))

    # 4. Inspect every `return` in from_env() to prove the returned `mega_gate_min_tokens` value.
    if not returns_with_env_state:
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: from_env() has no return statement to verify "
            "mega_gate_min_tokens | Fix: return cls(..., mega_gate_min_tokens=...)."
        )
        return True, None

    returned_values: list[object] = []
    valid_ctor_names = {"cls"} | set(class_names)
    for ret, env_vars_at_ret in returns_with_env_state:
        if not isinstance(ret.value, ast.Call) or not (
            isinstance(ret.value.func, ast.Name) and ret.value.func.id in valid_ctor_names
        ):
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() returns non-constructor expression "
                "that cannot be statically verified for mega_gate_min_tokens | "
                "Fix: return cls(..., mega_gate_min_tokens=...)."
            )
            continue
        has_star_kwargs = any(kw.arg is None for kw in ret.value.keywords)
        mg_kw = next((kw for kw in ret.value.keywords if kw.arg == "mega_gate_min_tokens"), None)
        if mg_kw is None:
            if has_star_kwargs:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() unpacks **kwargs without "
                    "explicit mega_gate_min_tokens | Fix: pass mega_gate_min_tokens explicitly."
                )
            elif ret.value.args:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes positional args without "
                    "explicit mega_gate_min_tokens | Fix: pass mega_gate_min_tokens as a keyword arg."
                )
            elif has_class_default:
                returned_values.append(class_default)
            else:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() omits mega_gate_min_tokens "
                    "and class field default could not be statically resolved | "
                    "Fix: define a static integer literal default in [1, 4096]."
                )
            continue

        val_node = mg_kw.value
        if isinstance(val_node, ast.Name) and val_node.id == "mega_gate_min_tokens":
            if (
                not mg_single_valid
                or all_bound_counts.get("mega_gate_min_tokens", 0) != 1
            ):
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() local mega_gate_min_tokens "
                    "cannot be statically proven (reassigned, destructured, or unverified env mapping) | "
                    "Fix: assign mega_gate_min_tokens once via _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', <int>, environ=env)."
                )
            else:
                returned_values.append(mg_single_value)
        elif (
            isinstance(val_node, ast.Attribute)
            and isinstance(val_node.value, ast.Name)
            and val_node.attr == "mega_gate_min_tokens"
            and val_node.value.id in delegated_vars
            and val_node.value.id not in mutated_delegated_vars
            and all_bound_counts.get(val_node.value.id, 0) == 1
            and delegated_vars[val_node.value.id] in delegated_defaults
        ):
            returned_values.append(delegated_defaults[delegated_vars[val_node.value.id]])
        elif isinstance(val_node, ast.Call):
            call_info = _parse_env_int_call(
                val_node, "XENGINE_MEGA_GATE_MIN_TOKENS"
            )
            if (
                call_info.matched
                and call_info.parseable
                and isinstance(call_info.env_arg, ast.Name)
                and call_info.env_arg.id in env_vars_at_ret
            ):
                eval_ok, eval_val = _eval_env_int_call(call_info)
                if eval_ok:
                    returned_values.append(eval_val)
            else:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes unverified call "
                    "for mega_gate_min_tokens to cls(...) | "
                    "Fix: pass a static integer literal or validated _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', <int>, environ=env)."
                )
        else:
            try:
                returned_values.append(ast.literal_eval(val_node))
            except (ValueError, SyntaxError):
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes non-literal "
                    "mega_gate_min_tokens expression to cls(...) | "
                    "Fix: pass a static integer literal or validated _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', <int>, environ=env)."
                )

    if not returned_values:
        return True, None

    for rv in returned_values:
        _validate_mega_gate_value(rv, f"{file_label}: from_env() mega_gate_min_tokens", violations)
    unique_by_typed_key: dict[tuple[type, object], object] = {}
    for rv in returned_values:
        unique_by_typed_key.setdefault(_typed_value_key(rv), rv)
    unique_vals = list(unique_by_typed_key.values())
    if len(unique_vals) > 1:
        violations.append(
            f"[Evolith-Dispatch-02] {file_label}: from_env() returns inconsistent mega_gate_min_tokens "
            f"defaults {unique_vals!r} | Fix: use one consistent default in [1, 4096]."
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
                # Record the actual runtime from_env() default under DEFAULT_MEGA_GATE_MIN_TOKENS
                # when Sm120RuntimeConfig.from_env() is present so reports never mask runtime drift.
                if cls_name == "Sm120RuntimeConfig" or "DEFAULT_MEGA_GATE_MIN_TOKENS" not in verified_thresholds:
                    verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] = from_env_mg
            elif cls_name == "Sm120RuntimeConfig":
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

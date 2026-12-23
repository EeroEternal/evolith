from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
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


def _extract_literal_assigns(
    tree: ast.Module, target_names: set[str] | frozenset[str]
) -> tuple[dict[str, object], list[str]]:
    found: dict[str, object] = {}
    unparseable: list[str] = []
    for node in tree.body:
        name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in target_names:
                    name = target.id
                    value_node = node.value
                    try:
                        found[name] = ast.literal_eval(value_node)
                    except (ValueError, SyntaxError):
                        found.pop(name, None)
                        unparseable.append(name)
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id in target_names:
                found.pop(node.target.id, None)
                unparseable.append(node.target.id)
            continue
        if name is not None and name in target_names:
            if value_node is None:
                found.pop(name, None)
                unparseable.append(name)
            else:
                try:
                    found[name] = ast.literal_eval(value_node)
                except (ValueError, SyntaxError):
                    found.pop(name, None)
                    unparseable.append(name)
    return found, sorted(set(unparseable))


def _extract_class_field_literal_assigns(
    tree: ast.Module,
    class_names: frozenset[str],
    target_names: frozenset[str],
) -> tuple[dict[str, object], list[str]]:
    found: dict[str, object] = {}
    unparseable: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in class_names:
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in target_names:
                        name = target.id
                        try:
                            found[name] = ast.literal_eval(stmt.value)
                        except (ValueError, SyntaxError):
                            found.pop(name, None)
                            unparseable.append(name)
                continue
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                if stmt.target.id in target_names:
                    found.pop(stmt.target.id, None)
                    unparseable.append(stmt.target.id)
                continue
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                if name not in target_names:
                    continue
                if stmt.value is None:
                    found.pop(name, None)
                    unparseable.append(name)
                else:
                    try:
                        found[name] = ast.literal_eval(stmt.value)
                    except (ValueError, SyntaxError):
                        found.pop(name, None)
                        unparseable.append(name)
    return found, sorted(set(unparseable))


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _parse_env_int_default(
    call: ast.Call, env_var: str
) -> tuple[bool, object | None, bool]:
    """Return `(matched, literal_default, is_parseable)` for `_parse_int`/`env_int` calls."""
    if _call_name(call) not in {"_parse_int", "env_int"}:
        return False, None, False
    name_node: ast.AST | None = call.args[0] if call.args else None
    if name_node is None:
        for kw in call.keywords:
            if kw.arg == "name":
                name_node = kw.value
                break
    if name_node is None:
        return False, None, False
    try:
        key_val = ast.literal_eval(name_node)
    except (ValueError, SyntaxError):
        return False, None, False
    if key_val != env_var:
        return False, None, False

    default_node: ast.AST | None = call.args[1] if len(call.args) >= 2 else None
    if default_node is None:
        for kw in call.keywords:
            if kw.arg == "default":
                default_node = kw.value
                break
    if default_node is None:
        return True, None, False
    try:
        return True, ast.literal_eval(default_node), True
    except (ValueError, SyntaxError):
        return True, None, False


def _validate_mega_gate_value(value: object, label: str, violations: list[str]) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 4096):
        violations.append(
            f"[Evolith-Dispatch-02] {label}={value!r} outside valid [1, 4096] | "
            "mega_gate_min_tokens must be a positive integer in [1, 4096] | "
            "Fix: set an integer literal in [1, 4096]."
        )


def _verify_from_env_mega_gate_default(
    tree: ast.Module,
    *,
    class_names: frozenset[str],
    file_label: str,
    class_default: object | None,
    has_class_default: bool,
    delegated_defaults: dict[str, object],
    violations: list[str],
) -> tuple[bool, object | None]:
    """Statically verify the actual `from_env()` default for `mega_gate_min_tokens` (fail-closed)."""
    cls_node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in class_names),
        None,
    )
    if cls_node is None:
        return False, None
    fn_node = next(
        (
            stmt
            for stmt in cls_node.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "from_env"
        ),
        None,
    )
    if fn_node is None:
        return False, None

    # 1. Inspect every _parse_int / env_int("XENGINE_MEGA_GATE_MIN_TOKENS", ...) call in from_env().
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        matched, default_val, parseable = _parse_env_int_default(
            node, "XENGINE_MEGA_GATE_MIN_TOKENS"
        )
        if not matched:
            continue
        if not parseable:
            violations.append(
                f"[Evolith-Dispatch-01] {file_label}: from_env() default for "
                "XENGINE_MEGA_GATE_MIN_TOKENS is not a static literal | "
                "Fix: pass an integer literal in [1, 4096] to _parse_int/env_int."
            )
        else:
            _validate_mega_gate_value(
                default_val, f"{file_label}: from_env() XENGINE_MEGA_GATE_MIN_TOKENS default", violations
            )

    # 2. Track local variable assignments to `mega_gate_min_tokens` and delegated `Sm120RuntimeConfig.from_env()`.
    local_mg_values: list[object] = []
    local_mg_unparseable = False
    delegated_vars: dict[str, str] = {}
    mutated_delegated_vars: set[str] = set()

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    if target.attr == "mega_gate_min_tokens":
                        mutated_delegated_vars.add(target.value.id)
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "mega_gate_min_tokens":
                    if isinstance(node.value, ast.Call):
                        matched, default_val, parseable = _parse_env_int_default(
                            node.value, "XENGINE_MEGA_GATE_MIN_TOKENS"
                        )
                        if matched:
                            if parseable:
                                local_mg_values.append(default_val)
                            else:
                                local_mg_unparseable = True
                            continue
                    try:
                        local_mg_values.append(ast.literal_eval(node.value))
                    except (ValueError, SyntaxError):
                        local_mg_unparseable = True
                elif isinstance(node.value, ast.Call):
                    if (
                        isinstance(node.value.func, ast.Attribute)
                        and isinstance(node.value.func.value, ast.Name)
                        and node.value.func.value.id == "Sm120RuntimeConfig"
                        and node.value.func.attr == "from_env"
                    ):
                        delegated_vars[target.id] = "Sm120RuntimeConfig"
                    elif target.id in delegated_vars:
                        mutated_delegated_vars.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "mega_gate_min_tokens":
                if node.value is None:
                    local_mg_unparseable = True
                elif isinstance(node.value, ast.Call):
                    matched, default_val, parseable = _parse_env_int_default(
                        node.value, "XENGINE_MEGA_GATE_MIN_TOKENS"
                    )
                    if matched:
                        if parseable:
                            local_mg_values.append(default_val)
                        else:
                            local_mg_unparseable = True
                    else:
                        local_mg_unparseable = True
                else:
                    try:
                        local_mg_values.append(ast.literal_eval(node.value))
                    except (ValueError, SyntaxError):
                        local_mg_unparseable = True
            elif node.target.id in delegated_vars:
                mutated_delegated_vars.add(node.target.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "mega_gate_min_tokens":
                local_mg_unparseable = True
            elif (
                isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.attr == "mega_gate_min_tokens"
            ):
                mutated_delegated_vars.add(node.target.value.id)

    # 3. Inspect every `return` in from_env() to prove the returned `mega_gate_min_tokens` value.
    returns = [n for n in ast.walk(fn_node) if isinstance(n, ast.Return)]
    if not returns:
        violations.append(
            f"[Evolith-Dispatch-01] {file_label}: from_env() has no return statement to verify "
            "mega_gate_min_tokens | Fix: return cls(..., mega_gate_min_tokens=...)."
        )
        return True, None

    returned_values: list[object] = []
    valid_ctor_names = {"cls"} | set(class_names)
    for ret in returns:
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
            if local_mg_unparseable or not local_mg_values or len(set(local_mg_values)) != 1:
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() local mega_gate_min_tokens "
                    "cannot be statically resolved to a single integer literal | "
                    "Fix: assign mega_gate_min_tokens via _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', <int>) "
                    "without dynamic overrides."
                )
            else:
                returned_values.append(local_mg_values[0])
        elif (
            isinstance(val_node, ast.Attribute)
            and isinstance(val_node.value, ast.Name)
            and val_node.attr == "mega_gate_min_tokens"
            and val_node.value.id in delegated_vars
            and val_node.value.id not in mutated_delegated_vars
            and delegated_vars[val_node.value.id] in delegated_defaults
        ):
            returned_values.append(delegated_defaults[delegated_vars[val_node.value.id]])
        else:
            try:
                returned_values.append(ast.literal_eval(val_node))
            except (ValueError, SyntaxError):
                violations.append(
                    f"[Evolith-Dispatch-01] {file_label}: from_env() passes non-literal "
                    "mega_gate_min_tokens expression to cls(...) | "
                    "Fix: pass a static literal or validated _parse_int('XENGINE_MEGA_GATE_MIN_TOKENS', <int>)."
                )

    if not returned_values:
        return True, None

    for rv in returned_values:
        _validate_mega_gate_value(rv, f"{file_label}: from_env() mega_gate_min_tokens", violations)
    unique_vals = list(dict.fromkeys(returned_values))
    if len(unique_vals) > 1:
        violations.append(
            f"[Evolith-Dispatch-02] {file_label}: from_env() returns inconsistent mega_gate_min_tokens "
            f"defaults {unique_vals!r} | Fix: use one consistent default in [1, 4096]."
        )
    resolved = unique_vals[0]
    if has_class_default and resolved != class_default:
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
            class_names=frozenset({cls_name}),
            file_label=cfg_label,
            class_default=cls_mg,
            has_class_default=has_cls_mg,
            delegated_defaults=delegated_from_env_defaults,
            violations=violations,
        )
        if has_from_env and from_env_mg is not None:
            delegated_from_env_defaults[cls_name] = from_env_mg
            verified_thresholds[f"{cfg_label}:from_env.mega_gate_min_tokens"] = from_env_mg
            # Record the actual runtime from_env() default under DEFAULT_MEGA_GATE_MIN_TOKENS
            # when Sm120RuntimeConfig.from_env() is present so reports never mask runtime drift.
            if cls_name == "Sm120RuntimeConfig" or "DEFAULT_MEGA_GATE_MIN_TOKENS" not in verified_thresholds:
                verified_thresholds["DEFAULT_MEGA_GATE_MIN_TOKENS"] = from_env_mg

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

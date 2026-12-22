"""Engine-agnostic SMT-LIB2 solver runner & cross-language AST/C++/CUDA extractors."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any


def find_z3_binary(*, which_fn: Callable[[str], str | None] = shutil.which) -> str | None:
    found = which_fn("z3")
    if found:
        return found
    for fallback in ("/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        if Path(fallback).is_file():
            return fallback
    return None


def detect_z3_version(
    z3_bin: str | None,
    *,
    run_fn: Callable[..., Any] = subprocess.run,
) -> str:
    if not z3_bin:
        return ""
    try:
        res = run_fn(
            [z3_bin, "--version"],
            text=True,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        text = (res.stdout or res.stderr or "").strip()
        return text.splitlines()[0] if text else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def run_z3_smt2(
    assertions_smt2: str,
    z3_bin: str,
    *,
    get_value_expr: str = "",
    timeout_sec: float = 5.0,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[str, str]:
    """Execute `z3 -smt2 -in`; query `(get-value ...)` only when `sat`."""
    check_script = assertions_smt2.rstrip() + "\n(check-sat)\n"
    proc = run_fn(
        [z3_bin, "-smt2", "-in"],
        input=check_script,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    lines = [
        ln.strip()
        for ln in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()
        if ln.strip()
    ]
    status = next((ln for ln in lines if ln in ("unsat", "sat", "unknown")), "error")
    if status == "sat" and get_value_expr:
        model_script = check_script + f"(get-value {get_value_expr})\n"
        mproc = run_fn(
            [z3_bin, "-smt2", "-in"],
            input=model_script,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        mlines = [
            ln.strip()
            for ln in (mproc.stdout or "").splitlines()
            if ln.strip() and ln.strip() != "sat"
        ]
        return "sat", " ".join(mlines)
    return status, " ".join(lines)


def eval_python_int_ast(
    node: ast.AST,
    env: dict[str, int],
    *,
    align_up_fn_name: str = "_align_up",
) -> int | None:
    """Strictly evaluate an integer arithmetic Python AST node without `eval()` or defaults."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = eval_python_int_ast(node.operand, env, align_up_fn_name=align_up_fn_name)
        return -inner if inner is not None else None
    if isinstance(node, ast.BinOp):
        left = eval_python_int_ast(node.left, env, align_up_fn_name=align_up_fn_name)
        right = eval_python_int_ast(node.right, env, align_up_fn_name=align_up_fn_name)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == align_up_fn_name
        and len(node.args) == 2
        and not node.keywords
    ):
        val = eval_python_int_ast(node.args[0], env, align_up_fn_name=align_up_fn_name)
        align = eval_python_int_ast(node.args[1], env, align_up_fn_name=align_up_fn_name)
        if val is not None and align is not None and align > 0:
            return ((val + align - 1) // align) * align
    return None


def extract_c_fn_body(src: str, fn_name: str) -> tuple[str, int] | None:
    """Extract function definition `void <fn_name>(...) { ... }` (ignoring `;` prototypes)."""
    pattern = re.compile(rf"void\s+{re.escape(fn_name)}\s*\([^;{{}}]*\)\s*\{{")
    m = pattern.search(src)
    if m is None:
        return None
    start_brace = src.find("{", m.start())
    depth = 0
    for idx in range(start_brace, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                lineno = src[: m.start()].count("\n") + 1
                return src[start_brace + 1 : idx], lineno
    return None


def strip_cpp_comments(src: str) -> str:
    """Strip C/C++/CUDA line and block comments while preserving line numbers."""

    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        return "\n" * text.count("\n")

    return re.sub(r"//[^\n]*|/\*.*?\*/", _repl, src, flags=re.S)


def run_z3_smt2_raw(
    z3_bin: str,
    smt2_query: str,
    *,
    timeout_sec: float = 10.0,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[str, str]:
    """Execute a complete SMT-LIB2 script on `z3 -in -smt2` and return `(first_line, full_output)`."""
    res = run_fn(
        [z3_bin, "-in", "-smt2"],
        input=smt2_query,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    first = out.splitlines()[0].strip() if out else ""
    return first, out


def strip_rust_comments(src: str) -> str:
    """Strip Rust `//` and nested `/* ... */` comments while preserving line numbers and strings."""
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)

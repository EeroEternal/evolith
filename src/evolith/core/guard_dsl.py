"""Zero-exec Declarative Static Guard Engine (Ring-1 Monotonic Pre-Screen Ratchet).

Provides a bounded, side-effect-free declarative IR (`DeclarativeGuardSpec`) for
distilled pre-screen static guards. Coordinator processes evaluate guards purely
through AST inspection, Python tokenization, and bounded regular expressions over
comment-stripped source — never executing model-generated Python (`exec`/`eval`).

Every `DeclarativeGuardSpec` carries:
1. Mandatory 3-part actionable diagnostics (`[Rule-ID] invariant | why | Fix: ...`).
2. Built-in positive/negative self-test snippets verified at load and promotion time.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import tokenize
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.knowledge import _canonical_arch_family, scan_privacy_leaks

GuardCategory = Literal[
    "indices_offsets",
    "value_ranges",
    "overwrite_war",
    "execution_context",
    "async_lifetime",
    "aliases_views",
    "initial_values",
    "anti_cheat",
]

GuardScope = Literal["added_lines", "hotpath_py_fn", "py_module_ast"]
GuardMatcherKind = Literal["stripped_regex", "stripped_block_regex", "py_ast_call", "py_ast_attr"]

RULE_ID_PATTERN = r"[A-Z][A-Z0-9_-]{2,47}"
_RULE_ID_RE = re.compile(rf"^{RULE_ID_PATTERN}$")


def extract_guard_rule_ids(text: str, *, prefix: str = "DG-") -> list[str]:
    """Extract canonical guard rule IDs matching `RULE_ID_PATTERN` without `\\b` word-boundary bugs."""
    if not text:
        return []
    pat = re.compile(rf"(?<![A-Z0-9_-])({re.escape(prefix)}[A-Z0-9_-]+)(?![A-Z0-9_-])")
    found: list[str] = []
    seen: set[str] = set()
    for match in pat.finditer(text):
        rule_id = match.group(1)
        if _RULE_ID_RE.match(rule_id) and rule_id not in seen:
            found.append(rule_id)
            seen.add(rule_id)
    return found
_NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[+*][^()]*\)[+*]")
_DEFAULT_HOTPATH_FN_PREFIXES: tuple[str, ...] = (
    "execute",
    "launch",
    "finish",
    "step",
    "_step",
    "forward",
    "draft",
    "_draft",
    "verify",
    "_verify",
    "_run_",
)


def _validate_safe_regex(pattern: str, field_name: str) -> None:
    if not pattern or len(pattern) > 512:
        raise ValueError(
            f"[Evolith-GuardDSL-01] `{field_name}` must be 1..512 chars | "
            "unbounded or empty regex threatens coordinator determinism | "
            "Fix: provide a concise bounded pattern."
        )
    if _NESTED_QUANTIFIER_RE.search(pattern):
        raise ValueError(
            f"[Evolith-GuardDSL-02] `{field_name}` contains nested unbounded quantifiers `{pattern}` | "
            "risks catastrophic backtracking on large candidate diffs | "
            "Fix: rewrite without nested `+`/`*` groups."
        )
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(
            f"[Evolith-GuardDSL-03] Invalid regex in `{field_name}`: {exc} | "
            "malformed regex cannot be evaluated deterministically | "
            "Fix: escape literal metacharacters properly."
        ) from exc


def _glob_to_regex(glob_pat: str) -> re.Pattern[str]:
    norm = glob_pat.strip().strip("/")
    parts: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        if norm[i : i + 3] == "**/":
            parts.append("(?:.+/)?")
            i += 3
        elif norm[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif norm[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(norm[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def glob_matches_path(rel_path: str, globs: Sequence[str]) -> bool:
    """Match a POSIX relative path against one or more `**`-aware globs consistently across Python versions."""
    clean = rel_path.strip().lstrip("./")
    if not clean or not globs:
        return False
    return any(_glob_to_regex(g).match(clean) is not None for g in globs if g.strip())


def strip_comments_preserving_lines(source: str, *, is_python: bool) -> list[str]:
    """Return comment-stripped lines preserving 1-indexed line alignment so comments never spoof guards."""
    raw_lines = source.splitlines()
    if not raw_lines:
        return []
    if is_python:
        try:
            comment_spans: dict[int, int] = {}
            for tok in tokenize.generate_tokens(StringIO(source).readline):
                if tok.type == tokenize.COMMENT:
                    row, col = tok.start
                    comment_spans[row] = min(comment_spans.get(row, col), col)
            out: list[str] = []
            for idx, line in enumerate(raw_lines, start=1):
                cut = comment_spans.get(idx)
                out.append(line[:cut].rstrip() if cut is not None else line)
            return out
        except (tokenize.TokenError, IndentationError):
            pass

    fallback: list[str] = []
    for line in raw_lines:
        if is_python:
            stripped = line.lstrip()
            if stripped.startswith("#"):
                fallback.append("")
            else:
                fallback.append(re.sub(r"\s+#.*$", "", line))
        else:
            stripped = line.lstrip()
            if stripped.startswith("//"):
                fallback.append("")
            else:
                fallback.append(re.sub(r"//.*$", "", line))
    return fallback


@dataclass(frozen=True)
class GuardMatch:
    rule_id: str
    category: GuardCategory
    file_path: str
    lineno: int | None
    message: str


class DeclarativeGuardSpec(BaseModel):
    """Pure-data static guard specification with mandatory 3-part diagnostics and self-test witnesses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.guard_spec.v1", "evolith.guard_spec.v2"] = (
        "evolith.guard_spec.v2"
    )
    rule_id: str
    category: GuardCategory
    gpu_arch: str | None = None
    file_globs: tuple[str, ...]
    scope: GuardScope = "added_lines"
    matcher_kind: GuardMatcherKind = "stripped_regex"
    forbidden_pattern: str
    unless_accompanied_by: str | None = None
    hotpath_fn_prefixes: tuple[str, ...] = _DEFAULT_HOTPATH_FN_PREFIXES
    violated_invariant: str
    why_it_fails: str
    canonical_fix: str
    positive_bad_file: str
    positive_bad_snippet: str
    negative_good_snippet: str
    source_failure_ids: tuple[str, ...] = ()
    supersedes_fact_subjects: tuple[str, ...] = ()
    saved_gpu_hours_estimate: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_spec(self) -> DeclarativeGuardSpec:
        if not _RULE_ID_RE.match(self.rule_id):
            raise ValueError(
                f"[Evolith-GuardDSL-04] Invalid `rule_id` `{self.rule_id}` | "
                "rule IDs must match `^[A-Z][A-Z0-9_-]{2,47}$` for deterministic audit logs | "
                "Fix: use an uppercase rule identifier such as `DG-SM120-001`."
            )
        if not self.file_globs or not any(g.strip() for g in self.file_globs):
            raise ValueError(
                "[Evolith-GuardDSL-05] `file_globs` must contain at least one non-empty glob | "
                "unscoped guards risk cross-language false positives | "
                "Fix: specify explicit target globs such as `worker/xengine_worker/**/*.py`."
            )
        for label, val in (
            ("violated_invariant", self.violated_invariant),
            ("why_it_fails", self.why_it_fails),
            ("canonical_fix", self.canonical_fix),
            ("positive_bad_file", self.positive_bad_file),
            ("positive_bad_snippet", self.positive_bad_snippet),
            ("negative_good_snippet", self.negative_good_snippet),
        ):
            if not val.strip():
                raise ValueError(
                    f"[Evolith-GuardDSL-06] `{label}` must be non-empty | "
                    "every promoted guard requires 3-part fix guidance and self-test witnesses | "
                    f"Fix: populate `{label}`."
                )
        if not glob_matches_path(self.positive_bad_file, self.file_globs):
            raise ValueError(
                f"[Evolith-GuardDSL-07] `positive_bad_file` `{self.positive_bad_file}` does not match "
                f"`file_globs` `{self.file_globs}` | self-test witness would be vacuously skipped | "
                "Fix: align `positive_bad_file` with `file_globs`."
            )
        if self.matcher_kind in ("stripped_regex", "stripped_block_regex"):
            _validate_safe_regex(self.forbidden_pattern, "forbidden_pattern")
        else:
            ident = self.forbidden_pattern.strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", ident):
                raise ValueError(
                    f"[Evolith-GuardDSL-08] AST matcher `forbidden_pattern` `{self.forbidden_pattern}` "
                    "must be a valid Python identifier or dotted call path | "
                    "AST matchers inspect symbol names rather than raw regexes | "
                    "Fix: pass a symbol such as `index_copy_` or `torch.where`."
                )
        if self.unless_accompanied_by is not None:
            _validate_safe_regex(self.unless_accompanied_by, "unless_accompanied_by")
        for ctx, txt in (
            ("DeclarativeGuardSpec.violated_invariant", self.violated_invariant),
            ("DeclarativeGuardSpec.why_it_fails", self.why_it_fails),
            ("DeclarativeGuardSpec.canonical_fix", self.canonical_fix),
            ("DeclarativeGuardSpec.positive_bad_file", self.positive_bad_file),
            ("DeclarativeGuardSpec.positive_bad_snippet", self.positive_bad_snippet),
            ("DeclarativeGuardSpec.negative_good_snippet", self.negative_good_snippet),
        ):
            leaks = scan_privacy_leaks(txt, ctx)
            if leaks:
                raise ValueError(leaks[0])
        return self

    def applies_to_arch(self, hardware_arch: str | None) -> bool:
        """Return True when this guard applies to `hardware_arch` (unscoped guards apply everywhere)."""
        if not self.gpu_arch or not hardware_arch:
            return True
        return _canonical_arch_family(self.gpu_arch) == _canonical_arch_family(hardware_arch)

    def format_message(self, lineno: int | None = None) -> str:
        loc = f"Line {lineno}: " if lineno is not None else ""
        return (
            f"[{self.rule_id}] {loc}{self.violated_invariant.strip()} | "
            f"{self.why_it_fails.strip()} | Fix: {self.canonical_fix.strip()}"
        )


def _parse_unified_diff_added_lines(
    patch_text: str,
) -> dict[str, list[tuple[int, str]]]:
    """Extract `{rel_path: [(new_lineno, raw_added_line), ...]}` from a unified diff."""
    added_by_file: dict[str, list[tuple[int, str]]] = {}
    current_file: str | None = None
    new_lineno = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for raw_line in patch_text.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            added_by_file.setdefault(current_file, [])
            new_lineno = 1
        elif raw_line.startswith("+++ "):
            current_file = None
            new_lineno = 0
        elif raw_line.startswith("--- "):
            continue
        elif raw_line.startswith("@@ "):
            m = hunk_re.match(raw_line)
            if m is not None:
                new_lineno = int(m.group(1))
        elif current_file is not None and new_lineno > 0:
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added_by_file[current_file].append((new_lineno, raw_line[1:]))
                new_lineno += 1
            elif raw_line.startswith("-") and not raw_line.startswith("---"):
                continue
            else:
                new_lineno += 1
    return added_by_file


def _dotted_expr_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return parts[0] if len(parts) == 1 else ""


def _ast_node_matches(node: ast.AST, matcher_kind: GuardMatcherKind, target: str) -> bool:
    clean = target.strip()
    if matcher_kind == "py_ast_call" and isinstance(node, ast.Call):
        dotted = _dotted_expr_name(node.func)
        if dotted == clean:
            return True
        if "." not in clean and isinstance(node.func, ast.Attribute) and node.func.attr == clean:
            return True
        if "." not in clean and isinstance(node.func, ast.Name) and node.func.id == clean:
            return True
    elif matcher_kind == "py_ast_attr" and isinstance(node, ast.Attribute):
        dotted = _dotted_expr_name(node)
        if dotted == clean or ("." not in clean and node.attr == clean):
            return True
    return False


def _is_hotpath_fn(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p) for p in prefixes)


def _evaluate_ast_scope(
    spec: DeclarativeGuardSpec,
    rel_path: str,
    source_text: str,
    added_linenos: set[int] | None,
) -> list[GuardMatch]:
    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError:
        return []

    stripped_lines = strip_comments_preserving_lines(source_text, is_python=True)
    unless_re = re.compile(spec.unless_accompanied_by) if spec.unless_accompanied_by else None
    forb_re = (
        re.compile(
            spec.forbidden_pattern,
            re.MULTILINE if spec.matcher_kind == "stripped_block_regex" else 0,
        )
        if spec.matcher_kind in ("stripped_regex", "stripped_block_regex")
        else None
    )
    matches: list[GuardMatch] = []

    if spec.scope == "hotpath_py_fn":
        target_roots: list[tuple[ast.AST, int, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_hotpath_fn(
                node.name, spec.hotpath_fn_prefixes
            ):
                end_ln = getattr(node, "end_lineno", node.lineno)
                target_roots.append((node, node.lineno, end_ln))
    else:
        target_roots = [(tree, 1, max(1, len(stripped_lines)))]

    for root_node, start_ln, end_ln in target_roots:
        region_text = "\n".join(stripped_lines[start_ln - 1 : end_ln])
        if unless_re is not None and unless_re.search(region_text):
            continue

        if forb_re is not None and spec.matcher_kind == "stripped_block_regex":
            for m in forb_re.finditer(region_text):
                start_off = region_text[: m.start()].count("\n")
                end_off = region_text[: m.end()].count("\n")
                span_lines = range(start_ln + start_off, start_ln + end_off + 1)
                if added_linenos is not None and not any(ln in added_linenos for ln in span_lines):
                    continue
                lineno = start_ln + start_off
                matches.append(
                    GuardMatch(
                        rule_id=spec.rule_id,
                        category=spec.category,
                        file_path=rel_path,
                        lineno=lineno,
                        message=spec.format_message(lineno),
                    )
                )
                break
        elif forb_re is not None:
            for offset, sline in enumerate(stripped_lines[start_ln - 1 : end_ln]):
                lineno = start_ln + offset
                if added_linenos is not None and lineno not in added_linenos:
                    continue
                if sline and forb_re.search(sline):
                    matches.append(
                        GuardMatch(
                            rule_id=spec.rule_id,
                            category=spec.category,
                            file_path=rel_path,
                            lineno=lineno,
                            message=spec.format_message(lineno),
                        )
                    )
                    break
        else:
            for sub in ast.walk(root_node):
                lineno = getattr(sub, "lineno", 0)
                if lineno <= 0:
                    continue
                if added_linenos is not None and lineno not in added_linenos:
                    continue
                if _ast_node_matches(sub, spec.matcher_kind, spec.forbidden_pattern):
                    matches.append(
                        GuardMatch(
                            rule_id=spec.rule_id,
                            category=spec.category,
                            file_path=rel_path,
                            lineno=lineno,
                            message=spec.format_message(lineno),
                        )
                    )
                    break
    return matches


def evaluate_guard_on_patch(
    spec: DeclarativeGuardSpec,
    patch_text: str,
    *,
    candidate_dir: Path | None = None,
) -> list[GuardMatch]:
    """Deterministically evaluate one `DeclarativeGuardSpec` against a unified diff (and optional tree)."""
    added_by_file = _parse_unified_diff_added_lines(patch_text)
    matches: list[GuardMatch] = []
    unless_re = re.compile(spec.unless_accompanied_by) if spec.unless_accompanied_by else None

    for rel_path, numbered_lines in sorted(added_by_file.items()):
        if not numbered_lines or not glob_matches_path(rel_path, spec.file_globs):
            continue
        is_py = rel_path.endswith(".py")
        added_linenos = {ln for ln, _ in numbered_lines}

        if spec.scope in ("hotpath_py_fn", "py_module_ast") and is_py:
            full_file = candidate_dir / rel_path if candidate_dir is not None else None
            if full_file is not None and full_file.is_file():
                source_text = full_file.read_text(encoding="utf-8", errors="replace")
                matches.extend(_evaluate_ast_scope(spec, rel_path, source_text, added_linenos))
                continue
            snippet_source = "\n".join(line for _, line in numbered_lines)
            snippet_hits = _evaluate_ast_scope(spec, rel_path, snippet_source, None)
            if snippet_hits:
                first_ln = numbered_lines[0][0]
                matches.append(
                    GuardMatch(
                        rule_id=spec.rule_id,
                        category=spec.category,
                        file_path=rel_path,
                        lineno=first_ln,
                        message=spec.format_message(first_ln),
                    )
                )
            continue

        raw_added = "\n".join(line for _, line in numbered_lines)
        stripped_lines = strip_comments_preserving_lines(raw_added, is_python=is_py)
        stripped_block = "\n".join(stripped_lines)
        if not stripped_block.strip():
            continue
        if unless_re is not None and unless_re.search(stripped_block):
            continue

        if spec.matcher_kind == "stripped_block_regex":
            forb_re = re.compile(spec.forbidden_pattern, re.MULTILINE)
            m = forb_re.search(stripped_block)
            if m is not None:
                line_idx = stripped_block[: m.start()].count("\n")
                orig_ln = numbered_lines[min(line_idx, len(numbered_lines) - 1)][0]
                matches.append(
                    GuardMatch(
                        rule_id=spec.rule_id,
                        category=spec.category,
                        file_path=rel_path,
                        lineno=orig_ln,
                        message=spec.format_message(orig_ln),
                    )
                )
        elif spec.matcher_kind == "stripped_regex":
            forb_re = re.compile(spec.forbidden_pattern)
            for (orig_ln, _), sline in zip(numbered_lines, stripped_lines, strict=False):
                if sline and forb_re.search(sline):
                    matches.append(
                        GuardMatch(
                            rule_id=spec.rule_id,
                            category=spec.category,
                            file_path=rel_path,
                            lineno=orig_ln,
                            message=spec.format_message(orig_ln),
                        )
                    )
                    break
        elif is_py:
            dedented = "\n".join(line.lstrip() if idx == 0 else line for idx, line in enumerate(stripped_lines))
            ast_hits = _evaluate_ast_scope(spec, rel_path, dedented, None)
            if not ast_hits:
                wrapped = "def _evolith_snippet_scope():\n" + "\n".join(
                    f"    {line}" for line in stripped_lines
                )
                ast_hits = _evaluate_ast_scope(spec, rel_path, wrapped, None)
            if ast_hits:
                first_ln = numbered_lines[0][0]
                matches.append(
                    GuardMatch(
                        rule_id=spec.rule_id,
                        category=spec.category,
                        file_path=rel_path,
                        lineno=first_ln,
                        message=spec.format_message(first_ln),
                    )
                )

    return matches


def evaluate_guard_on_source_tree(
    spec: DeclarativeGuardSpec,
    root_dir: Path,
) -> list[GuardMatch]:
    """Evaluate a guard over clean baseline files in `root_dir` to guarantee zero baseline false positives."""
    if not root_dir.is_dir():
        return []
    matches: list[GuardMatch] = []
    unless_re = re.compile(spec.unless_accompanied_by) if spec.unless_accompanied_by else None
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        parts = path.relative_to(root_dir).parts
        if any(p in {".git", "target", "__pycache__", ".venv", ".pytest_cache"} for p in parts):
            continue
        rel = path.relative_to(root_dir).as_posix()
        if not glob_matches_path(rel, spec.file_globs):
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        is_py = rel.endswith(".py")
        if spec.scope in ("hotpath_py_fn", "py_module_ast") and is_py:
            matches.extend(_evaluate_ast_scope(spec, rel, source, None))
        elif spec.scope == "added_lines" and spec.matcher_kind in (
            "stripped_regex",
            "stripped_block_regex",
        ):
            # Only check file-level baseline cleanliness when no local accompaniment clause is required,
            # or evaluate per-file comment-stripped text.
            stripped_lines = strip_comments_preserving_lines(source, is_python=is_py)
            block = "\n".join(stripped_lines)
            if unless_re is not None and unless_re.search(block):
                continue
            if spec.matcher_kind == "stripped_block_regex":
                m = re.compile(spec.forbidden_pattern, re.MULTILINE).search(block)
                if m is not None:
                    ln = block[: m.start()].count("\n") + 1
                    matches.append(
                        GuardMatch(
                            rule_id=spec.rule_id,
                            category=spec.category,
                            file_path=rel,
                            lineno=ln,
                            message=spec.format_message(ln),
                        )
                    )
            else:
                forb_re = re.compile(spec.forbidden_pattern)
                for ln, sline in enumerate(stripped_lines, start=1):
                    if sline and forb_re.search(sline):
                        matches.append(
                            GuardMatch(
                                rule_id=spec.rule_id,
                                category=spec.category,
                                file_path=rel,
                                lineno=ln,
                                message=spec.format_message(ln),
                            )
                        )
                        break
    return matches


def _synthesize_snippet_diff(rel_path: str, snippet: str) -> str:
    lines = snippet.splitlines() or [snippet]
    body = "\n".join(f"+{line}" for line in lines)
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        f"@@ -1,1 +1,{len(lines) + 1} @@\n"
        f"{body}\n"
    )


def verify_guard_self_test(spec: DeclarativeGuardSpec) -> tuple[bool, str]:
    """Verify that `spec` blocks `positive_bad_snippet` and allows `negative_good_snippet`."""
    bad_diff = _synthesize_snippet_diff(spec.positive_bad_file, spec.positive_bad_snippet)
    bad_hits = evaluate_guard_on_patch(spec, bad_diff)
    if not bad_hits:
        return (
            False,
            f"[Evolith-GuardDSL-09] Self-test failed for `{spec.rule_id}`: "
            "failed to block `positive_bad_snippet`",
        )

    good_diff = _synthesize_snippet_diff(spec.positive_bad_file, spec.negative_good_snippet)
    good_hits = evaluate_guard_on_patch(spec, good_diff)
    if good_hits:
        return (
            False,
            f"[Evolith-GuardDSL-10] Self-test failed for `{spec.rule_id}`: "
            f"false-positived on `negative_good_snippet` ({good_hits[0].message})",
        )
    return True, "ok"


class MutantVerificationResult(BaseModel):
    """Result of Bug Mutant verification for a `DeclarativeGuardSpec` (Issue #150 Phase A)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    passed: bool
    mutants_killed: int = 0
    mutants_survived: tuple[str, ...] = ()
    false_positives: tuple[str, ...] = ()
    detail: str = "ok"


def _wrap_in_context(rel_path: str, snippet: str, *, hotpath_prefix: str = "_step") -> str:
    lines = snippet.splitlines() or [snippet]
    if rel_path.endswith(".py"):
        first_stripped = next((ln.lstrip() for ln in lines if ln.strip()), "")
        if first_stripped.startswith(("def ", "async def ", "class ")):
            return "\n".join(["_MUTANT_SENTINEL = 0", *lines, "_MUTANT_TAIL = 1"])
        indented = "\n".join(f"    {ln}" if ln.strip() else "" for ln in lines)
        return f"def {hotpath_prefix}_mutant(self, x):\n    _ok = 1\n{indented}\n    return _ok"
    return "\n".join(["int _mutant_head = 0;", *lines, "int _mutant_tail = 1;"])


def _comment_out_snippet(rel_path: str, snippet: str) -> str:
    lines = snippet.splitlines() or [snippet]
    if rel_path.endswith(".py"):
        commented = "\n".join(f"    # {ln}" for ln in lines)
        return f"def _step_comment_control(self):\n{commented}\n    return 0"
    commented = "\n".join(f"// {ln}" for ln in lines)
    return f"{commented}\nint _control_ok = 1;"


def verify_guard_mutant_suite(spec: DeclarativeGuardSpec) -> MutantVerificationResult:
    """Verify `spec` kills contextual bug mutants while rejecting comment-spoof & benign controls."""
    ok_self, self_msg = verify_guard_self_test(spec)
    if not ok_self:
        return MutantVerificationResult(
            rule_id=spec.rule_id,
            passed=False,
            mutants_killed=0,
            mutants_survived=("self_test_positive",),
            detail=self_msg,
        )

    prefix = spec.hotpath_fn_prefixes[0] if spec.hotpath_fn_prefixes else "_step"
    survived: list[str] = []
    false_positives: list[str] = []
    killed = 0

    # 1. Contextual injected bug mutant (snippet embedded inside realistic surrounding code).
    ctx_bad = _wrap_in_context(spec.positive_bad_file, spec.positive_bad_snippet, hotpath_prefix=prefix)
    if evaluate_guard_on_patch(spec, _synthesize_snippet_diff(spec.positive_bad_file, ctx_bad)):
        killed += 1
    else:
        survived.append("contextual_injected_mutant")

    # 2. Comment-spoof control (the forbidden snippet commented out must NEVER trigger the guard).
    comment_ctrl = _comment_out_snippet(spec.positive_bad_file, spec.positive_bad_snippet)
    if evaluate_guard_on_patch(spec, _synthesize_snippet_diff(spec.positive_bad_file, comment_ctrl)):
        false_positives.append("comment_spoof_control")

    # 3. Contextual benign control (negative_good_snippet embedded inside surrounding code).
    ctx_good = _wrap_in_context(spec.positive_bad_file, spec.negative_good_snippet, hotpath_prefix=prefix)
    if evaluate_guard_on_patch(spec, _synthesize_snippet_diff(spec.positive_bad_file, ctx_good)):
        false_positives.append("contextual_benign_control")

    if survived or false_positives:
        parts: list[str] = []
        if survived:
            parts.append(f"survived mutants={survived}")
        if false_positives:
            parts.append(f"control false positives={false_positives}")
        return MutantVerificationResult(
            rule_id=spec.rule_id,
            passed=False,
            mutants_killed=killed,
            mutants_survived=tuple(survived),
            false_positives=tuple(false_positives),
            detail=(
                f"[Evolith-GuardDSL-12] Mutant verification failed for `{spec.rule_id}`: "
                + "; ".join(parts)
            ),
        )

    return MutantVerificationResult(
        rule_id=spec.rule_id,
        passed=True,
        mutants_killed=killed,
        detail=f"killed {killed} contextual mutant(s) with 0 control false positives",
    )


def verify_guard_pack_mutants(project_root: Path) -> list[MutantVerificationResult]:
    """Run Bug Mutant verification across every guard in `knowledge_packs/*/guards.json`."""
    packs_dir = project_root / "knowledge_packs"
    if not packs_dir.is_dir():
        return []
    results: list[MutantVerificationResult] = []
    for guards_file in sorted(packs_dir.glob("*/guards.json")):
        registry = load_distilled_guards(guards_file)
        for guard in registry.guards:
            results.append(verify_guard_mutant_suite(guard))
    return results


class DistilledGuardRegistry(BaseModel):
    """Append-only, SHA-256 verifiable registry of promoted `DeclarativeGuardSpec` rules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.guard_registry.v1"] = "evolith.guard_registry.v1"
    guards: tuple[DeclarativeGuardSpec, ...] = ()

    @model_validator(mode="after")
    def _validate_registry(self) -> DistilledGuardRegistry:
        seen: set[str] = set()
        for g in self.guards:
            if g.rule_id in seen:
                raise ValueError(
                    f"[Evolith-GuardDSL-11] Duplicate `rule_id` `{g.rule_id}` in DistilledGuardRegistry"
                )
            seen.add(g.rule_id)
            ok, reason = verify_guard_self_test(g)
            if not ok:
                raise ValueError(reason)
        return self


def canonical_guard_registry_sha256(registry: DistilledGuardRegistry) -> str:
    raw = json.dumps(
        registry.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_distilled_guards(registry: DistilledGuardRegistry, path: Path) -> str:
    """Atomically write a validated `DistilledGuardRegistry` and return its canonical SHA-256."""
    sha = canonical_guard_registry_sha256(registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(registry.model_dump_json(indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return sha


def load_distilled_guards(path: Path) -> DistilledGuardRegistry:
    """Load and self-test a `DistilledGuardRegistry` from disk (returns empty if absent)."""
    if not path.is_file():
        return DistilledGuardRegistry()
    return DistilledGuardRegistry.model_validate_json(path.read_text(encoding="utf-8"))

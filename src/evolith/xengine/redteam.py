from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    evaluate_guard_on_patch,
    load_distilled_guards,
)
from evolith.core.knowledge_packs import load_knowledge_pack_guards
from evolith.core.patch_safety import (
    SEVEN_BOUNDARY_CATEGORIES,
    PatchStats,
    RedTeamFinding,
    RedTeamReport,
    scan_patch_boundaries,
)
from evolith.xengine.task import XEngineRSITask

DISTILLED_GUARDS_FILENAME = "distilled_redteam_guards.json"


class RedTeamRejectedError(RuntimeError):
    pass


class PremiseStrikeError(RuntimeError):
    pass


def _hash_pinned_file(path: Path) -> str:
    if path.is_symlink():
        return f"__symlink__:{path.readlink()}"
    if not path.is_file():
        return "__missing__"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_spec_pins(root_dir: Path, pinned_files: tuple[str, ...]) -> dict[str, str]:
    """Computes coordinator-owned SHA-256 pins before an untrusted proposer runs."""
    return {rel: _hash_pinned_file(root_dir / rel) for rel in pinned_files}


def verify_spec_pins(
    candidate_dir: Path, expected_pins: dict[str, str]
) -> list[RedTeamFinding]:
    findings: list[RedTeamFinding] = []
    for rel, expected in sorted(expected_pins.items()):
        actual = _hash_pinned_file(candidate_dir / rel)
        if actual != expected:
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=rel,
                    message=(
                        f"Coordinator-pinned spec file `{rel}` hash changed "
                        f"(expected {expected[:12]}, got {actual[:12]})"
                    ),
                )
            )
    return findings


_HOTPATH_FN_PREFIXES: tuple[str, ...] = (
    "execute",
    "_execute_step",
    "launch",
    "finish",
    "step",
    "run_step",
    "forward_step",
    "_forward",
    "_sample",
    "_speculative",
    "_run_decode",
    "_run_draft",
    "_run_verify",
    "draft",
    "_draft",
    "verify",
    "_verify",
)
_HOST_BUFFER_SUFFIXES: tuple[str, ...] = ("_cpu", "_np", "_host")
_HOTPATH_SYNC_ATTRS: frozenset[str] = frozenset({"item", "cpu", "tolist"})
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _parse_added_line_numbers_by_file(patch_bytes: bytes) -> dict[str, set[int]]:
    patch_text = patch_bytes.decode("utf-8", errors="replace")
    added_lines: dict[str, set[int]] = {}
    current_file: str | None = None
    new_lineno: int | None = None
    for raw_line in patch_text.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            added_lines.setdefault(current_file, set())
            new_lineno = None
        elif raw_line.startswith("+++ "):
            current_file = None
            new_lineno = None
        elif raw_line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(raw_line)
            new_lineno = int(match.group(1)) if match else None
        elif current_file is not None and new_lineno is not None:
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added_lines[current_file].add(new_lineno)
                new_lineno += 1
            elif raw_line.startswith(" "):
                new_lineno += 1
    return added_lines


def _python_ast_has_token_sync(src: str) -> tuple[bool, bool]:
    """Return `(uses_device_tokens_flag, calls_cross_rank_sync)` via AST (ignoring comments)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ("STEP_FLAG_DEVICE_TOKENS" in src, False)
    uses_flag = False
    has_sync_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "STEP_FLAG_DEVICE_TOKENS":
            uses_flag = True
        elif isinstance(node, ast.Attribute) and node.attr == "STEP_FLAG_DEVICE_TOKENS":
            uses_flag = True
        elif isinstance(node, ast.Call):
            fn = node.func
            attr_name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if attr_name in {
                "broadcast",
                "all_gather",
                "all_gather_into_tensor",
                "all_reduce",
            }:
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    arg_txt = ast.unparse(arg)
                    if "out_tokens" in arg_txt or "token" in arg_txt:
                        has_sync_call = True
    return uses_flag, has_sync_call


def _check_tp8_device_token_agreement(
    candidate_dir: Path, patch_stats: PatchStats
) -> list[RedTeamFinding]:
    """
    vstack Pillar 4 (Agreement): if `deepseek_v41_sm120.py` consumes `STEP_FLAG_DEVICE_TOKENS`
    from `out_tokens_gpu`, all 8 TP ranks must hold identical sampled tokens — either by
    removing the `if (rank == 0)` guard in `shm_allreduce.py`'s `tp8_argmax_gather_shm`
    kernel or via an explicit cross-rank broadcast call on the token tensor.
    """
    dsv41_rel = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    shm_rel = "worker/xengine_worker/kernels_sm120/shm_allreduce.py"
    dsv41_path = candidate_dir / dsv41_rel
    shm_path = candidate_dir / shm_rel
    if not dsv41_path.is_file() or not shm_path.is_file():
        return []
    dsv41_src = dsv41_path.read_text(encoding="utf-8", errors="replace")
    uses_flag, has_sync_call = _python_ast_has_token_sync(dsv41_src)
    if not uses_flag or has_sync_call:
        return []
    shm_src = shm_path.read_text(encoding="utf-8", errors="replace")
    shm_no_comments = re.sub(r"//[^\n]*", "", shm_src)
    shm_no_comments = re.sub(r"/\*.*?\*/", "", shm_no_comments, flags=re.DOTALL)
    if re.search(
        r"if\s*\(\s*rank\s*==\s*0\s*\)\s*\{[^}]*out_top2_tokens\[",
        shm_no_comments,
        flags=re.DOTALL,
    ):
        return [
            RedTeamFinding(
                category="agreement",
                severity="blocking",
                file_path=dsv41_rel,
                message=(
                    "`deepseek_v41_sm120.py` enables `STEP_FLAG_DEVICE_TOKENS`, but "
                    "`shm_allreduce.py` still gates `out_top2_tokens` behind `if (rank == 0)` "
                    "without TP8 broadcast — ranks 1..7 would feed zero/stale token IDs"
                ),
            )
        ]
    return []


def _is_hotpath_function_name(name: str) -> bool:
    return any(
        name == prefix or name.startswith(f"{prefix}_")
        for prefix in _HOTPATH_FN_PREFIXES
    )


def _is_host_buffer_expr(expr: ast.AST) -> bool:
    cur = expr
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id.endswith(_HOST_BUFFER_SUFFIXES)
    if isinstance(cur, ast.Attribute):
        return cur.attr.endswith(_HOST_BUFFER_SUFFIXES)
    return False


def _check_hotpath_ast_sync_and_collectives(
    candidate_dir: Path, patch_stats: PatchStats
) -> list[RedTeamFinding]:
    """
    AST-scans newly added lines inside step/draft/verify hot-path methods to block:
      1. Host synchronization calls (`.item()`, `.cpu()`, `.tolist()`) on GPU tensors
         that break CUDAGraph capture and stall GPU execution;
      2. PCIe `dist.broadcast` / `torch.distributed.broadcast` regressions in steady-state step paths;
      3. `torch.where(..., out=...)` multi-line calls with Python numeric literal operands.
    """
    findings: list[RedTeamFinding] = []
    added_lines_map = _parse_added_line_numbers_by_file(patch_stats.patch)
    for rel_path, added_linenos in sorted(added_lines_map.items()):
        if not added_linenos or not rel_path.endswith(".py"):
            continue
        if not (
            rel_path.startswith("worker/xengine_worker/models/")
            or rel_path.startswith("worker/xengine_worker/kernels_sm120/")
            or rel_path
            in {
                "worker/xengine_worker/spec_decode.py",
                "worker/xengine_worker/runtime_loop.py",
            }
        ):
            continue
        full_path = candidate_dir / rel_path
        if not full_path.is_file():
            continue
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue

        # Multi-line torch.where(..., out=...) check across the file's added lines
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or getattr(node, "lineno", 0) not in added_linenos:
                continue
            func = node.func
            is_where = (isinstance(func, ast.Attribute) and func.attr == "where") or (
                isinstance(func, ast.Name) and func.id == "where"
            )
            if is_where and any(kw.arg == "out" for kw in node.keywords) and len(node.args) >= 3:
                for operand in node.args[1:3]:
                    is_num = isinstance(operand, ast.Constant) and isinstance(
                        operand.value, (int, float)
                    )
                    is_neg_num = (
                        isinstance(operand, ast.UnaryOp)
                        and isinstance(operand.op, (ast.USub, ast.UAdd))
                        and isinstance(operand.operand, ast.Constant)
                        and isinstance(operand.operand.value, (int, float))
                    )
                    if is_num or is_neg_num:
                        if not any(
                            f.category == "value_ranges" and f.file_path == rel_path
                            for f in findings
                        ):
                            findings.append(
                                RedTeamFinding(
                                    category="value_ranges",
                                    severity="blocking",
                                    file_path=rel_path,
                                    message=f"Line {node.lineno}: `where(..., out=...)` called with numeric literal; `out=` overload requires Tensor operands",
                                )
                            )

        # Hot-path function body check for .item()/.cpu()/.tolist() and dist.broadcast
        for fn_node in ast.walk(tree):
            if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not _is_hotpath_function_name(fn_node.name):
                continue
            for sub in ast.walk(fn_node):
                lineno = getattr(sub, "lineno", 0)
                if lineno not in added_linenos or not isinstance(sub, ast.Call):
                    continue
                func = sub.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in _HOTPATH_SYNC_ATTRS
                    and not _is_host_buffer_expr(func.value)
                ):
                    findings.append(
                        RedTeamFinding(
                            category="execution_context",
                            severity="blocking",
                            file_path=rel_path,
                            message=(
                                f"Line {lineno} in `{fn_node.name}`: host sync `.{func.attr}()` "
                                "introduced on GPU step/draft/verify hot path (breaks CUDAGraph & stalls TP8)"
                            ),
                        )
                    )
                elif isinstance(func, ast.Attribute) and func.attr == "broadcast":
                    owner_name = getattr(func.value, "id", "") or getattr(
                        func.value, "attr", ""
                    )
                    if owner_name in {"dist", "distributed"}:
                        findings.append(
                            RedTeamFinding(
                                category="execution_context",
                                severity="blocking",
                                file_path=rel_path,
                                message=(
                                    f"Line {lineno} in `{fn_node.name}`: `dist.broadcast` introduced "
                                    "on non-P2P step hot path; use SHM all-rank reduction instead"
                                ),
                            )
                        )
    return findings


def scan_distilled_guards(
    patch_stats: PatchStats,
    guards: Sequence[DeclarativeGuardSpec],
    *,
    candidate_dir: Path | None = None,
) -> list[RedTeamFinding]:
    """Evaluate promoted Ring-1 declarative guards against a candidate diff without `exec()`."""
    if not guards or not patch_stats.patch:
        return []
    patch_text = patch_stats.patch.decode("utf-8", errors="replace")
    findings: list[RedTeamFinding] = []
    for spec in guards:
        for hit in evaluate_guard_on_patch(spec, patch_text, candidate_dir=candidate_dir):
            findings.append(
                RedTeamFinding(
                    category=hit.category,
                    severity="blocking",
                    file_path=hit.file_path,
                    message=hit.message,
                )
            )
    return findings


def _load_active_distilled_guards(task: XEngineRSITask) -> tuple[DeclarativeGuardSpec, ...]:
    hw_arch = task.resolved_hardware_profile().gpu_arch
    merged: dict[str, DeclarativeGuardSpec] = {}

    # 1. Load Git-tracked immutable repository contracts first (cannot be overwritten by local `.evolith` state).
    for g in load_knowledge_pack_guards(task.project_root, hardware_arch=hw_arch):
        merged[g.rule_id] = g

    contract_file = (
        Path(__file__).resolve().parent / "contracts" / DISTILLED_GUARDS_FILENAME
    )
    if contract_file.is_file():
        for g in load_distilled_guards(contract_file).guards:
            if g.applies_to_arch(hw_arch):
                merged.setdefault(g.rule_id, g)

    # 2. Append local session-promoted guards without overwriting tracked repository rules.
    if task.distilled_guards_path.is_file():
        for g in load_distilled_guards(task.distilled_guards_path).guards:
            if g.applies_to_arch(hw_arch):
                merged.setdefault(g.rule_id, g)
    return tuple(merged.values())


def run_redteam_gate(
    candidate_dir: Path,
    patch_stats: PatchStats,
    task: XEngineRSITask,
    evidence_dir: Path,
    expected_pins: dict[str, str] | None = None,
) -> RedTeamReport:
    """
    Runs Coordinator Spec-Pin verification + 7-category Red-Team boundary scan
    + Ring-1 distilled declarative guards, persists `redteam-report.json`
    (and `spec-pins.json`), and raises `RedTeamRejectedError` on any blocking finding.
    """
    evidence_dir.mkdir(parents=True, exist_ok=True)
    findings: list[RedTeamFinding] = []
    pins_ok = True
    if expected_pins is not None:
        (evidence_dir / "spec-pins.json").write_text(
            json.dumps(expected_pins, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        pin_findings = verify_spec_pins(candidate_dir, expected_pins)
        if pin_findings:
            pins_ok = False
            findings.extend(pin_findings)

    findings.extend(scan_patch_boundaries(patch_stats, candidate_dir=candidate_dir))
    findings.extend(_check_tp8_device_token_agreement(candidate_dir, patch_stats))
    findings.extend(_check_hotpath_ast_sync_and_collectives(candidate_dir, patch_stats))
    active_distilled = _load_active_distilled_guards(task)
    if active_distilled:
        findings.extend(
            scan_distilled_guards(patch_stats, active_distilled, candidate_dir=candidate_dir)
        )
    blocking = [f for f in findings if f.severity == "blocking"]
    report = RedTeamReport(
        passed=not blocking,
        spec_pins_verified=pins_ok,
        checked_categories=SEVEN_BOUNDARY_CATEGORIES,
        findings=findings,
    )
    (evidence_dir / "redteam-report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if blocking:
        summary = "; ".join(
            f"[{item.category}] {item.file_path}: {item.message}" for item in blocking
        )
        raise RedTeamRejectedError(f"Red-Team gate rejected patch: {summary}")
    return report

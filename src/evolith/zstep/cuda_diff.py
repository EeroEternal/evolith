"""Compiled CUDA host-launcher launch-config differential (no nvcc required).

Phase 1b (issue #29): the 3-way soundness clause models only the default
(``pxb_bfp != 1``) cap and the Python/C++ guards are 3000-trial compiled
differentials, but the CUDA launcher guards were previously only static
AST/regex extracted. This module compiles the *real* host-side launch-decision
statements of each CUDA launcher with a host ``clang++``/``g++``
(``<<<grid, block, ...>>>`` is never executed) and differentially checks the
reflected ``(small_pxb, launch_blocks, flag_base)`` against an independent
Python descriptor, sampling ``pxb_bfp in {0, 1}`` and
``ar_cta_done_ptr in {0, 1}`` across atypical boundary shapes.

Design guarantees:
- Per-launcher differential: each CUDA launcher is checked against *its own*
  extracted descriptor, so the upstream asymmetry (AR uses ``small_lim`` while
  fused uses a literal cap) is fully compatible.
- Fail-closed parsing & execution: unknown identifiers in decision statements
  are NEVER silently zero-initialized (rejected as ``INCONCLUSIVE_PARSE_ERROR``);
  compiled stdout must emit exact 3-column output for every input row;
  anti-vacuity self-checks (2/2 perturbations) are mandatory and fail closed.
- Shrink-on-failure: zero overhead on passing runs; on the first mismatch, the
  failing input is monotonically shrunk against the compiled binary to emit a
  minimal counterexample for the next Fixer round.
"""

from __future__ import annotations

import hashlib
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel


class CudaLaunchSpec(BaseModel):
    """Independent Python model of one CUDA launcher's host-side launch decision."""

    fn_name: str
    anchor: str
    has_pxb_bfp: bool = False
    has_ar_cta_done_guard: bool = False
    blocks_lo: int = -1
    blocks_hi: int = -1
    cap_literal: int | None = None
    uses_small_lim: bool = False
    small_lim_bfp0: int = 0
    small_lim_bfp1: int = 0
    small_blocks: int = -1
    flag_base_mode: Literal["zero", "blocks", "const"] = "zero"
    flag_base_const: int = 0


_CU_FN_NAMES = (
    "launch_shm_v5_allreduce_add_rmsnorm_cuda",
    "launch_shm_v5_allreduce_cuda",
)

# Exact lockstep-critical host decision variables extracted verbatim and compiled.
_DECISION_VARS = (
    "small_lim",
    "small_pxb",
    "launch_blocks",
    "flag_base",
)

# Strict whitelist of identifiers allowed inside the compiled host decision
# statements. Any other identifier fails closed as INCONCLUSIVE_PARSE_ERROR
# rather than being silently stubbed to 0.
_ALLOWED_HARNESS_IDENTIFIERS: frozenset[str] = frozenset(
    {
        # Output / intermediate decision variables
        "small_lim",
        "small_pxb",
        "launch_blocks",
        "flag_base",
        # Modeled host inputs
        "num_vecs",
        "blocks",
        "my_hbm_ptr",
        "ar_cta_done_ptr",
        "pxb_bfp",
        # C++ keywords / scalar types / literals
        "const",
        "bool",
        "int",
        "int64_t",
        "uint64_t",
        "int32_t",
        "uint32_t",
        "long",
        "unsigned",
        "signed",
        "true",
        "false",
        "nullptr",
        "auto",
        "static_cast",
        "std",
    }
)

# Boundary/atypical sampling values (avoid narrow representative-only subsets).
_BOUNDARY_BLOCKS = (1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 40, 48, 55, 56, 57, 63, 64, 65, 128)
_BOUNDARY_VEC_COUNTS = (
    1,
    2,
    3,
    7,
    2560,
    4095,
    4096,
    8192,
    10239,
    10240,
    10241,
    16384,
    20479,
    20480,
    20481,
    40959,
    40960,
    40961,
    65536,
)

# Process-local cache keyed by (harness_sha256, stdin_sha256) so different
# inputs (including shrink probes or different trial counts) NEVER collide.
_CUDA_HARNESS_CACHE: dict[tuple[str, str], list[tuple[int, int, int]]] = {}


def find_host_compiler() -> str | None:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path is not None:
            return path
    return None


def shrink_failing_input(
    sample: tuple[int, ...],
    is_bad: Callable[[tuple[int, ...]], bool],
    *,
    min_vals: tuple[int, ...] | None = None,
    max_rounds: int = 8,
) -> tuple[int, ...]:
    """Monotonic coordinate-descent shrink of a failing integer tuple.

    Only ever moves coordinates strictly downward (``min_v <= cand < original``)
    while preserving ``is_bad(trial) == True``. Zero cost on passing runs since
    it is invoked only after a mismatch is already observed.
    """
    current = list(sample)
    if not is_bad(tuple(current)):
        return tuple(current)
    floors = list(min_vals) if min_vals is not None else [0] * len(current)

    for _ in range(max_rounds):
        changed = False
        for i in range(len(current)):
            original = current[i]
            floor = floors[i]
            if original <= floor:
                continue
            raw_cands = (
                floor,
                0,
                1,
                2,
                3,
                7,
                8,
                16,
                32,
                original // 2,
                original - 1,
            )
            seen: set[int] = set()
            for cand in raw_cands:
                if cand < floor or cand >= original or cand in seen:
                    continue
                seen.add(cand)
                trial = list(current)
                trial[i] = cand
                if is_bad(tuple(trial)):
                    current = trial
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return tuple(current)


def _strip_cpp_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving line count."""
    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        return "\n" * text.count("\n")

    return re.sub(r"//[^\n]*|/\*.*?\*/", _repl, src, flags=re.S)


def _extract_cuda_launch_decision(
    cu_src: str, fn_name: str, *, rel_cu: str, line_offset: int
) -> tuple[list[str], int, str | None]:
    """Extract the host-side launch-decision statements of one CUDA launcher.

    Returns ``(statements, anchor_line, error)``:
    - ``anchor_line == -1`` and ``error is None`` indicates the launcher uses a
      non-``small_pxb`` dispatch mechanism (``NOT_APPLICABLE``).
    - ``error is not None`` indicates a fail-closed parse error.
    """
    clean_src = _strip_cpp_comments(cu_src)
    candidates = list(re.finditer(rf"\b{re.escape(fn_name)}\s*\(", clean_src))
    if not candidates:
        return [], 0, f"{rel_cu}:1 missing CUDA launcher {fn_name}"

    matched_cand: re.Match[str] | None = None
    body = ""
    found_any_def = False
    for cand in candidates:
        # Find the closing ')' of the parameter list first so we distinguish
        # definitions `{...}` from prototypes `;` and call sites.
        paren_open = clean_src.find("(", cand.start())
        if paren_open < 0:
            continue
        pdepth = 0
        paren_close = -1
        for idx in range(paren_open, len(clean_src)):
            ch = clean_src[idx]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    paren_close = idx
                    break
        if paren_close < 0:
            continue
        after_sig = clean_src[paren_close + 1 :].lstrip()
        if not after_sig.startswith("{"):
            continue
        found_any_def = True
        sb = clean_src.find("{", paren_close)
        depth = 0
        end_brace = -1
        for idx in range(sb, len(clean_src)):
            ch = clean_src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_brace = idx
                    break
        if end_brace < 0:
            continue
        b = clean_src[sb + 1 : end_brace]
        if "small_pxb" in b or "launch_blocks" in b:
            matched_cand = cand
            body = b
            break

    if matched_cand is None:
        if found_any_def:
            # Launcher definition exists but does not use small_pxb / launch_blocks.
            return [], -1, None
        return [], 0, f"{rel_cu}:1 missing definition body for CUDA launcher {fn_name}"

    anchor_line = clean_src[: matched_cand.start()].count("\n") + 1 + line_offset

    # Restrict extraction to the host setup before the first kernel launch or
    # conditional cluster branch so we capture the top-level launch decision.
    stmts: list[str] = []
    for var in _DECISION_VARS:
        pat = re.compile(
            rf"(?:^|[;\{{}}])\s*((?:const\s+)?(?:(?:unsigned|signed|long)\s+)*[A-Za-z_][A-Za-z0-9_:]*\s+{re.escape(var)}\s*=\s*[^;]+;)",
            re.S,
        )
        matches = list(pat.finditer(body))
        if not matches:
            continue
        stmt = matches[0].group(1).strip()
        stmts.append(stmt)

    if not any(re.search(r"\bsmall_pxb\b", s) for s in stmts) or not any(
        re.search(r"\blaunch_blocks\b", s) for s in stmts
    ):
        return (
            [],
            anchor_line,
            f"{rel_cu}:{anchor_line} {fn_name} missing parseable small_pxb/launch_blocks statements",
        )
    return stmts, anchor_line, None


def _eval_cuda_launch_descriptor(
    spec: CudaLaunchSpec,
    *,
    num_vecs: int,
    blocks: int,
    my_hbm_active: bool,
    pxb_bfp: int,
    ar_cta_done_active: bool,
) -> tuple[int, int, int]:
    """Independent Python model of ``(small_pxb, launch_blocks, flag_base)``."""
    cap = spec.small_lim_bfp1 if (spec.has_pxb_bfp and pxb_bfp == 1) else spec.small_lim_bfp0
    cta_ok = (not ar_cta_done_active) if spec.has_ar_cta_done_guard else True
    if spec.uses_small_lim:
        small_pxb = bool(
            cta_ok
            and my_hbm_active
            and spec.blocks_lo <= blocks <= spec.blocks_hi
            and num_vecs <= cap
        )
    elif spec.cap_literal is not None:
        small_pxb = bool(
            cta_ok
            and my_hbm_active
            and spec.blocks_lo <= blocks <= spec.blocks_hi
            and num_vecs <= spec.cap_literal
        )
    else:
        small_pxb = False
    launch_blocks = spec.small_blocks if small_pxb else blocks
    if not small_pxb or spec.flag_base_mode == "zero":
        flag_base = 0
    elif spec.flag_base_mode == "blocks":
        flag_base = blocks
    else:
        flag_base = spec.flag_base_const
    return int(small_pxb), int(launch_blocks), int(flag_base)


def _sample_descriptor_from_statements(
    fn_name: str, anchor: str, stmts: list[str]
) -> tuple[CudaLaunchSpec | None, str | None]:
    """Build the independent Python descriptor by strictly parsing extracted statements."""
    stmt_by_var: dict[str, str] = {}
    for s in stmts:
        for var in _DECISION_VARS:
            if re.search(rf"\b{var}\s*=", s):
                stmt_by_var[var] = s
                break

    small_pxb_stmt = stmt_by_var.get("small_pxb", "")
    launch_blocks_stmt = stmt_by_var.get("launch_blocks", "")
    small_lim_stmt = stmt_by_var.get("small_lim", "")
    flag_base_stmt = stmt_by_var.get("flag_base", "")

    # 1. small_lim
    uses_lim = False
    has_pxb_bfp = False
    cap_literal: int | None = None
    cap_b1 = 0
    cap_b0 = 0
    if small_lim_stmt:
        m_lim = re.search(
            r"\bsmall_lim\s*=\s*\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*(\d+)\s*:\s*(\d+)\s*;",
            small_lim_stmt,
        )
        m_lim_const = re.search(r"\bsmall_lim\s*=\s*(\d+)\s*;", small_lim_stmt)
        if m_lim:
            cap_b1, cap_b0 = int(m_lim.group(1)), int(m_lim.group(2))
            has_pxb_bfp = True
            uses_lim = True
        elif m_lim_const:
            cap_b1 = cap_b0 = int(m_lim_const.group(1))
            uses_lim = True
        else:
            return None, f"{anchor}: unparseable small_lim statement `{small_lim_stmt}`"

    # 2. small_pxb
    has_ar_cta_done_guard = False
    if "ar_cta_done_ptr" in small_pxb_stmt:
        if re.search(r"ar_cta_done_ptr\s*==\s*0", small_pxb_stmt):
            has_ar_cta_done_guard = True
        else:
            return None, f"{anchor}: unparseable ar_cta_done_ptr guard in `{small_pxb_stmt}`"

    if not re.search(r"my_hbm_ptr\s*!=\s*0", small_pxb_stmt):
        return None, f"{anchor}: missing my_hbm_ptr != 0 guard in `{small_pxb_stmt}`"

    mrange = re.search(r"blocks\s*>=\s*(\d+)\s*&&\s*blocks\s*<=\s*(\d+)", small_pxb_stmt)
    meq = re.search(r"blocks\s*==\s*(\d+)", small_pxb_stmt)
    if mrange:
        blocks_lo, blocks_hi = int(mrange.group(1)), int(mrange.group(2))
    elif meq:
        blocks_lo = blocks_hi = int(meq.group(1))
    else:
        return None, f"{anchor}: cannot parse small_pxb blocks range in `{small_pxb_stmt}`"

    if re.search(r"num_vecs\s*<=\s*small_lim\b", small_pxb_stmt):
        if not uses_lim:
            return None, f"{anchor}: small_pxb references small_lim without parseable definition"
    else:
        mcap = re.search(r"num_vecs\s*<=\s*(\d+)", small_pxb_stmt)
        if not mcap:
            return None, f"{anchor}: cannot parse num_vecs cap in `{small_pxb_stmt}`"
        uses_lim = False
        cap_literal = int(mcap.group(1))
        cap_b1 = cap_b0 = cap_literal

    # 3. launch_blocks
    m_lb = re.search(r"\blaunch_blocks\s*=\s*small_pxb\s*\?\s*(\d+)\s*:\s*blocks\s*;", launch_blocks_stmt)
    if not m_lb:
        return None, f"{anchor}: cannot parse launch_blocks statement `{launch_blocks_stmt}`"
    small_blocks = int(m_lb.group(1))

    # 4. flag_base (supports `small_pxb ? blocks : 0`, `small_pxb ? <int> : 0`, or absent)
    flag_base_mode: Literal["zero", "blocks", "const"] = "zero"
    flag_base_const = 0
    if flag_base_stmt:
        if re.search(r"\bflag_base\s*=\s*small_pxb\s*\?\s*blocks\s*:\s*0\s*;", flag_base_stmt):
            flag_base_mode = "blocks"
        else:
            mflag = re.search(
                r"\bflag_base\s*=\s*small_pxb\s*\?\s*(\d+)\s*:\s*0\s*;", flag_base_stmt
            )
            if mflag:
                flag_base_mode = "const"
                flag_base_const = int(mflag.group(1))
            else:
                return None, f"{anchor}: unparseable flag_base statement `{flag_base_stmt}`"

    return (
        CudaLaunchSpec(
            fn_name=fn_name,
            anchor=anchor,
            has_pxb_bfp=has_pxb_bfp,
            has_ar_cta_done_guard=has_ar_cta_done_guard,
            blocks_lo=blocks_lo,
            blocks_hi=blocks_hi,
            cap_literal=cap_literal,
            uses_small_lim=uses_lim,
            small_lim_bfp0=cap_b0,
            small_lim_bfp1=cap_b1,
            small_blocks=small_blocks,
            flag_base_mode=flag_base_mode,
            flag_base_const=flag_base_const,
        ),
        None,
    )


def _build_cuda_harness(stmts: list[str], anchor: str) -> tuple[str | None, str | None]:
    """Build a fail-closed C++17 harness for the extracted launch-decision statements.

    Rejects any identifier outside ``_ALLOWED_HARNESS_IDENTIFIERS`` instead of
    silently zero-initializing unknown variables.
    """
    used: set[str] = set()
    for s in stmts:
        # Strip numeric literal suffixes like 1310720LL / 0ULL before identifier scan.
        no_num_lit = re.sub(r"\b(?:0x[0-9A-Fa-f]+|\d+)[uUlL]*\b", " ", s)
        used.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", no_num_lit))

    unknown = sorted(used - _ALLOWED_HARNESS_IDENTIFIERS)
    if unknown:
        return (
            None,
            f"{anchor}: unmodeled identifier(s) in CUDA launch decision: {', '.join(unknown)}",
        )

    out_vars = ("small_pxb", "launch_blocks", "flag_base")
    cleaned: list[str] = []
    for s_ in stmts:
        rewritten = s_
        for v in out_vars:
            rewritten = re.sub(
                rf"^\s*(?:const\s+)?(?:(?:unsigned|signed|long)\s+)*[A-Za-z_][A-Za-z0-9_:]*\s+{v}\s*=",
                f"{v} =",
                rewritten,
            )
        cleaned.append(rewritten)
    body = "\n        ".join(cleaned)
    harness = f"""#include <cstdint>
#include <cstdio>

int main() {{
    long long num_vecs_in = 0;
    int blocks = 0, my_hbm_active = 0, pxb_bfp = 0, ar_cta_done_active = 0;
    while (std::scanf("%lld %d %d %d %d",
                      &num_vecs_in, &blocks, &my_hbm_active, &pxb_bfp, &ar_cta_done_active) == 5) {{
        const int64_t num_vecs = static_cast<int64_t>(num_vecs_in);
        const std::uintptr_t my_hbm_ptr = my_hbm_active ? static_cast<std::uintptr_t>(0x1000ULL) : 0U;
        const std::uintptr_t ar_cta_done_ptr = ar_cta_done_active ? static_cast<std::uintptr_t>(0x2000ULL) : 0U;
        bool small_pxb = false;
        int launch_blocks = blocks;
        int flag_base = 0;
        {body}
        std::printf("%d %d %d\\n", small_pxb ? 1 : 0, launch_blocks, flag_base);
    }}
    return 0;
}}
"""
    return harness, None


def _run_compiled_binary(
    bin_file: Path,
    stdin_rows: list[tuple[int, int, int, int, int]],
    *,
    timeout_sec: float,
) -> tuple[list[tuple[int, int, int]] | None, str | None]:
    """Run an already-compiled harness binary and strictly validate 3-column output."""
    stdin_data = "".join(
        f"{nv} {b} {a} {p} {c}\n" for (nv, b, a, p, c) in stdin_rows
    )
    try:
        run = subprocess.run(
            [str(bin_file)],
            input=stdin_data,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"compiled CUDA differential harness timed out after {timeout_sec:.1f}s"

    if run.returncode != 0:
        return None, (run.stderr or run.stdout or f"exit code {run.returncode}").strip()[:280]

    real: list[tuple[int, int, int]] = []
    for line in run.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 3:
            return None, f"expected 3 output columns from CUDA harness, got {len(parts)}: {stripped!r}"
        real.append((int(parts[0]), int(parts[1]), int(parts[2])))

    if len(real) != len(stdin_rows):
        return (
            None,
            f"CUDA harness output row count mismatch: expected {len(stdin_rows)}, got {len(real)}",
        )
    return real, None


def verify_cuda_guard_differential(
    sources: dict[str, Any],
    *,
    clause_cls: type[BaseModel],
    clause_id: str,
    trials: int = 3000,
    seed: int = 20261125,
    timeout_sec: float = 5.0,
    pillar: str = "ModelCalibration",
) -> Any:
    """Compile each CUDA launcher's host-side decision and diff it vs its descriptor."""
    rel_cu: str = sources["rel_cu"]
    cu_off: int = sources["cu_line_offset"]
    cu_src = sources["cu_src"] or ""

    present = [fn for fn in _CU_FN_NAMES if fn in cu_src]
    if not present:
        return clause_cls(
            clause_id=clause_id,
            pillar=pillar,
            method="compiled_cuda_launch_diff",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail="No CUDA host launcher present; launch-config differential not applicable",
        )

    compiler = find_host_compiler()
    if compiler is None:
        return clause_cls(
            clause_id=clause_id,
            pillar=pillar,
            method="compiled_cuda_launch_diff",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail="Host C++ compiler (clang++/g++) not found; CUDA launch differential skipped",
        )

    anchors: list[str] = []
    specs: dict[str, CudaLaunchSpec] = {}
    harnesses: dict[str, str] = {}
    for fn_name in present:
        stmts, anchor_line, err = _extract_cuda_launch_decision(
            cu_src, fn_name, rel_cu=rel_cu, line_offset=cu_off
        )
        if anchor_line == -1 and err is None:
            # Launcher uses a non-small_pxb launch mechanism; skip it.
            continue
        if err is not None:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=[f"{rel_cu}:{max(1, anchor_line)}"],
                counterexample=f"{fn_name}: {err}",
            )
        anchor = f"{rel_cu}:{anchor_line}"
        spec, spec_err = _sample_descriptor_from_statements(fn_name, anchor, stmts)
        if spec_err is not None or spec is None:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=[anchor],
                counterexample=f"{fn_name}: {spec_err or 'descriptor sampling failed'}",
            )
        harness, harness_err = _build_cuda_harness(stmts, anchor)
        if harness_err is not None or harness is None:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=[anchor],
                counterexample=f"{fn_name}: {harness_err or 'harness generation failed'}",
            )
        specs[fn_name] = spec
        harnesses[fn_name] = harness
        anchors.append(anchor)

    if not specs:
        return clause_cls(
            clause_id=clause_id,
            pillar=pillar,
            method="compiled_cuda_launch_diff",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail=(
                "No CUDA launcher uses the small_pxb launch-dispatch decision; "
                "CUDA launch-config differential not applicable"
            ),
        )

    # Sample configs (num_vecs, blocks, my_hbm_active, pxb_bfp, ar_cta_done_active).
    # Seed exact cap/block boundary probes first so anti-vacuity and off-by-one
    # boundaries are deterministically covered even at small `trials`.
    rng = random.Random(seed)
    sample_pxb_bfp = any(s.has_pxb_bfp for s in specs.values())
    sample_cta_done = any(s.has_ar_cta_done_guard for s in specs.values())
    rows: list[tuple[int, int, int, int, int]] = []
    for spec in specs.values():
        caps = (
            [spec.small_lim_bfp0, spec.small_lim_bfp1]
            if spec.uses_small_lim
            else [spec.cap_literal or 40960]
        )
        for b_edge in dict.fromkeys((spec.blocks_lo, spec.blocks_hi)):
            if b_edge <= 0:
                continue
            for cap_val in dict.fromkeys(caps):
                if cap_val <= 0:
                    continue
                for nv_edge in dict.fromkeys((max(1, cap_val // 2 + 1), cap_val, cap_val + 1)):
                    for bfp_v in ((0, 1) if sample_pxb_bfp else (0,)):
                        rows.append((nv_edge, b_edge, 1, bfp_v, 0))
    while len(rows) < trials:
        nv = rng.choice(_BOUNDARY_VEC_COUNTS) if rng.random() < 0.7 else rng.randint(1, 65536)
        b = rng.choice(_BOUNDARY_BLOCKS) if rng.random() < 0.8 else rng.randint(1, 128)
        active = rng.choice((0, 1))
        pxb_bfp = rng.choice((0, 1)) if sample_pxb_bfp else 0
        cta_done = rng.choice((0, 1)) if sample_cta_done else 0
        rows.append((nv, b, active, pxb_bfp, cta_done))
    rows = rows[:trials]

    stdin_sha = hashlib.sha256(
        "".join(f"{nv} {b} {a} {p} {c}\n" for (nv, b, a, p, c) in rows).encode("utf-8")
    ).hexdigest()

    compiled_outputs: dict[str, list[tuple[int, int, int]]] = {}

    for fn_name, spec in specs.items():
        harness = harnesses[fn_name]
        harness_sha = hashlib.sha256(harness.encode("utf-8")).hexdigest()
        cache_key = (harness_sha, stdin_sha)

        with tempfile.TemporaryDirectory(prefix="evolith_cuda_diff_") as td:
            bin_file = Path(td) / "harness_bin"

            def _ensure_compiled() -> str | None:
                if bin_file.is_file():
                    return None
                src_file = Path(td) / "harness.cpp"
                src_file.write_text(harness, encoding="utf-8")
                comp = subprocess.run(
                    [compiler, "-std=c++17", "-O1", str(src_file), "-o", str(bin_file)],
                    text=True,
                    capture_output=True,
                    timeout=max(10.0, timeout_sec * 2.0),
                    check=False,
                )
                if comp.returncode != 0:
                    return (comp.stderr or comp.stdout).strip()[:280]
                return None

            if cache_key in _CUDA_HARNESS_CACHE:
                real = _CUDA_HARNESS_CACHE[cache_key]
            else:
                comp_err = _ensure_compiled()
                if comp_err is not None:
                    return clause_cls(
                        clause_id=clause_id,
                        pillar=pillar,
                        method="compiled_cuda_launch_diff",
                        enforced=True,
                        verdict="INCONCLUSIVE_MODEL_MISMATCH",
                        passed=False,
                        anchored_sites=anchors,
                        counterexample=f"{fn_name}: C++ harness failed to compile: {comp_err}",
                    )
                real_res, run_err = _run_compiled_binary(bin_file, rows, timeout_sec=timeout_sec)
                if run_err is not None or real_res is None:
                    verdict = (
                        "INCONCLUSIVE_TIMEOUT"
                        if (run_err and "timed out" in run_err)
                        else "INCONCLUSIVE_PARSE_ERROR"
                    )
                    return clause_cls(
                        clause_id=clause_id,
                        pillar=pillar,
                        method="compiled_cuda_launch_diff",
                        enforced=True,
                        verdict=verdict,
                        passed=False,
                        anchored_sites=anchors,
                        counterexample=f"{fn_name}: {run_err}",
                    )
                real = real_res
                _CUDA_HARNESS_CACHE[cache_key] = real

            compiled_outputs[fn_name] = real

            for idx, got in enumerate(real):
                nv, b, a, p, c = rows[idx]
                exp = _eval_cuda_launch_descriptor(
                    spec,
                    num_vecs=nv,
                    blocks=b,
                    my_hbm_active=bool(a),
                    pxb_bfp=p,
                    ar_cta_done_active=bool(c),
                )
                if got != exp:
                    # Shrink strictly monotonically using the live compiled binary.
                    comp_err = _ensure_compiled()
                    if comp_err is None:
                        def _disagrees(cand: tuple[int, ...]) -> bool:
                            cnv, cb, ca, cp, cc = cand
                            out_single, err_single = _run_compiled_binary(
                                bin_file,
                                [(cnv, cb, ca, cp, cc)],
                                timeout_sec=min(2.0, timeout_sec),
                            )
                            if err_single is not None or not out_single:
                                return False
                            exp_single = _eval_cuda_launch_descriptor(
                                spec,
                                num_vecs=cnv,
                                blocks=cb,
                                my_hbm_active=bool(ca),
                                pxb_bfp=cp,
                                ar_cta_done_active=bool(cc),
                            )
                            return out_single[0] != exp_single

                        minimal = shrink_failing_input(
                            (nv, b, a, p, c),
                            _disagrees,
                            min_vals=(1, 1, 0, 0, 0),
                        )
                    else:
                        minimal = (nv, b, a, p, c)

                    return clause_cls(
                        clause_id=clause_id,
                        pillar=pillar,
                        method="compiled_cuda_launch_diff",
                        enforced=True,
                        verdict="INCONCLUSIVE_MODEL_MISMATCH",
                        passed=False,
                        anchored_sites=[spec.anchor],
                        explored_states=idx + 1,
                        counterexample=(
                            f"{fn_name} compiled launch decision {got} != descriptor {exp} on "
                            f"(num_vecs={nv}, blocks={b}, my_hbm={a}, pxb_bfp={p}, ar_cta_done={c}); "
                            f"shrunk minimal: (num_vecs={minimal[0]}, blocks={minimal[1]}, "
                            f"my_hbm={minimal[2]}, pxb_bfp={minimal[3]}, ar_cta_done={minimal[4]})"
                        ),
                    )

    # Mandatory 2/2 anti-vacuity self-checks on already-validated non-empty compiled outputs.
    for fn_name, spec in specs.items():
        real_p = compiled_outputs.get(fn_name)
        if not real_p or len(real_p) != len(rows):
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=anchors,
                counterexample=f"Anti-vacuity check missing compiled outputs for {fn_name}",
            )

        pert_blocks = spec.model_copy(
            update={"small_blocks": spec.small_blocks + 1 if spec.small_blocks > 0 else 1}
        )
        if spec.uses_small_lim:
            pert_cap = spec.model_copy(
                update={
                    "small_lim_bfp0": max(1, spec.small_lim_bfp0 // 2),
                    "small_lim_bfp1": max(1, spec.small_lim_bfp1 // 2),
                }
            )
        else:
            cur_cap = spec.cap_literal if spec.cap_literal is not None else 40960
            pert_cap = spec.model_copy(
                update={
                    "cap_literal": max(1, cur_cap // 2),
                    "small_lim_bfp0": max(1, cur_cap // 2),
                    "small_lim_bfp1": max(1, cur_cap // 2),
                }
            )

        for label, pert_spec in (("small_blocks+1", pert_blocks), ("small_cap//2", pert_cap)):
            caught = any(
                real_p[idx]
                != _eval_cuda_launch_descriptor(
                    pert_spec,
                    num_vecs=rows[idx][0],
                    blocks=rows[idx][1],
                    my_hbm_active=bool(rows[idx][2]),
                    pxb_bfp=rows[idx][3],
                    ar_cta_done_active=bool(rows[idx][4]),
                )
                for idx in range(len(rows))
            )
            if not caught:
                return clause_cls(
                    clause_id=clause_id,
                    pillar=pillar,
                    method="compiled_cuda_launch_diff",
                    enforced=True,
                    verdict="INCONCLUSIVE_PARSE_ERROR",
                    passed=False,
                    anchored_sites=[spec.anchor],
                    explored_states=len(rows),
                    counterexample=(
                        f"Anti-vacuity self-check failed for {fn_name} on perturbation `{label}`"
                    ),
                )

    return clause_cls(
        clause_id=clause_id,
        pillar=pillar,
        method="compiled_cuda_launch_diff",
        enforced=True,
        verdict="CLOSED_DIFF",
        passed=True,
        anchored_sites=anchors,
        explored_states=len(rows),
        detail=(
            f"Compiled CUDA launcher(s) ({', '.join(sorted(specs))}) matched independent descriptors "
            f"across {len(rows)} seeded trials (pxb_bfp in {{0,1}} + 2/2 anti-vacuity perturbations caught)"
        ),
    )

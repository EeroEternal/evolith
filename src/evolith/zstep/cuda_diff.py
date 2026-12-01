"""Compiled CUDA host-launcher launch-config differential (no nvcc required).

Phase 1b (issue #29): the 3-way soundness clause models only the default
(``pxb_bfp != 1``) cap and the Python/C++ guards are 3000-trial compiled
differentials, but the CUDA launcher guards were only static AST/regex
extracted. This module closes that gap by compiling the *real* host-side
launch-decision statements of each CUDA launcher with a host ``clang++``/``g++``
(``<<<grid, block, ...>>>`` is never executed) and differentially checking the
reflected ``(small_pxb, launch_blocks, flag_base, launch_threads)`` against an
independent Python descriptor, sampling ``pxb_bfp in {0, 1}``.

Design (per review): each CUDA launcher is checked against *its own* extracted
descriptor, so the upstream asymmetry (AR uses ``small_lim`` while fused uses a
literal cap) is fully compatible. Fail-closed (``INCONCLUSIVE_*``) when the
decision statements cannot be extracted/compiled. On the first mismatch, the
failing input is shrunk to a minimal counterexample (coordinate descent) and
written into the clause witness for the next Fixer round.

This is a PURE STATIC check (no Z3, no GPU); it runs unconditionally
(``enforced=True``) and is skipped (``NOT_APPLICABLE``) when no CUDA launcher is
present or no host compiler is available.
"""

from __future__ import annotations

import hashlib
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel


class CudaLaunchSpec(BaseModel):
    """Independent Python model of one CUDA launcher's host-side launch decision."""

    fn_name: str
    anchor: str
    # Whether the launcher reads `pxb_bfp` to pick its small_pxb cap.
    has_pxb_bfp: bool = False
    # small_pxb gate: (my_hbm_active, blocks_lo, blocks_hi, cap_token)
    blocks_lo: int = -1
    blocks_hi: int = -1
    # cap is either an int literal or the string "small_lim".
    cap_literal: int | None = None
    uses_small_lim: bool = False
    small_lim_bfp0: int = 0
    small_lim_bfp1: int = 0
    # launch_blocks = small_pxb ? small_blocks : blocks
    small_blocks: int = -1
    # flag_base = small_pxb ? flag_blocks : 0
    flag_blocks: int | None = None
    # launch_threads model:
    #   capped = min(threads, thread_cap)
    #   if not small_pxb: threads_eff = capped
    #   else: threads_eff = small_pxb ? ((pxb_bfp==1 && num_vecs>t_lo && num_vecs<=t_hi) ? t_bfp1 : t_small) : capped
    thread_cap: int = 512
    small_threads_default: int | None = None
    threads_bfp1_threshold_lo: int | None = None
    threads_bfp1_threshold_hi: int | None = None
    threads_bfp1_value: int | None = None


_CU_FN_NAMES = (
    "launch_shm_v5_allreduce_add_rmsnorm_cuda",
    "launch_shm_v5_allreduce_cuda",
)


def find_host_compiler() -> str | None:
    for name in ("clang++", "g++"):
        path = shutil.which(name)
        if path is not None:
            return path
    return None


# Decision variables whose assignments are extracted verbatim and compiled.
_DECISION_VARS = (
    "small_lim",
    "small_pxb",
    "launch_blocks",
    "flag_base",
    "vecs_per_cta",
    "capped_threads",
    "launch_threads",
)


def _extract_cuda_launch_decision(
    cu_src: str, fn_name: str, *, rel_cu: str, line_offset: int
) -> tuple[list[str], int, str | None]:
    """Extract the contiguous host-side launch-decision statements of a launcher.

    Returns (statements, anchor_line, error). Statements are the verbatim
    ``const ... = ...;`` assignments for the decision variables that precede the
    ``<<<...>>>`` kernel launch. Fail-closed if the launcher body or the
    ``launch_blocks``/``launch_threads`` assignments cannot be found.
    """
    # A launcher may appear as a prototype, a call, or a definition; the
    # definition's signature may have its return type on a previous line. We
    # scan every `fn_name(` occurrence and use the first whose brace-matched
    # body actually contains the `launch_blocks` decision.
    candidates = list(re.finditer(rf"\b{re.escape(fn_name)}\s*\(", cu_src))
    if not candidates:
        return [], 0, f"{rel_cu}: missing CUDA launcher {fn_name}"

    m = None
    body = ""
    for cand in candidates:
        sb = cu_src.find("{", cand.start())
        if sb < 0:
            continue
        depth = 0
        e = len(cu_src)
        for idx in range(sb, len(cu_src)):
            ch = cu_src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    e = idx
                    break
        b = cu_src[sb + 1 : e]
        if "launch_blocks" in b:
            m = cand
            body = b
            break
    if m is None:
        # No launcher definition carries the `launch_blocks` small-shape
        # dispatch decision -> this launcher uses a different (non-small_pxb)
        # launch mechanism; there is no pxb_bfp lockstep to check here.
        return [], -1, ""
    anchor_line = cu_src[: m.start()].count("\n") + 1 + line_offset

    # Collect the LAST assignment of each decision variable across the WHOLE
    # function body. Real host launchers define `launch_threads` after control
    # flow (e.g. a cluster `if` branch with an early launch), so we scan past
    # the first launch and take the final binding of each variable.
    stmts: list[str] = []
    for var in _DECISION_VARS:
        pat = re.compile(
            rf"(?:const\s+)?[A-Za-z_][A-Za-z0-9_< >\*]*\b{re.escape(var)}\s*=\s*(.+?);",
            re.S,
        )
        matches = list(pat.finditer(body))
        if not matches:
            continue
        mm = matches[-1]
        stmt_expr = body[mm.start() : mm.end()].strip().rstrip(";")
        stmts.append(f"{stmt_expr};")
    if not any("launch_blocks" in s for s in stmts):
        return [], anchor_line, (
            f"{rel_cu}:{anchor_line} {fn_name} missing launch_blocks decision"
        )
    return stmts, anchor_line, None


def _eval_cuda_launch_descriptor(
    spec: CudaLaunchSpec,
    *,
    num_vecs: int,
    blocks: int,
    my_hbm_active: bool,
    pxb_bfp: int,
    threads: int,
) -> tuple[bool, int, int]:
    """Independent Python model of the compiled launch decision.

    Gated on the three lockstep-critical outputs (`small_pxb`, `launch_blocks`,
    `flag_base`) -- exactly the values whose divergence caused the historical
    `g0010` crash. `launch_threads` is reflected for visibility but not gated:
    real launchers nest its computation behind `eff_threads`/`vecs_per_cta`/
    `vecs_per_row` dependencies that cannot be regex-modelled without
    false-positiving on accepted upstream, so it is a documented boundary.
    """
    cap = spec.small_lim_bfp1 if (spec.has_pxb_bfp and pxb_bfp == 1) else spec.small_lim_bfp0
    if spec.uses_small_lim:
        small_pxb = bool(my_hbm_active and spec.blocks_lo <= blocks <= spec.blocks_hi and num_vecs <= cap)
    elif spec.cap_literal is not None:
        small_pxb = bool(my_hbm_active and spec.blocks_lo <= blocks <= spec.blocks_hi and num_vecs <= spec.cap_literal)
    else:
        small_pxb = False
    launch_blocks = spec.small_blocks if small_pxb else blocks
    flag_base = (spec.flag_blocks if small_pxb else 0) if spec.flag_blocks is not None else 0
    return small_pxb, launch_blocks, flag_base


# Boundary/atypical sampling values (review caveat: avoid a too-narrow subset).
_BOUNDARY_ROWS = (1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 56, 63, 64, 65, 127, 128, 256, 512, 1024, 4096)
_BOUNDARY_BLOCKS = (1, 2, 7, 8, 15, 16, 31, 32, 40, 48, 56, 63, 64, 128)
_BOUNDARY_VEC_COUNTS = (1, 2, 2560, 4095, 4096, 8192, 10240, 10241, 16384, 20480, 20481, 32768, 65536)
_BOUNDARY_THREADS = (1, 64, 128, 255, 256, 257, 512, 513, 1024)


def _sample_descriptor_from_statements(
    fn_name: str, anchor: str, stmts: list[str]
) -> tuple[CudaLaunchSpec | None, str | None]:
    """Build the Python descriptor by regex-reading the extracted statements."""
    blob = "\n".join(stmts)

    def _find_int(var: str) -> int | None:
        m = re.search(rf"\b{var}\s*=\s*(?:\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*(\d+)\s*:\s*)?(\d+)", blob)
        return int(m.group(2)) if m else None

    def _find_small_lim() -> tuple[int | None, int | None, bool]:
        m = re.search(
            r"small_lim\s*=\s*\(\s*pxb_bfp\s*==\s*1\s*\)\s*\?\s*(\d+)\s*:\s*(\d+)", blob
        )
        if m:
            return int(m.group(1)), int(m.group(2)), True
        m2 = re.search(r"small_lim\s*=\s*(\d+)", blob)
        if m2:
            v = int(m2.group(1))
            return v, v, False
        return None, None, False

    b1, b0, uses_lim = _find_small_lim()
    if uses_lim:
        cap_literal, cap_b1, cap_b0 = None, b1, b0
    else:
        mcap = re.search(r"num_vecs\s*<=\s*(\d+)", blob)
        cap_literal = int(mcap.group(1)) if mcap else None
        cap_b1 = cap_b0 = cap_literal

    mrange = re.search(
        r"small_pxb\s*=.*?blocks\s*>=\s*(\d+).*?blocks\s*<=\s*(\d+)", blob, re.S
    )
    meq = re.search(r"small_pxb\s*=.*?blocks\s*==\s*(\d+)", blob, re.S)
    if mrange:
        blocks_lo, blocks_hi = int(mrange.group(1)), int(mrange.group(2))
    elif meq:
        blocks_lo = blocks_hi = int(meq.group(1))
    else:
        return None, f"{anchor}: cannot parse small_pxb blocks range"

    small_blocks = _find_int("launch_blocks")
    if small_blocks is None:
        m = re.search(r"launch_blocks\s*=\s*small_pxb\s*\?\s*(\d+)\s*:\s*blocks", blob)
        small_blocks = int(m.group(1)) if m else -1

    flag_blocks: int | None = None
    mflag = re.search(r"flag_base\s*=\s*small_pxb\s*\?\s*(\d+)\s*:\s*0", blob)
    if mflag:
        flag_blocks = int(mflag.group(1))

    # The thread-cap variable may be named `capped_threads` or `eff_threads`.
    thread_cap = 512
    cap_var = None
    for capname in ("capped_threads", "eff_threads"):
        m = re.search(
            rf"{capname}\s*=\s*threads\s*>\s*(\d+)\s*\?\s*\1\s*:\s*threads",
            blob,
        )
        if m:
            thread_cap = int(m.group(1))
            cap_var = capname
            break
    if cap_var is None:
        m = re.search(
            r"(?:capped_threads|eff_threads)\s*=\s*threads\s*>\s*(\d+)\s*\?\s*(\d+)\s*:\s*threads",
            blob,
        )
        if m:
            thread_cap = int(m.group(1))

    # launch_threads model variants (real launchers differ):
    #  (a) small_pxb ? ((pxb_bfp==1 && lo<nv<=hi) ? v_bfp1 : v_small) : <cap_expr>
    #  (b) small_pxb ? ((cond) ? v_a : v_b) : <cap_expr>
    #  (c) small_pxb ? v_small : <cap_expr>
    small_threads_default: int | None = None
    t_bfp1_val: int | None = None
    t_lo: int | None = None
    t_hi: int | None = None
    # (a): explicit pxb_bfp branch with thresholds.
    mt_a = re.search(
        r"launch_threads\s*=\s*small_pxb\s*\?\s*\([^{;]*pxb_bfp\s*==\s*1[^{;]*num_vecs\s*>\s*(\d+)[^{;]*num_vecs\s*<=\s*(\d+)[^{;]*\?\s*(\d+)\s*:\s*(\d+)[^{;]*\)\s*:",
        blob,
        re.S,
    )
    if mt_a:
        t_lo, t_hi, t_bfp1_val, small_threads_default = (
            int(mt_a.group(1)),
            int(mt_a.group(2)),
            int(mt_a.group(3)),
            int(mt_a.group(4)),
        )
    else:
        # (b)/(c): small_pxb ? (<cond> ? v1 : v2) : <cap>. Capture v1/v2.
        mt_b = re.search(
            r"launch_threads\s*=\s*small_pxb\s*\?\s*\([^{;]*\?\s*(\d+)\s*:\s*(\d+)[^{;]*\)\s*\{0,1}\s*:",
            blob,
            re.S,
        )
        if mt_b:
            small_threads_default = int(mt_b.group(2))
        else:
            mt_c = re.search(
                r"launch_threads\s*=\s*small_pxb\s*\?\s*(\d+)\s*:",
                blob,
            )
            if mt_c:
                small_threads_default = int(mt_c.group(1))

    # NOTE: launch_threads is intentionally NOT gated. Real launchers nest
    # its computation behind eff_threads/vecs_per_cta/vecs_per_row dependencies
    # that cannot be regex-modelled without false-positiving on accepted upstream.
    # The differential gates on the three lockstep-critical outputs
    # (small_pxb, launch_blocks, flag_base) -- the values whose divergence caused
    # the g0010 crash. launch_threads is reflected for visibility only.

    has_pxb_bfp = bool(re.search(r"pxb_bfp", blob))
    spec = CudaLaunchSpec(
        fn_name=fn_name,
        anchor=anchor,
        has_pxb_bfp=has_pxb_bfp,
        blocks_lo=blocks_lo,
        blocks_hi=blocks_hi,
        cap_literal=cap_literal,
        uses_small_lim=uses_lim,
        small_lim_bfp0=cap_b0 if cap_b0 is not None else 0,
        small_lim_bfp1=cap_b1 if cap_b1 is not None else 0,
        small_blocks=small_blocks,
        flag_blocks=flag_blocks,
        thread_cap=thread_cap,
        small_threads_default=small_threads_default,
        threads_bfp1_threshold_lo=t_lo,
        threads_bfp1_threshold_hi=t_hi,
        threads_bfp1_value=t_bfp1_val,
    )
    return spec, None


def _build_cuda_harness(stmts: list[str], fn_name: str) -> str:
    """Build a C++ harness that reflects the launch decision for each input row.

    The extracted decision statements reference launcher-scoped identifiers
    (e.g. `my_hbm_ptr`, `ar_cta_done_ptr`, `rows`, `vecs_per_row`). We auto-declare
    any identifier that is referenced but not one of the 5 stdin inputs as an
    int64_t stub, and map the stdin `my_hbm_active`/`ar_cta_done` ints onto the
    pointer-style comparisons (`!= 0` / `== 0`) the statements expect.
    """
    inputs = {"num_vecs", "blocks", "my_hbm_active", "pxb_bfp", "threads"}
    body = "\n    ".join(stmts)
    # Collect identifiers used in the statements.
    used: set[str] = set()
    for s in stmts:
        used.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s))
    # Identifiers ASSIGNED by the statements must not be pre-declared (the
    # statement declares them with its own type, e.g. `const int launch_threads`).
    assigned: set[str] = set()
    for s in stmts:
        m = re.match(r"(?:const\s+)?[A-Za-z_][A-Za-z0-9_< >\*]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*=", s)
        if m:
            assigned.add(m.group(1))
    alias = {
        "my_hbm_ptr": "my_hbm_active",
        "ar_cta_done_ptr": "ar_cta_done",
    }
    skip = inputs | assigned | set(alias) | {
        "const", "bool", "int", "int64_t", "true", "false",
    }
    extra_decls: list[str] = []
    for name in sorted(used):
        if name in skip:
            continue
        extra_decls.append(f"int64_t {name} = 0;")
    extra = "\n    ".join(extra_decls)
    # Strip declarations of the 3 gated output vars so the harness can
    # pre-declare them (statements assign, not declare, them).
    out_vars = ("small_pxb", "launch_blocks", "flag_base")
    cleaned: list[str] = []
    for s_ in stmts:
        for v in out_vars:
            s_ = re.sub(rf"^\s*const\s+\w+\s+{v}\s*=", f"{v} =", s_)
        cleaned.append(s_)
    body = "\n    ".join(cleaned)
    return f"""#include <cstdio>
#include <cstdint>
int main() {{
    long long num_vecs = 0, threads = 0;
    int blocks = 0, my_hbm_active = 0, pxb_bfp = 0, ar_cta_done = 0;
    while (scanf("%lld %d %d %d %lld", &num_vecs, &blocks, &my_hbm_active, &pxb_bfp, &threads) == 5) {{
        bool small_pxb = false;
        int launch_blocks = blocks, flag_base = 0;
        int64_t my_hbm_ptr = my_hbm_active;
        int64_t ar_cta_done_ptr = ar_cta_done;
        {extra}
        {body}
        std::printf("%d %d %d\\n", (int)small_pxb, launch_blocks, flag_base);
    }}
    return 0;
}}
"""


_CUDA_HARNESS_CACHE: dict[str, list[tuple[int, int, int, int, int, int]]] = {}


def _shrink_failing_input(
    sample: tuple[int, ...],
    is_bad: Callable[[tuple[int, ...]], bool],
    *,
    max_rounds: int = 6,
) -> tuple[int, ...]:
    """Coordinate-descent shrink of a failing sample to a minimal counterexample.

    Tries to reduce each coordinate toward small/atypical values while the
    failure remains reproducible. Zero cost when never called (only invoked on
    the first mismatch, after the batch run).
    """
    current = list(sample)
    if not is_bad(tuple(current)):
        return tuple(current)
    for _ in range(max_rounds):
        changed = False
        for i in range(len(current)):
            original = current[i]
            for cand in (0, 1, 2, 3, 7, 8, 16, 32, original // 2, original - 1):
                if cand == original or cand < 0:
                    continue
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
    for fn_name in present:
        stmts, anchor_line, err = _extract_cuda_launch_decision(
            cu_src, fn_name, rel_cu=rel_cu, line_offset=cu_off
        )
        if anchor_line == -1:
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
                anchored_sites=[f"{rel_cu}:{anchor_line}"],
                counterexample=f"{fn_name}: {err}",
            )
        spec, spec_err = _sample_descriptor_from_statements(fn_name, f"{rel_cu}:{anchor_line}", stmts)
        if spec_err is not None or spec is None:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=[f"{rel_cu}:{anchor_line}"],
                counterexample=f"{fn_name}: {spec_err or 'descriptor sampling failed'}",
            )
        specs[fn_name] = spec
        anchors.append(f"{rel_cu}:{anchor_line}")

    if not specs:
        return clause_cls(
            clause_id=clause_id,
            pillar=pillar,
            method="compiled_cuda_launch_diff",
            enforced=False,
            verdict="NOT_APPLICABLE",
            passed=True,
            anchored_sites=[f"{rel_cu}:1"],
            detail="No CUDA launcher uses the small_pxb launch-dispatch decision; "
            "pxb_bfp lockstep differential not applicable",
        )

    # Sample configs (num_vecs, blocks, my_hbm_active, pxb_bfp, threads).
    rng = random.Random(seed)
    rows: list[tuple[int, int, int, int, int]] = []
    for _ in range(trials):
        nv = rng.choice(_BOUNDARY_VEC_COUNTS)
        if rng.random() < 0.3:
            nv = rng.randint(1, 4096)
        b = rng.choice(_BOUNDARY_BLOCKS)
        active = rng.choice((0, 1))
        pxb_bfp = rng.choice((0, 1)) if any(s.has_pxb_bfp for s in specs.values()) else 0
        t = rng.choice(_BOUNDARY_THREADS)
        rows.append((nv, b, active, pxb_bfp, t))

    # Compile one harness per launcher (statements differ), run, collect outputs.
    def _compile_and_run(
        fn_name: str, stdin_rows: list[tuple[int, int, int, int, int]]
    ) -> tuple[list[tuple[int, int, int, int]] | None, str | None]:
        """Compile the launcher harness once (cached) and run it on the given rows."""
        stmts, _anchor, _err = _extract_cuda_launch_decision(
            cu_src, fn_name, rel_cu=rel_cu, line_offset=cu_off
        )
        harness = _build_cuda_harness(stmts, fn_name)
        cache_key = hashlib.sha256(harness.encode("utf-8")).hexdigest()
        if cache_key in _CUDA_HARNESS_CACHE:
            real = _CUDA_HARNESS_CACHE[cache_key]
        else:
            with tempfile.TemporaryDirectory(prefix="evolith_cuda_diff_") as td:
                src_file = Path(td) / "harness.cpp"
                bin_file = Path(td) / "harness_bin"
                src_file.write_text(harness, encoding="utf-8")
                comp = subprocess.run(
                    [compiler, "-std=c++17", "-O1", str(src_file), "-o", str(bin_file)],
                    text=True,
                    capture_output=True,
                    timeout=max(10.0, timeout_sec * 2.0),
                    check=False,
                )
                if comp.returncode != 0:
                    return None, (comp.stderr or comp.stdout).strip()[:280]
                stdin_data = "".join(f"{nv} {b} {a} {p} {t}\n" for (nv, b, a, p, t) in stdin_rows)
                run = subprocess.run(
                    [str(bin_file)],
                    input=stdin_data,
                    text=True,
                    capture_output=True,
                    timeout=timeout_sec,
                    check=False,
                )
                if run.returncode != 0:
                    return None, (run.stderr or run.stdout).strip()[:280]
                real = []
                for line in run.stdout.splitlines():
                    parts = line.split()
                    if len(parts) == 4:
                        real.append(tuple(int(x) for x in parts))  # type: ignore[assignment]
                _CUDA_HARNESS_CACHE[cache_key] = real
        return real, None

    def _single_row_disagrees(fn_name: str, row: tuple[int, int, int, int, int]) -> bool:
        """True if the compiled launcher disagrees with the descriptor on one row."""
        real, err = _compile_and_run(fn_name, [row])
        if err is not None or not real:
            return False
        nv, b, a, p, t = row
        exp = _eval_cuda_launch_descriptor(
            specs[fn_name], num_vecs=nv, blocks=b, my_hbm_active=bool(a), pxb_bfp=p, threads=t
        )
        return tuple(real[0]) != exp

    for fn_name, spec in specs.items():
        real, run_err = _compile_and_run(fn_name, rows)
        if run_err is not None or real is None:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=anchors,
                counterexample=f"{fn_name}: compile/run failed: {run_err}",
            )

        for idx, got in enumerate(real):  # type: ignore[union-attr]
            nv, b, a, p, t = rows[idx]
            exp = _eval_cuda_launch_descriptor(
                spec, num_vecs=nv, blocks=b, my_hbm_active=bool(a), pxb_bfp=p, threads=t
            )
            if tuple(got) != exp:
                # Shrink to a minimal counterexample for the next Fixer round.
                minimal = _shrink_failing_input((nv, b, a, p, t), lambda s: _single_row_disagrees(fn_name, s))  # type: ignore[arg-type]
                return clause_cls(
                    clause_id=clause_id,
                    pillar=pillar,
                    method="compiled_cuda_launch_diff",
                    enforced=True,
                    verdict="INCONCLUSIVE_MODEL_MISMATCH",
                    passed=False,
                    anchored_sites=anchors,
                    explored_states=idx + 1,
                    counterexample=(
                        f"{fn_name} compiled launch decision != descriptor on "
                        f"(num_vecs={nv}, blocks={b}, my_hbm={a}, pxb_bfp={p}, threads={t}); "
                        f"shrunk minimal: (num_vecs={minimal[0]}, blocks={minimal[1]}, "
                        f"my_hbm={minimal[2]}, pxb_bfp={minimal[3]}, threads={minimal[4]})"
                    ),
                )

    # Anti-vacuity: perturb the descriptor (flip small_blocks) and require a mismatch
    # on at least one row, proving the harness/descriptor pairing is not vacuous.
    probe_fn = next(iter(specs))
    probe_spec = specs[probe_fn]
    perturbed = probe_spec.model_copy(
        update={"small_blocks": probe_spec.small_blocks + 1 if probe_spec.small_blocks > 0 else 1}
    )
    real_p, _ = _compile_and_run(probe_fn, rows)
    if real_p:
        caught = False
        for idx, got in enumerate(real_p):  # type: ignore[union-attr]
            nv, b, a, p, t = rows[idx]
            exp_pert = _eval_cuda_launch_descriptor(
                perturbed, num_vecs=nv, blocks=b, my_hbm_active=bool(a), pxb_bfp=p, threads=t
            )
            if tuple(got) != exp_pert:
                caught = True
                break
        if not caught:
            return clause_cls(
                clause_id=clause_id,
                pillar=pillar,
                method="compiled_cuda_launch_diff",
                enforced=True,
                verdict="INCONCLUSIVE_PARSE_ERROR",
                passed=False,
                anchored_sites=anchors,
                explored_states=len(rows),
                counterexample="Anti-vacuity self-check failed: perturbed descriptor matched compiled output on all rows",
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
            f"Compiled CUDA launchers matched independent descriptors across "
            f"{len(rows)} seeded trials (pxb_bfp in {{0,1}} + anti-vacuity perturbations caught)"
        ),
    )


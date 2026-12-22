"""PTX 64-bit global offset slice & Z3 QF_BV overflow witness verifier (`[Evolith-PTX-01]`)."""

from __future__ import annotations

from evolith.formal.smt import run_z3_smt2

from evolith.formal.ptx.parser import (
    PtxHazardKind,
    PtxSafetyFinding,
    _ADDR_BRACKET_RE,
    _PtxKernel,
    _PtxStmt,
    _REG_TOKEN_RE,
    _parse_int_lit,
)

def _synthesize_z3_32bit_overflow_witness(
    *,
    signed_ext: bool,
    const_factor: int | None,
    elem_scale: int,
    max_row_bound: int,
    max_stride_bound: int,
    z3_bin: str | None,
) -> tuple[bool, str]:
    """Prove via Z3 `QF_BV` whether `ext64(mul32(a, b)) * scale != mul64(a, b) * scale` under host bounds."""
    scale = max(1, elem_scale)
    row_cap = max(1, max_row_bound)
    stride_cap = max(1, max_stride_bound)
    stride_floor = min(4096, stride_cap)
    if z3_bin:
        ext_op = "(_ sign_extend 32)" if signed_ext else "(_ zero_extend 32)"
        b_constraints = (
            f"(assert (= b (_ bv{const_factor} 64)))"
            if const_factor is not None
            else f"(assert (bvuge b (_ bv{stride_floor} 64)))\n(assert (bvule b (_ bv{stride_cap} 64)))"
        )
        smt2 = "\n".join(
            [
                "(set-logic QF_BV)",
                "(declare-const a (_ BitVec 64))",
                "(declare-const b (_ BitVec 64))",
                "(assert (bvuge a (_ bv1 64)))",
                f"(assert (bvule a (_ bv{row_cap} 64)))",
                b_constraints,
                f"(define-fun scale64 () (_ BitVec 64) (_ bv{scale} 64))",
                "(define-fun exact_bytes () (_ BitVec 64) (bvmul (bvmul a b) scale64))",
                "(assert (bvult exact_bytes #x0000000c00000000))",
                "(define-fun a32 () (_ BitVec 32) ((_ extract 31 0) a))",
                "(define-fun b32 () (_ BitVec 32) ((_ extract 31 0) b))",
                f"(define-fun trunc_bytes () (_ BitVec 64) (bvmul ({ext_op} (bvmul a32 b32)) scale64))",
                "(assert (not (= exact_bytes trunc_bytes)))",
            ]
        )
        status, model_str = run_z3_smt2(
            smt2,
            z3_bin,
            get_value_expr="(a b exact_bytes trunc_bytes)",
            timeout_sec=3.0,
        )
        if status == "sat":
            return True, f"Z3 QF_BV sat witness: {model_str}"
        if status == "unsat":
            return False, "Z3 QF_BV unsat (proved overflow-free under host bounds)"

    b_val = const_factor if const_factor is not None else stride_cap
    limit = (1 << 31) if signed_ext else (1 << 32)
    a_val = min(row_cap, (limit // max(1, b_val)) + 1)
    exact_b = a_val * b_val * scale
    raw32 = (a_val * b_val) & 0xFFFFFFFF
    if signed_ext and (raw32 & 0x80000000):
        raw32 -= 1 << 32
    trunc_b = raw32 * scale
    return (
        exact_b != trunc_b,
        f"analytical witness: a={a_val}, b={b_val}, elem_scale={scale} -> "
        f"exact_offset={exact_b} B vs 32-bit_wrapped_offset={trunc_b} B",
    )


def _classify_32bit_unbounded_origin(
    reg: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> bool:
    """Return True if any definition of 32-bit `reg` depends on `.param` or unbounded `%ctaid`."""
    if reg in visited:
        return False
    visited.add(reg)
    if reg.startswith("%ctaid."):
        return True
    if reg.startswith(("%tid.", "%ntid.", "%laneid", "%warpid")):
        return False
    for st in defs_all.get(reg, ()):
        op = st.opcode
        if op.startswith("ld.param."):
            return True
        if op.startswith(
            ("mov.", "cvt.", "add.", "sub.", "shl.", "shr.", "or.", "xor.", "max.", "min.", "mad.lo.", "mul.lo.")
        ):
            for src_op in st.operands[1:]:
                for sub_reg in _REG_TOKEN_RE.findall(src_op):
                    if _classify_32bit_unbounded_origin(sub_reg, defs_all, visited):
                        return True
    return False


def _find_truncating_32bit_mul_in_expr(
    reg32: str,
    defs_all: dict[str, list[_PtxStmt]],
    visited: set[str],
) -> tuple[_PtxStmt, int | None] | None:
    """Detect `mul.lo.{s32,u32}` / `mad.lo.{s32,u32}` over unbounded runtime/grid factors across all defs."""
    if reg32 in visited:
        return None
    visited.add(reg32)
    for st in defs_all.get(reg32, ()):
        op = st.opcode
        if op.startswith(("mul.lo.s32", "mul.lo.u32", "mad.lo.s32", "mad.lo.u32")) and len(st.operands) >= 3:
            lhs, rhs = st.operands[1], st.operands[2]
            lhs_regs = _REG_TOKEN_RE.findall(lhs)
            rhs_regs = _REG_TOKEN_RE.findall(rhs)
            lhs_unb = any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in lhs_regs)
            rhs_unb = any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in rhs_regs)
            lhs_lit = _parse_int_lit(lhs)
            rhs_lit = _parse_int_lit(rhs)
            if lhs_unb and rhs_unb:
                return st, None
            if lhs_unb and rhs_lit is not None and abs(rhs_lit) >= 4096:
                return st, abs(rhs_lit)
            if rhs_unb and lhs_lit is not None and abs(lhs_lit) >= 4096:
                return st, abs(lhs_lit)
            if op.startswith("mad.lo.") and len(st.operands) >= 4:
                for add_reg in _REG_TOKEN_RE.findall(st.operands[3]):
                    hit = _find_truncating_32bit_mul_in_expr(add_reg, defs_all, visited)
                    if hit is not None:
                        return hit
            continue

        if op.startswith("shl.b32") and len(st.operands) >= 3:
            shift_lit = _parse_int_lit(st.operands[2])
            src_regs = _REG_TOKEN_RE.findall(st.operands[1])
            if shift_lit is not None and shift_lit >= 12:
                if any(_classify_32bit_unbounded_origin(r, defs_all, set()) for r in src_regs):
                    return st, (1 << shift_lit)
            for r in src_regs:
                hit = _find_truncating_32bit_mul_in_expr(r, defs_all, visited)
                if hit is not None:
                    return hit
            continue

        if op.startswith(("add.s32", "add.u32", "sub.s32", "sub.u32", "or.b32", "mov.u32", "mov.b32", "mov.s32")):
            for src_op in st.operands[1:]:
                for r in _REG_TOKEN_RE.findall(src_op):
                    hit = _find_truncating_32bit_mul_in_expr(r, defs_all, visited)
                    if hit is not None:
                        return hit
    return None


def _audit_kernel_64bit_offsets(
    kernel: _PtxKernel,
    *,
    defs_all: dict[str, list[_PtxStmt]],
    max_row_bound: int,
    max_stride_bound: int,
    z3_bin: str | None,
) -> tuple[list[PtxSafetyFinding], bool]:
    findings: list[PtxSafetyFinding] = []
    z3_used = False

    global_addr_regs: set[str] = set()
    for st in kernel.stmts:
        if ".global" in st.opcode:
            for opnd in st.operands:
                for m in _ADDR_BRACKET_RE.finditer(opnd):
                    global_addr_regs.add(m.group(1))

    if not global_addr_regs:
        return findings, False

    worklist = list(sorted(global_addr_regs))
    seen64: set[str] = set()
    reported_lines: set[int] = set()

    while worklist:
        r64 = worklist.pop()
        if r64 in seen64:
            continue
        seen64.add(r64)
        for st in defs_all.get(r64, ()):
            op = st.opcode

            if op.startswith(("cvt.s64.s32", "cvt.u64.u32", "cvt.s64.u32", "cvt.u64.s32")) and len(st.operands) >= 2:
                signed_ext = ".s32" in op
                for r32 in _REG_TOKEN_RE.findall(st.operands[1]):
                    hit = _find_truncating_32bit_mul_in_expr(r32, defs_all, set())
                    if hit is not None:
                        mul_stmt, const_factor = hit
                        if mul_stmt.lineno not in reported_lines:
                            reported_lines.add(mul_stmt.lineno)
                            proved, wit = _synthesize_z3_32bit_overflow_witness(
                                signed_ext=signed_ext,
                                const_factor=const_factor,
                                elem_scale=1,
                                max_row_bound=max_row_bound,
                                max_stride_bound=max_stride_bound,
                                z3_bin=z3_bin,
                            )
                            z3_used = z3_used or bool(z3_bin)
                            if proved:
                                findings.append(
                                    PtxSafetyFinding(
                                        rule_id="Evolith-PTX-01",
                                        hazard_kind=PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET,
                                        kernel_name=kernel.name,
                                        lineno=mul_stmt.lineno,
                                        instruction=mul_stmt.raw,
                                        witness=wit,
                                        message=(
                                            f"[Evolith-PTX-01] `{kernel.name}`:{mul_stmt.lineno}: 32-bit truncating "
                                            f"multiplication `{mul_stmt.raw}` widened via `{st.raw}` into `.global` pointer "
                                            f"({wit}) "
                                            "| overflows past 2^31 / 2^32 elements on large HBM tensors (FA-4 #3166 / Liger #1570) "
                                            "| Fix: cast row/batch/page indices to `int64_t` / `tl.int64` BEFORE multiplying by stride."
                                        ),
                                    )
                                )
                continue

            if op.startswith(("mul.wide.s32", "mul.wide.u32", "mad.wide.s32", "mad.wide.u32")) and len(st.operands) >= 3:
                signed_ext = ".s32" in op
                elem_scale = _parse_int_lit(st.operands[2]) or _parse_int_lit(st.operands[1]) or 1
                for opnd in st.operands[1:3]:
                    for r32 in _REG_TOKEN_RE.findall(opnd):
                        hit = _find_truncating_32bit_mul_in_expr(r32, defs_all, set())
                        if hit is not None:
                            mul_stmt, const_factor = hit
                            if mul_stmt.lineno not in reported_lines:
                                reported_lines.add(mul_stmt.lineno)
                                proved, wit = _synthesize_z3_32bit_overflow_witness(
                                    signed_ext=signed_ext,
                                    const_factor=const_factor,
                                    elem_scale=abs(elem_scale),
                                    max_row_bound=max_row_bound,
                                    max_stride_bound=max_stride_bound,
                                    z3_bin=z3_bin,
                                )
                                z3_used = z3_used or bool(z3_bin)
                                if proved:
                                    findings.append(
                                        PtxSafetyFinding(
                                            rule_id="Evolith-PTX-01",
                                            hazard_kind=PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET,
                                            kernel_name=kernel.name,
                                            lineno=mul_stmt.lineno,
                                            instruction=mul_stmt.raw,
                                            witness=wit,
                                            message=(
                                                f"[Evolith-PTX-01] `{kernel.name}`:{mul_stmt.lineno}: 32-bit linear index "
                                                f"`{mul_stmt.raw}` wraps before byte scaling `{st.raw}` ({wit}) "
                                                "| `int32` element index overflows past 2^31 elements before `sizeof(T)` widening "
                                                "| Fix: compute `(int64_t)row * stride` (or `tl.int64`) in 64-bit arithmetic."
                                            ),
                                        )
                                    )
                if op.startswith("mad.wide.") and len(st.operands) >= 4:
                    for r64_next in _REG_TOKEN_RE.findall(st.operands[3]):
                        worklist.append(r64_next)
                continue

            if op.startswith(
                (
                    "add.s64",
                    "add.u64",
                    "sub.s64",
                    "sub.u64",
                    "mul.lo.s64",
                    "mul.lo.u64",
                    "mad.lo.s64",
                    "mad.lo.u64",
                    "shl.b64",
                    "or.b64",
                    "mov.u64",
                    "mov.b64",
                    "mov.s64",
                    "cvta.to.global.u64",
                )
            ):
                for opnd in st.operands[1:]:
                    for sub_reg in _REG_TOKEN_RE.findall(opnd):
                        if sub_reg.startswith("%rd"):
                            worklist.append(sub_reg)

    return findings, z3_used

"""PTX-level symbolic 64-bit offset & Lachesis CFG sync safety verifier package."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

from evolith.formal.ptx.offsets import _audit_kernel_64bit_offsets
from evolith.formal.ptx.parser import (
    _ADDR_SIZE_RE,
    _TARGET_RE,
    _VERSION_RE,
    PtxHazardKind,
    PtxModuleSignature,
    PtxSafetyFinding,
    PtxSafetyReport,
    _build_defs_map,
    _extract_ptx_kernels,
    inspect_ptx_module_signature,
)
from evolith.formal.ptx.sync_pdl import _audit_kernel_sync_discipline
from evolith.formal.ptx.write_confinement import (
    canonicalize_output_param_grant,
    format_canonical_output_param_grant,
    is_output_param_grant_subsumed,
)
from evolith.formal.smt import find_z3_binary, strip_cpp_comments


def audit_ptx_safety(
    ptx_source: str,
    *,
    use_z3: bool = True,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
    check_before_thread_sync_fence: bool = True,
    fail_closed_unmodeled: bool = False,
    require_explicit_fp_rounding: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> PtxSafetyReport:
    """Audit compiled NVIDIA PTX assembly for 64-bit offset overflows & Lachesis CFG sync hazards.

    Address-window calibration regimes (`[Evolith-PTX-01]`):
      - Default unbounded host launch (`max_row_bound=4_194_304`, `max_stride_bound=1_048_576`,
        up to `2^42` elements): flags 32-bit `mul.lo.{s32,u32}` global-offset calculations that can
        wrap past `2^31` / `2^32` elements unless bounded by host launch preconditions (`9/13`
        proved Lachesis kernels pass without host bounds, including `sealkv-reduce`; `4/13` —
        `fa4-1cta`, `fa4-clc-causal`, `fi-routing-dsv3`, `te-fused-adam` — require `Pre` bounds).
      - Host `Pre`-bounded launch (e.g. Lachesis `Pre` `max_row_bound=4096`, `max_stride_bound=4096`):
        certifies `13/13` proved Lachesis kernels overflow-free with base-parameter grants. Dynamic
        descriptor indexing in `te-fused-adam` requires a whole-parameter grant. Enforces CFG sync, TMA `E-reacquire` /
        `D-TXP` (`152/152` incremental twin detections), and write-confinement rules.
    """
    clean = strip_cpp_comments(ptx_source)
    tm = _TARGET_RE.search(clean)
    vm = _VERSION_RE.search(clean)
    am = _ADDR_SIZE_RE.search(clean)
    target_arch = tm.group(1) if tm else ""
    ptx_ver = vm.group(1) if vm else ""
    addr_size = int(am.group(1)) if am else 64
    kernels = _extract_ptx_kernels(clean)

    z3_bin: str | None = None
    if use_z3:
        z3_bin = find_z3_binary(which_fn=which_fn) if which_fn is not None else find_z3_binary()

    allowed_out_set: frozenset[str] | None = (
        frozenset(
            format_canonical_output_param_grant(str(p))
            for p in allowed_output_params
            if str(p).strip()
        )
        if allowed_output_params is not None
        else None
    )
    allowed_out_base_set: frozenset[str] = (
        frozenset(
            base
            for p in allowed_out_set
            if (base := canonicalize_output_param_grant(p)[0])
        )
        if allowed_out_set
        else frozenset()
    )

    all_findings: list[PtxSafetyFinding] = []
    all_unmodeled: list[str] = []
    total_unmarked_fp = 0
    total_const_approx = 0
    total_nondet_fp_atomic = 0
    write_roots_by_kernel: dict[str, tuple[str, ...]] = {}
    any_z3_used = False

    if not kernels:
        if fail_closed_unmodeled:
            all_unmodeled.append("module:zero_entry_kernels")
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-09",
                    hazard_kind=PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
                    kernel_name="<module>",
                    lineno=1,
                    instruction="<no .entry kernel>",
                    witness="PTX module decoded 0 `.entry` kernels under `fail_closed_unmodeled=True`",
                    message=(
                        "[Evolith-PTX-09] `<module>`:1: PTX text contains zero `.entry` kernels "
                        "| empty, device-function-only, or truncated PTX cannot be certified SAFE under `fail_closed_unmodeled` "
                        "| Fix: pass complete compiled `.ptx` containing at least one `.entry` kernel."
                    ),
                )
            )
        if allowed_out_set is not None:
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-13",
                    hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                    kernel_name="<module>",
                    lineno=1,
                    instruction="<no .entry kernel>",
                    witness=(
                        f"PTX module contains 0 `.entry` kernels while `allowed_output_params={sorted(allowed_out_set)}` is active"
                    ),
                    message=(
                        f"[Evolith-PTX-13] `<module>`:1: PTX text contains zero `.entry` kernel entrypoints "
                        f"under active `allowed_output_params={sorted(allowed_out_set)}` write-confinement contract "
                        "| comment-only (`// no kernel`), header-only, or `.func`-only PTX cannot attest write-set confinement (`AGENTS.md`) "
                        "| Fix: supply compiled `.ptx` containing the target `.entry` kernel(s)."
                    ),
                )
            )
    elif allowed_out_set and not any(bool(allowed_out_base_set & set(k.params)) for k in kernels):
        all_findings.append(
            PtxSafetyFinding(
                rule_id="Evolith-PTX-13",
                hazard_kind=PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,
                kernel_name=kernels[0].name,
                lineno=kernels[0].start_line,
                instruction=f".entry {kernels[0].name}",
                witness=(
                    f"audited `.entry` signature(s) {[list(k.params) for k in kernels]} declare none of "
                    f"trusted `allowed_output_params={sorted(allowed_out_set)}`"
                ),
                message=(
                    f"[Evolith-PTX-13] `{kernels[0].name}`:{kernels[0].start_line}: PTX `.entry` parameter list(s) "
                    f"declare none of trusted `allowed_output_params={sorted(allowed_out_set)}` "
                    "| decoy or unrelated no-op `.entry` stubs cannot satisfy the target kernel's write-confinement contract "
                    "| Fix: attach compiled `.ptx` for the actual kernel declaring the trusted output parameter(s)."
                ),
            )
        )

    if addr_size != 64:
        all_unmodeled.append(f"module:.address_size={addr_size}")
        if fail_closed_unmodeled:
            all_findings.append(
                PtxSafetyFinding(
                    rule_id="Evolith-PTX-09",
                    hazard_kind=PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,
                    kernel_name="<module>",
                    lineno=1,
                    instruction=f".address_size {addr_size}",
                    witness=f"module `.address_size {addr_size}` != 64",
                    message=(
                        f"[Evolith-PTX-09] `<module>`:1: refused `.address_size {addr_size}` "
                        "| 64-bit HBM address-window safety proofs require `.address_size 64` (Lachesis Front/Prog.lean) "
                        "| Fix: compile PTX in 64-bit address mode (`.address_size 64`)."
                    ),
                )
            )

    for k in kernels:
        defs_all = _build_defs_map(k.stmts)
        off_findings, k_z3 = _audit_kernel_64bit_offsets(
            k,
            defs_all=defs_all,
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            z3_bin=z3_bin,
        )
        any_z3_used = any_z3_used or k_z3
        all_findings.extend(off_findings)
        (
            sync_findings,
            k_unmodeled,
            k_unmarked_fp,
            k_const_approx,
            k_nondet_atomic,
            k_write_roots,
        ) = _audit_kernel_sync_discipline(
            k,
            defs_all=defs_all,
            check_before_thread_sync_fence=check_before_thread_sync_fence,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
            allowed_output_params=allowed_out_set,
        )
        all_findings.extend(sync_findings)
        all_unmodeled.extend(k_unmodeled)
        total_unmarked_fp += k_unmarked_fp
        total_const_approx += k_const_approx
        total_nondet_fp_atomic += k_nondet_atomic
        write_roots_by_kernel[k.name] = k_write_roots

    return PtxSafetyReport(
        passed=(len(all_findings) == 0),
        target_arch=target_arch,
        ptx_version=ptx_ver,
        address_size=addr_size,
        kernels_audited=tuple(k.name for k in kernels),
        z3_used=any_z3_used,
        unmodeled_constructs=tuple(all_unmodeled),
        unmarked_fp_rounding_sites=total_unmarked_fp,
        constant_folded_approx_sites=total_const_approx,
        nondeterministic_fp_atomic_sites=total_nondet_fp_atomic,
        global_write_roots=write_roots_by_kernel,
        findings=tuple(all_findings),
    )


__all__ = [
    "PtxHazardKind",
    "PtxModuleSignature",
    "PtxSafetyFinding",
    "PtxSafetyReport",
    "audit_ptx_safety",
    "canonicalize_output_param_grant",
    "format_canonical_output_param_grant",
    "inspect_ptx_module_signature",
    "is_output_param_grant_subsumed",
]

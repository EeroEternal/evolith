"""Hardware-orthogonal compiler register/spill auditing & pipeline priors (`evolith.core`).

Connects `evolith.hardware` (`AcceleratorSpec.microarch`), `evolith.model_families`
(`ModelFamilySpec.attention_geometry`), and `evolith.core.topology` (`PrecisionTrack`)
to enforce local-memory zero-spill gates and select architecture- & head-dimension-accurate
register-recycling strategies without hardcoding SM120 assumptions onto `TMEM` (`sm_100`)
or `SAIL` (`ppu_zw810e`) targets.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from evolith.core.topology import PrecisionTrack
from evolith.hardware import AcceleratorSpec, resolve_accelerator_by_arch
from evolith.model_families import ModelFamilySpec

REGISTER_RECYCLING_PRIORS_CATALOG: dict[str, str] = {
    "within_gemm1_rz_zero_c": (
        "Use hardware `RZ` zero-accumulator predicates (`c_zero`) on the first K-tile of QK/GEMM1 "
        "instead of a 64-op register zero-initialization loop; safe at 0B spill even on wide "
        "D=128/256 FP8/BF16 kernels where O_regs + Q_regs + V_regs approach the 240-reg cap."
    ),
    "subtile_score_slot_recycling": (
        "Keep full-tile online reduction statistics (N128 row_max/row_sum), pack one narrow "
        "sub-tile slot (N64, e.g. NVFP4 D<=128 where live regs stay <=168), and overwrite dead "
        "FP32 score registers with next tile's GEMM1 before GEMM2; do NOT apply cross-PV score "
        "holding when wide-D FP8/BF16 operands push live registers past `setmaxnreg` (240)."
    ),
    "mla_kv_rope_register_prefetch": (
        "In MLA / compressed-KV prefill (e.g. DSV4 d_nope=448, d_rope=64), prefetch the compact "
        "kv_rope slice into tile-local registers ahead of block-scaled qk_nope MMAs and release "
        "the IO gather barrier immediately after xv_nope so IO warps overlap tile ci+2 gather."
    ),
    "reverse_traversal_prologue_mask_peel": (
        "Traverse sequence/candidate tiles from high to low so only the prologue frontier tile "
        "requires causal/tail bounds masking; keep the `#pragma unroll 1` steady-state loop "
        "100% predicate-free and peel a separate final drain tile."
    ),
    "algebraic_coord_over_identity_tensor": (
        "Reconstruct logical (row, col) coordinates directly via bitwise shifts on "
        "(lane_id, frag_idx) instead of keeping a CuTe `identity_tensor` live across the loop."
    ),
    "compile_time_aux_output_elision": (
        "Specialize optional auxiliary outputs (such as `return_lse=False`) at compile time "
        "to eliminate dead epilogue registers and global memory stores on inference paths."
    ),
    "tmem_double_buffered_accumulators": (
        "Stage MMA accumulators in dedicated Tensor Memory (`TMEM` via `tcgen05`) to decouple "
        "accumulator capacity from per-thread general-purpose registers."
    ),
    "ozaki_bf16_split_mma": (
        "Exploit BF16/FP4 matrix engines via error-free Ozaki slice splitting while keeping "
        "per-thread accumulator slices within register-file bounds."
    ),
}

SM120_REGISTER_RECYCLING_PRIORS: tuple[tuple[str, str], ...] = tuple(
    (key, REGISTER_RECYCLING_PRIORS_CATALOG[key])
    for key in (
        "subtile_score_slot_recycling",
        "within_gemm1_rz_zero_c",
        "mla_kv_rope_register_prefetch",
        "reverse_traversal_prologue_mask_peel",
        "algebraic_coord_over_identity_tensor",
        "compile_time_aux_output_elision",
    )
)

_ENTRY_RE = re.compile(
    r"ptxas info\s*:\s*Compiling entry function '([^']+)' for '([^']+)'"
)
_PROPS_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
_USED_RE = re.compile(
    r"ptxas info\s*:\s*Used\s+(\d+)\s+registers(?:,\s*used\s+\d+\s+barriers)?(?:,\s*(\d+)\s+bytes smem)?"
)


def _coerce_hardware(hardware: AcceleratorSpec | str | None) -> AcceleratorSpec | None:
    if hardware is None:
        return None
    if isinstance(hardware, AcceleratorSpec):
        return hardware
    try:
        return resolve_accelerator_by_arch(hardware)
    except KeyError:
        return None


class KernelRegisterAudit(BaseModel):
    """Static compiler register, shared-memory, and local-spill profile for one GPU kernel."""

    kernel_name: str
    arch_tag: str = "sm120"
    regs_per_thread: int = Field(ge=0)
    threads_per_cta: int = Field(default=384, ge=1)
    warpgroup_reg_overrides: tuple[tuple[int, int], ...] = ()
    sm_register_capacity: int = Field(default=65536, ge=1)
    spill_stores_bytes: int = Field(default=0, ge=0)
    spill_loads_bytes: int = Field(default=0, ge=0)
    stack_frame_bytes: int = Field(default=0, ge=0)
    shared_mem_bytes: int = Field(default=0, ge=0)
    has_sequential_dual_mma: bool = False

    def cta_register_footprint(self) -> int:
        """Return total 32-bit registers reserved on an SM by one CTA."""
        if self.warpgroup_reg_overrides:
            return sum(int(threads) * int(regs) for threads, regs in self.warpgroup_reg_overrides)
        return int(self.threads_per_cta) * int(self.regs_per_thread)

    def register_occupancy_ratio(self) -> float:
        """Fraction of per-SM 32-bit register capacity consumed by one CTA."""
        return self.cta_register_footprint() / float(self.sm_register_capacity)

    def total_spill_bytes(self) -> int:
        return int(self.spill_stores_bytes + self.spill_loads_bytes + self.stack_frame_bytes)

    def has_local_memory_spill(self) -> bool:
        return self.total_spill_bytes() > 0

    def resolved_hardware(self) -> AcceleratorSpec | None:
        return _coerce_hardware(self.arch_tag)

    def needs_register_recycling(self, *, high_watermark: float = 0.85) -> bool:
        """True when a spill-free dual-MMA kernel is pinned against a non-TMEM register ceiling."""
        hw = self.resolved_hardware()
        if hw is not None and hw.microarch.has_tensor_memory:
            return False
        return (
            not self.has_local_memory_spill()
            and self.register_occupancy_ratio() >= high_watermark
            and self.has_sequential_dual_mma
        )


def parse_ptxas_verbose_log(
    log_text: str,
    *,
    default_arch: str = "sm120",
    threads_per_cta: int = 384,
    sm_register_capacity: int | None = None,
    has_sequential_dual_mma: bool = False,
    hardware: AcceleratorSpec | str | None = None,
) -> tuple[KernelRegisterAudit, ...]:
    """Parse `nvcc --ptxas-options=-v` / CuTe-DSL `ptxas info` output into structured audits."""
    hw_default = _coerce_hardware(hardware) or _coerce_hardware(default_arch)
    base_arch = hw_default.arch if hw_default is not None and hardware is not None else default_arch
    audits: list[KernelRegisterAudit] = []
    cur_name: str | None = None
    cur_arch = base_arch
    cur_stack = 0
    cur_spill_st = 0
    cur_spill_ld = 0

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        m_entry = _ENTRY_RE.search(line)
        if m_entry:
            cur_name = m_entry.group(1)
            cur_arch = m_entry.group(2)
            cur_stack = 0
            cur_spill_st = 0
            cur_spill_ld = 0
            continue

        m_props = _PROPS_RE.search(line)
        if m_props and cur_name is not None:
            cur_stack = int(m_props.group(1))
            cur_spill_st = int(m_props.group(2))
            cur_spill_ld = int(m_props.group(3))
            continue

        m_used = _USED_RE.search(line)
        if m_used and cur_name is not None:
            regs = int(m_used.group(1))
            smem = int(m_used.group(2)) if m_used.group(2) is not None else 0
            entry_hw = _coerce_hardware(cur_arch) or hw_default
            eff_cap = (
                sm_register_capacity
                if sm_register_capacity is not None
                else (entry_hw.microarch.regs_per_sm if entry_hw is not None else 65536)
            )
            audits.append(
                KernelRegisterAudit(
                    kernel_name=cur_name,
                    arch_tag=cur_arch,
                    regs_per_thread=regs,
                    threads_per_cta=threads_per_cta,
                    sm_register_capacity=eff_cap,
                    spill_stores_bytes=cur_spill_st,
                    spill_loads_bytes=cur_spill_ld,
                    stack_frame_bytes=cur_stack,
                    shared_mem_bytes=smem,
                    has_sequential_dual_mma=has_sequential_dual_mma,
                )
            )
            cur_name = None

    return tuple(audits)


def evaluate_register_spill_gate(
    audits: Sequence[KernelRegisterAudit],
    *,
    max_spill_bytes: int = 0,
) -> tuple[bool, tuple[str, ...]]:
    """Enforce zero (or bounded) local-memory register spills and SM register capacity."""
    reasons: list[str] = []
    for audit in audits:
        spill = audit.total_spill_bytes()
        if spill > max_spill_bytes:
            reasons.append(
                f"kernel `{audit.kernel_name}` incurred local-memory register spill "
                f"(stack={audit.stack_frame_bytes}B, spill_stores={audit.spill_stores_bytes}B, "
                f"spill_loads={audit.spill_loads_bytes}B > cap {max_spill_bytes}B)"
            )
        cta_regs = audit.cta_register_footprint()
        if cta_regs > audit.sm_register_capacity:
            reasons.append(
                f"kernel `{audit.kernel_name}` CTA register footprint {cta_regs} "
                f"exceeds SM register capacity {audit.sm_register_capacity}"
            )
    return (len(reasons) == 0), tuple(reasons)


class DynamicSetmaxnregPoolAudit(BaseModel):
    """Lachesis-derived (`SURFACE.md` `registerPool`, `T169`/`T1353`) warpgroup register-pool audit."""

    kernel_name: str
    threads_per_cta: int = Field(ge=1)
    entry_maxnreg: int | None = None
    inc_targets: tuple[int, ...] = ()
    dec_targets: tuple[int, ...] = ()
    passed: bool
    violations: tuple[str, ...] = ()


def evaluate_setmaxnreg_pool_conservation(
    kernel_name: str,
    *,
    threads_per_cta: int,
    entry_maxnreg: int | None,
    inc_targets: Sequence[int],
    dec_targets: Sequence[int],
) -> DynamicSetmaxnregPoolAudit:
    """Check dynamic `setmaxnreg.{inc,dec}` directives & CTA register-pool deadlock freedom.

    Implements three Lachesis silicon-calibrated invariants (PTX ISA 9.4 S:46443-46475):
    1. Explicit `.maxnreg r` directive is mandatory whenever `setmaxnreg` appears (`T1353`:
       omitting `.maxnreg` lets `ptxas` silently drop `setmaxnreg` when occupancy hints change).
    2. Every target register count must lie in `[24, 256]` and be a multiple of `8` (S:46459-46460).
    3. For block size `b = threads_per_cta`, warpgroup width `w = min(b, 128)`, and minimum reachable
       register floor `m = min({r} union dec_targets union inc_targets)`, every `n` in `inc_targets`
       must satisfy `w * n + (b - w) * m <= b * r`; otherwise no combination of peer warpgroup `.dec`
       releases can satisfy `.inc n` and the SM hangs (`T169`).
    """
    inc_tup = tuple(int(x) for x in inc_targets)
    dec_tup = tuple(int(x) for x in dec_targets)
    all_counts = inc_tup + dec_tup
    if not all_counts:
        return DynamicSetmaxnregPoolAudit(
            kernel_name=kernel_name,
            threads_per_cta=threads_per_cta,
            entry_maxnreg=entry_maxnreg,
            inc_targets=inc_tup,
            dec_targets=dec_tup,
            passed=True,
        )

    violations: list[str] = []
    for n in all_counts:
        if n < 24 or n > 256 or (n % 8) != 0:
            violations.append(
                f"[Evolith-PTX-08] `{kernel_name}` executes `setmaxnreg` with illegal count `{n}` "
                "| PTX ISA S:46459-46460 requires `setmaxnreg` counts in `[24, 256]` aligned to 8 registers "
                "| Fix: round `setmaxnreg` target to an 8-register multiple within `[24, 256]`."
            )

    if entry_maxnreg is None:
        violations.append(
            f"[Evolith-PTX-08] `{kernel_name}` executes `setmaxnreg` without an explicit `.maxnreg <r>` entry directive "
            "| `ptxas` silently ignores `setmaxnreg` when `.maxnreg` is omitted and `.minnctapersm` changes (Lachesis T1353) "
            "| Fix: declare `.maxnreg <initial_regs>` in the PTX `.entry` header (or `--maxrregcount` / `__launch_bounds__`)."
        )
    else:
        b = int(threads_per_cta)
        r = int(entry_maxnreg)
        w = min(b, 128)
        m = min((r, *all_counts))
        pool_budget = b * r
        for n in inc_tup:
            required = w * n + (b - w) * m
            if required > pool_budget:
                violations.append(
                    f"[Evolith-PTX-08] `{kernel_name}` `setmaxnreg.inc {n}` exceeds CTA dynamic register pool "
                    f"(`{w}*{n} + ({b}-{w})*{m} = {required} > {b}*{r} = {pool_budget}`) "
                    "| no combination of peer warpgroup `setmaxnreg.dec` releases can satisfy `.inc` -> SM hardware hang (Lachesis T169) "
                    f"| Fix: lower `setmaxnreg.inc` target, deepen peer `setmaxnreg.dec` below `{m}`, or raise `.maxnreg` above `{r}`."
                )

    return DynamicSetmaxnregPoolAudit(
        kernel_name=kernel_name,
        threads_per_cta=threads_per_cta,
        entry_maxnreg=entry_maxnreg,
        inc_targets=inc_tup,
        dec_targets=dec_tup,
        passed=(len(violations) == 0),
        violations=tuple(violations),
    )


def recommend_attention_register_strategy(
    hardware: AcceleratorSpec | str,
    model_family: ModelFamilySpec,
    *,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    operand_bits: int = 8,
) -> tuple[str, ...]:
    """Select spill-safe register-recycling priors for `(hardware × model_family × precision)`."""
    hw = _coerce_hardware(hardware)
    if hw is None:
        raise KeyError(f"Unknown hardware profile or arch {hardware!r}")

    if hw.microarch.has_tensor_memory:
        return ("tmem_double_buffered_accumulators", "compile_time_aux_output_elision")

    if hw.microarch.mma_execution_model == "sail_matrix_ozaki":
        return tuple(hw.microarch.pipeline_priors)

    geom = model_family.attention_geometry
    recs: list[str] = []
    if geom.has_compressed_kv_latent and geom.qk_rope_head_dim > 0:
        recs.append("mla_kv_rope_register_prefetch")

    if (
        precision_track == PrecisionTrack.CALIBRATED_LOSSY
        and operand_bits <= 4
        and geom.v_head_dim <= 128
    ):
        recs.append("subtile_score_slot_recycling")
    else:
        recs.append("within_gemm1_rz_zero_c")

    recs.extend(
        (
            "reverse_traversal_prologue_mask_peel",
            "algebraic_coord_over_identity_tensor",
            "compile_time_aux_output_elision",
        )
    )
    return tuple(dict.fromkeys(recs))


def format_register_wall_guidance(
    audits: Sequence[KernelRegisterAudit],
    *,
    high_watermark: float = 0.85,
    hardware: AcceleratorSpec | str | None = None,
    model_family: ModelFamilySpec | None = None,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
) -> tuple[str, ...]:
    """Emit architecture- & model-aware proposer reflection diagnostics on register saturation."""
    notes: list[str] = []
    hw_override = _coerce_hardware(hardware)
    flagged = [a for a in audits if a.needs_register_recycling(high_watermark=high_watermark)]
    spilled = [a for a in audits if a.has_local_memory_spill()]

    for sp in spilled:
        notes.append(
            f"[Register Spill Alert] `{sp.kernel_name}` spilled "
            f"{sp.spill_stores_bytes}B stores / {sp.spill_loads_bytes}B loads "
            f"({sp.stack_frame_bytes}B stack) at {sp.regs_per_thread} regs/thread -> "
            "shrink live accumulator/operand ranges or replace addressable Python lists/arrays "
            "across dynamic loops with scalar SSA registers."
        )

    if flagged:
        eff_hw = hw_override or flagged[0].resolved_hardware()
        arch_label = eff_hw.arch.upper().replace("_", "") if eff_hw is not None else "SM120"
        mma_desc = (
            eff_hw.microarch.mma_execution_model
            if eff_hw is not None
            else "synchronous warp MMA"
        )
        summary = ", ".join(
            f"`{a.kernel_name}` ({a.cta_register_footprint()}/{a.sm_register_capacity} regs = "
            f"{a.register_occupancy_ratio():.1%})"
            for a in flagged
        )
        if eff_hw is not None and model_family is not None:
            priors = recommend_attention_register_strategy(
                eff_hw,
                model_family,
                precision_track=precision_track,
                operand_bits=4 if precision_track == PrecisionTrack.CALIBRATED_LOSSY else 8,
            )
            prior_text = " + ".join(f"`{p}`" for p in priors[:3])
        else:
            prior_text = (
                "`within_gemm1_rz_zero_c` (wide D>=128 FP8/BF16) or "
                "`subtile_score_slot_recycling` (narrow NVFP4 D<=128) + "
                "`reverse_traversal_prologue_mask_peel`"
            )
        notes.append(
            f"[{arch_label} Register-Wall Pipeline Hint] {summary} is register-saturated on "
            f"`{mma_desc}` without room for a second full accumulator buffer -> apply {prior_text}."
        )

    return tuple(notes)

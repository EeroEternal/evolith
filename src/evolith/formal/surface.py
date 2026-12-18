"""Machine-Audited Formal Trust Surface & Directional Departure Ledger (`SURFACE.md` Bridge).

Implements Lachesis's `SURFACE.md` + `trusted.txt` discipline for `evolith.formal`:
1. Classifies every static/SMT/certificate rule's relationship to real GPU silicon and PTX ISA 9.4
   into an explicit direction (`stricter`, `looser`, `both`, or `open_corner`):
   - `stricter`: sound over-approximation (may reject complex dynamic idioms, never silently blesses races within its domain);
   - `looser`: relies on an explicit compiler/hardware premise (e.g., `ptxas` faithfully lowers `.rn` / barriers);
   - `both`: over-approximates control flow while relying on bounded host preconditions (`max_row_bound`);
   - `open_corner`: explicitly recorded capability gap / unmodeled hardware corner (never claimed as proved).
2. `audit_formal_surface_completeness()` deterministically verifies that 100% of `PtxHazardKind`
   members in `evolith.formal.ptx_safety` are documented in `FORMAL_SURFACE_LEDGER` (`[Evolith-Surf-01]`).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from evolith.formal.ptx_safety import PtxHazardKind


class FormalDepartureDirection(StrEnum):
    STRICTER = "stricter"
    LOOSER = "looser"
    BOTH = "both"
    OPEN_CORNER = "open_corner"


class FormalSurfaceEntry(BaseModel):
    """One audited row in Evolith's formal verification trust surface."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    direction: FormalDepartureDirection
    hazard_kinds: tuple[PtxHazardKind, ...] = ()
    citations: tuple[str, ...] = Field(min_length=1)
    premise_or_abstraction: str
    capability_boundary: str


class FormalSurfaceAuditReport(BaseModel):
    """Completeness & consistency verdict over `FORMAL_SURFACE_LEDGER`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    entries_checked: int
    covered_ptx_hazards: tuple[str, ...]
    open_corners: tuple[str, ...]
    violations: tuple[str, ...] = ()


FORMAL_SURFACE_LEDGER: tuple[FormalSurfaceEntry, ...] = (
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-01",
        direction=FormalDepartureDirection.BOTH,
        hazard_kinds=(PtxHazardKind.TRUNCATED_32BIT_GLOBAL_OFFSET,),
        citations=("FA4-#3166", "Liger-#1570", "Z3-QF_BV"),
        premise_or_abstraction=(
            "Multi-definition backward register slice + Z3 QF_BV 64-bit bitvector witness within "
            "`max_row_bound` x `max_stride_bound` (< 48 GiB HBM)."
        ),
        capability_boundary=(
            "Bounds direct `.param` / `%ctaid` 32-bit truncating multiplications into `.global` "
            "dereferences; indirect pointer tables loaded from global memory are outside QF_BV slice."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-02",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(
            PtxHazardKind.UNPREDICATED_MBARRIER_INIT,
            PtxHazardKind.ELECT_SYNC_MISSING_WARP_BARRIER,
            PtxHazardKind.BULK_OR_ASYNC_SHARED_MISSING_FENCE,
            PtxHazardKind.TCGEN05_MISSING_WAIT,
        ),
        citations=("S:41399-41404", "E1-wld", "E-tcld-wld", "FA4-#3197", "FA4-#3260"),
        premise_or_abstraction=(
            "3-valued single-lane leader predicate polarity lattice (`at_most_one_true` / "
            "`at_most_one_false` / `unknown`) + path-correlated CFG forward `may-reach` fixpoint."
        ),
        capability_boundary=(
            "Intra-thread CFG dominance of `fence.proxy.async` / `tcgen05.wait::{ld,st}` / WAR register "
            "anti-dependencies; inter-warpgroup handoffs rely on explicit `mbarrier` / `bar` edges."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-03",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.TCGEN05_MISSING_THREAD_SYNC_FENCE,),
        citations=("S:41262-41263", "S:45044-45062", "E-tc-before", "T359", "T839"),
        premise_or_abstraction=(
            "Requires unpredicated `tcgen05.fence::before_thread_sync` between `tcgen05.{wait::ld,wait::st,alloc}` "
            "and cross-thread barrier handoff (`mbarrier.arrive`, `bar.*`)."
        ),
        capability_boundary=(
            "Eliminates reliance on `ptxas` scoreboard placement (`CO`), since `tcgen05.wait::ld` emits "
            "no SASS instruction on Blackwell."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-04",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.UNPREDICATED_TMA_BULK_TENSOR_STORE,),
        citations=("E3-lane0st", "T846", "T1385"),
        premise_or_abstraction=(
            "Requires polarity-verified single-lane `elect.sync` guard (rejecting `%laneid == 0` peel traps "
            "and inverted `@%p_elect bra` branches) on `cp.async.bulk.tensor.*.global.shared`."
        ),
        capability_boundary=(
            "Checks warp-level single-issuer election; cross-warp disjoint tile coordinates remain a host/tile contract."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-05",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.WAIT_GROUP_READ_MISSING_PROXY_FENCE,),
        citations=("S:23095-23100", "S:7343-7356", "E-px-read", "D69"),
        premise_or_abstraction=(
            "Requires unpredicated `fence.proxy.async.shared::cta` on every CFG path from "
            "`cp.async.bulk.wait_group.read` to `st.shared` or barrier handback."
        ),
        capability_boundary="Models `.read` lack of implicit generic-async proxy visibility.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-06",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.DIVERGENT_BRA_UNI_OR_UNPREDICATED_CLC,),
        citations=("S:30500-30512", "T1286", "E4-clcpred", "CUTLASS-#3937"),
        premise_or_abstraction=(
            "Rejects `.uni` branches tainted by `%tid.*`/`%laneid`/`elect.sync` and verifies CFG/predicate "
            "provenance of `clusterlaunchcontrol.query_cancel.get_first_ctaid` against matching `is_canceled`."
        ),
        capability_boundary="Syntactic data-dependency taint + forward CFG `.b128` handle provenance.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-07",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.PDL_POST_TRIGGER_GLOBAL_READ,),
        citations=("T888", "L042", "T893", "T1024"),
        premise_or_abstraction=(
            "Bans non-`.nc` `ld.global` reachable on CFG after `griddepcontrol.launch_dependents`."
        ),
        capability_boundary=(
            "Covers single-kernel prerequisite post-trigger global reads; cross-grid buffer disjointness "
            "still requires host launch isolation."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-08",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.SETMAXNREG_POOL_OR_DIRECTIVE_HAZARD,),
        citations=("S:46464-46475", "S:49041-49049", "T1353", "T169", "D55"),
        premise_or_abstraction=(
            "Enforces explicit `.maxnreg` entry directive, 8-register step alignment, `[24, 256]` range, "
            "and closed-form CTA pool conservation `w*n + (b-w)*m <= b*r` (`w = min(b, 128)`)."
        ),
        capability_boundary="Assumes `.maxnreg` upper-bounds compiled entry register allocation (`D55`).",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-09",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.REFUSED_UNMODELED_PTX_CONSTRUCT,),
        citations=("Lachesis-SURFACE.md:435-447",),
        premise_or_abstraction=(
            "Fail-closed refusal by name (`tensormap.replace`, `st.async`, `multimem.*`, `.sync_restrict`, "
            "indirect `call`, `.address_size != 64`, or 0 `.entry` kernels) when `fail_closed_unmodeled=True`."
        ),
        capability_boundary="Explicit capability refusal rather than silent `passed=True`.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-10",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.UNMARKED_FLOAT_ROUNDING_CONTRACTION,),
        citations=("S:11663-11897", "E-mark-rn", "T914", "T916", "T1555"),
        premise_or_abstraction=(
            "Flags `add`/`sub`/`mul` floating-point instructions lacking explicit `.rn`/`.rz`/`.rm`/`.rp` "
            "rounding modifiers when `require_explicit_fp_rounding=True`."
        ),
        capability_boundary=(
            "Note `ptxas 12.9-13.0` compiler bug `T1555` on `.f32x2` ignores `--fmad=false`; requires `ptxas >= 13.1`."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-11",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.TMA_RING_REACQUIRE_OR_PIECEWISE_TX_HAZARD,),
        citations=("S:7324-7365", "S:29944-29968", "E-reacquire", "D-TXP", "T1318"),
        premise_or_abstraction=(
            "Requires every cyclic `cp.async.bulk...mbarrier::complete_tx` loop to re-acquire `[FULL]` "
            "across all warp lanes before refilling, and bans intra-phase `expect_tx` updates after a copy is in flight."
        ),
        capability_boundary="Normalizes `[base + const_offset]` shared mbarrier aliases across single-def arithmetic.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-12",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.BATCH_INVARIANCE_APPROX_FOLD_OR_FP_ATOMIC,),
        citations=("T909", "T1363", "FA4-Invariance.lean:15-16"),
        premise_or_abstraction=(
            "Flags compile-time constant operands into `.approx` transcendentals (`ptxas` folds 1 ULP away "
            "from runtime `MUFU`) and schedule-nondeterministic `.global` FP `atom`/`red` reductions."
        ),
        capability_boundary="Enforced in bitwise batch-invariance mode (`require_explicit_fp_rounding=True`).",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-13",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.GLOBAL_WRITE_OUTSIDE_DECLARED_OUTPUTS,),
        citations=("Router-Theorem.lean:105-108", "SealKV-Theorem.lean:62-64"),
        premise_or_abstraction=(
            "Traces all 64-bit pointer definitions backward from `.global` stores, atomics, reductions, "
            "and TMA bulk stores to verify every root belongs to `allowed_output_params` (`confined`)."
        ),
        capability_boundary=(
            "Confines base pointer / struct-field `.param` roots; intra-buffer slice bounds are paired "
            "with `[Evolith-PTX-01]` + runtime SplitMix64 canary redzones."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-14",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.VACUOUS_NO_REACHABLE_KERNEL_EXIT,),
        citations=("Lachesis-README.md:13-16", "FA4-Realize.lean"),
        premise_or_abstraction=(
            "Verifies via CFG BFS that entry statement 0 can reach at least one normal `ret`/`exit` node."
        ),
        capability_boundary=(
            "Rules out unconditional spin-hangs and `trap`-only kernels; data-dependent loop termination "
            "still relies on bounded step / residency premises."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-15",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(PtxHazardKind.CLC_ASYNC_RESPONSE_OR_WEAK_MBARRIER_INVAL,),
        citations=(
            "S:30336-30379",
            "S:7099-7119",
            "S:28749-28750",
            "S:29197-29209",
            "D-Q1",
            "T825",
            "T1039",
        ),
        premise_or_abstraction=(
            "Verifies retry-loop acquiring `mbarrier.{try_wait,test_wait}` before reading/overwriting CLC "
            "`try_cancel` response buffers, before multicast CTA exit, and before weak `mbarrier.inval`; "
            "bans post-failure `try_cancel` re-issue and plain `st.shared` overwrites of live mbarriers."
        ),
        capability_boundary=(
            "Intra-entry CFG + normalized `[base + const]` shared slot aliasing; dynamic runtime shared-memory "
            "pointer tables remain subject to runtime Compute Sanitizer / canary validation."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-04",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("Lachesis-DETAILS.md:54-70", "SealKV-Theorem.lean:13-36", "Higham-3.1"),
        premise_or_abstraction=(
            "Exact rational (`Fraction`) condition-scaled bound `|cand - exact| <= eps*A + delta*M + floor`, "
            "failing closed on `NaN`, negative tolerances, or binary64 `Inf` product/sum overflows."
        ),
        capability_boundary="Applies to bounded finite operands (`Values`).",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-05",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("S:13540-13542", "S:12212-12213", "Router-Theorem.lean:110-141", "T1556"),
        premise_or_abstraction=(
            "Two-stage factored grouped Top-K MoE router verifier: tight `2^-11 * |tanh(0.5*x)|` + FP32 FMA "
            "envelope, `[0, num_experts)` ID bounds, finite group sums, and exact `+0 > -0` lower-index tie-break."
        ),
        capability_boundary="Checks token-level routing functional contract; downstream permutation kernels are separate.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-06",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("SealKV-Theorem.lean:13-69", "SealKV-Sample.lean:14-150", "S:13457-13458"),
        premise_or_abstraction=(
            "80-digit `Decimal` two-stage split-KV online-softmax / LSE merge verifier (`epsO(k_eff)` with "
            "`ex2.approx` 2-ULP + `rcp.rn` + output cast `b` and `effective_higham_summand_count` anti-padding)."
        ),
        capability_boundary=(
            "Certifies the Stage-2 split-KV merge over Stage-1 partial `(LSE, O)` or `(m, l, O)` tensors; "
            "Stage-1 intra-tile attention accuracy is audited separately via `[Evolith-TL-04]`."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-07",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("FA4-Theorem.lean:5-54", "FA4-Output-Statement.lean", "FA4Clc-Theorem.lean:36-60"),
        premise_or_abstraction=(
            "Recompute unmasked f16 or right-aligned causal bf16 FA4 output and LSE from 128-wide rows "
            "with exact score ticks, subnormal charges and a 100-digit Decimal reference."
        ),
        capability_boundary=(
            "Checks supplied rows only. Assumes the decoded f32 scale includes log2(e). "
            "Does not establish sample provenance, launch safety or Lean equivalence."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-08",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("FA4-Theorem.lean:5-54", "FA4Clc-Theorem.lean:95-110"),
        premise_or_abstraction=(
            "Controller reconstructs fresh inputs and contiguous GQA groups for four queries per head "
            "from a callable in the digest-checked XEngine archive or its pinned EvoKernels wheel."
        ),
        capability_boundary=(
            "Depends on a trusted host, image and probe process. Does not attest arbitrary Python "
            "or establish which kernel ran inside a model benchmark."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-09",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("FA4-Invariance.lean:5-14",),
        premise_or_abstraction=(
            "Compare O and LSE bit patterns across repeated, paired and reordered CUDA calls."
        ),
        capability_boundary=(
            "One generated workload per execution. BF16, GQA and position changes are empirical extensions."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-10",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("FA4Clc-Theorem.lean:95-110",),
        premise_or_abstraction=(
            "Verify Qwen3 prefill and cached decode with per-layer CUDA events and greedy token parity."
        ),
        capability_boundary=(
            "One offline prompt in a trusted process. No throughput or service deployment claim."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-TL-11",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("AdamW-Output.lean:7-43", "AdamW-Output-Estimate.lean:30-70"),
        premise_or_abstraction=(
            "Propagate per-operation FP32 radii for AdamW and coupled L2, checking p, m and v."
        ),
        capability_boundary=(
            "Sampled numerical check for the specified FMA order and host corrections only."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-Cert-01..03",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("Lachesis-Tools-Cert.lean:7-41",),
        premise_or_abstraction=(
            "Separates untrusted protocol state search from SHA-256-sealed step-semantics replay "
            "(`admits_safe_run` with unweakened Ring-0 guards vs `not_safe_counterexample`)."
        ),
        capability_boundary="Covers finite-step protocol traces over Evolith's runtime state ledgers.",
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-Drift-01..04",
        direction=FormalDepartureDirection.STRICTER,
        hazard_kinds=(),
        citations=("FA4-Invariance.lean:15-16", "Higham-3.1", "PR-154-Round6-Drift"),
        premise_or_abstraction=(
            "Auto-extracts `@triton.jit` reduction layout, transitive helper calls, and accumulator widths, "
            "cross-validates AST claims against compiled `.ptx` specializations (FP atomics & MMA widths), "
            "and resolves writable ABI `.param` grants strictly from the frozen incumbent signature."
        ),
        capability_boundary=(
            "Covers `@triton.jit`/`@triton.autotune` AST + compiled `.ptx` modules; dynamic Python metaprogramming "
            "outside `ast.parse` requires compiled `.ptx` verification (`require_compiled_ptx=True`)."
        ),
    ),
    FormalSurfaceEntry(
        rule_id="Evolith-PTX-LB-GAP",
        direction=FormalDepartureDirection.OPEN_CORNER,
        hazard_kinds=(),
        citations=("Lachesis-DETAILS.md:172", "Lachesis-SURFACE.md"),
        premise_or_abstraction=(
            "Known open hardware/model corner: faults reachable solely via speculative load-buffering cycles "
            "on B300 and fine-grained intra-allocation runtime aliasing are not proved statically."
        ),
        capability_boundary=(
            "Mitigated in Evolith by pairing static PTX gates with SplitMix64 canary redzones, Compute Sanitizer, "
            "and 3-round interleaved cold-container AB/BA GPU verification."
        ),
    ),
)


def audit_formal_surface_completeness(
    entries: Sequence[FormalSurfaceEntry] = FORMAL_SURFACE_LEDGER,
) -> FormalSurfaceAuditReport:
    """Verify every `PtxHazardKind` is documented in `FORMAL_SURFACE_LEDGER` (`[Evolith-Surf-01]`)."""
    violations: list[str] = []
    seen_ids: set[str] = set()
    covered_hazards: set[PtxHazardKind] = set()
    open_corners: list[str] = []

    for entry in entries:
        if entry.rule_id in seen_ids:
            violations.append(
                f"[Evolith-Surf-01] Duplicate formal surface rule_id `{entry.rule_id}` "
                "| ambiguous departure ledger entry "
                "| Fix: keep exactly one canonical `FormalSurfaceEntry` per `rule_id`."
            )
        seen_ids.add(entry.rule_id)
        if not entry.premise_or_abstraction.strip() or not entry.capability_boundary.strip():
            violations.append(
                f"[Evolith-Surf-01] Surface entry `{entry.rule_id}` has empty premise or capability boundary "
                "| silent assumptions violate AGENTS.md explicit capability boundary rule "
                "| Fix: document both `premise_or_abstraction` and `capability_boundary`."
            )
        if entry.direction == FormalDepartureDirection.OPEN_CORNER:
            open_corners.append(entry.rule_id)
        covered_hazards.update(entry.hazard_kinds)

    all_hazards = set(PtxHazardKind)
    missing_hazards = sorted(h.value for h in (all_hazards - covered_hazards))
    if missing_hazards:
        violations.append(
            f"[Evolith-Surf-01] `PtxHazardKind` member(s) {missing_hazards} missing from `FORMAL_SURFACE_LEDGER` "
            "| every PTX static check must declare its soundness direction (`stricter`/`looser`/`both`) and boundary "
            "| Fix: register the new `PtxHazardKind` in `src/evolith/formal/surface.py`."
        )

    if not open_corners:
        violations.append(
            "[Evolith-Surf-01] `FORMAL_SURFACE_LEDGER` declares zero `open_corner` entries "
            "| omitting known static analysis limits overclaims formal completeness (`AGENTS.md`) "
            "| Fix: retain explicit `open_corner` entries for unmodeled hardware/aliasing corners."
        )

    return FormalSurfaceAuditReport(
        passed=(len(violations) == 0),
        entries_checked=len(entries),
        covered_ptx_hazards=tuple(sorted(h.value for h in covered_hazards)),
        open_corners=tuple(open_corners),
        violations=tuple(violations),
    )

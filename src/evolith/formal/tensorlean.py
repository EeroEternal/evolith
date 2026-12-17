"""Upstream-Faithful TensorLean 5-Tuple Spec Bridge, Auto-`spec_layout` & Proof Verifier.

Aligns `evolith.formal` with upstream `TensorLean` (`Spec/SpecDefinition.lean`, `ProofCore.lean`,
and `TensorLean.proof/tools/verify.py`, Apache-2.0, arXiv:2612.05654) while keeping capability
boundaries strictly explicit (`AGENTS.md`):

1. **Ring-0 Immutable Mathematical Contract (`TensorLeanFiveTupleSpec`, `[Evolith-TL-01]`)**:
   - Separates invariant mathematical semantics (`requires` / `Pre`, `spec_math` / `f_math`,
     `spec_mut` / `f_machine`, `spec_tol`) from physical tensor storage (`spec_layout` / `Layout`).
   - `verify_ring0_spec_immutability` hashes the four Ring-0 mathematical fields so candidate
     evolutions may freely specialize tile/shared/register `spec_layout` while any attempt to
     weaken `requires`, alter `spec_math`/`spec_mut`, or widen `spec_tol` fails closed.
2. **Automatic `spec_layout` Lowering from `KernelDslTemplate` (`emit_tensorlean_spec_module`)**:
   - Eliminates manual `spec_layout` boilerplate (51%–76% of human specification effort) by
     emitting structured Lean 4 `Spec.KernelSpec` + `Layout` definitions directly from
     `KernelDslTemplate` metadata (`Triton`, `CuTe-DSL`, `TileLang`).
3. **Release-Boundary & `lake build` Certificate Verifier (`verify_tensorlean_proof_bundle`, `[Evolith-TL-02]`)**:
   - Enforces zero `sorry`/`admit`/`sorryAx`/`Smt.trust`, zero forbidden private-engine imports
     (`Check`, `HB`, `DLF`, `DRF`, `Alias`, `ErrorBound`, `Smt`), valid local imports, unbroken
     `include_str` PTX bindings, and byte-exact SHA-256 parity against the candidate's `.ptx`.
   - Reports explicit assurance tiers: `MECHANIZED_LEAN4_PROVED` ONLY when `lake build` executes
     and exits `0`, vs `STATIC_RELEASE_BOUNDARY_VERIFIED` when audited statically without `lake`.
4. **Inductive Error-Envelope Precision Classifier (`classify_precision_track_from_spec_tol`, `[Evolith-TL-03]`)**:
   - Uses Higham §3.1 unit-roundoff accumulation bounds (`gamma_k = k*u / (1 - k*u)`) to classify
     `spec_tol` deterministically into `PrecisionTrack.LOSSLESS` vs `PrecisionTrack.CALIBRATED_LOSSY`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.dsl_templates import KernelDslTemplate
from evolith.core.topology import PrecisionTrack

_FORBIDDEN_IMPORTS_RE = re.compile(
    r"^\s*import\s+(Check|ErrorBound|HB|DLF|DRF|Alias|Smt)\b",
    re.MULTILINE,
)
_FORBIDDEN_TOKENS_RE = re.compile(r"\b(sorry|admit|sorryAx|Smt\.trust)\b")
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_IMPORT_LINE_RE = re.compile(r"^\s*import\s+([^\s]+)", re.MULTILINE)
_INCLUDE_STR_RE = re.compile(r'include_str\s+"([^"]+)"')

_EXTERNAL_LEAN_PREFIXES: frozenset[str] = frozenset(
    {
        "PtxSem",
        "PtxSemSemantics",
        "Spec",
        "Reconstruct",
        "Frontend",
        "Mathlib",
        "Std",
        "Init",
        "Lean",
        "Batteries",
        "ProofCore",
        "CUDA",
        "Triton",
        "CuTe",
        "FlashAttention",
        "FlashAttention3",
        "FlashAttention4",
        "DeepGemm",
    }
)

# IEEE / TensorCore unit roundoff `u` (`2^-p`) per storage/compute format:
_UNIT_ROUNDOFF: dict[str, float] = {
    "fp64": 2.0**-53,
    "fp32": 2.0**-24,
    "tf32": 2.0**-11,
    "fp16": 2.0**-11,
    "bf16": 2.0**-8,
    "fp8_e4m3": 2.0**-4,
    "fp8_e5m2": 2.0**-3,
    "nvfp4_e2m1": 2.0**-2,
}


class TensorLeanToleranceSpec(BaseModel):
    """Inductive floating-point round-off & propagation envelope (`spec_tol`)."""

    model_config = ConfigDict(frozen=True)

    dtype: Literal[
        "fp64", "fp32", "tf32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1"
    ] = "bf16"
    accumulate_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    output_dtype: Literal[
        "fp64", "fp32", "tf32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1"
    ] | None = None
    quantization_origin: Literal["post_hoc_downcast", "native_checkpoint"] = (
        "post_hoc_downcast"
    )
    reduction_depth: int = Field(default=128, ge=1)
    max_rel_err: float = Field(default=2.0**-7, ge=0.0)
    max_abs_err: float = Field(default=1e-3, ge=0.0)


class TensorLeanFiveTupleSpec(BaseModel):
    """TensorLean 5-tuple kernel contract (`Pre`, `f_math`, `f_machine`, `Layout`, `spec_tol`)."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    namespace: str = "Evolith.ZStep"
    symbolic_dims: tuple[str, ...] = ()
    in_type_decl: str
    out_type_decl: str = "Unit"
    state_type_decl: str = "Unit"
    requires_lean: str = "fun _ _ => True"
    spec_math_lean: str = "fun _ _ => ()"
    spec_mut_lean: str = "fun s _ => s"
    spec_layout_lean: str | None = None
    spec_tol: TensorLeanToleranceSpec = Field(default_factory=TensorLeanToleranceSpec)

    def compute_ring0_math_sha256(self) -> str:
        """Hash ONLY Ring-0 invariant math fields (`requires`, `spec_math`, `spec_mut`, `spec_tol`).

        `spec_layout_lean` is intentionally excluded so candidate kernels can evolve physical
        tiling/shared-memory layouts while preserving exact mathematical equivalence.
        """
        tol_dict: dict[str, Any] = {
            "dtype": self.spec_tol.dtype,
            "accumulate_dtype": self.spec_tol.accumulate_dtype,
            "reduction_depth": self.spec_tol.reduction_depth,
            "max_rel_err": self.spec_tol.max_rel_err,
            "max_abs_err": self.spec_tol.max_abs_err,
        }
        if self.spec_tol.output_dtype is not None:
            tol_dict["output_dtype"] = self.spec_tol.output_dtype
        if self.spec_tol.quantization_origin != "post_hoc_downcast":
            tol_dict["quantization_origin"] = self.spec_tol.quantization_origin

        raw_obj: dict[str, Any] = {
            "spec_id": self.spec_id,
            "in_type_decl": self.in_type_decl,
            "out_type_decl": self.out_type_decl,
            "state_type_decl": self.state_type_decl,
            "requires_lean": self.requires_lean.strip(),
            "spec_math_lean": self.spec_math_lean.strip(),
            "spec_mut_lean": self.spec_mut_lean.strip(),
            "spec_tol": tol_dict,
        }
        if self.symbolic_dims:
            raw_obj["symbolic_dims"] = list(self.symbolic_dims)
        payload = json.dumps(raw_obj, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class TensorLeanProofVerificationReport(BaseModel):
    """Verification receipt for a TensorLean proof bundle (`Goal.lean` + bound `.ptx`)."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    assurance_tier: Literal[
        "MECHANIZED_LEAN4_PROVED",
        "STATIC_RELEASE_BOUNDARY_VERIFIED",
        "REJECTED",
    ]
    goal_modules: tuple[str, ...] = ()
    bound_ptx_files: tuple[str, ...] = ()
    bound_ptx_sha256: dict[str, str] = Field(default_factory=dict)
    ring0_math_sha256: str = ""
    lake_invoked: bool = False
    violations: tuple[str, ...] = ()


def verify_ring0_spec_immutability(
    incumbent_spec: TensorLeanFiveTupleSpec,
    candidate_spec: TensorLeanFiveTupleSpec,
) -> tuple[bool, str | None]:
    """Ensure a candidate specialization changed at most `spec_layout_lean` (`[Evolith-TL-01]`)."""
    inc_hash = incumbent_spec.compute_ring0_math_sha256()
    cand_hash = candidate_spec.compute_ring0_math_sha256()
    if inc_hash != cand_hash:
        return (
            False,
            f"[Evolith-TL-01] Candidate mutated Ring-0 TensorLean mathematical specification "
            f"`{incumbent_spec.spec_id}` (incumbent sha256={inc_hash[:12]} != candidate sha256={cand_hash[:12]}) "
            "| `requires`, `spec_math`, `spec_mut`, and `spec_tol` are trusted Ring-0 infrastructure "
            "| Fix: keep mathematical specification & tolerance frozen; modify only `spec_layout_lean` or PTX.",
        )
    return True, None


def derive_spec_layout_from_dsl_template(template: KernelDslTemplate) -> str:
    """Auto-synthesize a structured Lean 4 `Layout` descriptor from `KernelDslTemplate`."""
    safe_id = re.sub(r"[^A-Za-z0-9_]", "_", template.template_id)
    return "\n".join(
        [
            f"/-- Auto-derived physical tensor & resource layout from `{template.template_id}` ({template.backend.value}). -/",
            f"def layout_{safe_id} : LayoutDescriptor := {{",
            f'  backend := "{template.backend.value}",',
            f'  arch := "{template.arch_tag}",',
            f'  opFamily := "{template.target_op_family}",',
            f"  maxRegsPerThread := {template.max_registers_per_thread},",
            f"  maxSharedMemBytes := {template.max_shared_mem_bytes},",
            f"  maxSpillBytes := {template.max_spill_bytes},",
            "  rowMajorContiguous := true",
            "}",
        ]
    )


def emit_tensorlean_spec_module(
    spec: TensorLeanFiveTupleSpec,
    *,
    dsl_template: KernelDslTemplate | None = None,
) -> str:
    """Render an upstream-compatible Lean 4 `Spec.KernelSpec` module."""
    safe_id = re.sub(r"[^A-Za-z0-9_]", "_", spec.spec_id)
    layout_block = spec.spec_layout_lean
    if layout_block is None and dsl_template is not None:
        layout_block = derive_spec_layout_from_dsl_template(dsl_template)

    lines = [
        "import Spec",
        "",
        f"/-! Auto-generated Evolith × TensorLean 5-tuple specification for `{spec.spec_id}`.",
        f"    Ring-0 Math SHA-256: `{spec.compute_ring0_math_sha256()}`",
        f"    Tolerance (`spec_tol`): dtype={spec.spec_tol.dtype}, "
        f"accum={spec.spec_tol.accumulate_dtype}, max_rel={spec.spec_tol.max_rel_err}, "
        f"max_abs={spec.spec_tol.max_abs_err}",
        "-/",
        "",
        "noncomputable section",
        "",
        f"namespace {spec.namespace}",
        "",
        "open Spec",
        "",
    ]
    layout_lean_expr = "none"
    if layout_block:
        lines.extend([layout_block.rstrip(), ""])
        m_def = re.search(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\b", layout_block)
        if m_def is not None:
            layout_lean_expr = f"some {m_def.group(1)}"
        else:
            layout_lean_expr = f"some ({layout_block.strip()})"
    lines.extend(
        [
            f"def spec_{safe_id} : KernelSpec ({spec.in_type_decl}) ({spec.out_type_decl}) ({spec.state_type_decl}) where",
            f"  Pre := {spec.requires_lean}",
            f"  f_machine := {spec.spec_mut_lean}",
            f"  f_math := {spec.spec_math_lean}",
            f"  Layout := {layout_lean_expr}",
            "",
            f"end {spec.namespace}",
            "",
        ]
    )
    return "\n".join(lines)


def effective_higham_summand_count(
    weights: Sequence[float],
    values: Sequence[float],
    *,
    unit_roundoff: float = 2.0**-24,
) -> int:
    """Count effective floating-point reduction steps, excluding zero and sub-ULP dust padding.

    Zero products (`w_j * v_j == 0`) add `+ 0.0` with zero rounding error, and dust terms smaller
    than `0.5 * u_acc * max_i |w_i * v_i|` can cross an accumulator half-ULP boundary at most
    `ceil(sum_dust / (0.5 * u_acc * max_prod))` times across any summation tree.
    """
    prods: list[float] = []
    for w_el, v_el in zip(weights, values, strict=True):
        if not (isinstance(w_el, (int, float)) and isinstance(v_el, (int, float))):
            return max(1, len(values))
        fw, fv = float(w_el), float(v_el)
        if not (math.isfinite(fw) and math.isfinite(fv)):
            return max(1, len(values))
        p = abs(fw * fv)
        if not math.isfinite(p):
            return max(1, len(values))
        if p > 0.0:
            prods.append(p)
    if not prods:
        return 1
    max_p = max(prods)
    half_ulp = 0.5 * unit_roundoff * max_p
    if half_ulp <= 0.0 or not math.isfinite(half_ulp):
        return len(prods)
    sig_count = 0
    dust_count = 0
    dust_sum = 0.0
    for p in prods:
        if p >= half_ulp:
            sig_count += 1
        else:
            dust_count += 1
            dust_sum += p
    dust_steps = min(dust_count, math.ceil(dust_sum / half_ulp)) if dust_sum > 0.0 else 0
    return max(1, sig_count + dust_steps)


def higham_gamma(reduction_depth: int, unit_roundoff: float) -> float:
    """Compute Higham §3.1 `gamma_k = (k * u) / (1 - k * u)` worst-case FP roundoff factor."""
    ku = float(reduction_depth) * unit_roundoff
    if ku >= 0.5:
        return 1.0
    return ku / (1.0 - ku)


def classify_precision_track_from_spec_tol(
    tol: TensorLeanToleranceSpec,
) -> tuple[PrecisionTrack, str]:
    """Classify `TensorLeanToleranceSpec` into `LOSSLESS` vs `CALIBRATED_LOSSY` (`[Evolith-TL-03]`)."""
    sub_bf16 = {"fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1", "tf32"}
    if tol.dtype in sub_bf16 and tol.quantization_origin != "native_checkpoint":
        return (
            PrecisionTrack.CALIBRATED_LOSSY,
            f"[Evolith-TL-03] `spec_tol.dtype={tol.dtype}` uses post-hoc sub-BF16/TF32 quantization "
            "-> routed to `PrecisionTrack.CALIBRATED_LOSSY`.",
        )
    eff_out_dtype = tol.output_dtype or ("bf16" if tol.dtype in sub_bf16 else tol.dtype)
    u_out = _UNIT_ROUNDOFF[eff_out_dtype]
    u_acc = _UNIT_ROUNDOFF[tol.accumulate_dtype]
    # Output cast roundoff `u_out` + FP32/FP16 reduction roundoff `gamma_k(u_acc)` with 2x FMA slack:
    lossless_rel_ceiling = 2.0 * (u_out + higham_gamma(tol.reduction_depth, u_acc))
    if tol.max_rel_err <= lossless_rel_ceiling:
        return (
            PrecisionTrack.LOSSLESS,
            f"spec_tol.max_rel_err={tol.max_rel_err:.6g} <= associative envelope {lossless_rel_ceiling:.6g} "
            f"(dtype={tol.dtype}, origin={tol.quantization_origin}, out={eff_out_dtype})",
        )
    return (
        PrecisionTrack.CALIBRATED_LOSSY,
        f"[Evolith-TL-03] `spec_tol.max_rel_err={tol.max_rel_err:.6g}` exceeds lossless `{tol.dtype}` "
        f"reordering envelope `{lossless_rel_ceiling:.6g}` -> routed to `PrecisionTrack.CALIBRATED_LOSSY`.",
    )


def _strip_lean_comments(source: str) -> str:
    """Strip nested Lean 4 `/- ... -/` block comments and `--` line comments."""
    out: list[str] = []
    i = 0
    n = len(source)
    depth = 0
    while i < n:
        if i + 1 < n and source[i] == "/" and source[i + 1] == "-":
            depth += 1
            i += 2
            continue
        if depth > 0 and i + 1 < n and source[i] == "-" and source[i + 1] == "/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(source[i])
        elif source[i] == "\n":
            out.append("\n")
        i += 1
    return _LINE_COMMENT_RE.sub("", "".join(out))


def verify_tensorlean_proof_bundle(
    proof_root: Path,
    *,
    expected_ptx_sha256: str | None = None,
    ring0_spec: TensorLeanFiveTupleSpec | None = None,
    run_lake_build: bool = False,
    require_mechanized_lake: bool = False,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> TensorLeanProofVerificationReport:
    """Audit a TensorLean proof tree against release boundaries and optional `lake build`."""
    violations: list[str] = []
    if not proof_root.is_dir():
        return TensorLeanProofVerificationReport(
            passed=False,
            assurance_tier="REJECTED",
            violations=(
                f"[Evolith-TL-02] TensorLean proof root `{proof_root}` does not exist "
                "| missing proof directory | Fix: provide a valid proof directory containing `Goal.lean`.",
            ),
        )

    lean_files = sorted(p for p in proof_root.rglob("*.lean") if ".lake" not in p.parts)
    goal_files = [p for p in lean_files if p.name == "Goal.lean"]
    if not goal_files:
        violations.append(
            f"[Evolith-TL-02] No `Goal.lean` module found under `{proof_root}` "
            "| TensorLean proof bundles require at least one `Goal.lean` theorem entrypoint "
            "| Fix: export `Goal.lean` referencing the verified `.ptx` artifact."
        )

    bound_ptx_hashes: dict[str, str] = {}
    expected_ring0_sha = (
        ring0_spec.compute_ring0_math_sha256() if ring0_spec is not None else ""
    )
    ring0_comment_re = re.compile(r"Ring-0 Math SHA-256:\s*`([0-9a-f]{64})`")
    for lf in lean_files:
        raw = lf.read_text(encoding="utf-8", errors="replace")
        rel = lf.relative_to(proof_root).as_posix()
        if expected_ring0_sha:
            for m_sha in ring0_comment_re.finditer(raw):
                if m_sha.group(1) != expected_ring0_sha:
                    violations.append(
                        f"[Evolith-TL-01] `{rel}` binds Ring-0 Math SHA-256 `{m_sha.group(1)[:12]}` "
                        f"!= expected `{expected_ring0_sha[:12]}` (`{ring0_spec.spec_id if ring0_spec else ''}`) "
                        "| proof bundle attempted to mutate or swap the frozen Ring-0 mathematical spec "
                        "| Fix: keep the canonical Ring-0 specification intact."
                    )
        stripped = _strip_lean_comments(raw)

        bad_imp = _FORBIDDEN_IMPORTS_RE.search(stripped)
        if bad_imp is not None:
            violations.append(
                f"[Evolith-TL-02] `{rel}` imports forbidden non-kernel module `{bad_imp.group(1)}` "
                "| proofs must check against `ProofCore` alone without private `Check`/`HB`/`Smt` trust "
                "| Fix: reconstruct proof using `ProofCore` certificate tactics."
            )
        bad_tok = _FORBIDDEN_TOKENS_RE.search(stripped)
        if bad_tok is not None:
            violations.append(
                f"[Evolith-TL-02] `{rel}` contains unsound axiom/escape token `{bad_tok.group(1)}` "
                "| `sorry`, `admit`, `sorryAx`, and `Smt.trust` invalidate formal soundness "
                "| Fix: discharge all proof obligations without `sorry` or `Smt.trust`."
            )

        for m_imp in _IMPORT_LINE_RE.finditer(stripped[:65536]):
            mod = m_imp.group(1).replace("«", "").replace("»", "")
            parts = mod.split(".")
            if parts[0] in _EXTERNAL_LEAN_PREFIXES:
                continue
            if not proof_root.joinpath(*parts).with_suffix(".lean").is_file():
                violations.append(
                    f"[Evolith-TL-02] `{rel}` has unresolved local import `import {mod}` "
                    "| missing local Lean dependency | Fix: include all local proof modules in bundle."
                )

        for m_inc in _INCLUDE_STR_RE.finditer(stripped):
            inc_rel = m_inc.group(1)
            target_path = (lf.parent / inc_rel).resolve()
            if not target_path.is_file():
                violations.append(
                    f"[Evolith-TL-02] `{rel}` has broken `include_str \"{inc_rel}\"` "
                    "| referenced PTX artifact missing | Fix: place compiled `.ptx` at the `include_str` path."
                )
            elif target_path.suffix == ".ptx":
                sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
                bound_ptx_hashes[inc_rel] = sha

    if expected_ptx_sha256 is not None:
        if not bound_ptx_hashes:
            violations.append(
                "[Evolith-TL-02] Proof bundle has zero `include_str \"...ptx\"` bindings "
                "| cannot bind proof to candidate `.ptx` artifact "
                "| Fix: bind candidate `.ptx` via `include_str` in the Lean proof."
            )
        elif expected_ptx_sha256 not in bound_ptx_hashes.values():
            violations.append(
                f"[Evolith-TL-02] Candidate PTX sha256 `{expected_ptx_sha256[:16]}` does not match "
                f"any proof-bound PTX `{list(bound_ptx_hashes.values())}` "
                "| stale proof replay across mutated PTX is forbidden "
                "| Fix: re-verify and export proof against the exact compiled `.ptx`."
            )

    goal_mods = tuple(
        ".".join(g.relative_to(proof_root).with_suffix("").parts) for g in goal_files
    )
    ring0_sha = ring0_spec.compute_ring0_math_sha256() if ring0_spec is not None else ""

    if violations:
        return TensorLeanProofVerificationReport(
            passed=False,
            assurance_tier="REJECTED",
            goal_modules=goal_mods,
            bound_ptx_files=tuple(sorted(bound_ptx_hashes)),
            bound_ptx_sha256=bound_ptx_hashes,
            ring0_math_sha256=ring0_sha,
            lake_invoked=False,
            violations=tuple(violations),
        )

    lake_bin = which_fn("lake")
    if require_mechanized_lake and not lake_bin:
        return TensorLeanProofVerificationReport(
            passed=False,
            assurance_tier="REJECTED",
            goal_modules=goal_mods,
            bound_ptx_files=tuple(sorted(bound_ptx_hashes)),
            bound_ptx_sha256=bound_ptx_hashes,
            ring0_math_sha256=ring0_sha,
            lake_invoked=False,
            violations=(
                "[Evolith-TL-02] `require_mechanized_lake=True` but Lean 4 `lake` binary is not installed "
                "| mechanized kernel proof checking cannot be attested without `lake` "
                "| Fix: install Lean 4 toolchain (`elan`/`lake`) or use static release-boundary tier.",
            ),
        )

    if (run_lake_build or require_mechanized_lake) and lake_bin:
        proc = run_fn(
            [lake_bin, "build", *goal_mods],
            cwd=proof_root,
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
            return TensorLeanProofVerificationReport(
                passed=False,
                assurance_tier="REJECTED",
                goal_modules=goal_mods,
                bound_ptx_files=tuple(sorted(bound_ptx_hashes)),
                bound_ptx_sha256=bound_ptx_hashes,
                ring0_math_sha256=ring0_sha,
                lake_invoked=True,
                violations=(
                    f"[Evolith-TL-02] `lake build {' '.join(goal_mods)}` failed (exit {proc.returncode}): {err_tail}",
                ),
            )
        return TensorLeanProofVerificationReport(
            passed=True,
            assurance_tier="MECHANIZED_LEAN4_PROVED",
            goal_modules=goal_mods,
            bound_ptx_files=tuple(sorted(bound_ptx_hashes)),
            bound_ptx_sha256=bound_ptx_hashes,
            ring0_math_sha256=ring0_sha,
            lake_invoked=True,
            violations=(),
        )

    return TensorLeanProofVerificationReport(
        passed=True,
        assurance_tier="STATIC_RELEASE_BOUNDARY_VERIFIED",
        goal_modules=goal_mods,
        bound_ptx_files=tuple(sorted(bound_ptx_hashes)),
        bound_ptx_sha256=bound_ptx_hashes,
        ring0_math_sha256=ring0_sha,
        lake_invoked=False,
        violations=(),
    )


class ConditionScaledErrorReport(BaseModel):
    """Lachesis/Higham condition-number-aware weighted-sum error evaluation (`[Evolith-TL-04]`).

    Bounds `|cand - exact| <= eps * A + delta * M + subnormal_floor`, where `A = sum_j |w_j * v_j|`
    is the un-cancelled magnitude sum and `M = max_j |v_j|` is peak operand magnitude (`DETAILS.md`
    `errorO`, `SealKV/Theorem.lean`). Avoids false rejections when signed terms cancel (`A >> |O|`)
    while enforcing tight unit-roundoff bounds on un-cancelled outputs.
    """

    model_config = ConfigDict(frozen=True)

    passed: bool
    candidate_value: float
    exact_value: float
    abs_error: float
    magnitude_sum: float
    max_term_magnitude: float
    condition_number: float
    allowed_bound: float
    bound_utilization: float
    naive_rel_error_vs_output: float
    diagnostic: str | None = None


def _fraction_to_float_saturating(val_q: Fraction, f64_max_q: Fraction) -> float:
    """Convert an exact `Fraction` to binary64 `float` without raising `OverflowError`."""
    if val_q > f64_max_q:
        return math.inf
    if val_q < -f64_max_q:
        return -math.inf
    return float(val_q)


def evaluate_condition_scaled_error_bound(
    candidate_value: float,
    weights: Sequence[float],
    values: Sequence[float],
    *,
    eps_rel_mag: float | None = None,
    delta_max_val: float = 0.0,
    subnormal_floor: float = 2.0**-25,
    spec_tol: TensorLeanToleranceSpec | None = None,
    context_label: str = "weighted_reduction",
) -> ConditionScaledErrorReport:
    """Evaluate `candidate_value` against exact `sum_j w_j * v_j` using condition-scaled bounds.

    Uses exact rational (`Fraction`) reference accumulation so intermediate binary64 overflow
    or `NaN` comparisons (`NaN > NaN == False`, `inf > inf == False`) can never pass silently.
    """
    if len(weights) != len(values):
        raise ValueError(
            f"weights length ({len(weights)}) != values length ({len(values)})"
        )

    if eps_rel_mag is not None:
        eff_eps = float(eps_rel_mag)
    elif spec_tol is not None:
        eff_out = spec_tol.output_dtype or spec_tol.dtype
        u_out = _UNIT_ROUNDOFF[eff_out]
        u_acc = _UNIT_ROUNDOFF[spec_tol.accumulate_dtype]
        eff_steps = effective_higham_summand_count(weights, values, unit_roundoff=u_acc)
        eff_eps = 3.0 * u_out + higham_gamma(max(eff_steps, spec_tol.reduction_depth), u_acc)
    else:
        u_acc_def = _UNIT_ROUNDOFF["fp32"]
        eff_steps = effective_higham_summand_count(weights, values, unit_roundoff=u_acc_def)
        eff_eps = 3.0 * _UNIT_ROUNDOFF["fp16"] + higham_gamma(eff_steps, u_acc_def)

    eff_delta = float(delta_max_val)
    eff_floor = float(subnormal_floor)

    # 1. Fail-closed parameter validation (reject NaN, Inf, or negative error parameters):
    for param_name, param_val in (
        ("eps_rel_mag", eff_eps),
        ("delta_max_val", eff_delta),
        ("subnormal_floor", eff_floor),
    ):
        if not (math.isfinite(param_val) and param_val >= 0.0):
            return ConditionScaledErrorReport(
                passed=False,
                candidate_value=float(candidate_value),
                exact_value=math.nan,
                abs_error=math.inf,
                magnitude_sum=math.nan,
                max_term_magnitude=math.nan,
                condition_number=math.inf,
                allowed_bound=math.nan,
                bound_utilization=math.inf,
                naive_rel_error_vs_output=math.inf,
                diagnostic=(
                    f"[Evolith-TL-04] `{context_label}` received invalid tolerance parameter "
                    f"`{param_name}={param_val}` "
                    "| non-finite (`NaN`/`Inf`) or negative tolerance parameters invalidate numerical gates "
                    "| Fix: pass finite non-negative float tolerances (`>= 0.0`)."
                ),
            )

    # 2. Fail-closed operand finiteness & binary64 product/sum overflow check, plus exact rational sum:
    exact_q = Fraction(0)
    mag_sum_q = Fraction(0)
    max_term_q = Fraction(0)
    f64_max_q = Fraction(sys.float_info.max)

    for idx, (raw_w, raw_v) in enumerate(zip(weights, values, strict=True)):
        w = float(raw_w)
        v = float(raw_v)
        if not (math.isfinite(w) and math.isfinite(v)):
            return ConditionScaledErrorReport(
                passed=False,
                candidate_value=float(candidate_value),
                exact_value=math.nan,
                abs_error=math.inf,
                magnitude_sum=math.nan,
                max_term_magnitude=math.nan,
                condition_number=math.inf,
                allowed_bound=math.nan,
                bound_utilization=math.inf,
                naive_rel_error_vs_output=math.inf,
                diagnostic=(
                    f"[Evolith-TL-04] `{context_label}` input operand at index {idx} is non-finite "
                    f"(weight={w}, value={v}) "
                    "| `NaN`/`Inf` reference operands violate Lachesis `Values` finite-input premise "
                    "| Fix: supply finite floating-point reference weights and values."
                ),
            )
        if not math.isfinite(w * v):
            return ConditionScaledErrorReport(
                passed=False,
                candidate_value=float(candidate_value),
                exact_value=math.inf,
                abs_error=math.inf,
                magnitude_sum=math.inf,
                max_term_magnitude=abs(v),
                condition_number=math.inf,
                allowed_bound=math.inf,
                bound_utilization=math.inf,
                naive_rel_error_vs_output=math.inf,
                diagnostic=(
                    f"[Evolith-TL-04] `{context_label}` product `weight[{idx}] * value[{idx}]` "
                    f"({w:.6g} * {v:.6g}) overflowed finite binary64 range "
                    "| overflowed `Inf` magnitude sums cannot authorize finite or infinite outputs "
                    "| Fix: keep operand magnitudes within bounded contract domain (`Values`)."
                ),
            )
        wq = Fraction(w)
        vq = Fraction(v)
        pq = wq * vq
        exact_q += pq
        mag_sum_q += abs(pq)
        if abs(vq) > max_term_q:
            max_term_q = abs(vq)

    allowed_q = (
        Fraction(eff_eps) * mag_sum_q
        + Fraction(eff_delta) * max_term_q
        + Fraction(eff_floor)
    )

    if abs(exact_q) > f64_max_q or mag_sum_q > f64_max_q or allowed_q > f64_max_q:
        return ConditionScaledErrorReport(
            passed=False,
            candidate_value=float(candidate_value),
            exact_value=math.inf if exact_q >= 0 else -math.inf,
            abs_error=math.inf,
            magnitude_sum=math.inf,
            max_term_magnitude=float(max_term_q),
            condition_number=math.inf,
            allowed_bound=math.inf,
            bound_utilization=math.inf,
            naive_rel_error_vs_output=math.inf,
            diagnostic=(
                f"[Evolith-TL-04] `{context_label}` reference magnitude sum or error bound "
                "overflowed finite IEEE-754 binary64 range "
                "| infinite error envelopes vacuously pass arbitrary outputs if unguarded "
                "| Fix: bound reduction inputs within finite IEEE range."
            ),
        )

    exact_val = float(exact_q)
    mag_sum = float(mag_sum_q)
    max_term = float(max_term_q)
    allowed = float(allowed_q)
    denom_out = max(abs(exact_val), 1e-30)
    cond_num = mag_sum / denom_out if mag_sum > 0.0 else 1.0

    cand_f = float(candidate_value)
    if not math.isfinite(cand_f):
        return ConditionScaledErrorReport(
            passed=False,
            candidate_value=cand_f,
            exact_value=exact_val,
            abs_error=math.inf,
            magnitude_sum=mag_sum,
            max_term_magnitude=max_term,
            condition_number=cond_num,
            allowed_bound=allowed,
            bound_utilization=math.inf,
            naive_rel_error_vs_output=math.inf,
            diagnostic=(
                f"[Evolith-TL-04] `{context_label}` emitted non-finite output `{cand_f}` "
                f"(exact={exact_val:.6g}, A={mag_sum:.6g}) "
                "| non-finite NaN/Inf output violates Ring-0 numerical finiteness contract "
                "| Fix: guard `-inf` masked tiles and accumulate reductions in FP32."
            ),
        )

    abs_err_q = abs(Fraction(cand_f) - exact_q)
    abs_err = _fraction_to_float_saturating(abs_err_q, f64_max_q)
    naive_rel = abs_err / denom_out if math.isfinite(abs_err) else math.inf
    util = (
        _fraction_to_float_saturating(abs_err_q / allowed_q, f64_max_q)
        if allowed_q > 0
        else (0.0 if abs_err_q == 0 else math.inf)
    )

    # Negated positive check (`not (... <= ...)`) guarantees fail-closed behavior under all edge cases:
    if not (math.isfinite(abs_err) and math.isfinite(allowed) and abs_err_q <= allowed_q):
        return ConditionScaledErrorReport(
            passed=False,
            candidate_value=cand_f,
            exact_value=exact_val,
            abs_error=abs_err,
            magnitude_sum=mag_sum,
            max_term_magnitude=max_term,
            condition_number=cond_num,
            allowed_bound=allowed,
            bound_utilization=util,
            naive_rel_error_vs_output=naive_rel,
            diagnostic=(
                f"[Evolith-TL-04] `{context_label}` error |cand - exact| = {abs_err:.6g} exceeds "
                f"condition-scaled bound {allowed:.6g} (utilization={util:.2f}x, A={mag_sum:.6g}, "
                f"M={max_term:.6g}, cond={cond_num:.2f}) "
                "| kernel roundoff/truncation exceeds legal IEEE/TensorCore accumulation envelope "
                "| Fix: accumulate inner products and online rescaling in FP32 before final output cast."
            ),
        )

    return ConditionScaledErrorReport(
        passed=True,
        candidate_value=cand_f,
        exact_value=exact_val,
        abs_error=abs_err,
        magnitude_sum=mag_sum,
        max_term_magnitude=max_term,
        condition_number=cond_num,
        allowed_bound=allowed,
        bound_utilization=util,
        naive_rel_error_vs_output=naive_rel,
        diagnostic=None,
    )


class FactoredMoeRouterReport(BaseModel):
    """Two-stage factored grouped Top-K MoE router verification receipt (`[Evolith-TL-05]`).

    Models `Lachesis/Proofs/Router/Theorem.lean` (`FlashInfer` DeepSeek-V3/V4 256-expert router):
    1. `scores_within_approx_envelope`: each computed sigmoid/biased score lies within PTX
       `tanh.approx.f32` (`2^-11`) + BF16/FP32 bias rounding tolerance of the input logits.
    2. `ranking_exact_given_scores`: conditioned on the biased scores the kernel actually
       computed, the selected top-`K` experts from the top-`K_g` groups are 100% exact,
       distinct, sorted descending, and tie-broken deterministically to smaller index (`+0 > -0`).
    3. `weights_within_div_approx_envelope`: optional normalized weights lie within PTX
       `div.approx.f32` (`2-ULP`) + BF16 output rounding envelope.
    """

    model_config = ConfigDict(frozen=True)

    passed: bool
    scores_within_approx_envelope: bool
    ranking_exact_given_scores: bool
    weights_within_div_approx_envelope: bool
    expected_winning_groups: tuple[int, ...] = ()
    expected_expert_ids: tuple[int, ...] = ()
    actual_expert_ids: tuple[int, ...] = ()
    max_sigmoid_envelope_excess: float = 0.0
    max_weight_error: float = 0.0
    violations: tuple[str, ...] = ()


def _ieee_score_rank_key(score: float, index: int) -> tuple[float, int, int]:
    """Lachesis `Ahead` total order: higher score first, `+0.0` ahead of `-0.0`, smaller index on ties."""
    zero_sign_rank = (1 if math.copysign(1.0, score) > 0.0 else 0) if score == 0.0 else 1
    return (score, zero_sign_rank, -index)


def verify_factored_moe_router_contract(
    *,
    logits: Sequence[float],
    computed_sigmoids: Sequence[float],
    computed_biased_scores: Sequence[float],
    selected_expert_ids: Sequence[int],
    biases: Sequence[float] | None = None,
    num_groups: int = 8,
    topk_groups: int = 4,
    topk_experts: int = 8,
    group_top_m: int = 2,
    selected_weights: Sequence[float] | None = None,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    tanh_approx_rel_bound: float = 2.0**-11,
    bias_dtype: Literal["bf16", "fp32"] = "bf16",
    weight_dtype: Literal["bf16", "fp32"] = "bf16",
) -> FactoredMoeRouterReport:
    """Verify a grouped Top-K MoE router via Lachesis's two-stage factored specification."""
    num_experts = len(logits)
    violations: list[str] = []
    if num_experts == 0 or (num_experts % num_groups) != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be positive and divisible by num_groups ({num_groups})"
        )
    if len(computed_sigmoids) != num_experts or len(computed_biased_scores) != num_experts:
        raise ValueError("computed_sigmoids and computed_biased_scores must match len(logits)")
    if biases is not None and len(biases) != num_experts:
        raise ValueError("biases must match len(logits)")
    if not (1 <= topk_groups <= num_groups):
        raise ValueError(f"topk_groups ({topk_groups}) must lie in [1, {num_groups}]")
    experts_per_group = num_experts // num_groups
    if not (1 <= group_top_m <= experts_per_group):
        raise ValueError(f"group_top_m ({group_top_m}) must lie in [1, {experts_per_group}]")
    if not (1 <= topk_experts <= topk_groups * experts_per_group):
        raise ValueError("topk_experts exceeds eligible experts in topk_groups")

    # Fail-closed validation of router error-model & scaling parameters (reject NaN / Inf / negative):
    actual_ids = tuple(int(e) for e in selected_expert_ids)
    for p_name, p_val, allow_neg in (
        ("tanh_approx_rel_bound", float(tanh_approx_rel_bound), False),
        ("norm_eps", float(norm_eps), False),
        ("routed_scaling_factor", float(routed_scaling_factor), True),
    ):
        if not math.isfinite(p_val) or (not allow_neg and p_val < 0.0):
            return FactoredMoeRouterReport(
                passed=False,
                scores_within_approx_envelope=False,
                ranking_exact_given_scores=False,
                weights_within_div_approx_envelope=False,
                actual_expert_ids=actual_ids,
                violations=(
                    f"[Evolith-TL-05] Invalid router verification parameter `{p_name}={p_val}` "
                    "| non-finite or negative error-model parameters invalidate router verification "
                    "| Fix: supply finite non-negative bounds (`tanh_approx_rel_bound`, `norm_eps`) and finite `routed_scaling_factor`.",
                ),
            )

    # Stage 1: Verify `v = fma.rn.ftz(tanh.approx(mul.rn.ftz(x, 0.5)), 0.5, 0.5)` and `s = v + bias`:
    # Per PTX ISA S:13540-13541 and `Lachesis/Proofs/Router/Theorem.lean` lines 35-39:
    # - `h = 0.5 * x` is exact in binary FP32 except subnormal FTZ (`|h - 0.5*x| <= 2^-126`);
    # - `|tanh.approx(h) - tanh(h)| <= tanh_approx_rel_bound * |tanh(h)|` (relative to `|tanh(h)|`, NOT `max(|tanh|, 1)`,
    #   so error vanishes linearly near `x = 0` instead of leaking `0.5 * 2^-11`);
    # - `fma.rn.ftz(t, 0.5, 0.5)` adds at most `u_f32 * |0.5*t + 0.5| + 2^-126`.
    u_f32 = _UNIT_ROUNDOFF["fp32"]
    u_bias = _UNIT_ROUNDOFF[bias_dtype]
    eff_tanh_bound = float(tanh_approx_rel_bound)
    scores_ok = True
    max_sig_excess = 0.0
    for idx in range(num_experts):
        x = float(logits[idx])
        v = float(computed_sigmoids[idx])
        s = float(computed_biased_scores[idx])
        b = float(biases[idx]) if biases is not None else 0.0
        if not (math.isfinite(x) and math.isfinite(v) and math.isfinite(s) and math.isfinite(b)):
            scores_ok = False
            violations.append(
                f"[Evolith-TL-05] Expert {idx} produced non-finite router intermediate "
                f"(logit={x}, sigmoid={v}, score={s}) "
                "| non-finite scores break grouped top-K ranking premises (`Result.ranking`) "
                "| Fix: clamp/guard non-finite router logits before `tanh.approx` / `fma`."
            )
            break

        t_exact = math.tanh(0.5 * x)
        sig_exact = 0.5 * t_exact + 0.5
        approx_half_err = 0.5 * (eff_tanh_bound + u_f32 * (1.0 + eff_tanh_bound)) * abs(t_exact) + 2.0**-126
        fma_round_err = u_f32 * (sig_exact + approx_half_err) + 2.0**-126
        sig_tol = approx_half_err + fma_round_err
        sig_err = abs(v - sig_exact)
        if not (sig_err <= sig_tol):
            scores_ok = False
            max_sig_excess = max(max_sig_excess, sig_err - sig_tol)

        if biases is None:
            # With no bias tensor (`b == 0`), `s` equals `v` up to `.ftz` subnormal flush (< 2^-126):
            bias_tol = 2.0**-125
        else:
            b_round_err = u_bias * abs(b) + 2.0**-126
            bias_tol = b_round_err + u_f32 * (abs(v + b) + b_round_err) + 2.0**-125
        s_err = abs(s - (v + b))
        if not (s_err <= bias_tol):
            scores_ok = False
            max_sig_excess = max(max_sig_excess, s_err - bias_tol)

    if not scores_ok and not violations:
        violations.append(
            f"[Evolith-TL-05] Router score computation exceeded PTX `tanh.approx`/`fma` envelope "
            f"(max excess={max_sig_excess:.6g}) "
            "| computed sigmoid or biased score drifted outside legal PTX ISA `2^-11 * |tanh(0.5*x)|` bound "
            "| Fix: compute `v = fma.rn.f32(tanh.approx.f32(0.5 * x), 0.5, 0.5)` and `s = add.rn.f32(v, bias)` in FP32."
        )

    # Validate selected expert ID bounds `[0, num_experts)` before any array lookup:
    out_of_range_ids = [e for e in actual_ids if e < 0 or e >= num_experts]
    if out_of_range_ids:
        violations.append(
            f"[Evolith-TL-05] Router emitted out-of-bounds expert ID(s) {out_of_range_ids} "
            f"outside `[0, {num_experts})` "
            "| corrupted or uninitialized expert index threatens downstream MoE permute/gather memory safety "
            f"| Fix: ensure warp reduction indices stay strictly within `[0, {num_experts})`."
        )

    # Stage 2: Exact combinatorial ranking conditioned on `computed_biased_scores`:
    expected_groups: tuple[int, ...] = ()
    expected_ids: tuple[int, ...] = ()
    group_sums_finite = True
    if all(math.isfinite(float(s)) for s in computed_biased_scores):
        group_sums: list[float] = []
        for g in range(num_groups):
            g_start = g * experts_per_group
            g_experts = list(range(g_start, g_start + experts_per_group))
            g_experts.sort(
                key=lambda e: _ieee_score_rank_key(float(computed_biased_scores[e]), e),
                reverse=True,
            )
            top_m_sum = sum(float(computed_biased_scores[e]) for e in g_experts[:group_top_m])
            group_sums.append(top_m_sum)

        if not all(math.isfinite(gs) for gs in group_sums):
            group_sums_finite = False
            violations.append(
                "[Evolith-TL-05] Router group top-M sum overflowed to non-finite `Inf` "
                "| non-finite group sums violate Lachesis `Result.ranking` finite-sum premise "
                "| Fix: keep biased router scores within finite FP32 summation range."
            )
        else:
            ranked_groups = sorted(
                range(num_groups),
                key=lambda g: _ieee_score_rank_key(group_sums[g], g),
                reverse=True,
            )
            expected_groups = tuple(ranked_groups[:topk_groups])
            winning_group_set = set(expected_groups)

            eligible_experts = [
                e for e in range(num_experts) if (e // experts_per_group) in winning_group_set
            ]
            eligible_experts.sort(
                key=lambda e: _ieee_score_rank_key(float(computed_biased_scores[e]), e),
                reverse=True,
            )
            expected_ids = tuple(eligible_experts[:topk_experts])

    ranking_ok = (
        (not out_of_range_ids)
        and group_sums_finite
        and bool(expected_ids)
        and (actual_ids == expected_ids)
    )
    if not ranking_ok and not out_of_range_ids and group_sums_finite:
        violations.append(
            f"[Evolith-TL-05] Grouped Top-{topk_experts} expert ranking mismatch given kernel's own computed scores: "
            f"expected {list(expected_ids)} (groups {list(expected_groups)}), got {list(actual_ids)} "
            "| warp butterfly reduction violated distinctness, group-masking, descending order, or lower-index tie-break (`Lachesis.Router.Best`) "
            "| Fix: pack `(score_bits, ~expert_idx)` keys with `+0.0 > -0.0` normalization so ties resolve deterministically to the lower index."
        )

    # Stage 3: Optional normalized weight verification within `div.approx` (2 ULP) + output cast:
    weights_ok = True
    max_w_err = 0.0
    if selected_weights is not None:
        if len(selected_weights) != len(actual_ids):
            weights_ok = False
            violations.append(
                f"[Evolith-TL-05] `selected_weights` length ({len(selected_weights)}) != `selected_expert_ids` length ({len(actual_ids)}) "
                "| mismatched router weight/id output arity "
                "| Fix: emit one normalized weight per selected expert."
            )
        elif out_of_range_ids or not actual_ids:
            weights_ok = False
        elif not all(math.isfinite(float(computed_sigmoids[e])) for e in actual_ids):
            weights_ok = False
        else:
            denom = sum(float(computed_sigmoids[e]) for e in actual_ids) + float(norm_eps)
            if not (math.isfinite(denom) and denom != 0.0):
                weights_ok = False
                violations.append(
                    f"[Evolith-TL-05] Router weight normalization denominator `{denom}` is zero or non-finite "
                    "| division by zero/NaN in `div.approx` produces undefined BF16 weights "
                    "| Fix: add positive `norm_eps` to the chosen-expert sigmoid sum before `div.approx`."
                )
            else:
                u_w = _UNIT_ROUNDOFF[weight_dtype]
                for pos, exp_id in enumerate(actual_ids):
                    exact_w = float(computed_sigmoids[exp_id]) * float(routed_scaling_factor) / denom
                    act_w = float(selected_weights[pos])
                    # Scale relative error by `|exact_w|` (never `max(|exact_w|, 1.0)`), plus FTZ floor:
                    w_tol = (u_w + 10.0 * u_f32) * abs(exact_w) + 2.0**-125
                    w_err = abs(act_w - exact_w)
                    if math.isfinite(w_err):
                        max_w_err = max(max_w_err, w_err)
                    else:
                        max_w_err = math.inf
                    if not (math.isfinite(act_w) and w_err <= w_tol):
                        weights_ok = False
                if not weights_ok:
                    violations.append(
                        f"[Evolith-TL-05] Router weight normalization error {max_w_err:.6g} exceeded "
                        f"`div.approx` + `{weight_dtype}` rounding envelope "
                        "| warp sigmoid sum or reciprocal scale lost precision "
                        "| Fix: sum chosen FP32 sigmoids via 5-stage butterfly before `div.approx.f32` and final BF16 round-to-nearest cast."
                    )

    return FactoredMoeRouterReport(
        passed=(scores_ok and ranking_ok and weights_ok and not violations),
        scores_within_approx_envelope=scores_ok,
        ranking_exact_given_scores=ranking_ok,
        weights_within_div_approx_envelope=weights_ok,
        expected_winning_groups=expected_groups,
        expected_expert_ids=expected_ids,
        actual_expert_ids=actual_ids,
        max_sigmoid_envelope_excess=max_sig_excess,
        max_weight_error=max_w_err,
        violations=tuple(violations),
    )

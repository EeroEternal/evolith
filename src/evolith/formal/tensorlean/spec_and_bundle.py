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

import hashlib
import json
import math
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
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

    dtype: Literal["fp64", "fp32", "tf32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1"] = (
        "bf16"
    )
    accumulate_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    output_dtype: (
        Literal["fp64", "fp32", "tf32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1"] | None
    ) = None
    quantization_origin: Literal["post_hoc_downcast", "native_checkpoint"] = "post_hoc_downcast"
    reduction_depth: int = Field(default=128, ge=1)
    max_rel_err: float = Field(default=2.0**-7, ge=0.0)
    max_abs_err: float = Field(default=1e-3, ge=0.0)


class TensorLeanFiveTupleSpec(BaseModel):
    """TensorLean 5-tuple kernel contract (`Pre`, `f_math`, `f_machine`, `Layout`, `spec_tol`)."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    namespace: str = "Evolith.XEngine"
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
    expected_ring0_sha = ring0_spec.compute_ring0_math_sha256() if ring0_spec is not None else ""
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
                    f'[Evolith-TL-02] `{rel}` has broken `include_str "{inc_rel}"` '
                    "| referenced PTX artifact missing | Fix: place compiled `.ptx` at the `include_str` path."
                )
            elif target_path.suffix == ".ptx":
                sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
                bound_ptx_hashes[inc_rel] = sha

    if expected_ptx_sha256 is not None:
        if not bound_ptx_hashes:
            violations.append(
                '[Evolith-TL-02] Proof bundle has zero `include_str "...ptx"` bindings '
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

    goal_mods = tuple(".".join(g.relative_to(proof_root).with_suffix("").parts) for g in goal_files)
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

"""Deterministic Triton / CUDA Compilation Artifact & Reduction-Layout Auto-Extractor (`[Evolith-Drift-04]`).

Bridges Round-6 / Round-7 kernel evolution trials directly into Evolith's Lachesis-grade
admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`) without relying on
hand-authored or candidate-self-reported metadata:

1. **Triton AST Reduction & Schedule Extractor (`extract_triton_kernel_reduction_spec`)**:
   - Parses `@triton.jit` + `@triton.autotune` Python source (resolving module-level `tl` / `constexpr` /
     `Config` aliases, `CONFIGS` lists & list comprehensions, `.sum()` tensor methods, `Tuple`/`NamedExpr`
     assignments, and caller-to-helper argument dtype propagation across transitive `@triton.jit` callees).
   - Fails closed when `> 1` uncalled `@triton.jit` roots exist without an explicit `kernel_name`
     (ignoring self-recursive edges so dead self-calls cannot hide a kernel from root detection).
2. **Compiled PTX Cache Discovery (`discover_compiled_ptx_artifact`)**:
   - Collects ALL matching `.ptx` specializations (including every `@triton.autotune` variant)
     from a `.ptx` file or Triton cache/build directory, disambiguating `.entry` names while
     preserving `.param` identifiers intact for `allowed_output_params` confinement.
3. **AST-vs-PTX Cross-Validation, Sealed `gate_payload` & Trusted ABI Confinement (`build_triton_evolution_audit_bundle`)**:
   - Cross-checks AST `uses_fp_atomic_add` and `accumulate_dtype` against compiled PTX per `.entry`
     (global/generic FP `atom.*`/`red.*`/`cp.reduce.async.bulk`, narrow MMA accumulators, and
     per-entry half-only arithmetic), failing closed whenever PTX contradicts AST claims.
   - Resolves `trusted_output_arg_names` EXCLUSIVELY against the frozen incumbent ABI signature
     (requiring `cand_rt == inc_rt`, 1-to-1 non-aggregate PTX `.param` arity, and exact positional
     correspondence to block `.param` name-spoofing and `tl.constexpr` shift attacks).
   - Seals `"kernel_audit_passed"` and `"kernel_audit_violations"` directly inside `gate_payload`
     so downstream admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`,
     `evaluate_candidate`) reject failed audit bundles unconditionally.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

from evolith.core.topology import PrecisionTrack
from evolith.formal.adam import verify_adam_checks
from evolith.formal.fa4 import verify_fa4_row_checks
from evolith.formal.ptx_safety import (
    PtxSafetyReport,
    audit_ptx_safety,
    inspect_ptx_module_signature,
)
from evolith.formal.tensorlean import (
    TensorLeanToleranceSpec,
    effective_higham_summand_count,
    evaluate_condition_scaled_error_bound,
    verify_sealkv_split_attention_merge,
)
from evolith.formal.triton_audit.ast_spec import (
    _DTYPE_WIDTH_ORDER,
    _OUTPUT_ROUNDOFF_ORDER,
    AccumulateDtype,
    CompiledPtxArtifact,
    KernelEvolutionAuditBundle,
    _narrower_float_dtype,
    _parse_sealkv_float_or_neg_inf,
    _parse_sealkv_matrix,
    _parse_sealkv_opt_float_seq,
    extract_triton_kernel_reduction_spec,
)
from evolith.formal.triton_audit.ptx_discovery import (
    _entry_name_matches_kernel,
    _resolve_trusted_output_params_from_incumbent_abi,
    discover_compiled_ptx_artifact,
)


def build_triton_evolution_audit_bundle(
    *,
    incumbent_triton_source: str,
    candidate_triton_source: str,
    compiled_ptx_path: Path | None = None,
    compiled_ptx_source: str | None = None,
    kernel_name: str | None = None,
    output_dtype: str = "bf16",
    reduction_depth: int | None = None,
    samples: Sequence[dict[str, object]] | None = None,
    observed_max_abs_drift: float | None = None,
    magnitude_sum: float | None = None,
    adam_checks: list[dict[str, object]] | None = None,
    fa4_row_checks: list[dict[str, object]] | None = None,
    sealkv_merge_checks: Sequence[dict[str, object]] | None = None,
    trusted_allowed_output_params: Sequence[str] | None = None,
    trusted_output_arg_names: Sequence[str] | None = None,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    require_batch_invariance: bool | None = None,
    require_compiled_ptx: bool = True,
    fail_closed_unmodeled: bool = False,
    require_explicit_fp_rounding: bool = False,
    max_reduction_depth: int = 8192,
    max_row_bound: int = 4_194_304,
    max_stride_bound: int = 1_048_576,
) -> KernelEvolutionAuditBundle:
    """Auto-extract, cross-validate, and seal a Lachesis-grade audit bundle for a Triton evolution candidate."""
    if (
        isinstance(max_reduction_depth, bool)
        or not isinstance(max_reduction_depth, int)
        or max_reduction_depth < 1
    ):
        raise ValueError("`max_reduction_depth` must be an integer >= 1")
    if compiled_ptx_path is not None and compiled_ptx_source is not None:
        raise ValueError("Pass at most one of `compiled_ptx_path` or `compiled_ptx_source`")

    inc_spec = extract_triton_kernel_reduction_spec(
        incumbent_triton_source, kernel_name=kernel_name
    )
    cand_spec = extract_triton_kernel_reduction_spec(
        candidate_triton_source,
        kernel_name=kernel_name or inc_spec.kernel_name,
    )

    violations: list[str] = []
    ptx_artifact: CompiledPtxArtifact | None = None
    if compiled_ptx_path is not None:
        try:
            ptx_artifact = discover_compiled_ptx_artifact(
                compiled_ptx_path,
                kernel_name=cand_spec.kernel_name,
            )
        except ValueError as exc:
            violations.append(str(exc))
    elif compiled_ptx_source is not None:
        if not isinstance(compiled_ptx_source, str) or not compiled_ptx_source.strip():
            violations.append(
                "[Evolith-Drift-04] `compiled_ptx_source` is empty "
                "| blank PTX text cannot be certified SAFE | Fix: supply non-empty compiled `.ptx` text."
            )
        else:
            sig = inspect_ptx_module_signature(compiled_ptx_source)
            if not sig.entry_params:
                violations.append(
                    "[Evolith-Drift-04] `compiled_ptx_source` contains zero `.entry` kernels "
                    "| comment-only or header-only PTX fails closed (`PR #156` P0-3) "
                    "| Fix: attach compiled `.ptx` with `.entry` kernel definitions."
                )
            elif not all(
                _entry_name_matches_kernel(en, cand_spec.kernel_name) for en in sig.entry_params
            ):
                violations.append(
                    f"[Evolith-Drift-04] `compiled_ptx_source` `.entry` names {sorted(sig.entry_params)} "
                    f"do not all match candidate kernel `{cand_spec.kernel_name}` "
                    "| unrelated or mixed decoy `.entry` PTX cannot certify the candidate kernel "
                    "| Fix: attach compiled PTX emitted exclusively from the candidate `@triton.jit` kernel."
                )
            else:
                ptx_artifact = CompiledPtxArtifact(
                    ptx_files=("<inline_ptx>",),
                    combined_ptx_source=compiled_ptx_source,
                    ptx_sha256=hashlib.sha256(compiled_ptx_source.encode("utf-8")).hexdigest(),
                    signature=sig,
                )

    if ptx_artifact is None and (require_compiled_ptx or cand_spec.uses_inline_asm):
        why_ptx = (
            "candidate invokes `tl.inline_asm_elementwise` whose raw PTX instructions are opaque to Python AST"
            if cand_spec.uses_inline_asm
            else "`require_compiled_ptx=True` mandates compiled PTX safety & write-confinement verification"
        )
        violations.append(
            f"[Evolith-Drift-04] Missing valid compiled `.ptx` artifact for `{cand_spec.kernel_name}` "
            f"| {why_ptx} "
            "| Fix: compile the Triton kernel and pass `compiled_ptx_path` (cache dir or `.ptx` file)."
        )

    eff_split_k_atomic = cand_spec.uses_fp_atomic_add
    eff_cand_acc: AccumulateDtype = cand_spec.accumulate_dtype

    if ptx_artifact is not None:
        psig = ptx_artifact.signature
        if psig.has_global_fp_atomic:
            eff_split_k_atomic = True
            if not cand_spec.uses_fp_atomic_add:
                violations.append(
                    f"[Evolith-Drift-04] Compiled PTX for `{cand_spec.kernel_name}` contains global/generic "
                    f"floating-point atomic/reduction instruction(s) {list(psig.global_fp_atomic_instructions[:2])} "
                    "not declared via `tl.atomic_add` in Triton AST "
                    "| inline PTX or compiler lowering introduced non-deterministic cross-CTA FP atomics "
                    "| Fix: eliminate global FP `atom.*`/`red.*` and use deterministic two-stage reductions."
                )
        for nm_dt in psig.narrow_mma_accum_dtypes:
            prev_acc = eff_cand_acc
            eff_cand_acc = _narrower_float_dtype(eff_cand_acc, nm_dt)
            if (
                _DTYPE_WIDTH_ORDER[eff_cand_acc] < _DTYPE_WIDTH_ORDER[cand_spec.accumulate_dtype]
                and prev_acc != eff_cand_acc
            ):
                violations.append(
                    f"[Evolith-Drift-04] Compiled PTX for `{cand_spec.kernel_name}` executes `{nm_dt}`-accumulator "
                    f"TensorCore MMA while Triton AST appeared to use `{cand_spec.accumulate_dtype}` "
                    "| compiled PTX narrow MMA overrides AST accumulator assumptions "
                    "| Fix: accumulate TensorCore MMA into `.f32` (`out_dtype=tl.float32`)."
                )
        # Per-entry half-only arithmetic check (so an FP32 specialization cannot mask a half-only specialization):
        if (
            psig.half_only_entries
            and (cand_spec.reduction_ops or cand_spec.has_loop_reduction)
            and _DTYPE_WIDTH_ORDER[eff_cand_acc] >= _DTYPE_WIDTH_ORDER["fp32"]
        ):
            eff_cand_acc = "fp16"
            violations.append(
                f"[Evolith-Drift-04] Compiled PTX entry/specialization(s) {list(psig.half_only_entries)} "
                f"for `{cand_spec.kernel_name}` execute half-precision arithmetic with zero `.f32`/`.f64` "
                "accumulation instructions despite AST reduction operations "
                "| reduction lowered entirely to half-precision without FP32 accumulation "
                "| Fix: promote reduction operands to `tl.float32` before `tl.sum` / loop accumulation."
            )

    resolved_out_params = _resolve_trusted_output_params_from_incumbent_abi(
        incumbent_spec=inc_spec,
        candidate_spec=cand_spec,
        ptx_sig=ptx_artifact.signature if ptx_artifact is not None else None,
        trusted_allowed_output_params=trusted_allowed_output_params,
        trusted_output_arg_names=trusted_output_arg_names,
        violations=violations,
        allow_internal_autotune_suffix=(
            ptx_artifact is not None
            and len(ptx_artifact.ptx_files) > 1
            and ptx_artifact.ptx_files != ("<inline_ptx>",)
        ),
    )

    ptx_report: PtxSafetyReport | None = None
    if ptx_artifact is not None:
        ptx_report = audit_ptx_safety(
            ptx_artifact.combined_ptx_source,
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
            allowed_output_params=resolved_out_params,
        )
        if not ptx_report.passed:
            violations.extend(f.message for f in ptx_report.findings)
        has_global_writes = any(bool(r) for r in ptx_report.global_write_roots.values())
        if resolved_out_params is None and has_global_writes:
            observed_roots = sorted(
                {r for roots in ptx_report.global_write_roots.values() for r in roots}
            )
            violations.append(
                f"[Evolith-PTX-13] Compiled PTX for `{cand_spec.kernel_name}` performs `.global` writes "
                f"({observed_roots}) without `trusted_allowed_output_params` or `trusted_output_arg_names` "
                "| omitting external trusted output confinement leaves read-only input tensors unprotected (`AGENTS.md`) "
                "| Fix: bind `trusted_output_arg_names` (from frozen incumbent) or `trusted_allowed_output_params`."
            )
    elif resolved_out_params is not None:
        violations.append(
            f"[Evolith-PTX-13] Write-confinement contract `{list(resolved_out_params)}` "
            "requires compiled `.ptx` (`ptx_source` cannot be omitted when output confinement is active) "
            "| cannot certify global write-set confinement without compiled PTX (`PR #156` P0-3) "
            "| Fix: compile and supply `compiled_ptx_path` or `compiled_ptx_source`."
        )

    layout_changed = inc_spec.layout != cand_spec.layout
    inferred_depth = reduction_depth
    if inferred_depth is None:
        cand_bk = cand_spec.layout.get("max_block_k")
        inferred_depth = (
            int(cand_bk)
            if isinstance(cand_bk, int) and not isinstance(cand_bk, bool) and cand_bk >= 1
            else min(128, max_reduction_depth)
        )

    if (
        isinstance(inferred_depth, bool)
        or not isinstance(inferred_depth, int)
        or inferred_depth < 1
    ):
        violations.append(
            f"[Evolith-Drift-03] Invalid `reduction_depth={inferred_depth!r}` "
            "| reduction depth must be a positive integer | Fix: pass integer `reduction_depth >= 1`."
        )
        eff_depth = min(128, max_reduction_depth)
    else:
        if inferred_depth > max_reduction_depth:
            violations.append(
                f"[Evolith-Drift-01] `reduction_depth={inferred_depth}` exceeds trusted "
                f"`max_reduction_depth={max_reduction_depth}` "
                "| candidates cannot inflate `BLOCK_K` / `reduction_depth` past trusted ceiling to widen Higham `gamma_k` bounds "
                f"| Fix: keep `reduction_depth <= {max_reduction_depth}`."
            )
        eff_depth = min(inferred_depth, max_reduction_depth)

    out_dt_clean = str(output_dtype).strip().lower()
    eff_batch_inv = (precision_track == PrecisionTrack.LOSSLESS) or bool(require_batch_invariance)

    if precision_track == PrecisionTrack.LOSSLESS:
        min_req_width = max(
            _DTYPE_WIDTH_ORDER[inc_spec.accumulate_dtype], _DTYPE_WIDTH_ORDER["fp32"]
        )
        if _DTYPE_WIDTH_ORDER[eff_cand_acc] < min_req_width:
            violations.append(
                f"[Evolith-Drift-01] Candidate `{cand_spec.kernel_name}` accumulator `{eff_cand_acc}` "
                f"is narrower than `LOSSLESS` requirement (`incumbent={inc_spec.accumulate_dtype}`, min `fp32`) "
                "| narrow accumulation amplifies rounding drift superlinearly with reduction depth "
                "| Fix: keep `tl.dot`/`tl.sum`/loop accumulators in `tl.float32`."
            )
        if out_dt_clean in {"fp8_e4m3", "fp8_e5m2", "nvfp4_e2m1", "tf32"}:
            violations.append(
                f"[Evolith-Drift-01] Lossy `output_dtype={out_dt_clean}` is forbidden on `PrecisionTrack.LOSSLESS` "
                "| sub-BF16 storage requires `PrecisionTrack.CALIBRATED_LOSSY` "
                "| Fix: use `{bf16, fp16, fp32}` output dtype on `LOSSLESS`."
            )

    if eff_split_k_atomic and eff_batch_inv:
        violations.append(
            f"[Evolith-Drift-01] Candidate `{cand_spec.kernel_name}` uses non-deterministic cross-CTA "
            "floating-point `atomic_add` under batch-invariant / `LOSSLESS` contract "
            "| CTA wave scheduling alters floating-point summation order across batch sizes "
            "| Fix: replace `tl.atomic_add` split-K with fixed partial buffers + deterministic SealKV/tree merge."
        )

    max_util = 0.0
    max_sample_err: float | None = None
    tol_accum = "fp32" if eff_cand_acc == "fp64" else eff_cand_acc
    tol_spec: TensorLeanToleranceSpec | None = None
    try:
        tol_spec = TensorLeanToleranceSpec.model_validate(
            {
                "dtype": out_dt_clean,
                "accumulate_dtype": tol_accum,
                "reduction_depth": eff_depth,
            }
        )
    except ValueError as exc:
        violations.append(
            f"[Evolith-Drift-03] Invalid `output_dtype={out_dt_clean}`: {exc} "
            "| unsupported output format | Fix: pass a valid `TensorLeanToleranceSpec` dtype."
        )

    serialized_samples: list[dict[str, object]] | None = None
    if samples is not None:
        if (
            isinstance(samples, (str, bytes))
            or not isinstance(samples, Sequence)
            or len(samples) == 0
        ):
            violations.append(
                "[Evolith-Drift-03] `samples` must be a non-empty list of sample objects when provided "
                "| empty or non-list `samples` cannot certify layout drift | Fix: attach >=1 reduction sample dict."
            )
        else:
            serialized_samples = []
            acc_u = {"fp64": 2.0**-53, "fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}[
                eff_cand_acc
            ]
            for idx, sample in enumerate(samples):
                if not isinstance(sample, dict):
                    violations.append(
                        f"[Evolith-Drift-03] `samples[{idx}]` must be a JSON object "
                        "| malformed reduction sample entry | Fix: pass `{candidate_value, values, weights?}`."
                    )
                    continue
                serialized_samples.append(dict(sample))
                if tol_spec is None:
                    continue
                raw_cv = sample.get("candidate_value")
                raw_vals = sample.get("values")
                raw_w = sample.get("weights")
                if (
                    isinstance(raw_cv, bool)
                    or not isinstance(raw_cv, (int, float))
                    or not isinstance(raw_vals, list)
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_vals)
                ):
                    violations.append(
                        f"[Evolith-Drift-03] Malformed `samples[{idx}]` in audit bundle "
                        "| non-numeric sample values | Fix: pass numeric `candidate_value` and `values`."
                    )
                    continue
                vals_f = [float(v) for v in raw_vals]
                if len(vals_f) > max_reduction_depth:
                    violations.append(
                        f"[Evolith-Drift-01] `samples[{idx}]` length `{len(vals_f)}` exceeds "
                        f"`max_reduction_depth={max_reduction_depth}` "
                        "| zero-padding cannot widen Higham `gamma_k` bounds (`AGENTS.md`) "
                        f"| Fix: keep sample length `<= {max_reduction_depth}`."
                    )
                    continue
                if raw_w is not None:
                    if (
                        not isinstance(raw_w, list)
                        or len(raw_w) != len(vals_f)
                        or any(
                            isinstance(w, bool) or not isinstance(w, (int, float)) for w in raw_w
                        )
                    ):
                        violations.append(
                            f"[Evolith-Drift-03] Malformed `samples[{idx}].weights` "
                            "| non-numeric or length-mismatched sample weights | Fix: pass numeric `weights` matching `values`."
                        )
                        continue
                    weights_f = [float(w) for w in raw_w]
                else:
                    weights_f = [1.0] * len(vals_f)
                active_k = effective_higham_summand_count(weights_f, vals_f, unit_roundoff=acc_u)
                if sample.get("reduction_depth") is not None:
                    raw_sd = sample.get("reduction_depth")
                    if isinstance(raw_sd, bool) or not isinstance(raw_sd, int) or raw_sd < 1:
                        violations.append(
                            f"[Evolith-Drift-03] Invalid `samples[{idx}].reduction_depth={raw_sd!r}` "
                            "| sample reduction depth must be integer >= 1 | Fix: omit or pass valid integer."
                        )
                        continue
                    if raw_sd > active_k or raw_sd > max_reduction_depth:
                        violations.append(
                            f"[Evolith-Drift-01] `samples[{idx}].reduction_depth={raw_sd}` exceeds "
                            f"effective summand count `{active_k}` / trusted ceiling `{max_reduction_depth}` "
                            "| phantom sample reduction depth cannot widen Higham `gamma_k` bounds "
                            "| Fix: match sample `reduction_depth` to non-zero summands."
                        )
                        continue
                s_rep = evaluate_condition_scaled_error_bound(
                    float(raw_cv),
                    weights_f,
                    vals_f,
                    spec_tol=tol_spec.model_copy(update={"reduction_depth": active_k}),
                    context_label=f"triton_bundle_sample[{idx}]",
                )
                max_util = max(max_util, s_rep.bound_utilization)
                max_sample_err = (
                    s_rep.abs_error
                    if max_sample_err is None
                    else max(max_sample_err, s_rep.abs_error)
                )
                if not s_rep.passed:
                    violations.append(
                        f"[Evolith-Drift-02] Reduction sample {idx} exceeded condition-scaled bound: {s_rep.diagnostic}"
                    )

    if observed_max_abs_drift is not None:
        if (
            isinstance(observed_max_abs_drift, bool)
            or not isinstance(observed_max_abs_drift, (int, float))
            or not math.isfinite(float(observed_max_abs_drift))
            or float(observed_max_abs_drift) < 0.0
        ):
            violations.append(
                f"[Evolith-Drift-03] Invalid `observed_max_abs_drift={observed_max_abs_drift!r}` "
                "| summary drift must be finite and >= 0.0 | Fix: supply finite non-negative drift."
            )
        elif (
            magnitude_sum is None
            or isinstance(magnitude_sum, bool)
            or not isinstance(magnitude_sum, (int, float))
            or not math.isfinite(float(magnitude_sum))
            or float(magnitude_sum) < 0.0
        ):
            violations.append(
                "[Evolith-Drift-03] `observed_max_abs_drift` requires finite non-negative `magnitude_sum` "
                "| unbounded summary drift cannot be masked by unrelated samples (`PR #156` P1-5) "
                "| Fix: supply `magnitude_sum = sum(|w_j * v_j|)` for the worst-case drift element."
            )
        elif tol_spec is not None:
            obs_f = float(observed_max_abs_drift)
            mag_f = float(magnitude_sum)
            if max_sample_err is not None and obs_f + 1e-12 < max_sample_err:
                violations.append(
                    f"[Evolith-Drift-03] `observed_max_abs_drift={obs_f:.6g}` < attached sample error `{max_sample_err:.6g}` "
                    "| summary drift must upper-bound all sample errors | Fix: report global max drift."
                )
            if eff_cand_acc != "fp64" and mag_f > eff_depth * 3.4028235e38:
                violations.append(
                    f"[Evolith-Drift-03] Summary `magnitude_sum={mag_f:.6g}` exceeds IEEE FP32 finite summand envelope "
                    f"(`reduction_depth * FLT_MAX`) for `{eff_cand_acc}` accumulator "
                    "| impossible finite FP32 magnitude sum cannot justify out-of-bounds summary drift "
                    "| Fix: record genuine FP32/BF16/FP16 magnitude sum `sum(|w_j * v_j|)`."
                )
            sum_rep = evaluate_condition_scaled_error_bound(
                obs_f,
                (0.5, -0.5),
                (mag_f, mag_f),
                spec_tol=tol_spec,
                context_label="triton_bundle_summary",
            )
            max_util = max(max_util, sum_rep.bound_utilization)
            if not sum_rep.passed:
                violations.append(
                    f"[Evolith-Drift-02] Summary drift `{obs_f:.6g}` exceeded envelope: {sum_rep.diagnostic}"
                )

    if layout_changed and samples is None and observed_max_abs_drift is None:
        violations.append(
            "[Evolith-Drift-03] Triton reduction layout changed (`incumbent_layout != candidate_layout`) "
            "with zero `samples` or `(observed_max_abs_drift, magnitude_sum)` measurements attached "
            "| tile/warp/stage layout edits alter FP reduction associativity (Round-6 drift hazard) "
            "| Fix: attach `samples` or `(observed_max_abs_drift, magnitude_sum)` when modifying reduction layout."
        )

    serialized_sealkv: list[dict[str, object]] | None = None
    if sealkv_merge_checks is not None:
        if (
            isinstance(sealkv_merge_checks, (str, bytes))
            or not isinstance(sealkv_merge_checks, Sequence)
            or len(sealkv_merge_checks) == 0
        ):
            violations.append(
                "[Evolith-TL-06] `sealkv_merge_checks` must be a non-empty list of objects when provided "
                "| empty or non-list `sealkv_merge_checks` | Fix: pass >=1 split-KV merge check dict."
            )
        else:
            serialized_sealkv = []
            for idx, skv in enumerate(sealkv_merge_checks):
                if not isinstance(skv, dict):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` must be a JSON object "
                        "| malformed SealKV check entry | Fix: pass `{split_outputs, candidate_output, ...}`."
                    )
                    continue
                out_skv = str(skv.get("output_dtype", out_dt_clean)).strip().lower()
                stamped_entry = dict(skv)
                stamped_entry["output_dtype"] = out_skv
                serialized_sealkv.append(stamped_entry)

                raw_so = skv.get("split_outputs")
                raw_co = skv.get("candidate_output")
                if not isinstance(raw_so, Sequence) or isinstance(raw_so, (str, bytes)):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].split_outputs` must be a 2D list "
                        "| malformed SealKV check | Fix: pass 2D float matrix `split_outputs`."
                    )
                    continue
                if len(raw_so) > max_reduction_depth:
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` split count `{len(raw_so)}` exceeds "
                        f"`max_reduction_depth={max_reduction_depth}` "
                        "| phantom split padding cannot widen `SealKV` bounds "
                        f"| Fix: keep split count `<= {max_reduction_depth}`."
                    )
                    continue
                acc_skv = str(skv.get("accumulate_dtype", "fp32")).strip().lower()
                lse_skv = str(skv.get("lse_dtype", "fp32")).strip().lower()
                if precision_track == PrecisionTrack.LOSSLESS and (
                    acc_skv != "fp32" or lse_skv != "fp32"
                ):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` declared `accumulate_dtype={acc_skv}` / "
                        f"`lse_dtype={lse_skv}` on `LOSSLESS` "
                        "| split-KV online rescaling and LSE output require `fp32` on `LOSSLESS` "
                        "| Fix: keep `accumulate_dtype='fp32'` and `lse_dtype='fp32'`."
                    )
                    continue
                lb_skv = str(skv.get("log_base", "exp2")).strip().lower()
                if (
                    out_skv not in {"bf16", "fp16", "fp32"}
                    or acc_skv not in {"fp32", "fp16", "bf16"}
                    or lse_skv not in {"fp32", "bf16", "fp16"}
                    or lb_skv not in {"exp2", "exp"}
                ):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` has invalid dtype or `log_base` "
                        "| unsupported SealKV dtype/base | Fix: use `{'bf16','fp16','fp32'}` and `log_base` in `{'exp2','exp'}`."
                    )
                    continue
                if (
                    out_dt_clean in _OUTPUT_ROUNDOFF_ORDER
                    and _OUTPUT_ROUNDOFF_ORDER[out_skv] > _OUTPUT_ROUNDOFF_ORDER[out_dt_clean]
                ):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` declared `output_dtype={out_skv}` "
                        f"wider than trusted bundle `output_dtype={out_dt_clean}` "
                        "| candidates cannot override `output_dtype` to loosen `SealKV` rounding tolerances (`AGENTS.md`) "
                        f"| Fix: match `sealkv_merge_checks` `output_dtype` to `{out_dt_clean}` (or tighter)."
                    )
                    continue
                part_norm = skv.get("partials_normalized", True)
                if not isinstance(part_norm, bool):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].partials_normalized` must be a boolean "
                        "| invalid SealKV normalization flag | Fix: pass `true` or `false`."
                    )
                    continue
                raw_spread = skv.get("max_lse_spread")
                if raw_spread is not None and (
                    isinstance(raw_spread, bool) or not isinstance(raw_spread, (int, float))
                ):
                    violations.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}].max_lse_spread` must be a number "
                        "| invalid `max_lse_spread` | Fix: pass finite non-negative float or omit."
                    )
                    continue
                try:
                    so_mat = _parse_sealkv_matrix(raw_so, "split_outputs")
                    co_seq = _parse_sealkv_opt_float_seq(
                        raw_co, "candidate_output", allow_neg_inf=False
                    )
                    if co_seq is None:
                        raise ValueError("`candidate_output` is required")
                    lses_seq = _parse_sealkv_opt_float_seq(
                        skv.get("split_lses"), "split_lses", allow_neg_inf=True
                    )
                    maxes_seq = _parse_sealkv_opt_float_seq(
                        skv.get("split_maxes"), "split_maxes", allow_neg_inf=True
                    )
                    sums_seq = _parse_sealkv_opt_float_seq(
                        skv.get("split_sums"), "split_sums", allow_neg_inf=False
                    )
                    raw_clse = skv.get("candidate_lse")
                    cand_lse_val = (
                        _parse_sealkv_float_or_neg_inf(raw_clse, "candidate_lse")
                        if raw_clse is not None
                        else None
                    )
                except ValueError as exc:
                    violations.append(
                        f"[Evolith-TL-06] Malformed `sealkv_merge_checks[{idx}]`: {exc} "
                        "| invalid SealKV check payload | Fix: supply numeric split arrays."
                    )
                    continue
                skv_rep = verify_sealkv_split_attention_merge(
                    split_outputs=so_mat,
                    candidate_output=co_seq,
                    split_lses=lses_seq,
                    split_maxes=maxes_seq,
                    split_sums=sums_seq,
                    candidate_lse=cand_lse_val,
                    log_base="exp2" if lb_skv == "exp2" else "exp",
                    output_dtype="bf16"
                    if out_skv == "bf16"
                    else ("fp16" if out_skv == "fp16" else "fp32"),
                    accumulate_dtype="fp32"
                    if acc_skv == "fp32"
                    else ("fp16" if acc_skv == "fp16" else "bf16"),
                    lse_dtype="fp32"
                    if lse_skv == "fp32"
                    else ("bf16" if lse_skv == "bf16" else "fp16"),
                    partials_normalized=part_norm,
                    max_lse_spread=float(raw_spread) if raw_spread is not None else None,
                    context_label=str(skv.get("label") or f"bundle_sealkv[{idx}]"),
                )
                max_util = max(max_util, skv_rep.max_bound_utilization)
                if not skv_rep.passed:
                    violations.extend(skv_rep.violations)

    reduction_audit_dict: dict[str, object] = {
        "incumbent_layout": inc_spec.layout,
        "candidate_layout": cand_spec.layout,
        "layout_changed": layout_changed,
        "incumbent_accumulate_dtype": inc_spec.accumulate_dtype,
        "candidate_accumulate_dtype": eff_cand_acc,
        "output_dtype": out_dt_clean,
        "split_k_atomic_add": eff_split_k_atomic,
        "require_batch_invariance": eff_batch_inv,
        "reduction_depth": inferred_depth,
    }
    if serialized_samples is not None:
        reduction_audit_dict["samples"] = serialized_samples
    if observed_max_abs_drift is not None:
        reduction_audit_dict["observed_max_abs_drift"] = observed_max_abs_drift
    if magnitude_sum is not None:
        reduction_audit_dict["magnitude_sum"] = magnitude_sum

    serialized_adam = None
    if adam_checks is not None:
        adam = verify_adam_checks(adam_checks)
        if out_dt_clean != "fp32":
            violations.append(
                "[Evolith-TL-11] FusedAdam requires FP32 | incompatible storage | Fix: use fp32."
            )
        elif adam.passed:
            serialized_adam = deepcopy(adam_checks)
        violations.extend(adam.violations)
        max_util = max(max_util, adam.max_bound_utilization)

    serialized_fa4 = None
    if fa4_row_checks is not None:
        fa4 = verify_fa4_row_checks(
            fa4_row_checks, output_dtype=out_dt_clean, max_reduction_depth=max_reduction_depth
        )
        if fa4.passed:
            serialized_fa4 = deepcopy(fa4_row_checks)
        violations.extend(fa4.violations)
        max_util = max(max_util, fa4.max_bound_utilization)

    passed_all = len(violations) == 0
    gate_payload: dict[str, object] = {
        "kernel_audit_passed": passed_all,
        "kernel_audit_violations": list(violations),
        "fail_closed_unmodeled": fail_closed_unmodeled,
        "require_explicit_fp_rounding": require_explicit_fp_rounding,
        "reduction_layout_audit": reduction_audit_dict,
    }
    if ptx_artifact is not None:
        gate_payload["ptx_source"] = ptx_artifact.combined_ptx_source
    if serialized_adam is not None:
        gate_payload["adam_checks"] = serialized_adam
    if serialized_fa4 is not None:
        gate_payload["fa4_row_checks"] = serialized_fa4
    if serialized_sealkv is not None:
        gate_payload["sealkv_merge_checks"] = serialized_sealkv

    return KernelEvolutionAuditBundle(
        passed=passed_all,
        incumbent_spec=inc_spec,
        candidate_spec=cand_spec,
        ptx_sha256=ptx_artifact.ptx_sha256 if ptx_artifact is not None else None,
        ptx_files=ptx_artifact.ptx_files if ptx_artifact is not None else (),
        ptx_safety=ptx_report,
        resolved_allowed_output_params=resolved_out_params,
        layout_changed=layout_changed,
        effective_candidate_accumulate_dtype=eff_cand_acc,
        effective_split_k_atomic_add=eff_split_k_atomic,
        max_bound_utilization=max_util,
        violations=tuple(violations),
        gate_payload=gate_payload,
    )

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from evolith.core.formal_replay import (
    ProtocolWitnessCertificate,
    verify_protocol_witness_certificate,
)
from evolith.core.topology import PrecisionTrack
from evolith.formal.adam import verify_adam_checks
from evolith.formal.fa4 import verify_fa4_row_checks
from evolith.formal.ptx_safety import (
    audit_ptx_safety,
    format_canonical_output_param_grant,
    is_output_param_grant_subsumed,
)
from evolith.formal.tensorlean import (
    TensorLeanToleranceSpec,
    classify_precision_track_from_spec_tol,
    effective_higham_summand_count,
    evaluate_condition_scaled_error_bound,
    higham_gamma,
    verify_factored_moe_router_contract,
    verify_sealkv_split_attention_merge,
)


@dataclass(frozen=True)
class HeterogeneousBatchInvarianceReport:
    """Result of the INF-2 heterogeneous mixed-batch invariance canary check."""

    present: bool
    passed: bool
    apc_chunked_tokens: int
    decode_requests: int
    spec_verify_tokens: int
    exact_token_match_rate: float | None
    max_logit_drift: float | None
    reasons: tuple[str, ...]


def evaluate_heterogeneous_batch_invariance(
    payload: dict[str, object],
    *,
    max_logit_drift: float = 8.0,
    require_present: bool = False,
    require_spec_verify: bool = False,
) -> HeterogeneousBatchInvarianceReport:
    """Validate an extreme heterogeneous mixed step (APC chunk + short Decode + spec verify).

    Catches batch-composition-dependent router/kernel drift (INF-2). Backward-compatible
    with legacy parity reports that omit `heterogeneous_mixed_batch` unless `require_present=True`.
    """
    raw = payload.get("heterogeneous_mixed_batch")
    if raw is None:
        if require_present:
            return HeterogeneousBatchInvarianceReport(
                present=False,
                passed=False,
                apc_chunked_tokens=0,
                decode_requests=0,
                spec_verify_tokens=0,
                exact_token_match_rate=None,
                max_logit_drift=None,
                reasons=(
                    "[Evolith-INF2-01] heterogeneous_mixed_batch canary missing from parity report | "
                    "required to verify APC chunk + short Decode + spec-verify batch-composition invariance | "
                    "Fix: run parity harness with mixed-batch canary enabled.",
                ),
            )
        return HeterogeneousBatchInvarianceReport(
            present=False,
            passed=True,
            apc_chunked_tokens=0,
            decode_requests=0,
            spec_verify_tokens=0,
            exact_token_match_rate=None,
            max_logit_drift=None,
            reasons=(),
        )

    if not isinstance(raw, dict):
        return HeterogeneousBatchInvarianceReport(
            present=True,
            passed=False,
            apc_chunked_tokens=0,
            decode_requests=0,
            spec_verify_tokens=0,
            exact_token_match_rate=None,
            max_logit_drift=None,
            reasons=(
                "[Evolith-INF2-01] heterogeneous_mixed_batch entry is malformed (expected object) | "
                "cannot verify mixed-batch invariance | Fix: emit a JSON object for heterogeneous_mixed_batch.",
            ),
        )

    reasons: list[str] = []
    apc_tokens = int(raw.get("apc_chunked_tokens", 0) or 0)
    decode_reqs = int(raw.get("decode_requests", 0) or 0)
    spec_tokens = int(raw.get("spec_verify_tokens", 0) or 0)

    if apc_tokens <= 0 or decode_reqs <= 0:
        reasons.append(
            "[Evolith-INF2-01] heterogeneous_mixed_batch failed exposure gate "
            f"(apc_chunked_tokens={apc_tokens}, decode_requests={decode_reqs}) | "
            "must co-schedule cached APC prefill chunk and active decode in the same step | "
            "Fix: ensure canary step mixes long APC chunked prefill with short decode requests."
        )
    if require_spec_verify and spec_tokens <= 0:
        reasons.append(
            "[Evolith-INF2-01] heterogeneous_mixed_batch missing speculative verify tokens "
            f"(spec_verify_tokens={spec_tokens}) | "
            "speculative verify must co-run with APC prefill and decode | "
            "Fix: include active speculative verification tokens in the mixed-batch canary."
        )

    raw_rate = raw.get("exact_token_match_rate")
    rate: float | None = None
    if raw_rate is None:
        reasons.append(
            "[Evolith-INF2-01] heterogeneous_mixed_batch missing exact_token_match_rate | "
            "cannot prove greedy token invariance under mixed batch composition | "
            "Fix: record exact_token_match_rate against isolated single-request reference."
        )
    else:
        rate = float(raw_rate)
        if not math.isfinite(rate) or rate != 1.0:
            reasons.append(
                f"[Evolith-INF2-01] heterogeneous_mixed_batch exact_token_match_rate={rate:.4f} != 1.0 | "
                "batch composition altered greedy token output | "
                "Fix: run `evolith xengine-debug-parity` to inspect per-token router/logit divergence."
            )

    raw_drift = raw.get("max_logit_drift")
    drift: float | None = None
    if raw_drift is not None:
        drift = float(raw_drift)
        if not math.isfinite(drift) or drift > max_logit_drift:
            reasons.append(
                f"[Evolith-INF2-01] heterogeneous_mixed_batch max_logit_drift={drift} exceeds limit {max_logit_drift:.2f} | "
                "batch composition caused excessive logit drift | "
                "Fix: inspect MoE router/attention reduction determinism under mixed batches."
            )

    if raw.get("first_mismatch") is not None:
        reasons.append(
            "[Evolith-INF2-01] heterogeneous_mixed_batch recorded first_mismatch against isolated reference | "
            "mixed batch diverged from isolated execution | "
            "Fix: inspect `first_mismatch` via `evolith xengine-debug-parity`."
        )

    return HeterogeneousBatchInvarianceReport(
        present=True,
        passed=not reasons,
        apc_chunked_tokens=apc_tokens,
        decode_requests=decode_reqs,
        spec_verify_tokens=spec_tokens,
        exact_token_match_rate=rate,
        max_logit_drift=drift,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class ReductionLayoutDriftReport:
    """Audit receipt for Triton/CUDA compiler reduction-layout changes & floating-point drift (`[Evolith-Drift-01..03]`)."""

    passed: bool
    layout_changed: bool
    incumbent_accumulate_dtype: str
    candidate_accumulate_dtype: str
    max_bound_utilization: float
    reasons: tuple[str, ...]


_ACCUM_RANK: dict[str, int] = {"fp16": 1, "bf16": 1, "fp32": 2, "fp64": 3}


def _strict_float(val: object, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"`{field_name}` must be a number (got {type(val).__name__})")
    return float(val)


def _strict_int(val: object, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"`{field_name}` must be an integer (got {type(val).__name__})")
    return int(val)


def _strict_float_seq(val: object, field_name: str) -> list[float]:
    if not isinstance(val, list):
        raise ValueError(f"`{field_name}` must be a list of numbers")
    return [_strict_float(item, f"{field_name}[]") for item in val]


def _strict_float_or_neg_inf(val: object, field_name: str) -> float:
    if isinstance(val, str) and val.strip().lower() in {"-inf", "-infinity"}:
        return -math.inf
    return _strict_float(val, field_name)


def _strict_float_or_neg_inf_seq(val: object, field_name: str) -> list[float]:
    if not isinstance(val, list):
        raise ValueError(f"`{field_name}` must be a list of numbers or '-inf'")
    return [_strict_float_or_neg_inf(item, f"{field_name}[]") for item in val]


def _strict_float_matrix(val: object, field_name: str) -> list[list[float]]:
    if not isinstance(val, list):
        raise ValueError(f"`{field_name}` must be a 2D list of numbers")
    return [_strict_float_seq(row, f"{field_name}[]") for row in val]


def _strict_int_seq(val: object, field_name: str) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(f"`{field_name}` must be a list of integers")
    return [_strict_int(item, f"{field_name}[]") for item in val]


DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH = 8192


def audit_triton_reduction_layout_drift(
    raw_audit: object,
    *,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    require_batch_invariance: bool | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> ReductionLayoutDriftReport:
    """Audit compiler/Triton reduction-tree layout changes (`BLOCK_K`, `num_warps`, `split_k`) against IEEE bounds."""
    if not isinstance(raw_audit, dict):
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=False,
            incumbent_accumulate_dtype="",
            candidate_accumulate_dtype="",
            max_bound_utilization=math.inf,
            reasons=(
                "[Evolith-Drift-03] `reduction_layout_audit` must be a JSON object "
                "| malformed compiler reduction-layout audit payload "
                "| Fix: emit a structured `reduction_layout_audit` dictionary.",
            ),
        )

    reasons: list[str] = []
    if (
        isinstance(max_reduction_depth, bool)
        or not isinstance(max_reduction_depth, int)
        or max_reduction_depth < 1
    ):
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=False,
            incumbent_accumulate_dtype="",
            candidate_accumulate_dtype="",
            max_bound_utilization=math.inf,
            reasons=(
                "[Evolith-Drift-03] Trusted `max_reduction_depth` must be an integer >= 1 "
                "| invalid reduction-depth ceiling | Fix: configure positive `max_reduction_depth`.",
            ),
        )

    if any(k in raw_audit for k in ("values", "candidate_value", "weights")):
        reasons.append(
            "[Evolith-Drift-03] `reduction_layout_audit` contains top-level sample keys (`values`/`candidate_value`) "
            "| flat sample keys outside `samples: [...]` cannot bypass sample verification "
            "| Fix: place reduction sample objects inside `reduction_layout_audit.samples`."
        )

    if (
        precision_track == PrecisionTrack.LOSSLESS
        and raw_audit.get("precision_track") is not None
        and str(raw_audit.get("precision_track")).strip().lower() != "lossless"
    ):
        reasons.append(
            f"[Evolith-Drift-01] Candidate payload attempted to downgrade trusted `LOSSLESS` track to "
            f"`{raw_audit.get('precision_track')}` in `reduction_layout_audit` "
            "| admission precision track is trusted Ring-0 configuration (`AGENTS.md`) "
            "| Fix: remove candidate `precision_track` overrides or run an authorized `CALIBRATED_LOSSY` task."
        )

    inc_acc = str(raw_audit.get("incumbent_accumulate_dtype", "fp32")).strip().lower()
    cand_acc = str(raw_audit.get("candidate_accumulate_dtype", "fp32")).strip().lower()
    out_dtype = str(raw_audit.get("output_dtype", "bf16")).strip().lower()
    if inc_acc not in _ACCUM_RANK or cand_acc not in _ACCUM_RANK:
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=False,
            incumbent_accumulate_dtype=inc_acc,
            candidate_accumulate_dtype=cand_acc,
            max_bound_utilization=math.inf,
            reasons=(
                *reasons,
                f"[Evolith-Drift-01] Unsupported accumulate dtype (`incumbent={inc_acc}`, `candidate={cand_acc}`) "
                "| reduction accumulator dtype must be one of `fp16`, `bf16`, `fp32`, `fp64` "
                "| Fix: declare explicit IEEE accumulator dtypes.",
            ),
        )

    raw_lc = raw_audit.get("layout_changed", False)
    if not isinstance(raw_lc, bool):
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=False,
            incumbent_accumulate_dtype=inc_acc,
            candidate_accumulate_dtype=cand_acc,
            max_bound_utilization=math.inf,
            reasons=(
                *reasons,
                "[Evolith-Drift-03] `layout_changed` must be a boolean "
                "| non-boolean `layout_changed` flag | Fix: pass `true` or `false`.",
            ),
        )
    inc_layout = raw_audit.get("incumbent_layout")
    cand_layout = raw_audit.get("candidate_layout")
    layout_changed = raw_lc or (
        inc_layout is not None and cand_layout is not None and inc_layout != cand_layout
    )

    if precision_track == PrecisionTrack.LOSSLESS:
        min_required_rank = max(_ACCUM_RANK[inc_acc], _ACCUM_RANK["fp32"])
        if _ACCUM_RANK[cand_acc] < min_required_rank:
            reasons.append(
                f"[Evolith-Drift-01] Candidate reduction accumulator `{cand_acc}` is narrower than required "
                f"`LOSSLESS` width (`incumbent={inc_acc}`, minimum `fp32`) "
                "| narrowing reduction accumulation width amplifies rounding drift superlinearly with reduction depth "
                "| Fix: keep `tl.dot`/`tl.sum` accumulator in `FP32` (`acc_dtype=tl.float32`)."
            )

    trusted_batch_inv = (precision_track == PrecisionTrack.LOSSLESS) or bool(
        require_batch_invariance
    )
    split_k_atomic = raw_audit.get("split_k_atomic_add", False)
    has_cand_batch_inv = (
        "require_batch_invariance" in raw_audit
        and raw_audit["require_batch_invariance"] is not None
    )
    cand_batch_inv = raw_audit.get("require_batch_invariance")
    if not isinstance(split_k_atomic, bool) or (
        has_cand_batch_inv and not isinstance(cand_batch_inv, bool)
    ):
        reasons.append(
            "[Evolith-Drift-03] `split_k_atomic_add` and `require_batch_invariance` must be booleans "
            "| invalid reduction-layout audit flags | Fix: pass boolean flags."
        )
    else:
        if trusted_batch_inv and has_cand_batch_inv and cand_batch_inv is False:
            reasons.append(
                "[Evolith-Drift-01] Candidate payload attempted to disable trusted `require_batch_invariance` gate "
                "(`require_batch_invariance=false`) under `LOSSLESS` / batch-invariant contract "
                "| admission gates are trusted Ring-0 infrastructure; candidates may only tighten constraints (`AGENTS.md`) "
                "| Fix: remove `require_batch_invariance: false` and keep deterministic reduction order."
            )
        eff_require_batch_inv = trusted_batch_inv or bool(cand_batch_inv)
        if split_k_atomic and eff_require_batch_inv:
            reasons.append(
                "[Evolith-Drift-01] Candidate enabled non-deterministic cross-CTA `split_k` floating-point `atomic_add` reduction "
                "| CTA scheduling order varies across batch compositions and waves, causing non-reproducible FP drift "
                "| Fix: replace `tl.atomic_add` split-K with fixed workspace partial sums + deterministic two-stage tree merge."
            )

    raw_depth = raw_audit.get("reduction_depth", min(128, max_reduction_depth))
    try:
        red_depth = _strict_int(raw_depth, "reduction_depth")
        if red_depth < 1:
            raise ValueError("`reduction_depth` must be >= 1")
    except ValueError as exc:
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=layout_changed,
            incumbent_accumulate_dtype=inc_acc,
            candidate_accumulate_dtype=cand_acc,
            max_bound_utilization=math.inf,
            reasons=(
                *reasons,
                f"[Evolith-Drift-03] Invalid `reduction_layout_audit.reduction_depth`: {exc} "
                "| cannot compute Higham `gamma_k` reduction envelope "
                "| Fix: record positive integer `reduction_depth`.",
            ),
        )

    if red_depth > max_reduction_depth:
        reasons.append(
            f"[Evolith-Drift-01] Candidate `reduction_layout_audit.reduction_depth={red_depth}` exceeds "
            f"trusted `max_reduction_depth={max_reduction_depth}` "
            "| candidates cannot inflate reduction depth to widen Higham `gamma_k` rounding tolerances (`AGENTS.md`) "
            f"| Fix: keep `reduction_depth <= {max_reduction_depth}` or configure trusted `XEngineRSITask.max_reduction_depth`."
        )
    bounded_red_depth = min(red_depth, max_reduction_depth)

    eff_accum_for_tol = "fp32" if cand_acc == "fp64" else cand_acc
    try:
        tol_spec = TensorLeanToleranceSpec.model_validate(
            {
                "dtype": out_dtype,
                "accumulate_dtype": eff_accum_for_tol,
                "reduction_depth": bounded_red_depth,
            }
        )
    except ValueError as exc:
        return ReductionLayoutDriftReport(
            passed=False,
            layout_changed=layout_changed,
            incumbent_accumulate_dtype=inc_acc,
            candidate_accumulate_dtype=cand_acc,
            max_bound_utilization=math.inf,
            reasons=(
                *reasons,
                f"[Evolith-Drift-03] Invalid `output_dtype={out_dtype}` in `reduction_layout_audit`: {exc} "
                "| unsupported output storage format | Fix: use a valid `TensorLeanToleranceSpec` dtype.",
            ),
        )

    if precision_track == PrecisionTrack.LOSSLESS and out_dtype in {
        "fp8_e4m3",
        "fp8_e5m2",
        "nvfp4_e2m1",
        "tf32",
    }:
        reasons.append(
            f"[Evolith-Drift-01] `output_dtype={out_dtype}` / `accumulate_dtype={cand_acc}` classifies as "
            "`CALIBRATED_LOSSY` and cannot be admitted on trusted `LOSSLESS` track "
            "| sub-BF16 storage or sub-FP32 accumulation violates lossless numerical contract "
            "| Fix: keep output dtype in `{bf16, fp16, fp32}` with `fp32` accumulation on `LOSSLESS`."
        )

    max_util = 0.0
    max_sample_abs_err: float | None = None
    raw_samples = raw_audit.get("samples")
    has_summary_drift = "observed_max_abs_drift" in raw_audit

    if raw_samples is not None:
        if not isinstance(raw_samples, list) or not raw_samples:
            reasons.append(
                "[Evolith-Drift-03] `reduction_layout_audit.samples` must be a non-empty list when provided "
                "| empty sample array cannot attest reduction-layout drift safety "
                "| Fix: record concrete reduction sample vectors (`candidate_value`, `values`, optional `weights`)."
            )
        else:
            for idx, sample in enumerate(raw_samples):
                if not isinstance(sample, dict):
                    reasons.append(
                        f"[Evolith-Drift-03] `reduction_layout_audit.samples[{idx}]` must be an object "
                        "| malformed reduction sample | Fix: pass `{candidate_value, values, weights?}`."
                    )
                    continue
                try:
                    cand_v = _strict_float(sample.get("candidate_value"), "candidate_value")
                    vals = _strict_float_seq(sample.get("values"), "values")
                    raw_w = sample.get("weights")
                    weights = (
                        _strict_float_seq(raw_w, "weights")
                        if raw_w is not None
                        else [1.0] * len(vals)
                    )
                    if len(vals) > max_reduction_depth:
                        reasons.append(
                            f"[Evolith-Drift-01] `reduction_layout_audit.samples[{idx}]` vector length "
                            f"`len(values)={len(vals)}` exceeds trusted `max_reduction_depth={max_reduction_depth}` "
                            "| zero-padding or oversized sample vectors cannot bypass `max_reduction_depth` to widen Higham `gamma_k` bounds (`AGENTS.md`) "
                            f"| Fix: keep sample vector length `<= {max_reduction_depth}` without phantom zero-padding."
                        )
                        continue
                    acc_u = {"fp64": 2.0**-53, "fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}[
                        cand_acc
                    ]
                    active_sample_depth = effective_higham_summand_count(
                        weights, vals, unit_roundoff=acc_u
                    )
                    if sample.get("reduction_depth") is not None:
                        s_depth = _strict_int(sample["reduction_depth"], "samples.reduction_depth")
                        if s_depth < 1:
                            raise ValueError("`samples.reduction_depth` must be >= 1")
                        if s_depth > active_sample_depth or s_depth > max_reduction_depth:
                            reasons.append(
                                f"[Evolith-Drift-01] `reduction_layout_audit.samples[{idx}].reduction_depth={s_depth}` "
                                f"exceeds non-zero sample summand count `{active_sample_depth}` / trusted ceiling `{max_reduction_depth}` "
                                "| candidates cannot claim phantom or zero-padded summands to widen sample error bounds (`AGENTS.md`) "
                                "| Fix: match sample `reduction_depth` to the non-zero `values` summands."
                            )
                            continue
                    sample_tol_spec = tol_spec.model_copy(
                        update={"reduction_depth": active_sample_depth}
                    )
                    rep = evaluate_condition_scaled_error_bound(
                        cand_v,
                        weights,
                        vals,
                        spec_tol=sample_tol_spec,
                        context_label=f"triton_reduction_sample[{idx}]",
                    )
                except ValueError as exc:
                    reasons.append(
                        f"[Evolith-Drift-03] Malformed `reduction_layout_audit.samples[{idx}]`: {exc} "
                        "| invalid sample schema | Fix: match `weights` and `values` lengths with numeric floats."
                    )
                    continue
                max_util = max(max_util, rep.bound_utilization)
                max_sample_abs_err = (
                    rep.abs_error
                    if max_sample_abs_err is None
                    else max(max_sample_abs_err, rep.abs_error)
                )
                if not rep.passed:
                    reasons.append(
                        f"[Evolith-Drift-02] Compiler reduction-layout drift exceeded condition-scaled bound on sample {idx}: "
                        f"{rep.diagnostic}"
                    )

    if has_summary_drift:
        try:
            obs_drift = _strict_float(
                raw_audit.get("observed_max_abs_drift"), "observed_max_abs_drift"
            )
            if not math.isfinite(obs_drift) or obs_drift < 0.0:
                raise ValueError("`observed_max_abs_drift` must be finite and >= 0.0")
            if max_sample_abs_err is not None and obs_drift + 1e-12 < max_sample_abs_err:
                reasons.append(
                    f"[Evolith-Drift-03] Summary `observed_max_abs_drift={obs_drift:.6g}` is smaller than "
                    f"attached sample error `{max_sample_abs_err:.6g}` "
                    "| summary supremum drift must upper-bound all observed sample errors "
                    "| Fix: report the true global maximum absolute drift across all evaluated outputs."
                )
            if "magnitude_sum" not in raw_audit or raw_audit.get("magnitude_sum") is None:
                reasons.append(
                    f"[Evolith-Drift-03] Reduction layout summary `observed_max_abs_drift={obs_drift:.6g}` "
                    "omits independent `magnitude_sum` (`A`) required to bound condition-scaled error "
                    "| unrelated passing `samples` cannot mask or certify an unbounded summary drift supremum "
                    "| Fix: supply finite `magnitude_sum = sum(|w_j * v_j|)` for the worst-case summary drift element."
                )
            else:
                mag_sum = _strict_float(raw_audit.get("magnitude_sum"), "magnitude_sum")
                if not math.isfinite(mag_sum) or mag_sum < 0.0:
                    raise ValueError("`magnitude_sum` must be finite and >= 0.0")
                if raw_audit.get("max_operand_abs") is not None:
                    max_op_abs = _strict_float(
                        raw_audit.get("max_operand_abs"), "max_operand_abs"
                    )
                    if not math.isfinite(max_op_abs) or max_op_abs < 0.0:
                        raise ValueError("`max_operand_abs` must be finite and >= 0.0")
                    if mag_sum > bounded_red_depth * max_op_abs * (1.0 + 1e-6) + 1e-12:
                        reasons.append(
                            f"[Evolith-Drift-03] Summary `magnitude_sum={mag_sum:.6g}` exceeds "
                            f"`reduction_depth * max_operand_abs` (`{bounded_red_depth * max_op_abs:.6g}`) "
                            "| inflated `magnitude_sum` would artificially loosen the condition-scaled drift envelope "
                            "| Fix: record the exact un-cancelled magnitude sum `sum(|w_j * v_j|)` of the drift witness row."
                        )
                if cand_acc != "fp64" and mag_sum > bounded_red_depth * 3.4028235e38:
                    reasons.append(
                        f"[Evolith-Drift-03] Summary `magnitude_sum={mag_sum:.6g}` exceeds IEEE FP32 finite summand envelope "
                        f"(`reduction_depth * FLT_MAX`) for `{cand_acc}` accumulator "
                        "| impossible finite FP32 magnitude sum cannot justify out-of-bounds summary drift "
                        "| Fix: record genuine FP32/BF16/FP16 magnitude sum `sum(|w_j * v_j|)`."
                    )
                sum_rep = evaluate_condition_scaled_error_bound(
                    obs_drift,
                    (0.5, -0.5),
                    (mag_sum, mag_sum),
                    spec_tol=tol_spec,
                    context_label="triton_reduction_summary",
                )
                max_util = max(max_util, sum_rep.bound_utilization)
                if not sum_rep.passed:
                    reasons.append(
                        f"[Evolith-Drift-02] Compiler reduction-layout summary drift `observed_max_abs_drift={obs_drift:.6g}` "
                        f"exceeded condition-scaled envelope: {sum_rep.diagnostic}"
                    )
        except ValueError as exc:
            reasons.append(
                f"[Evolith-Drift-03] Invalid summary drift field in `reduction_layout_audit`: {exc} "
                "| non-numeric summary drift | Fix: supply finite numeric `observed_max_abs_drift` and `magnitude_sum`."
            )

    if layout_changed and raw_samples is None and not has_summary_drift:
        reasons.append(
            "[Evolith-Drift-03] Triton/compiler reduction layout changed (`incumbent_layout != candidate_layout`) "
            "with zero `samples` or `observed_max_abs_drift` measurements attached "
            "| layout reordering alters floating-point reduction associativity (Round-6 drift hazard) "
            "| Fix: attach `samples` or `(observed_max_abs_drift, magnitude_sum)` to verify drift stays within Higham/Lachesis condition-scaled bounds."
        )

    return ReductionLayoutDriftReport(
        passed=not reasons,
        layout_changed=layout_changed,
        incumbent_accumulate_dtype=inc_acc,
        candidate_accumulate_dtype=cand_acc,
        max_bound_utilization=max_util,
        reasons=tuple(reasons),
    )


def _check_lachesis_contracts_in_payload(
    payload: dict[str, object],
    reasons: list[str],
    *,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> None:
    """Enforce Lachesis PTX safety + write confinement, condition-scaled bounds, MoE router, reduction-drift, and certificates."""
    if "kernel_audit_passed" in payload:
        kap = payload["kernel_audit_passed"]
        if not isinstance(kap, bool):
            reasons.append(
                "[Evolith-Drift-04] `kernel_audit_passed` must be a boolean "
                "| malformed sealed kernel audit status | Fix: build payload via `build_triton_evolution_audit_bundle`."
            )
        elif not kap:
            reasons.append(
                "[Evolith-Drift-04] Sealed kernel evolution audit bundle failed (`kernel_audit_passed=false`) "
                "| unverified or failed Triton/PTX audit bundles cannot pass admission gates "
                "| Fix: resolve all `kernel_audit_violations` before evaluation."
            )

    if "kernel_audit_violations" in payload:
        raw_kav = payload["kernel_audit_violations"]
        if not isinstance(raw_kav, list) or any(
            not isinstance(v, str) or not v.strip() for v in raw_kav
        ):
            reasons.append(
                "[Evolith-Drift-04] `kernel_audit_violations` must be a list of non-empty diagnostic strings "
                "| malformed sealed kernel audit violations | Fix: build payload via `build_triton_evolution_audit_bundle`."
            )
        elif raw_kav:
            reasons.extend(raw_kav)

    if (
        precision_track == PrecisionTrack.LOSSLESS
        and payload.get("precision_track") is not None
        and str(payload.get("precision_track")).strip().lower() != "lossless"
    ):
        reasons.append(
            f"[Evolith-Drift-01] Candidate payload attempted to downgrade trusted `LOSSLESS` track to "
            f"`{payload.get('precision_track')}` "
            "| admission precision track is trusted Ring-0 configuration (`AGENTS.md`) "
            "| Fix: remove candidate `precision_track` overrides or run an authorized `CALIBRATED_LOSSY` task."
        )

    trusted_out_list: list[str] | None = (
        [
            format_canonical_output_param_grant(p)
            for p in allowed_output_params
            if isinstance(p, str) and p.strip()
        ]
        if allowed_output_params is not None
        else None
    )
    trusted_out_set: set[str] | None = (
        set(trusted_out_list) if trusted_out_list is not None else None
    )
    eff_allowed_out: list[str] | None = trusted_out_list
    allowed_out_malformed = False

    if "allowed_output_params" in payload and payload["allowed_output_params"] is not None:
        raw_allowed_out = payload["allowed_output_params"]
        if not isinstance(raw_allowed_out, list) or any(
            not isinstance(p, str) or not p.strip() for p in raw_allowed_out
        ):
            allowed_out_malformed = True
            reasons.append(
                "[Evolith-PTX-13] `allowed_output_params` must be a list of non-empty parameter names "
                "| malformed write-confinement contract | Fix: pass `[\"param_out\", ...]`."
            )
        else:
            cand_out_list = [format_canonical_output_param_grant(p) for p in raw_allowed_out]
            if trusted_out_set is None:
                reasons.append(
                    f"[Evolith-PTX-13] Candidate payload declared self-authored `allowed_output_params={cand_out_list}` "
                    "without an external trusted task/caller `allowed_output_params` contract "
                    "| candidates cannot self-authorize writable tensor parameters (`AGENTS.md`) "
                    "| Fix: bind trusted `allowed_output_params` on `XEngineRSITask` / gate caller."
                )
                eff_allowed_out = cand_out_list
            else:
                unauthorized = sorted(
                    {
                        p
                        for p in cand_out_list
                        if not is_output_param_grant_subsumed(p, trusted_out_set)
                    }
                )
                if unauthorized:
                    reasons.append(
                        f"[Evolith-PTX-13] Candidate payload attempted to widen trusted `allowed_output_params` "
                        f"with unauthorized parameter(s) {unauthorized} (trusted={sorted(trusted_out_set)}) "
                        "| candidates may only tighten write-set confinement, never widen it (`AGENTS.md`) "
                        "| Fix: restrict `allowed_output_params` to a subset of trusted output parameters."
                    )
                eff_allowed_out = [
                    p for p in cand_out_list if is_output_param_grant_subsumed(p, trusted_out_set)
                ]

    raw_ptx_source = payload.get("ptx_source")
    if "ptx_source" in payload and raw_ptx_source is not None and (
        not isinstance(raw_ptx_source, str) or not raw_ptx_source.strip()
    ):
        reasons.append(
            "[Evolith-PTX-09] `ptx_source` is empty or non-string "
            "| blank PTX text cannot be certified SAFE | Fix: supply non-empty compiled `.ptx` text."
        )
    elif isinstance(raw_ptx_source, str) and raw_ptx_source.strip():
        fail_unmodeled = payload.get("fail_closed_unmodeled", False)
        req_fp_round = payload.get("require_explicit_fp_rounding", False)
        if not isinstance(fail_unmodeled, bool) or not isinstance(req_fp_round, bool):
            reasons.append(
                "[Evolith-PTX-09] `fail_closed_unmodeled` and `require_explicit_fp_rounding` must be booleans "
                "| invalid PTX audit configuration | Fix: pass boolean flags."
            )
        elif not allowed_out_malformed:
            ptx_rep = audit_ptx_safety(
                raw_ptx_source,
                fail_closed_unmodeled=fail_unmodeled,
                require_explicit_fp_rounding=req_fp_round,
                allowed_output_params=eff_allowed_out,
            )
            if not ptx_rep.passed:
                reasons.extend(f.message for f in ptx_rep.findings)
            if not ptx_rep.kernels_audited and not any(
                "[Evolith-PTX-13]" in f.message or "[Evolith-PTX-09]" in f.message
                for f in ptx_rep.findings
            ):
                reasons.append(
                    "[Evolith-PTX-09] `ptx_source` contains zero `.entry` kernel entrypoints "
                    "| comment-only (`// no kernel`) or header-only PTX cannot certify kernel safety "
                    "| Fix: attach compiled `.ptx` containing at least one `.entry` kernel."
                )
            has_global_writes = any(
                bool(roots) for roots in ptx_rep.global_write_roots.values()
            )
            if trusted_out_set is None and has_global_writes:
                observed_roots = sorted(
                    {r for roots in ptx_rep.global_write_roots.values() for r in roots}
                )
                reasons.append(
                    f"[Evolith-PTX-13] PTX payload performs `.global` writes ({observed_roots}) "
                    "without an external trusted task/caller `allowed_output_params` whitelist "
                    "| omitting the trusted output parameter contract leaves read-only input tensors unprotected (`AGENTS.md`) "
                    "| Fix: configure `XEngineRSITask.allowed_output_params` (or pass trusted `allowed_output_params` to the gate)."
                )
    elif eff_allowed_out is not None and not allowed_out_malformed:
        reasons.append(
            f"[Evolith-PTX-13] Write-confinement contract `allowed_output_params={eff_allowed_out}` "
            "requires non-empty `ptx_source` "
            "| cannot certify global write-set confinement when compiled PTX is omitted "
            "| Fix: attach `ptx_source` alongside `allowed_output_params`."
        )

    if "condition_scaled_checks" in payload and payload["condition_scaled_checks"] is not None:
        raw_cs = payload["condition_scaled_checks"]
        if not isinstance(raw_cs, list) or not raw_cs:
            reasons.append(
                "[Evolith-TL-04] `condition_scaled_checks` must be a non-empty list of check objects "
                "| empty or malformed numerical verification array | Fix: emit >=1 condition-scaled check object."
            )
        else:
            for idx, item in enumerate(raw_cs):
                if not isinstance(item, dict):
                    reasons.append(
                        f"[Evolith-TL-04] `condition_scaled_checks[{idx}]` must be an object "
                        "| malformed check entry | Fix: pass `{candidate_value, values, weights?}`."
                    )
                    continue
                try:
                    cand_val = _strict_float(item.get("candidate_value"), "candidate_value")
                    vals = _strict_float_seq(item.get("values"), "values")
                    raw_w = item.get("weights")
                    weights = (
                        _strict_float_seq(raw_w, "weights")
                        if raw_w is not None
                        else [1.0] * len(vals)
                    )
                    eps_opt = (
                        _strict_float(item["eps_rel_mag"], "eps_rel_mag")
                        if item.get("eps_rel_mag") is not None
                        else None
                    )
                    delta_val = (
                        _strict_float(item["delta_max_val"], "delta_max_val")
                        if item.get("delta_max_val") is not None
                        else 0.0
                    )
                    floor_val = (
                        _strict_float(item["subnormal_floor"], "subnormal_floor")
                        if item.get("subnormal_floor") is not None
                        else 2.0**-25
                    )
                    spec_tol: TensorLeanToleranceSpec | None = None
                    if item.get("spec_tol") is not None:
                        if not isinstance(item["spec_tol"], dict):
                            raise ValueError("`spec_tol` must be an object")
                        spec_tol = TensorLeanToleranceSpec.model_validate(item["spec_tol"])
                    label = str(item.get("label") or f"condition_scaled[{idx}]")
                    if len(vals) > max_reduction_depth:
                        reasons.append(
                            f"[Evolith-TL-04] `{label}` vector length `len(values)={len(vals)}` exceeds "
                            f"trusted `max_reduction_depth={max_reduction_depth}` "
                            "| zero-padding or oversized vectors cannot bypass `max_reduction_depth` to widen Higham `gamma_k` bounds (`AGENTS.md`) "
                            f"| Fix: keep `len(values) <= {max_reduction_depth}` without phantom zero-padding."
                        )
                        continue
                    acc_dt_cs = spec_tol.accumulate_dtype if spec_tol is not None else "fp32"
                    acc_u_cs = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}[acc_dt_cs]
                    sample_vec_depth = effective_higham_summand_count(
                        weights, vals, unit_roundoff=acc_u_cs
                    )
                    declared_item_depths: list[int] = []
                    if item.get("reduction_depth") is not None:
                        d_top = _strict_int(item["reduction_depth"], "reduction_depth")
                        if d_top < 1:
                            raise ValueError("`reduction_depth` must be >= 1")
                        declared_item_depths.append(d_top)
                    if (
                        isinstance(item.get("spec_tol"), dict)
                        and item["spec_tol"].get("reduction_depth") is not None
                    ):
                        d_spec = _strict_int(
                            item["spec_tol"]["reduction_depth"], "spec_tol.reduction_depth"
                        )
                        if d_spec < 1:
                            raise ValueError("`spec_tol.reduction_depth` must be >= 1")
                        declared_item_depths.append(d_spec)
                    if any(
                        d > sample_vec_depth or d > max_reduction_depth
                        for d in declared_item_depths
                    ):
                        reasons.append(
                            f"[Evolith-TL-04] `{label}` declared `reduction_depth={max(declared_item_depths)}` "
                            f"exceeding concrete `values` length `{sample_vec_depth}` / trusted ceiling `{max_reduction_depth}` "
                            "| candidates cannot inflate `reduction_depth` to widen Higham `gamma_k` error bounds (`AGENTS.md`) "
                            "| Fix: omit `reduction_depth` or match it to the concrete `values` vector."
                        )
                        continue
                    if spec_tol is not None and spec_tol.reduction_depth != sample_vec_depth:
                        spec_tol = spec_tol.model_copy(
                            update={"reduction_depth": sample_vec_depth}
                        )
                    if precision_track == PrecisionTrack.LOSSLESS:
                        if spec_tol is not None:
                            eff_out_dt = spec_tol.output_dtype or spec_tol.dtype
                            is_sub_bf16 = spec_tol.dtype in {
                                "fp8_e4m3",
                                "fp8_e5m2",
                                "nvfp4_e2m1",
                                "tf32",
                            } or eff_out_dt in {
                                "fp8_e4m3",
                                "fp8_e5m2",
                                "nvfp4_e2m1",
                                "tf32",
                            }
                            spec_track, _ = classify_precision_track_from_spec_tol(spec_tol)
                            if (
                                is_sub_bf16
                                or spec_tol.accumulate_dtype != "fp32"
                                or (
                                    isinstance(item.get("spec_tol"), dict)
                                    and "max_rel_err" in item["spec_tol"]
                                    and spec_track != PrecisionTrack.LOSSLESS
                                )
                            ):
                                reasons.append(
                                    f"[Evolith-TL-04] `{label}` attempted to use lossy `spec_tol` (`dtype={spec_tol.dtype}`, "
                                    f"`accumulate_dtype={spec_tol.accumulate_dtype}`) on trusted `LOSSLESS` track "
                                    "| candidates cannot weaken `LOSSLESS` tolerance envelopes (`AGENTS.md`) "
                                    "| Fix: use `{bf16, fp16, fp32}` with `fp32` accumulation on `LOSSLESS`."
                                )
                                continue
                        eps_ceiling = 3.0 * (2.0**-8) + higham_gamma(
                            sample_vec_depth,
                            2.0**-24,
                        )
                        if (
                            (eps_opt is not None and eps_opt > eps_ceiling)
                            or delta_val > 2.0**-7
                            or floor_val > 2.0**-14
                        ):
                            reasons.append(
                                f"[Evolith-TL-04] `{label}` supplied loosened tolerance parameters "
                                f"(`eps_rel_mag={eps_opt}`, `delta_max_val={delta_val}`, `subnormal_floor={floor_val}`) "
                                "exceeding trusted `LOSSLESS` IEEE/BF16 ceilings "
                                "| candidates may only tighten numerical tolerances on `LOSSLESS` (`AGENTS.md`) "
                                "| Fix: omit custom tolerances or tighten them within BF16/FP32 IEEE bounds."
                            )
                            continue
                    cs_rep = evaluate_condition_scaled_error_bound(
                        cand_val,
                        weights,
                        vals,
                        eps_rel_mag=eps_opt,
                        delta_max_val=delta_val,
                        subnormal_floor=floor_val,
                        spec_tol=spec_tol,
                        context_label=label,
                    )
                    if not cs_rep.passed and cs_rep.diagnostic is not None:
                        reasons.append(cs_rep.diagnostic)
                except ValueError as exc:
                    reasons.append(
                        f"[Evolith-TL-04] Malformed `condition_scaled_checks[{idx}]`: {exc} "
                        "| invalid condition-scaled check schema | Fix: provide valid numeric arrays and tolerances."
                    )

    if "moe_router_checks" in payload and payload["moe_router_checks"] is not None:
        raw_mr = payload["moe_router_checks"]
        if not isinstance(raw_mr, list) or not raw_mr:
            reasons.append(
                "[Evolith-TL-05] `moe_router_checks` must be a non-empty list of router check objects "
                "| empty or malformed MoE router verification array | Fix: emit >=1 router check object."
            )
        else:
            for idx, item in enumerate(raw_mr):
                if not isinstance(item, dict):
                    reasons.append(
                        f"[Evolith-TL-05] `moe_router_checks[{idx}]` must be an object "
                        "| malformed router check entry | Fix: pass router verification fields."
                    )
                    continue
                try:
                    logits = _strict_float_seq(item.get("logits"), "logits")
                    sigs = _strict_float_seq(item.get("computed_sigmoids"), "computed_sigmoids")
                    scores = _strict_float_seq(
                        item.get("computed_biased_scores"), "computed_biased_scores"
                    )
                    sel_ids = _strict_int_seq(
                        item.get("selected_expert_ids"), "selected_expert_ids"
                    )
                    biases = (
                        _strict_float_seq(item["biases"], "biases")
                        if item.get("biases") is not None
                        else None
                    )
                    sel_weights = (
                        _strict_float_seq(item["selected_weights"], "selected_weights")
                        if item.get("selected_weights") is not None
                        else None
                    )
                    num_groups = _strict_int(item.get("num_groups", 8), "num_groups")
                    topk_groups = _strict_int(item.get("topk_groups", 4), "topk_groups")
                    topk_experts = _strict_int(item.get("topk_experts", 8), "topk_experts")
                    group_top_m = _strict_int(item.get("group_top_m", 2), "group_top_m")
                    scale = _strict_float(
                        item.get("routed_scaling_factor", 1.0), "routed_scaling_factor"
                    )
                    norm_eps = _strict_float(item.get("norm_eps", 1e-20), "norm_eps")
                    tanh_bound = _strict_float(
                        item.get("tanh_approx_rel_bound", 2.0**-11), "tanh_approx_rel_bound"
                    )
                    if precision_track == PrecisionTrack.LOSSLESS and (
                        tanh_bound > 2.0**-11 or norm_eps > 1e-4
                    ):
                        reasons.append(
                            f"[Evolith-TL-05] `moe_router_checks[{idx}]` loosened hardware router tolerance "
                            f"(`tanh_approx_rel_bound={tanh_bound}`, `norm_eps={norm_eps}`) on `LOSSLESS` track "
                            "| candidates cannot widen `tanh.approx.f32` (`<= 2^-11`) router error bounds (`AGENTS.md`) "
                            "| Fix: keep `tanh_approx_rel_bound <= 2^-11`."
                        )
                        continue
                    bias_dt = str(item.get("bias_dtype", "bf16"))
                    weight_dt = str(item.get("weight_dtype", "bf16"))
                    if bias_dt not in {"bf16", "fp32"} or weight_dt not in {"bf16", "fp32"}:
                        raise ValueError("`bias_dtype` and `weight_dtype` must be `bf16` or `fp32`")
                    r_rep = verify_factored_moe_router_contract(
                        logits=logits,
                        computed_sigmoids=sigs,
                        computed_biased_scores=scores,
                        selected_expert_ids=sel_ids,
                        biases=biases,
                        num_groups=num_groups,
                        topk_groups=topk_groups,
                        topk_experts=topk_experts,
                        group_top_m=group_top_m,
                        selected_weights=sel_weights,
                        routed_scaling_factor=scale,
                        norm_eps=norm_eps,
                        tanh_approx_rel_bound=tanh_bound,
                        bias_dtype="bf16" if bias_dt == "bf16" else "fp32",
                        weight_dtype="bf16" if weight_dt == "bf16" else "fp32",
                    )
                    if not r_rep.passed:
                        reasons.extend(r_rep.violations)
                except ValueError as exc:
                    reasons.append(
                        f"[Evolith-TL-05] Malformed `moe_router_checks[{idx}]`: {exc} "
                        "| invalid MoE router check schema | Fix: supply matching numeric arrays and group dimensions."
                    )

    if "adam_checks" in payload:
        layout = payload.get("reduction_layout_audit")
        if not isinstance(layout, dict) or layout.get("output_dtype") != "fp32":
            reasons.append("[Evolith-TL-11] FusedAdam requires FP32 | incompatible storage | Fix: use fp32.")
        reasons.extend(verify_adam_checks(payload["adam_checks"]).violations)

    if "fa4_row_checks" in payload or fa4_inputs_sha256 is not None:
        layout = payload.get("reduction_layout_audit")
        fa4 = verify_fa4_row_checks(
            payload.get("fa4_row_checks"),
            output_dtype=layout.get("output_dtype") if isinstance(layout, dict) else None,
            max_reduction_depth=max_reduction_depth,
        )
        reasons.extend(fa4.violations)
        if fa4_inputs_sha256 is not None and fa4.inputs_sha256 != fa4_inputs_sha256:
            reasons.append(
                "[Evolith-TL-07] FA4 input digest mismatch | required rows missing or changed "
                "| Fix: rerun the trusted probe on the pinned Q/K/V rows and scale."
            )

    if "sealkv_merge_checks" in payload and payload["sealkv_merge_checks"] is not None:
        raw_skv = payload["sealkv_merge_checks"]
        if not isinstance(raw_skv, list) or not raw_skv:
            reasons.append(
                "[Evolith-TL-06] `sealkv_merge_checks` must be a non-empty list of split-KV merge check objects "
                "| empty or malformed SealKV merge verification array | Fix: emit >=1 split-KV merge check object."
            )
        else:
            for idx, item in enumerate(raw_skv):
                if not isinstance(item, dict):
                    reasons.append(
                        f"[Evolith-TL-06] `sealkv_merge_checks[{idx}]` must be an object "
                        "| malformed SealKV check entry | Fix: pass `{split_outputs, candidate_output, split_lses | (split_maxes, split_sums)}`."
                    )
                    continue
                try:
                    label = str(item.get("label") or f"sealkv_merge[{idx}]")
                    split_outs = _strict_float_matrix(item.get("split_outputs"), "split_outputs")
                    if len(split_outs) > max_reduction_depth:
                        reasons.append(
                            f"[Evolith-TL-06] `{label}` split count `len(split_outputs)={len(split_outs)}` exceeds "
                            f"trusted `max_reduction_depth={max_reduction_depth}` "
                            "| phantom masked/zero split padding cannot bypass `max_reduction_depth` to widen `SealKV` `epsO(k)` bounds (`AGENTS.md`) "
                            f"| Fix: keep `len(split_outputs) <= {max_reduction_depth}` without phantom split padding."
                        )
                        continue
                    cand_out = _strict_float_seq(item.get("candidate_output"), "candidate_output")
                    sp_lses = (
                        _strict_float_or_neg_inf_seq(item["split_lses"], "split_lses")
                        if item.get("split_lses") is not None
                        else None
                    )
                    sp_maxes = (
                        _strict_float_or_neg_inf_seq(item["split_maxes"], "split_maxes")
                        if item.get("split_maxes") is not None
                        else None
                    )
                    sp_sums = (
                        _strict_float_seq(item["split_sums"], "split_sums")
                        if item.get("split_sums") is not None
                        else None
                    )
                    cand_lse = (
                        _strict_float_or_neg_inf(item["candidate_lse"], "candidate_lse")
                        if item.get("candidate_lse") is not None
                        else None
                    )
                    log_base = str(item.get("log_base", "exp2")).strip().lower()
                    if log_base not in {"exp2", "exp"}:
                        raise ValueError("`log_base` must be 'exp2' or 'exp'")
                    rla_obj = payload.get("reduction_layout_audit")
                    kernel_out_dt = (
                        str(rla_obj.get("output_dtype")).strip().lower()
                        if isinstance(rla_obj, dict) and rla_obj.get("output_dtype") is not None
                        else None
                    )
                    default_skv_out = (
                        kernel_out_dt
                        if kernel_out_dt in {"bf16", "fp16", "fp32"}
                        else "bf16"
                    )
                    out_dt = str(item.get("output_dtype", default_skv_out)).strip().lower()
                    acc_dt = str(item.get("accumulate_dtype", "fp32")).strip().lower()
                    lse_dt = str(item.get("lse_dtype", "fp32")).strip().lower()
                    if (
                        out_dt not in {"bf16", "fp16", "fp32"}
                        or acc_dt not in {"fp32", "fp16", "bf16"}
                        or lse_dt not in {"fp32", "bf16", "fp16"}
                    ):
                        raise ValueError(
                            "`output_dtype`/`accumulate_dtype`/`lse_dtype` must be in {'bf16', 'fp16', 'fp32'}"
                        )
                    out_roundoff = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}
                    if (
                        kernel_out_dt in out_roundoff
                        and out_roundoff[out_dt] > out_roundoff[kernel_out_dt]
                    ):
                        reasons.append(
                            f"[Evolith-TL-06] `{label}` declared `output_dtype={out_dt}` wider than "
                            f"kernel `output_dtype={kernel_out_dt}` "
                            "| candidates cannot loosen `SealKV` output rounding bounds beyond the kernel's actual output storage dtype (`AGENTS.md`) "
                            f"| Fix: match `sealkv_merge_checks` `output_dtype` to `{kernel_out_dt}` (or tighter)."
                        )
                        continue
                    if precision_track == PrecisionTrack.LOSSLESS and (
                        acc_dt != "fp32" or lse_dt != "fp32"
                    ):
                        reasons.append(
                            f"[Evolith-TL-06] `{label}` declared narrow `accumulate_dtype={acc_dt}` / `lse_dtype={lse_dt}` on trusted `LOSSLESS` track "
                            "| split-KV online softmax rescaling, accumulation, and LSE output must remain in `fp32` on `LOSSLESS` (`AGENTS.md`) "
                            "| Fix: keep `accumulate_dtype='fp32'` and `lse_dtype='fp32'`."
                        )
                        continue
                    part_norm = item.get("partials_normalized", True)
                    if not isinstance(part_norm, bool):
                        raise ValueError("`partials_normalized` must be a boolean")
                    max_spread = (
                        _strict_float(item["max_lse_spread"], "max_lse_spread")
                        if item.get("max_lse_spread") is not None
                        else None
                    )
                    skv_rep = verify_sealkv_split_attention_merge(
                        split_outputs=split_outs,
                        candidate_output=cand_out,
                        split_lses=sp_lses,
                        split_maxes=sp_maxes,
                        split_sums=sp_sums,
                        candidate_lse=cand_lse,
                        log_base="exp2" if log_base == "exp2" else "exp",
                        output_dtype=(
                            "bf16" if out_dt == "bf16" else ("fp16" if out_dt == "fp16" else "fp32")
                        ),
                        accumulate_dtype=(
                            "fp32" if acc_dt == "fp32" else ("fp16" if acc_dt == "fp16" else "bf16")
                        ),
                        lse_dtype=(
                            "fp32" if lse_dt == "fp32" else ("bf16" if lse_dt == "bf16" else "fp16")
                        ),
                        partials_normalized=part_norm,
                        max_lse_spread=max_spread,
                        context_label=label,
                    )
                    if not skv_rep.passed:
                        reasons.extend(skv_rep.violations)
                except ValueError as exc:
                    reasons.append(
                        f"[Evolith-TL-06] Malformed `sealkv_merge_checks[{idx}]`: {exc} "
                        "| invalid SealKV split-KV merge check schema | Fix: supply valid numeric `split_outputs`, `candidate_output`, and `split_lses` / `(split_maxes, split_sums)`."
                    )

    if "reduction_layout_audit" in payload and payload["reduction_layout_audit"] is not None:
        drift_rep = audit_triton_reduction_layout_drift(
            payload["reduction_layout_audit"],
            precision_track=precision_track,
            max_reduction_depth=max_reduction_depth,
        )
        if not drift_rep.passed:
            reasons.extend(drift_rep.reasons)

    if "protocol_witness_certificates" in payload and payload["protocol_witness_certificates"] is not None:
        raw_certs = payload["protocol_witness_certificates"]
        if not isinstance(raw_certs, list) or not raw_certs:
            reasons.append(
                "[Evolith-Cert-01] `protocol_witness_certificates` must be a non-empty list "
                "| empty certificate list cannot attest protocol execution | Fix: attach >=1 `ProtocolWitnessCertificate`."
            )
        else:
            for idx, item in enumerate(raw_certs):
                try:
                    cert = ProtocolWitnessCertificate.model_validate(item)
                    chk = verify_protocol_witness_certificate(cert)
                    if not chk.checked and chk.reason is not None:
                        reasons.append(chk.reason)
                except ValueError as exc:
                    reasons.append(
                        f"[Evolith-Cert-01] Malformed `protocol_witness_certificates[{idx}]`: {exc} "
                        "| invalid witness certificate schema | Fix: seal certificate via `build_protocol_witness_certificate`."
                    )



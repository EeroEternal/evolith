"""Unit tests for automatic warmup coverage gap discovery and minimum-cover solver."""

from __future__ import annotations

from typing import Any

import pytest

from evolith.xengine.warmup_discovery import (
    XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
    RuntimeDispatchTrace,
    SpecializationKey,
    WarmupContract,
    WarmupCoverageManifest,
    WarmupProbeSpec,
    adapt_xengine_warmup_manifest,
    discover_warmup_gaps,
)


def _key(
    *,
    backend: str = "sm120",
    kernel: str = "fused_moe",
    dtype: str = "bf16",
    shape_bucket: int | str = 16,
    alignment: int = 16,
    has_aux_save_states: bool = False,
    mixed_step: bool = False,
    spec_width: int = 0,
    graph_mode: str = "full_cudagraph",
) -> SpecializationKey:
    return SpecializationKey(
        backend=backend,
        kernel=kernel,
        dtype=dtype,
        shape_bucket=shape_bucket,
        alignment=alignment,
        has_aux_save_states=has_aux_save_states,
        mixed_step=mixed_step,
        spec_width=spec_width,
        graph_mode=graph_mode,
    )


def _contract() -> WarmupContract:
    return WarmupContract(
        allowed_backends=["sm120"],
        allowed_kernels=["fused_moe", "paged_attn", "gdn_step"],
        allowed_dtypes=["bf16", "fp8"],
        allowed_shape_buckets=[1, 8, 16, 32, 64],
        allowed_alignments=[8, 16],
        max_spec_width=4,
        allowed_graph_modes=["full_cudagraph", "piecewise"],
        allow_aux_save_states=True,
        allow_mixed_step=True,
    )


def test_greedy_minimum_cover_eliminates_recompilations_with_minimal_startup_time() -> None:
    warmed = _key(kernel="fused_moe", shape_bucket=16, spec_width=0)
    miss_a = _key(kernel="fused_moe", shape_bucket=32, spec_width=2, mixed_step=True)
    miss_b = _key(kernel="paged_attn", shape_bucket=32, spec_width=2, mixed_step=True)
    miss_c = _key(kernel="gdn_step", shape_bucket=32, has_aux_save_states=True, spec_width=2)

    manifest = WarmupCoverageManifest(
        manifest_id="sm120-startup-v1",
        warmed_keys=[warmed],
        contract=_contract(),
    )
    traces = [
        RuntimeDispatchTrace(key=warmed, recompilation_count=0, dispatch_count=200),
        RuntimeDispatchTrace(key=miss_a, recompilation_count=2, dispatch_count=50),
        RuntimeDispatchTrace(key=miss_b, recompilation_count=3, dispatch_count=50),
        RuntimeDispatchTrace(key=miss_c, recompilation_count=1, dispatch_count=20),
    ]

    # Combined probe covers miss_a + miss_b + miss_c for 90ms vs 50ms each (150ms).
    combined_probe = WarmupProbeSpec(
        probe_id="mixed_step_b32_sw2_probe",
        covers=[miss_a, miss_b, miss_c],
        estimated_startup_ms=90.0,
    )
    expensive_pair = WarmupProbeSpec(
        probe_id="pair_probe",
        covers=[miss_a, miss_b],
        estimated_startup_ms=80.0,
    )
    single_c = WarmupProbeSpec(
        probe_id="single_c",
        covers=[miss_c],
        estimated_startup_ms=40.0,
    )

    report = discover_warmup_gaps(
        manifest,
        traces,
        candidate_probes=[expensive_pair, single_c, combined_probe],
    )
    assert report.observed_unique_keys == 4
    assert len(report.already_warmed_keys) == 1
    assert report.manifest_drift_keys == []
    assert len(report.uncovered_keys) == 3
    assert report.rejected_out_of_contract == []
    assert [p.probe_id for p in report.selected_probes] == ["mixed_step_b32_sw2_probe"]
    assert report.estimated_added_startup_ms == pytest.approx(90.0)
    assert report.residual_uncovered_keys == []
    assert report.observed_runtime_recompilations == 6
    assert report.predicted_in_contract_recompilations == 0
    assert report.predicted_runtime_recompilations == 0


def test_out_of_contract_shapes_are_rejected_not_warmed() -> None:
    manifest = WarmupCoverageManifest(
        manifest_id="sm120-startup-v1",
        warmed_keys=[],
        contract=_contract(),
    )
    in_contract = _key(kernel="paged_attn", shape_bucket=16, spec_width=2)
    bad_shape = _key(kernel="paged_attn", shape_bucket=137, spec_width=2)
    bad_spec = _key(kernel="paged_attn", shape_bucket=16, spec_width=9)
    bad_align = _key(kernel="paged_attn", shape_bucket=16, alignment=3)

    smuggling_probe = WarmupProbeSpec(
        probe_id="smuggling_probe",
        covers=[in_contract, bad_shape],
        estimated_startup_ms=10.0,
    )

    report = discover_warmup_gaps(
        manifest,
        [
            RuntimeDispatchTrace(key=in_contract, recompilation_count=1, dispatch_count=10),
            RuntimeDispatchTrace(key=bad_shape, recompilation_count=4, dispatch_count=4),
            RuntimeDispatchTrace(key=bad_spec, recompilation_count=2, dispatch_count=2),
            RuntimeDispatchTrace(key=bad_align, recompilation_count=1, dispatch_count=1),
        ],
        candidate_probes=[smuggling_probe],
        default_single_key_startup_ms=25.0,
    )
    assert report.uncovered_keys == [in_contract]
    assert len(report.rejected_out_of_contract) == 3
    reasons = {item.reason for item in report.rejected_out_of_contract}
    assert "out_of_contract_shape_bucket:137" in reasons
    assert "spec_width_exceeds_contract:9>4" in reasons
    assert "unsupported_alignment:3" in reasons

    # The smuggling probe must be ignored; only the in-contract key gets an auto probe.
    assert all(p.probe_id != "smuggling_probe" for p in report.selected_probes)
    assert len(report.selected_probes) == 1
    assert report.selected_probes[0].covers == [in_contract]
    assert report.predicted_in_contract_recompilations == 0
    assert report.predicted_runtime_recompilations == 7


def test_manifest_drift_and_budget_limits_are_reported_honestly() -> None:
    warmed = _key(kernel="fused_moe", shape_bucket=16)
    miss_1 = _key(kernel="fused_moe", shape_bucket=32)
    miss_2 = _key(kernel="fused_moe", shape_bucket=64)

    manifest = WarmupCoverageManifest(
        manifest_id="sm120-startup-v2",
        warmed_keys=[warmed],
        contract=_contract(),
    )
    report = discover_warmup_gaps(
        manifest,
        [
            RuntimeDispatchTrace(key=warmed, recompilation_count=2, dispatch_count=100),
            RuntimeDispatchTrace(key=miss_1, recompilation_count=3, dispatch_count=10),
            RuntimeDispatchTrace(key=miss_2, recompilation_count=5, dispatch_count=10),
        ],
        default_single_key_startup_ms=60.0,
        max_startup_budget_ms=60.0,
    )
    assert report.manifest_drift_keys == [warmed]
    assert len(report.selected_probes) == 1
    # Tie-breaker favors miss_2 (5 recompilations eliminated > 3).
    assert report.selected_probes[0].covers == [miss_2]
    assert report.residual_uncovered_keys == [miss_1]
    assert report.predicted_in_contract_recompilations == 5  # 2 drift + 3 residual
    assert report.predicted_runtime_recompilations == 5


def _xengine_manifest_fixture() -> dict[str, Any]:
    """Real non-empty `xengine.warmup_manifest.v1` payload matching `WarmupCoverageManifest.to_dict()`."""
    return {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "warmed_specs": [
            {
                "key": "sm120::qwen4_gdn_decode::bf16::decode_q1::align=1::aux=0::mixed=0::spec=0::graph=full",
                "backend": "sm120",
                "kernel_name": "qwen4_gdn_decode",
                "dtype": "bf16",
                "shape_bucket": "decode_q1",
                "alignment": 1,
                "has_aux_save_states": False,
                "mixed_step": False,
                "spec_width": 0,
                "graph_mode": "full",
                "warmup_calls": 1,
            },
            {
                "key": "sm120::qwen4_gdn_grouped_prefill::bf16::rows>=128_aligned16::align=16::aux=1::mixed=0::spec=0::graph=eager",
                "backend": "sm120",
                "kernel_name": "qwen4_gdn_grouped_prefill",
                "dtype": "bf16",
                "shape_bucket": "rows>=128_aligned16",
                "alignment": 16,
                "has_aux_save_states": True,
                "mixed_step": False,
                "spec_width": 0,
                "graph_mode": "eager",
                "warmup_calls": 1,
            },
        ],
        "observed_dispatches": [
            {
                "key": "sm120::qwen4_gdn_decode::bf16::decode_q1::align=1::aux=0::mixed=0::spec=0::graph=full",
                "backend": "sm120",
                "kernel_name": "qwen4_gdn_decode",
                "dtype": "bf16",
                "shape_bucket": "decode_q1",
                "alignment": 1,
                "has_aux_save_states": False,
                "mixed_step": False,
                "spec_width": 0,
                "graph_mode": "full",
                "observed_calls": 120,
                "prewarmed": True,
            },
            {
                "key": "sm120::qwen4_gdn_spec_verify::bf16::verify_q4::align=1::aux=1::mixed=0::spec=3::graph=full",
                "backend": "sm120",
                "kernel_name": "qwen4_gdn_spec_verify",
                "dtype": "bf16",
                "shape_bucket": "verify_q4",
                "alignment": 1,
                "has_aux_save_states": True,
                "mixed_step": False,
                "spec_width": 3,
                "graph_mode": "full",
                "observed_calls": 18,
                "prewarmed": False,
            },
        ],
        "unwarmed_runtime_dispatches": [
            "sm120::qwen4_gdn_spec_verify::bf16::verify_q4::align=1::aux=1::mixed=0::spec=3::graph=full"
        ],
        "unused_warmed_specs": [
            "sm120::qwen4_gdn_grouped_prefill::bf16::rows>=128_aligned16::align=16::aux=1::mixed=0::spec=0::graph=eager"
        ],
        "coverage_ratio": 0.5,
        "runtime_jit_compilations": {"qwen4_gdn_spec_verify": 2},
        "total_runtime_jit_compilations": 2,
        "zero_runtime_jit_ok": False,
        "capture_plan": {
            "total_descriptors": 4,
            "warmed_descriptors": 2,
            "deduped_descriptors": 2,
            "warmed": [],
        },
    }


def _qwen4_trusted_contract() -> WarmupContract:
    return WarmupContract(
        allowed_backends=["sm120"],
        allowed_kernels=[
            "qwen4_gdn_decode",
            "qwen4_gdn_grouped_prefill",
            "qwen4_gdn_spec_verify",
        ],
        allowed_dtypes=["bf16"],
        allowed_shape_buckets=["decode_q1", "rows>=128_aligned16", "verify_q4"],
        allowed_alignments=[1, 16],
        max_spec_width=3,
        allowed_graph_modes=["full", "eager", "piecewise"],
        allow_aux_save_states=True,
        allow_mixed_step=True,
    )


def test_adapt_xengine_warmup_manifest_handles_real_fixture_gaps_and_recompilations() -> None:
    payload = _xengine_manifest_fixture()
    contract = _qwen4_trusted_contract()

    manifest, traces = adapt_xengine_warmup_manifest(payload, contract=contract)
    assert manifest.manifest_id == "xengine:sm120:qwen4"
    assert manifest.contract == contract
    assert len(manifest.warmed_keys) == 2
    assert manifest.duplicate_warmed_spec_count == 0
    assert manifest.duplicate_observed_spec_count == 0
    assert len(traces) == 2

    report = discover_warmup_gaps(manifest, traces)
    assert report.observed_unique_keys == 2
    assert len(report.already_warmed_keys) == 1
    assert len(report.uncovered_keys) == 1
    assert report.uncovered_keys[0].kernel == "qwen4_gdn_spec_verify"
    assert report.uncovered_keys[0].spec_width == 3
    assert report.rejected_out_of_contract == []
    assert report.observed_runtime_recompilations == 2
    assert report.predicted_in_contract_recompilations == 0
    assert report.predicted_runtime_recompilations == 0


def test_adapt_xengine_warmup_manifest_deduplicates_and_maps_recompilation_events() -> None:
    payload = _xengine_manifest_fixture()
    warmed = list(payload["warmed_specs"])
    # Intentionally inject duplicate warmed spec and duplicate observed dispatch + optional attrs.
    dup_warmed = dict(warmed[0])
    payload["warmed_specs"] = [warmed[0], dup_warmed, warmed[1]]

    observed = list(payload["observed_dispatches"])
    observed_with_opts = {
        **observed[1],
        "num_seqs": 8,
        "cache_restore_mode": "hybrid_apc",
    }
    payload["observed_dispatches"] = [observed[0], dict(observed[0]), observed_with_opts]
    payload["schema"] = XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION
    payload.pop("schema_version")
    payload["runtime_jit_compilations"] = {}
    payload["recompilation_events"] = [
        {
            "spec": observed_with_opts,
            "recompilation_count": 3,
            "observed_compile_ms": 420.5,
        }
    ]

    manifest, traces = adapt_xengine_warmup_manifest(
        payload,
        contract=_qwen4_trusted_contract(),
        manifest_id="custom-sm120-qwen4",
    )
    assert manifest.manifest_id == "custom-sm120-qwen4"
    assert len(manifest.warmed_keys) == 2
    assert manifest.duplicate_warmed_spec_count == 1
    assert manifest.duplicate_observed_spec_count == 1
    trace_by_kernel = {t.key.kernel: t for t in traces}
    assert trace_by_kernel["qwen4_gdn_decode"].dispatch_count == 240
    assert trace_by_kernel["qwen4_gdn_spec_verify"].recompilation_count == 3
    assert trace_by_kernel["qwen4_gdn_spec_verify"].observed_compile_ms == pytest.approx(420.5)
    assert trace_by_kernel["qwen4_gdn_spec_verify"].key.num_seqs == 8
    assert trace_by_kernel["qwen4_gdn_spec_verify"].key.cache_restore_mode == "hybrid_apc"


def test_adapt_xengine_warmup_manifest_enforces_schema_required_fields_and_trusted_contract() -> None:
    contract = _qwen4_trusted_contract()

    # Unknown / missing / conflicting schema versions rejected.
    with pytest.raises(ValueError, match="Unsupported XEngine warmup manifest schema"):
        adapt_xengine_warmup_manifest(
            {**_xengine_manifest_fixture(), "schema_version": "xengine.warmup_manifest.v2"},
            contract=contract,
        )
    missing_schema = _xengine_manifest_fixture()
    missing_schema.pop("schema_version")
    with pytest.raises(ValueError, match="Unsupported XEngine warmup manifest schema"):
        adapt_xengine_warmup_manifest(missing_schema, contract=contract)
    with pytest.raises(ValueError, match="Conflicting warmup manifest schema"):
        adapt_xengine_warmup_manifest(
            {**_xengine_manifest_fixture(), "schema": "xengine.warmup_manifest.v99"},
            contract=contract,
        )

    # Missing required top-level or spec fields rejected.
    missing_warmed = _xengine_manifest_fixture()
    missing_warmed.pop("warmed_specs")
    with pytest.raises(ValueError, match="warmed_specs"):
        adapt_xengine_warmup_manifest(missing_warmed, contract=contract)

    bad_spec = _xengine_manifest_fixture()
    bad_spec["observed_dispatches"] = [{"backend": "sm120", "dtype": "bf16", "shape_bucket": "x"}]
    with pytest.raises(ValueError, match="kernel_name"):
        adapt_xengine_warmup_manifest(bad_spec, contract=contract)

    # Unmatched runtime JIT compilation kernel fails closed.
    bad_jit = _xengine_manifest_fixture()
    bad_jit["runtime_jit_compilations"] = {"untracked_kernel": 1}
    with pytest.raises(ValueError, match="Unmatched runtime_jit_compilations"):
        adapt_xengine_warmup_manifest(bad_jit, contract=contract)

    # Trusted external contract rejects out-of-contract candidate specs (even if candidate claims it warmed them).
    out_of_contract_spec = {
        "backend": "sm120",
        "kernel_name": "qwen4_gdn_spec_verify",
        "dtype": "bf16",
        "shape_bucket": "verify_q8_unbounded",
        "alignment": 1,
        "has_aux_save_states": True,
        "mixed_step": True,
        "spec_width": 7,
        "graph_mode": "full",
        "observed_calls": 5,
        "prewarmed": True,
    }
    rogue_payload = _xengine_manifest_fixture()
    rogue_payload["warmed_specs"] = [
        *rogue_payload["warmed_specs"],
        out_of_contract_spec,
    ]
    rogue_payload["observed_dispatches"] = [
        *rogue_payload["observed_dispatches"],
        out_of_contract_spec,
    ]
    rogue_payload["runtime_jit_compilations"] = {}

    manifest, traces = adapt_xengine_warmup_manifest(rogue_payload, contract=contract)
    report = discover_warmup_gaps(manifest, traces)
    assert len(report.rejected_out_of_contract) == 1
    assert report.rejected_out_of_contract[0].key.shape_bucket == "verify_q8_unbounded"
    assert report.rejected_out_of_contract[0].reason == "out_of_contract_shape_bucket:verify_q8_unbounded"
    assert all(
        k.shape_bucket != "verify_q8_unbounded"
        for k in report.already_warmed_keys + report.uncovered_keys
    )


def test_r18_declaration_only_runner_none_never_counts_declared_specs_as_warmed() -> None:
    contract = _qwen4_trusted_contract()
    decode_spec = _xengine_manifest_fixture()["warmed_specs"][0]
    observed_decode = _xengine_manifest_fixture()["observed_dispatches"][0]

    # Case 1: runner_present=False, declaration_only, zero observations, legacy warmed_specs populated.
    decl_only_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": False,
        "evidence_status": "declaration_only",
        "declared_specs": [decode_spec],
        "executed_specs": [],
        "verified_specs": [],
        "failed_specs": [],
        "warmed_specs": [decode_spec],
        "observed_dispatches": [],
    }
    manifest, traces = adapt_xengine_warmup_manifest(decl_only_payload, contract=contract)
    assert manifest.warmed_keys == []
    assert len(manifest.declared_keys) == 1
    assert manifest.runner_present is False
    assert manifest.evidence_status == "declaration_only"
    assert manifest.has_failed_warmups is False

    report = discover_warmup_gaps(manifest, traces)
    assert report.evidence_status == "declaration_only"
    assert report.runner_present is False
    assert report.zero_observations is True
    assert report.full_verified_coverage is False

    # Case 2: declaration_only WITH observed dispatch -> dispatch MUST be flagged uncovered!
    decl_only_with_obs = {**decl_only_payload, "observed_dispatches": [observed_decode]}
    manifest2, traces2 = adapt_xengine_warmup_manifest(decl_only_with_obs, contract=contract)
    report2 = discover_warmup_gaps(manifest2, traces2)
    assert report2.already_warmed_keys == []
    assert len(report2.uncovered_keys) == 1
    assert report2.uncovered_keys[0].kernel == "qwen4_gdn_decode"
    assert report2.evidence_status == "declaration_only"
    assert report2.full_verified_coverage is False

    # Case 3: legacy payload without verified_specs key, but runner_present=False -> still NOT warmed!
    legacy_unexec = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": False,
        "evidence_status": "unexecuted",
        "warmed_specs": [decode_spec],
        "observed_dispatches": [observed_decode],
    }
    manifest3, traces3 = adapt_xengine_warmup_manifest(legacy_unexec, contract=contract)
    assert manifest3.warmed_keys == []
    report3 = discover_warmup_gaps(manifest3, traces3)
    assert len(report3.uncovered_keys) == 1
    assert report3.full_verified_coverage is False

    # Case 4: forged runner_present=False claiming non-empty verified_specs is rejected.
    forged = {**decl_only_payload, "verified_specs": [decode_spec]}
    with pytest.raises(ValueError, match="declaration-only"):
        adapt_xengine_warmup_manifest(forged, contract=contract)


def test_r18_partial_failure_manifest_never_reports_full_verified_coverage() -> None:
    contract = _qwen4_trusted_contract()
    fixture = _xengine_manifest_fixture()
    spec_ok = fixture["warmed_specs"][0]
    spec_fail = fixture["warmed_specs"][1]
    obs_ok = fixture["observed_dispatches"][0]

    partial_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "partial_failure",
        "declared_specs": [spec_ok, spec_fail],
        "executed_specs": [spec_ok, spec_fail],
        "verified_specs": [spec_ok],
        "failed_specs": [{"spec": spec_fail, "error": "CUDA_ERROR_OUT_OF_MEMORY"}],
        "warmed_specs": [spec_ok, spec_fail],
        "observed_dispatches": [obs_ok],
        "runtime_jit_compilations": {},
    }
    manifest, traces = adapt_xengine_warmup_manifest(partial_payload, contract=contract)
    assert len(manifest.warmed_keys) == 1
    assert manifest.warmed_keys[0].kernel == "qwen4_gdn_decode"
    assert len(manifest.failed_keys) == 1
    assert manifest.failed_keys[0].kernel == "qwen4_gdn_grouped_prefill"
    assert manifest.has_failed_warmups is True
    assert manifest.evidence_status == "partial_failure"

    report = discover_warmup_gaps(manifest, traces)
    assert report.uncovered_keys == []
    assert report.has_failed_warmups is True
    assert len(report.failed_warmup_keys) == 1
    assert report.evidence_status == "partial_failure"
    assert report.full_verified_coverage is False

    # Contradictory spec in both verified_specs and failed_specs fails closed.
    contradictory = {**partial_payload, "verified_specs": [spec_ok, spec_fail]}
    with pytest.raises(ValueError, match="both verified_specs and failed_specs"):
        adapt_xengine_warmup_manifest(contradictory, contract=contract)


def test_r18_zero_observation_and_real_verified_manifests_with_and_without_gaps() -> None:
    contract = _qwen4_trusted_contract()
    fixture = _xengine_manifest_fixture()
    spec_decode = fixture["warmed_specs"][0]
    spec_prefill = fixture["warmed_specs"][1]
    obs_decode = fixture["observed_dispatches"][0]
    obs_verify = fixture["observed_dispatches"][1]

    # 1. Zero-observation verified payload CANNOT claim full_verified_coverage.
    zero_obs_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "verified",
        "declared_specs": [spec_decode, spec_prefill],
        "executed_specs": [spec_decode, spec_prefill],
        "verified_specs": [spec_decode, spec_prefill],
        "failed_specs": [],
        "observed_dispatches": [],
        "runtime_jit_compilations": {},
    }
    z_manifest, z_traces = adapt_xengine_warmup_manifest(zero_obs_payload, contract=contract)
    z_report = discover_warmup_gaps(z_manifest, z_traces)
    assert len(z_manifest.warmed_keys) == 2
    assert z_report.observed_unique_keys == 0
    assert z_report.zero_observations is True
    assert z_report.has_failed_warmups is False
    assert z_report.evidence_status == "zero_observations"
    assert z_report.full_verified_coverage is False

    # 2. Real verified payload WITHOUT gaps -> full_verified_coverage is True.
    full_ok_payload: dict[str, Any] = {
        **zero_obs_payload,
        "observed_dispatches": [obs_decode],
    }
    ok_manifest, ok_traces = adapt_xengine_warmup_manifest(full_ok_payload, contract=contract)
    ok_report = discover_warmup_gaps(ok_manifest, ok_traces)
    assert ok_report.observed_unique_keys == 1
    assert ok_report.already_warmed_keys == [ok_manifest.warmed_keys[0]]
    assert ok_report.uncovered_keys == []
    assert ok_report.zero_observations is False
    assert ok_report.has_failed_warmups is False
    assert ok_report.evidence_status == "verified"
    assert ok_report.full_verified_coverage is True

    # 3. Real verified payload WITH gap -> verified_with_gaps, full_verified_coverage is False.
    with_gap_payload: dict[str, Any] = {
        **zero_obs_payload,
        "observed_dispatches": [obs_decode, obs_verify],
        "runtime_jit_compilations": {"qwen4_gdn_spec_verify": 2},
    }
    gap_manifest, gap_traces = adapt_xengine_warmup_manifest(with_gap_payload, contract=contract)
    gap_report = discover_warmup_gaps(gap_manifest, gap_traces)
    assert gap_report.observed_unique_keys == 2
    assert len(gap_report.already_warmed_keys) == 1
    assert len(gap_report.uncovered_keys) == 1
    assert gap_report.uncovered_keys[0].kernel == "qwen4_gdn_spec_verify"
    assert gap_report.observed_runtime_recompilations == 2
    assert gap_report.predicted_in_contract_recompilations == 0
    assert gap_report.zero_observations is False
    assert gap_report.has_failed_warmups is False
    assert gap_report.evidence_status == "verified_with_gaps"
    assert gap_report.full_verified_coverage is False


def test_r28_unverified_noop_and_executed_unverified_never_claim_full_verified_coverage() -> None:
    contract = _qwen4_trusted_contract()
    fixture = _xengine_manifest_fixture()
    spec_decode = fixture["warmed_specs"][0]
    obs_decode = fixture["observed_dispatches"][0]

    # 1. Dummy `pass` runner: runner_present=True, invoked_specs populated, executed/verified empty.
    noop_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "unverified_noop_execution",
        "declared_specs": [spec_decode],
        "invoked_specs": [{**spec_decode, "invoked_calls": 1}],
        "executed_specs": [],
        "verified_specs": [],
        "failed_specs": [],
        "warmed_specs": [],
        "observed_dispatches": [obs_decode],
        "runtime_jit_compilations": {},
    }
    noop_manifest, noop_traces = adapt_xengine_warmup_manifest(noop_payload, contract=contract)
    assert len(noop_manifest.invoked_keys) == 1
    assert noop_manifest.executed_keys == []
    assert noop_manifest.warmed_keys == []
    assert noop_manifest.evidence_status == "unverified_noop_execution"

    noop_report = discover_warmup_gaps(noop_manifest, noop_traces)
    assert noop_report.evidence_status == "unverified_noop_execution"
    assert noop_report.full_verified_coverage is False
    assert noop_report.already_warmed_keys == []
    assert len(noop_report.uncovered_keys) == 1

    # Legacy payload with unverified_noop_execution must NOT treat warmed_specs as warmed.
    legacy_noop = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "unverified_noop_execution",
        "warmed_specs": [spec_decode],
        "observed_dispatches": [obs_decode],
    }
    lnoop_manifest, lnoop_traces = adapt_xengine_warmup_manifest(legacy_noop, contract=contract)
    assert lnoop_manifest.warmed_keys == []
    lnoop_report = discover_warmup_gaps(lnoop_manifest, lnoop_traces)
    assert lnoop_report.evidence_status == "unverified_noop_execution"
    assert lnoop_report.full_verified_coverage is False

    # Forged unverified_noop_execution claiming verified_specs or executed_specs fails closed.
    with pytest.raises(ValueError, match="unverified_noop_execution"):
        adapt_xengine_warmup_manifest(
            {**noop_payload, "verified_specs": [spec_decode]},
            contract=contract,
        )
    with pytest.raises(ValueError, match="unverified_noop_execution"):
        adapt_xengine_warmup_manifest(
            {**noop_payload, "executed_specs": [spec_decode]},
            contract=contract,
        )

    # 2. executed_unverified: invoked + executed populated, verified empty -> never full_verified.
    exec_unver_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "executed_unverified",
        "declared_specs": [spec_decode],
        "invoked_specs": [{**spec_decode, "invoked_calls": 1}],
        "executed_specs": [{**spec_decode, "executed_calls": 1}],
        "verified_specs": [],
        "failed_specs": [],
        "observed_dispatches": [obs_decode],
        "runtime_jit_compilations": {},
    }
    eu_manifest, eu_traces = adapt_xengine_warmup_manifest(exec_unver_payload, contract=contract)
    assert len(eu_manifest.invoked_keys) == 1
    assert len(eu_manifest.executed_keys) == 1
    assert eu_manifest.warmed_keys == []
    assert eu_manifest.evidence_status == "executed_unverified"

    eu_report = discover_warmup_gaps(eu_manifest, eu_traces)
    assert eu_report.evidence_status == "executed_unverified"
    assert eu_report.full_verified_coverage is False
    assert len(eu_report.uncovered_keys) == 1

    # Forged executed_unverified claiming non-empty verified_specs fails closed.
    with pytest.raises(ValueError, match="executed_unverified"):
        adapt_xengine_warmup_manifest(
            {**exec_unver_payload, "verified_specs": [spec_decode]},
            contract=contract,
        )

    # Even a manually constructed manifest with warmed_keys + unverified status never passes.
    for status in ("unverified_noop_execution", "executed_unverified"):
        manual = WarmupCoverageManifest(
            manifest_id=f"manual-{status}",
            warmed_keys=[eu_manifest.executed_keys[0]],
            contract=contract,
            runner_present=True,
            evidence_status=status,
        )
        manual_report = discover_warmup_gaps(manual, eu_traces)
        assert manual_report.evidence_status == status
        assert manual_report.full_verified_coverage is False


def test_r28_step_header_inferred_observation_source_tracked_without_breaking_direct_dispatch() -> None:
    contract = _qwen4_trusted_contract()
    fixture = _xengine_manifest_fixture()
    spec_decode = fixture["warmed_specs"][0]
    spec_prefill = fixture["warmed_specs"][1]
    obs_decode = fixture["observed_dispatches"][0]
    obs_verify = fixture["observed_dispatches"][1]

    # 1. Mixed observation sources: direct_dispatch + step_header_inferred.
    mixed_payload: dict[str, Any] = {
        "schema_version": XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION,
        "backend": "sm120",
        "model_family": "qwen4",
        "runner_present": True,
        "evidence_status": "verified",
        "declared_specs": [spec_decode, spec_prefill],
        "invoked_specs": [spec_decode, spec_prefill],
        "executed_specs": [spec_decode, spec_prefill],
        "verified_specs": [spec_decode, spec_prefill],
        "failed_specs": [],
        "observed_dispatches": [
            {**obs_decode, "observation_source": "direct_dispatch"},
            {**obs_verify, "observation_source": "step_header_inferred"},
        ],
        "runtime_jit_compilations": {},
    }
    manifest, traces = adapt_xengine_warmup_manifest(mixed_payload, contract=contract)
    trace_by_kernel = {t.key.kernel: t for t in traces}
    assert trace_by_kernel["qwen4_gdn_decode"].observation_source == "direct_dispatch"
    assert trace_by_kernel["qwen4_gdn_spec_verify"].observation_source == "step_header_inferred"

    report = discover_warmup_gaps(manifest, traces)
    assert report.observation_sources == ["direct_dispatch", "step_header_inferred"]
    assert report.has_step_header_inferred_observations is True
    assert [k.kernel for k in report.step_header_inferred_keys] == ["qwen4_gdn_spec_verify"]
    assert [k.kernel for k in report.already_warmed_keys] == ["qwen4_gdn_decode"]
    assert [k.kernel for k in report.uncovered_keys] == ["qwen4_gdn_spec_verify"]

    # 2. Pure direct-dispatch manifest reports clean direct-dispatch metadata.
    direct_payload: dict[str, Any] = {
        **mixed_payload,
        "observation_source": "direct_dispatch",
        "observed_dispatches": [obs_decode],
    }
    d_manifest, d_traces = adapt_xengine_warmup_manifest(direct_payload, contract=contract)
    d_report = discover_warmup_gaps(d_manifest, d_traces)
    assert d_manifest.observation_source == "direct_dispatch"
    assert d_report.observation_sources == ["direct_dispatch"]
    assert d_report.step_header_inferred_keys == []
    assert d_report.has_step_header_inferred_observations is False
    assert d_report.full_verified_coverage is True

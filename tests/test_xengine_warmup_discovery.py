"""Unit tests for automatic warmup coverage gap discovery and minimum-cover solver."""

from __future__ import annotations

import pytest

from evolith.xengine.warmup_discovery import (
    RuntimeDispatchTrace,
    SpecializationKey,
    WarmupContract,
    WarmupCoverageManifest,
    WarmupProbeSpec,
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

"""Automatic warmup coverage gap discovery and minimum-cost set-cover solver.

Compares a startup `WarmupCoverageManifest` against observed runtime specialization
dispatch/recompilation traces, rejects undeclared out-of-contract shapes rather than
warming unbounded shape spaces, and solves a greedy minimum-cover warmup suite
targeting `runtime_recompilations == 0` with minimal added startup latency.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION = "xengine.warmup_manifest.v1"

NonEmptyStr = Annotated[str, Field(min_length=1)]
NonNegInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
ShapeBucket = int | str


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class SpecializationKey(_StrictModel):
    """Exact kernel/graph specialization identity that determines JIT/capture coverage."""

    backend: NonEmptyStr
    kernel: NonEmptyStr
    dtype: NonEmptyStr
    shape_bucket: ShapeBucket
    alignment: PositiveInt
    has_aux_save_states: bool
    mixed_step: bool
    spec_width: NonNegInt
    graph_mode: NonEmptyStr
    num_seqs: PositiveInt | None = None
    cache_restore_mode: NonEmptyStr | None = None

    @field_validator("shape_bucket")
    @classmethod
    def _validate_shape_bucket(cls, value: ShapeBucket) -> ShapeBucket:
        if isinstance(value, bool):
            raise ValueError("shape_bucket cannot be a boolean")
        if isinstance(value, int):
            if value <= 0:
                raise ValueError("shape_bucket integer must be positive")
            return value
        if not value.strip():
            raise ValueError("shape_bucket string must be non-empty")
        return value

    def canonical_id(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


class WarmupContract(_StrictModel):
    """Declared finite contract bounding which specialization keys may be warmed."""

    allowed_backends: list[NonEmptyStr] = Field(min_length=1)
    allowed_kernels: list[NonEmptyStr] = Field(min_length=1)
    allowed_dtypes: list[NonEmptyStr] = Field(min_length=1)
    allowed_shape_buckets: list[ShapeBucket] = Field(min_length=1)
    allowed_alignments: list[PositiveInt] = Field(min_length=1)
    max_spec_width: NonNegInt
    allowed_graph_modes: list[NonEmptyStr] = Field(min_length=1)
    allow_aux_save_states: bool = True
    allow_mixed_step: bool = True

    def rejection_reason(self, key: SpecializationKey) -> str | None:
        if key.backend not in self.allowed_backends:
            return f"undeclared_backend:{key.backend}"
        if key.kernel not in self.allowed_kernels:
            return f"undeclared_kernel:{key.kernel}"
        if key.dtype not in self.allowed_dtypes:
            return f"undeclared_dtype:{key.dtype}"
        if key.shape_bucket not in self.allowed_shape_buckets:
            return f"out_of_contract_shape_bucket:{key.shape_bucket}"
        if key.alignment not in self.allowed_alignments:
            return f"unsupported_alignment:{key.alignment}"
        if key.spec_width > self.max_spec_width:
            return f"spec_width_exceeds_contract:{key.spec_width}>{self.max_spec_width}"
        if key.graph_mode not in self.allowed_graph_modes:
            return f"undeclared_graph_mode:{key.graph_mode}"
        if key.has_aux_save_states and not self.allow_aux_save_states:
            return "aux_save_states_not_in_contract"
        if key.mixed_step and not self.allow_mixed_step:
            return "mixed_step_not_in_contract"
        return None


_UNEXECUTED_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {
        "declaration_only",
        "declared_only",
        "unexecuted",
        "not_executed",
        "no_runner",
        "unverified_declaration_only",
        "unexecuted_declaration_only",
    }
)
_UNVERIFIED_EXECUTION_STATUSES: frozenset[str] = frozenset(
    {
        "unverified_noop_execution",
        "executed_unverified",
    }
)
_FAILURE_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {
        "partial_failure",
        "partial_warmup_failure",
        "failed",
        "warmup_failed",
    }
)
_STEP_HEADER_INFERRED_SOURCE = "step_header_inferred"


class WarmupCoverageManifest(_StrictModel):
    """Startup manifest declaring warmed specializations and finite contract bounds."""

    manifest_id: NonEmptyStr
    warmed_keys: list[SpecializationKey]
    contract: WarmupContract
    duplicate_warmed_spec_count: NonNegInt = 0
    duplicate_observed_spec_count: NonNegInt = 0
    declared_keys: list[SpecializationKey] = Field(default_factory=list)
    invoked_keys: list[SpecializationKey] = Field(default_factory=list)
    executed_keys: list[SpecializationKey] = Field(default_factory=list)
    failed_keys: list[SpecializationKey] = Field(default_factory=list)
    runner_present: bool | None = None
    evidence_status: NonEmptyStr = "verified"
    observation_source: NonEmptyStr | None = None

    @property
    def has_failed_warmups(self) -> bool:
        return len(self.failed_keys) > 0 or self.evidence_status in _FAILURE_EVIDENCE_STATUSES


class RuntimeDispatchTrace(_StrictModel):
    """Observed runtime dispatch/recompilation counts for one specialization key."""

    key: SpecializationKey
    recompilation_count: NonNegInt
    dispatch_count: PositiveInt = 1
    observed_compile_ms: NonNegFloat = 0.0
    observation_source: NonEmptyStr = "direct_dispatch"


class WarmupProbeSpec(_StrictModel):
    """Startup warmup probe covering one or more specialization keys."""

    probe_id: NonEmptyStr
    covers: list[SpecializationKey] = Field(min_length=1)
    estimated_startup_ms: PositiveFloat


class RejectedSpecialization(_StrictModel):
    key: SpecializationKey
    reason: NonEmptyStr
    recompilation_count: NonNegInt


class WarmupGapReport(_StrictModel):
    schema_version: Literal["evolith.warmup_gap_report.v1"] = "evolith.warmup_gap_report.v1"
    manifest_id: NonEmptyStr
    observed_unique_keys: NonNegInt
    already_warmed_keys: list[SpecializationKey]
    manifest_drift_keys: list[SpecializationKey]
    uncovered_keys: list[SpecializationKey]
    rejected_out_of_contract: list[RejectedSpecialization]
    selected_probes: list[WarmupProbeSpec]
    residual_uncovered_keys: list[SpecializationKey]
    estimated_added_startup_ms: NonNegFloat
    observed_runtime_recompilations: NonNegInt
    predicted_in_contract_recompilations: NonNegInt
    predicted_runtime_recompilations: NonNegInt
    evidence_status: NonEmptyStr = "verified"
    runner_present: bool | None = None
    failed_warmup_keys: list[SpecializationKey] = Field(default_factory=list)
    has_failed_warmups: bool = False
    zero_observations: bool = False
    full_verified_coverage: bool = False
    observation_sources: list[NonEmptyStr] = Field(default_factory=list)
    step_header_inferred_keys: list[SpecializationKey] = Field(default_factory=list)
    has_step_header_inferred_observations: bool = False


def _require_non_bool_int(value: Any, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _require_non_neg_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {type(value).__name__}")
    out = float(value)
    if out < 0.0 or out != out or out == float("inf"):
        raise ValueError(f"{field_name} must be finite and >= 0.0, got {value!r}")
    return out


def _spec_from_xengine_dict(entry: Any, *, context: str) -> SpecializationKey:
    if not isinstance(entry, Mapping):
        raise ValueError(f"{context} entry must be a mapping, got {type(entry).__name__}")
    for required in ("backend", "dtype", "shape_bucket"):
        if required not in entry:
            raise ValueError(f"{context} entry missing required field {required!r}")
    kernel_val = entry.get("kernel_name") if "kernel_name" in entry else entry.get("kernel")
    if kernel_val is None:
        raise ValueError(f"{context} entry missing required field 'kernel_name'")
    alignment = _require_non_bool_int(
        entry.get("alignment", 1), f"{context}.alignment", minimum=1
    )
    spec_width = _require_non_bool_int(
        entry.get("spec_width", 0), f"{context}.spec_width", minimum=0
    )
    has_aux = entry.get("has_aux_save_states", False)
    if not isinstance(has_aux, bool):
        raise ValueError(
            f"{context}.has_aux_save_states must be a bool, got {type(has_aux).__name__}"
        )
    mixed_step = entry.get("mixed_step", False)
    if not isinstance(mixed_step, bool):
        raise ValueError(f"{context}.mixed_step must be a bool, got {type(mixed_step).__name__}")
    graph_mode = entry.get("graph_mode", "eager")
    if not isinstance(graph_mode, str) or not graph_mode.strip():
        raise ValueError(f"{context}.graph_mode must be a non-empty string")
    num_seqs_raw = entry.get("num_seqs")
    num_seqs = (
        None
        if num_seqs_raw is None
        else _require_non_bool_int(num_seqs_raw, f"{context}.num_seqs", minimum=1)
    )
    cache_restore_raw = entry.get("cache_restore_mode")
    if cache_restore_raw is not None and (
        not isinstance(cache_restore_raw, str) or not cache_restore_raw.strip()
    ):
        raise ValueError(f"{context}.cache_restore_mode must be a non-empty string when set")
    return SpecializationKey(
        backend=entry["backend"],
        kernel=kernel_val,
        dtype=entry["dtype"],
        shape_bucket=entry["shape_bucket"],
        alignment=alignment,
        has_aux_save_states=has_aux,
        mixed_step=mixed_step,
        spec_width=spec_width,
        graph_mode=graph_mode,
        num_seqs=num_seqs,
        cache_restore_mode=cache_restore_raw,
    )


def _parse_spec_list(
    raw_items: Any,
    *,
    field_name: str,
    allow_wrapped_spec: bool = False,
) -> tuple[list[SpecializationKey], dict[str, SpecializationKey], dict[str, str], int]:
    if not isinstance(raw_items, list):
        raise ValueError(f"xengine.warmup_manifest.v1 requires a list {field_name!r} field")
    keys: list[SpecializationKey] = []
    by_cid: dict[str, SpecializationKey] = {}
    xkey_to_cid: dict[str, str] = {}
    duplicate_count = 0
    for idx, item in enumerate(raw_items):
        spec_payload = (
            item["spec"]
            if allow_wrapped_spec and isinstance(item, Mapping) and "spec" in item
            else item
        )
        key = _spec_from_xengine_dict(spec_payload, context=f"{field_name}[{idx}]")
        cid = key.canonical_id()
        if cid in by_cid:
            duplicate_count += 1
        else:
            by_cid[cid] = key
            keys.append(key)
        raw_xkey = item.get("key") if isinstance(item, Mapping) else None
        if raw_xkey is None and isinstance(spec_payload, Mapping):
            raw_xkey = spec_payload.get("key")
        if isinstance(raw_xkey, str) and raw_xkey:
            xkey_to_cid.setdefault(raw_xkey, cid)
    return keys, by_cid, xkey_to_cid, duplicate_count


def adapt_xengine_warmup_manifest(
    payload: Mapping[str, Any],
    *,
    contract: WarmupContract,
    manifest_id: str | None = None,
) -> tuple[WarmupCoverageManifest, list[RuntimeDispatchTrace]]:
    """Adapt an XEngine `xengine.warmup_manifest.v1` payload into Evolith models.

    Security invariants:
    - `contract` MUST be supplied externally by the trusted caller/operator and
      is NEVER synthesized from candidate specs or observed dispatches.
    - `declared_specs` are NEVER treated as warmed. Only `verified_specs` count
      as warmed (falling back to legacy `warmed_specs` solely when `verified_specs`
      is absent in legacy v1 payloads AND `runner_present` / `evidence_status`
      do not mark the manifest unexecuted or declaration-only).
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping payload, got {type(payload).__name__}")
    if not isinstance(contract, WarmupContract):
        raise TypeError("contract must be a trusted WarmupContract instance")

    schema_version = payload.get("schema_version")
    schema_short = payload.get("schema")
    if (
        schema_version is not None
        and schema_short is not None
        and schema_version != schema_short
    ):
        raise ValueError(
            "Conflicting warmup manifest schema fields: "
            f"schema_version={schema_version!r}, schema={schema_short!r}"
        )
    schema = schema_version if schema_version is not None else schema_short
    if schema != XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported XEngine warmup manifest schema {schema!r}; "
            f"expected {XENGINE_WARMUP_MANIFEST_SCHEMA_VERSION!r}"
        )

    has_verified_field = "verified_specs" in payload
    has_warmed_field = "warmed_specs" in payload
    if not has_verified_field and not has_warmed_field:
        raise ValueError(
            "xengine.warmup_manifest.v1 requires a list 'verified_specs' or 'warmed_specs' field"
        )
    if has_warmed_field and not isinstance(payload["warmed_specs"], list):
        raise ValueError("xengine.warmup_manifest.v1 requires a list 'warmed_specs' field")
    if "observed_dispatches" not in payload or not isinstance(
        payload["observed_dispatches"], list
    ):
        raise ValueError(
            "xengine.warmup_manifest.v1 requires a list 'observed_dispatches' field"
        )

    raw_runner_present = payload.get("runner_present")
    if raw_runner_present is not None and not isinstance(raw_runner_present, bool):
        raise ValueError(
            f"runner_present must be a bool when present, got {type(raw_runner_present).__name__}"
        )

    raw_evidence_status = payload.get("evidence_status")
    norm_raw_status: str | None = None
    if raw_evidence_status is not None:
        if not isinstance(raw_evidence_status, str) or not raw_evidence_status.strip():
            raise ValueError("evidence_status must be a non-empty string when present")
        norm_raw_status = raw_evidence_status.strip().lower()

    raw_obs_source = payload.get("observation_source")
    manifest_obs_source: str | None = None
    if raw_obs_source is not None:
        if not isinstance(raw_obs_source, str) or not raw_obs_source.strip():
            raise ValueError("observation_source must be a non-empty string when present")
        manifest_obs_source = raw_obs_source.strip()

    declared_keys: list[SpecializationKey] = []
    if "declared_specs" in payload:
        declared_keys, _, _, _ = _parse_spec_list(
            payload["declared_specs"], field_name="declared_specs"
        )

    invoked_keys: list[SpecializationKey] = []
    if "invoked_specs" in payload:
        invoked_keys, _, _, _ = _parse_spec_list(
            payload["invoked_specs"], field_name="invoked_specs"
        )

    executed_keys: list[SpecializationKey] = []
    if "executed_specs" in payload:
        executed_keys, _, _, _ = _parse_spec_list(
            payload["executed_specs"], field_name="executed_specs"
        )

    failed_keys: list[SpecializationKey] = []
    failed_by_cid: dict[str, SpecializationKey] = {}
    if "failed_specs" in payload:
        failed_keys, failed_by_cid, _, _ = _parse_spec_list(
            payload["failed_specs"],
            field_name="failed_specs",
            allow_wrapped_spec=True,
        )

    is_unexecuted = (raw_runner_present is False) or (
        norm_raw_status in _UNEXECUTED_EVIDENCE_STATUSES
    )
    is_unverified_exec = norm_raw_status in _UNVERIFIED_EXECUTION_STATUSES

    if has_verified_field:
        (
            warmed_keys,
            warmed_by_cid,
            warmed_xengine_key_to_cid,
            duplicate_warmed_count,
        ) = _parse_spec_list(payload["verified_specs"], field_name="verified_specs")
        if is_unexecuted and (warmed_keys or executed_keys):
            raise ValueError(
                "Unexecuted / declaration-only warmup manifest cannot claim "
                "non-empty verified_specs or executed_specs"
            )
        if norm_raw_status == "unverified_noop_execution" and (warmed_keys or executed_keys):
            raise ValueError(
                "unverified_noop_execution warmup manifest cannot claim "
                "non-empty verified_specs or executed_specs"
            )
        if norm_raw_status == "executed_unverified" and warmed_keys:
            raise ValueError(
                "executed_unverified warmup manifest cannot claim non-empty verified_specs"
            )
    elif is_unexecuted:
        if executed_keys:
            raise ValueError(
                "Unexecuted / declaration-only warmup manifest cannot claim "
                "non-empty executed_specs"
            )
        warmed_keys = []
        warmed_by_cid = {}
        warmed_xengine_key_to_cid = {}
        duplicate_warmed_count = 0
    elif is_unverified_exec:
        if norm_raw_status == "unverified_noop_execution" and executed_keys:
            raise ValueError(
                "unverified_noop_execution warmup manifest cannot claim non-empty executed_specs"
            )
        warmed_keys = []
        warmed_by_cid = {}
        warmed_xengine_key_to_cid = {}
        duplicate_warmed_count = 0
    else:
        (
            warmed_keys,
            warmed_by_cid,
            warmed_xengine_key_to_cid,
            duplicate_warmed_count,
        ) = _parse_spec_list(payload["warmed_specs"], field_name="warmed_specs")

    if failed_by_cid:
        overlap = set(warmed_by_cid) & set(failed_by_cid)
        if overlap and has_verified_field:
            raise ValueError(
                "Specialization cannot appear in both verified_specs and failed_specs"
            )
        if overlap:
            warmed_keys = [k for k in warmed_keys if k.canonical_id() not in overlap]
            for cid in overlap:
                warmed_by_cid.pop(cid, None)
            warmed_xengine_key_to_cid = {
                xk: cid
                for xk, cid in warmed_xengine_key_to_cid.items()
                if cid not in overlap
            }

    raw_observed = payload["observed_dispatches"]

    observed_order: list[str] = []
    observed_keys: dict[str, SpecializationKey] = {}
    observed_dispatches: dict[str, int] = {}
    observed_recompiles: dict[str, int] = {}
    observed_compile_ms: dict[str, float] = {}
    observed_sources: dict[str, str] = {}
    observed_xengine_key_to_cid: dict[str, str] = {}
    duplicate_observed_count = 0

    default_obs_source = manifest_obs_source or "direct_dispatch"

    for idx, item in enumerate(raw_observed):
        key = _spec_from_xengine_dict(item, context=f"observed_dispatches[{idx}]")
        cid = key.canonical_id()
        dispatch_raw = (
            item["observed_calls"]
            if "observed_calls" in item
            else item.get("dispatch_count", 1)
        )
        dispatch_count = _require_non_bool_int(
            dispatch_raw, f"observed_dispatches[{idx}].observed_calls", minimum=1
        )
        recomp_count = _require_non_bool_int(
            item.get("recompilation_count", 0),
            f"observed_dispatches[{idx}].recompilation_count",
            minimum=0,
        )
        compile_ms = _require_non_neg_float(
            item.get("observed_compile_ms", item.get("compile_ms", 0.0)),
            f"observed_dispatches[{idx}].observed_compile_ms",
        )
        raw_item_source = item.get("observation_source")
        if raw_item_source is not None:
            if not isinstance(raw_item_source, str) or not raw_item_source.strip():
                raise ValueError(
                    f"observed_dispatches[{idx}].observation_source must be a non-empty string"
                )
            item_obs_source = raw_item_source.strip()
        else:
            item_obs_source = default_obs_source

        if cid in observed_keys:
            duplicate_observed_count += 1
            if observed_sources[cid] == _STEP_HEADER_INFERRED_SOURCE and (
                item_obs_source != _STEP_HEADER_INFERRED_SOURCE
            ):
                observed_sources[cid] = item_obs_source
        else:
            observed_keys[cid] = key
            observed_order.append(cid)
            observed_sources[cid] = item_obs_source
        observed_dispatches[cid] = observed_dispatches.get(cid, 0) + dispatch_count
        observed_recompiles[cid] = observed_recompiles.get(cid, 0) + recomp_count
        observed_compile_ms[cid] = observed_compile_ms.get(cid, 0.0) + compile_ms
        raw_xkey = item.get("key")
        if isinstance(raw_xkey, str) and raw_xkey:
            observed_xengine_key_to_cid.setdefault(raw_xkey, cid)

    event_recompiles_by_kernel: dict[str, int] = {}
    raw_events = payload.get("recompilation_events")
    if raw_events is not None:
        if not isinstance(raw_events, list):
            raise ValueError("recompilation_events must be a list when present")
        for idx, event in enumerate(raw_events):
            if not isinstance(event, Mapping):
                raise ValueError(
                    f"recompilation_events[{idx}] must be a mapping, got {type(event).__name__}"
                )
            spec_payload = event["spec"] if "spec" in event else event
            key = _spec_from_xengine_dict(
                spec_payload, context=f"recompilation_events[{idx}]"
            )
            cid = key.canonical_id()
            recomp_raw = (
                event["recompilation_count"]
                if "recompilation_count" in event
                else event.get("count", 1)
            )
            recomp_count = _require_non_bool_int(
                recomp_raw, f"recompilation_events[{idx}].recompilation_count", minimum=0
            )
            compile_ms = _require_non_neg_float(
                event.get("observed_compile_ms", event.get("compile_ms", 0.0)),
                f"recompilation_events[{idx}].observed_compile_ms",
            )
            if cid not in observed_keys:
                observed_keys[cid] = key
                observed_order.append(cid)
                event_dispatch_raw = event.get("dispatch_count", max(1, recomp_count))
                observed_dispatches[cid] = _require_non_bool_int(
                    event_dispatch_raw,
                    f"recompilation_events[{idx}].dispatch_count",
                    minimum=1,
                )
            elif "dispatch_count" in event:
                observed_dispatches[cid] += _require_non_bool_int(
                    event["dispatch_count"],
                    f"recompilation_events[{idx}].dispatch_count",
                    minimum=0,
                )
            observed_recompiles[cid] = observed_recompiles.get(cid, 0) + recomp_count
            observed_compile_ms[cid] = observed_compile_ms.get(cid, 0.0) + compile_ms
            event_recompiles_by_kernel[key.kernel] = (
                event_recompiles_by_kernel.get(key.kernel, 0) + recomp_count
            )

    raw_jit = payload.get("runtime_jit_compilations")
    if raw_jit is not None:
        if not isinstance(raw_jit, Mapping):
            raise ValueError("runtime_jit_compilations must be a mapping when present")
        for raw_name, raw_count in sorted(raw_jit.items()):
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("runtime_jit_compilations keys must be non-empty strings")
            jit_count = _require_non_bool_int(
                raw_count, f"runtime_jit_compilations[{raw_name!r}]", minimum=0
            )
            if jit_count == 0:
                continue
            target_cid: str | None = observed_xengine_key_to_cid.get(raw_name)
            if target_cid is None and raw_name in warmed_xengine_key_to_cid:
                wcid = warmed_xengine_key_to_cid[raw_name]
                if wcid not in observed_keys:
                    observed_keys[wcid] = warmed_by_cid[wcid]
                    observed_order.append(wcid)
                    observed_dispatches[wcid] = max(1, jit_count)
                target_cid = wcid
            if target_cid is not None:
                remaining_jit = max(
                    0, jit_count - observed_recompiles.get(target_cid, 0)
                )
                observed_recompiles[target_cid] = (
                    observed_recompiles.get(target_cid, 0) + remaining_jit
                )
                continue

            already_accounted = event_recompiles_by_kernel.get(raw_name, 0)
            remaining_jit = max(0, jit_count - already_accounted)
            if remaining_jit == 0:
                continue
            unwarmed_matches = sorted(
                cid
                for cid, spec in observed_keys.items()
                if spec.kernel == raw_name and cid not in warmed_by_cid
            )
            warmed_observed_matches = sorted(
                cid
                for cid, spec in observed_keys.items()
                if spec.kernel == raw_name and cid in warmed_by_cid
            )
            if unwarmed_matches:
                chosen_cid = unwarmed_matches[0]
            elif warmed_observed_matches:
                chosen_cid = warmed_observed_matches[0]
            else:
                warmed_only_matches = sorted(
                    cid for cid, spec in warmed_by_cid.items() if spec.kernel == raw_name
                )
                if not warmed_only_matches:
                    raise ValueError(
                        f"Unmatched runtime_jit_compilations kernel {raw_name!r} "
                        "has no corresponding specialization spec"
                    )
                chosen_cid = warmed_only_matches[0]
                observed_keys[chosen_cid] = warmed_by_cid[chosen_cid]
                observed_order.append(chosen_cid)
                observed_dispatches[chosen_cid] = max(1, remaining_jit)
            observed_recompiles[chosen_cid] = (
                observed_recompiles.get(chosen_cid, 0) + remaining_jit
            )

    if manifest_id is not None:
        if not isinstance(manifest_id, str) or not manifest_id.strip():
            raise ValueError("manifest_id must be a non-empty string")
        resolved_manifest_id = manifest_id
    else:
        raw_backend = payload.get("backend")
        raw_model = payload.get("model_family") or payload.get("model")
        backend_label = (
            raw_backend.strip()
            if isinstance(raw_backend, str) and raw_backend.strip()
            else "unknown"
        )
        model_label = (
            raw_model.strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else "unknown"
        )
        resolved_manifest_id = f"xengine:{backend_label}:{model_label}"

    if is_unexecuted:
        resolved_evidence_status = "declaration_only"
    elif failed_keys or norm_raw_status in _FAILURE_EVIDENCE_STATUSES:
        resolved_evidence_status = "partial_failure"
    elif norm_raw_status in _UNVERIFIED_EXECUTION_STATUSES:
        resolved_evidence_status = norm_raw_status
    elif has_verified_field and not warmed_keys and executed_keys:
        resolved_evidence_status = "executed_unverified"
    elif has_verified_field and not warmed_keys and invoked_keys and not executed_keys:
        resolved_evidence_status = "unverified_noop_execution"
    elif not observed_order:
        resolved_evidence_status = "zero_observations"
    elif has_verified_field:
        resolved_evidence_status = "verified"
    else:
        resolved_evidence_status = (
            norm_raw_status if norm_raw_status is not None else "legacy_warmed_specs"
        )

    manifest = WarmupCoverageManifest(
        manifest_id=resolved_manifest_id,
        warmed_keys=warmed_keys,
        contract=contract,
        duplicate_warmed_spec_count=duplicate_warmed_count,
        duplicate_observed_spec_count=duplicate_observed_count,
        declared_keys=declared_keys,
        invoked_keys=invoked_keys,
        executed_keys=executed_keys,
        failed_keys=failed_keys,
        runner_present=raw_runner_present,
        evidence_status=resolved_evidence_status,
        observation_source=manifest_obs_source,
    )
    traces = [
        RuntimeDispatchTrace(
            key=observed_keys[cid],
            recompilation_count=observed_recompiles.get(cid, 0),
            dispatch_count=observed_dispatches[cid],
            observed_compile_ms=observed_compile_ms.get(cid, 0.0),
            observation_source=observed_sources.get(cid, default_obs_source),
        )
        for cid in observed_order
    ]
    return manifest, traces


def _aggregate_traces(
    traces: Sequence[RuntimeDispatchTrace],
) -> tuple[dict[str, SpecializationKey], dict[str, int], dict[str, set[str]]]:
    keys_by_id: dict[str, SpecializationKey] = {}
    recompiles_by_id: dict[str, int] = {}
    sources_by_id: dict[str, set[str]] = {}
    for trace in traces:
        cid = trace.key.canonical_id()
        keys_by_id.setdefault(cid, trace.key)
        recompiles_by_id[cid] = recompiles_by_id.get(cid, 0) + trace.recompilation_count
        sources_by_id.setdefault(cid, set()).add(trace.observation_source)
    return keys_by_id, recompiles_by_id, sources_by_id


def discover_warmup_gaps(
    manifest: WarmupCoverageManifest,
    traces: Sequence[RuntimeDispatchTrace],
    *,
    candidate_probes: Sequence[WarmupProbeSpec] = (),
    default_single_key_startup_ms: float = 50.0,
    allow_synthetic_single_key_probes: bool = True,
    max_startup_budget_ms: float | None = None,
) -> WarmupGapReport:
    """Discover uncovered specializations and compute a greedy minimum-cover warmup suite."""
    if default_single_key_startup_ms <= 0.0:
        raise ValueError("default_single_key_startup_ms must be positive")
    if max_startup_budget_ms is not None and max_startup_budget_ms < 0.0:
        raise ValueError("max_startup_budget_ms must be non-negative")

    warmed_ids = {k.canonical_id() for k in manifest.warmed_keys}
    keys_by_id, recompiles_by_id, sources_by_id = _aggregate_traces(traces)

    already_warmed: list[SpecializationKey] = []
    manifest_drift: list[SpecializationKey] = []
    uncovered_ids: set[str] = set()
    rejected: list[RejectedSpecialization] = []

    for cid in sorted(keys_by_id):
        key = keys_by_id[cid]
        recompiles = recompiles_by_id[cid]
        reason = manifest.contract.rejection_reason(key)
        if reason is not None:
            rejected.append(
                RejectedSpecialization(
                    key=key,
                    reason=reason,
                    recompilation_count=recompiles,
                )
            )
            continue
        if cid in warmed_ids:
            already_warmed.append(key)
            if recompiles > 0:
                manifest_drift.append(key)
            continue
        uncovered_ids.add(cid)

    # Filter candidate probes so no probe can smuggle out-of-contract specializations.
    valid_probes: list[tuple[WarmupProbeSpec, set[str]]] = []
    seen_probe_ids: set[str] = set()
    for probe in candidate_probes:
        if probe.probe_id in seen_probe_ids:
            raise ValueError(f"Duplicate probe_id `{probe.probe_id}`")
        seen_probe_ids.add(probe.probe_id)
        if any(manifest.contract.rejection_reason(k) is not None for k in probe.covers):
            continue
        cover_ids = {k.canonical_id() for k in probe.covers}
        valid_probes.append((probe, cover_ids))

    if allow_synthetic_single_key_probes:
        covered_by_catalog = set().union(*(cids for _, cids in valid_probes)) if valid_probes else set()
        for cid in sorted(uncovered_ids - covered_by_catalog):
            key = keys_by_id[cid]
            probe_id = f"auto_warmup:{key.kernel}:{key.shape_bucket}:sw{key.spec_width}:{key.graph_mode}"
            suffix = 1
            while probe_id in seen_probe_ids:
                suffix += 1
                probe_id = f"{probe_id}#{suffix}"
            seen_probe_ids.add(probe_id)
            valid_probes.append(
                (
                    WarmupProbeSpec(
                        probe_id=probe_id,
                        covers=[key],
                        estimated_startup_ms=default_single_key_startup_ms,
                    ),
                    {cid},
                )
            )

    remaining = set(uncovered_ids)
    selected_probes: list[WarmupProbeSpec] = []
    spent_ms = 0.0
    used_probe_ids: set[str] = set()

    while remaining:
        best_choice: tuple[float, int, float, str, WarmupProbeSpec, set[str]] | None = None
        for probe, cover_ids in valid_probes:
            if probe.probe_id in used_probe_ids:
                continue
            if (
                max_startup_budget_ms is not None
                and spent_ms + probe.estimated_startup_ms > max_startup_budget_ms + 1e-9
            ):
                continue
            newly_covered = remaining & cover_ids
            if not newly_covered:
                continue
            cost_per_key = probe.estimated_startup_ms / len(newly_covered)
            recompiles_eliminated = sum(recompiles_by_id[cid] for cid in newly_covered)
            score = (
                cost_per_key,
                -recompiles_eliminated,
                probe.estimated_startup_ms,
                probe.probe_id,
            )
            if best_choice is None or score < best_choice[:4]:
                best_choice = (*score, probe, newly_covered)
        if best_choice is None:
            break
        _, _, _, _, chosen_probe, covered_now = best_choice
        selected_probes.append(chosen_probe)
        used_probe_ids.add(chosen_probe.probe_id)
        spent_ms += chosen_probe.estimated_startup_ms
        remaining -= covered_now

    observed_recompilations = sum(recompiles_by_id.values())
    drift_recompilations = sum(recompiles_by_id[k.canonical_id()] for k in manifest_drift)
    residual_recompilations = sum(recompiles_by_id[cid] for cid in remaining)
    rejected_recompilations = sum(item.recompilation_count for item in rejected)
    predicted_in_contract = drift_recompilations + residual_recompilations
    predicted_total = predicted_in_contract + rejected_recompilations

    zero_observations = len(keys_by_id) == 0
    has_failed_warmups = manifest.has_failed_warmups
    manifest_status = manifest.evidence_status.strip().lower()
    if manifest.runner_present is False or manifest_status in _UNEXECUTED_EVIDENCE_STATUSES:
        report_evidence_status = "declaration_only"
    elif has_failed_warmups:
        report_evidence_status = "partial_failure"
    elif manifest_status in _UNVERIFIED_EXECUTION_STATUSES:
        report_evidence_status = manifest_status
    elif zero_observations:
        report_evidence_status = "zero_observations"
    elif uncovered_ids or manifest_drift or rejected or observed_recompilations > 0:
        report_evidence_status = (
            "verified_with_gaps" if manifest_status == "verified" else manifest_status
        )
    else:
        report_evidence_status = manifest_status

    all_sources: set[str] = set()
    for src_set in sources_by_id.values():
        all_sources.update(src_set)
    if manifest.observation_source is not None:
        all_sources.add(manifest.observation_source)
    step_header_inferred_keys = [
        keys_by_id[cid]
        for cid in sorted(keys_by_id)
        if _STEP_HEADER_INFERRED_SOURCE in sources_by_id.get(cid, set())
    ]
    has_step_header_inferred = (
        len(step_header_inferred_keys) > 0
        or manifest.observation_source == _STEP_HEADER_INFERRED_SOURCE
    )

    full_verified_coverage = (
        report_evidence_status == "verified"
        and manifest_status not in _UNVERIFIED_EXECUTION_STATUSES
        and manifest.runner_present is not False
        and not has_failed_warmups
        and not zero_observations
        and not uncovered_ids
        and not manifest_drift
        and not rejected
        and observed_recompilations == 0
    )

    return WarmupGapReport(
        manifest_id=manifest.manifest_id,
        observed_unique_keys=len(keys_by_id),
        already_warmed_keys=already_warmed,
        manifest_drift_keys=manifest_drift,
        uncovered_keys=[keys_by_id[cid] for cid in sorted(uncovered_ids)],
        rejected_out_of_contract=rejected,
        selected_probes=selected_probes,
        residual_uncovered_keys=[keys_by_id[cid] for cid in sorted(remaining)],
        estimated_added_startup_ms=round(spent_ms, 6),
        observed_runtime_recompilations=observed_recompilations,
        predicted_in_contract_recompilations=predicted_in_contract,
        predicted_runtime_recompilations=predicted_total,
        evidence_status=report_evidence_status,
        runner_present=manifest.runner_present,
        failed_warmup_keys=list(manifest.failed_keys),
        has_failed_warmups=has_failed_warmups,
        zero_observations=zero_observations,
        full_verified_coverage=full_verified_coverage,
        observation_sources=sorted(all_sources),
        step_header_inferred_keys=step_header_inferred_keys,
        has_step_header_inferred_observations=has_step_header_inferred,
    )

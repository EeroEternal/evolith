from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict

from evolith.core.adversarial_parity import CanaryAuditReport
from evolith.core.formal_replay import (
    ProtocolWitnessCertificate,
    verify_protocol_witness_certificate,
)
from evolith.core.occam import occams_razor_gate
from evolith.core.register_wall import (
    KernelRegisterAudit,
    evaluate_register_spill_gate,
    parse_ptxas_verbose_log,
)
from evolith.core.topology import LossyQualityGateSpec, PrecisionTrack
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
from evolith.xengine.evokernels import frozen_wheel
from evolith.xengine.execution_evidence import evaluate_policy_execution_evidence
from evolith.xengine.fa4_execution import Probe, check_fa4_execution
from evolith.xengine.forced_replay import (
    evaluate_forced_replay_audit,
    load_forced_replay_audits,
    validate_forced_replay_spec_monotonicity,
)
from evolith.xengine.replay_contract import ReplayReceipt
from evolith.xengine.stall_gate import evaluate_stall_gate, load_preregistered_contract
from evolith.xengine.task import (
    ScreenDecision,
    TierMetric,
    VerificationDecision,
    XEngineRSITask,
    matches_verification_round,
)


def _check_precision_track_gates(
    task: XEngineRSITask,
    metrics_or_parity_dir: Path,
    reasons: list[str],
    *,
    parity_path: Path | None = None,
) -> None:
    """Enforce strict separation between `LOSSLESS` and `CALIBRATED_LOSSY` tracks (`AGENTS.md`)."""
    if parity_path is not None and parity_path.is_file():
        try:
            par_payload = json.loads(parity_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            par_payload = {}
        declared_track = str(par_payload.get("precision_track", "")).strip().lower()
        if (
            task.precision_track == PrecisionTrack.LOSSLESS
            and declared_track == PrecisionTrack.CALIBRATED_LOSSY.value
        ):
            reasons.append(
                "lossy candidate forbidden on PrecisionTrack.LOSSLESS (parity declared calibrated_lossy)"
            )
    if task.precision_track != PrecisionTrack.CALIBRATED_LOSSY:
        return
    gate = task.lossy_quality_gate or LossyQualityGateSpec()
    qpath = task.lossy_quality_report_path or (metrics_or_parity_dir / "lossy-quality.json")
    if not qpath.is_file():
        reasons.append(
            f"PrecisionTrack.CALIBRATED_LOSSY requires lossy quality report at {qpath.name}"
        )
        return
    try:
        qdata = json.loads(qpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        reasons.append(f"lossy quality report malformed JSON: {exc}")
        return
    try:
        m_kl = float(qdata["measured_kl"])
        m_ppl = float(qdata["measured_ppl_delta"])
        m_ret = float(qdata.get("measured_retrieval_acc", 1.0))
        m_em = float(qdata.get("measured_task_em_ratio", 1.0))
    except (KeyError, TypeError, ValueError) as exc:
        reasons.append(f"lossy quality report missing required numeric metrics: {exc}")
        return
    if not all(math.isfinite(v) for v in (m_kl, m_ppl, m_ret, m_em)):
        reasons.append("lossy quality report contains non-finite metric values")
        return
    ok, q_reasons = gate.evaluate(
        measured_kl=m_kl,
        measured_ppl_delta=m_ppl,
        measured_retrieval_acc=m_ret,
        measured_task_em_ratio=m_em,
    )
    if not ok:
        reasons.extend(f"LossyQualityGateSpec failed: {r}" for r in q_reasons)


def _has_linux_x86_rust_target() -> bool:
    if shutil.which("rustup") is None:
        return False
    try:
        res = subprocess.run(
            ["rustup", "target", "list", "--installed"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0 and "x86_64-unknown-linux-gnu" in res.stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return False


def _file_imports_torch(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "torch" or alias.name.startswith("torch.") for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "torch" or node.module.startswith("torch.")):
                return True
    return False


def _discover_local_python_tests(candidate_dir: Path) -> list[str]:
    tests_root = candidate_dir / "worker/tests"
    if not tests_root.is_dir():
        return []
    has_torch = importlib.util.find_spec("torch") is not None
    return sorted(
        f"worker/tests/{p.name}"
        for p in tests_root.glob("test_*.py")
        if p.is_file() and (has_torch or not _file_imports_torch(p))
    )


def run_local_gates(candidate_dir: Path, task: XEngineRSITask, evidence_dir: Path) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    is_darwin = platform.system() == "Darwin"
    cargo_test = (
        ["cargo", "test", "-p", "xe-kv", "-p", "xe-wire"]
        if is_darwin
        else ["cargo", "test", "--workspace"]
    )
    commands: list[tuple[list[str], dict[str, str] | None]] = [
        (["cargo", "fmt", "--all", "--check"], None),
        (cargo_test, None),
    ]
    # On macOS, typecheck Linux crates (full workspace when a Linux C cross-compiler
    # is installed for C build scripts like `onig_sys`, or pure-Rust crates otherwise)
    if is_darwin and _has_linux_x86_rust_target():
        if shutil.which("x86_64-linux-gnu-gcc") is not None:
            commands.append(
                (
                    [
                        "cargo",
                        "check",
                        "--workspace",
                        "--tests",
                        "--target",
                        "x86_64-unknown-linux-gnu",
                    ],
                    None,
                )
            )
        else:
            commands.append(
                (
                    [
                        "cargo",
                        "check",
                        "--tests",
                        "-p",
                        "xe-kv",
                        "-p",
                        "xe-wire",
                        "-p",
                        "xe-shm",
                        "-p",
                        "xe-scheduler",
                        "--target",
                        "x86_64-unknown-linux-gnu",
                    ],
                    None,
                )
            )
    if shutil.which("ruff") is not None:
        commands.append((["ruff", "check", "worker/"], None))

    py_tests = _discover_local_python_tests(candidate_dir)
    if py_tests:
        py_env = dict(os.environ)
        worker_path = str(candidate_dir / "worker")
        wheel_files = frozen_wheel(candidate_dir)
        if wheel_files:
            (raw,) = (data for name, data in wheel_files.items() if name.endswith(".whl"))
            installed = evidence_dir.resolve() / "local-wheel" / hashlib.sha256(raw).hexdigest()
            with ZipFile(BytesIO(raw)) as wheel:
                wheel.extractall(installed)
            worker_path = f"{installed}{os.pathsep}{worker_path}"
        existing_pp = py_env.get("PYTHONPATH", "")
        py_env["PYTHONPATH"] = (
            f"{worker_path}{os.pathsep}{existing_pp}" if existing_pp else worker_path
        )
        commands.append(([sys.executable, "-m", "pytest", "-q", *py_tests], py_env))

    for index, (command, custom_env) in enumerate(commands):
        tool_tag = Path(command[0]).name
        result = subprocess.run(
            command,
            cwd=candidate_dir,
            text=True,
            capture_output=True,
            timeout=task.local_timeout_sec,
            env=custom_env,
        )
        (evidence_dir / f"local-{index:02d}-{tool_tag}.log").write_text(
            result.stdout + result.stderr, encoding="utf-8"
        )
        if result.returncode:
            raise RuntimeError(
                f"Local gate {' '.join(command[:2])} exited {result.returncode}"
            )


def load_benchmark(path: Path) -> dict[str, list[TierMetric]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _group_metrics(payload["tiers"])


def _group_metrics(rows: list[dict]) -> dict[str, list[TierMetric]]:
    grouped: dict[str, list[TierMetric]] = {}
    for row in rows:
        metric = TierMetric.model_validate(row)
        grouped.setdefault(metric.label, []).append(metric)
    return grouped


def check_benchmark_provenance(
    path: Path, *, require_present: bool = False, expected_sha: str = "",
) -> list[str]:
    if not path.is_file() and not (require_present or expected_sha):
        return []
    return _receipt_errors(path, _read_receipt(path), require_present, expected_sha)


def _read_receipt(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _receipt_errors(path: Path, payload: object, require_present: bool, expected_sha: str) -> list[str]:
    from evolith.xengine.trace_conformance import commit_fields, is_valid_git_commit_provenance

    def reject(issue: str) -> list[str]:
        return [f"[Evolith-Prov-01] {path.name}: {issue} | source lineage unverified | "
                "Fix: regenerate the receipt with XENGINE_GIT_SHA pinned to the upstream revision."]

    if not isinstance(payload, dict):
        return reject("expected a JSON object")
    fields = commit_fields(payload)
    if not fields and (require_present or expected_sha):
        return reject("missing git_commit")
    for key, value in fields:
        if not is_valid_git_commit_provenance(value):
            return reject(f"invalid {key}")
        if expected_sha and not (
            str(value).lower().startswith(expected_sha.lower())
            or (key == "provenance.git_commit" and len(str(value)) == 7
                and expected_sha.lower().startswith(str(value).lower()))
        ):
            return reject(f"{key} differs from archived upstream")
    return []


def verification_receipt_errors(
    evidence: Path, repeats: int, upstream: str, *, lossless: bool,
    aggregates: dict[str, dict[str, list[TierMetric]]] | None = None,
) -> list[str]:
    from evolith.xengine.trace_conformance import is_valid_git_commit_provenance

    if not is_valid_git_commit_provenance(upstream):
        return ["[Evolith-Prov-01] invalid upstream | unbound run | Fix: pin a Git revision."]
    parity = evidence / "verify-parity.json"
    data = _read_receipt(parity)
    errors = _receipt_errors(parity, data, True, upstream)
    if not errors and data is not None:
        flags = ["batched_vs_single_exact_match", "chunked_vs_unchunked_exact_match"]
        if lossless:
            flags.append("all_matched")
        for idx, flag in enumerate(flags, 1):
            if data.get(flag) is not True:
                errors.append(f"[Evolith-Parity-0{idx}] {flag} must be true | incomplete parity | Fix: rerun parity.")
    for role in ("baseline", "candidate"):
        rows: list[dict[str, object]] = []
        for index in range(repeats):
            path = evidence / f"{role}-r{index}.json"
            raw = _read_receipt(path)
            issues = _receipt_errors(path, raw, True, upstream)
            if issues or raw is None:
                errors.extend(issues)
                break
            tiers = raw.get("tiers")
            if (not isinstance(tiers, list) or not tiers
                    or any(not isinstance(t, dict) for t in tiers)
                    or not matches_verification_round(raw, index)):
                errors.append(f"[Evolith-Prov-02] invalid {path.name} | invalid tiers, repeat or AB/BA round_order | "
                              "Fix: regenerate the paired benchmark.")
                break
            # A single-run benchmark starts its local repeat counter at zero.
            rows.extend({**tier, "repeat": index} for tier in tiers)
        else:
            try:
                aggregate = (load_benchmark(evidence / f"{role}-metrics.json")
                             if aggregates is None else aggregates[role])
                if _group_metrics(rows) == aggregate:
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                pass
            errors.append(f"[Evolith-Prov-02] {role}-metrics.json differs from raw rounds | "
                          "unverified aggregate could change admission | Fix: rebuild from verified rounds.")
    return errors


def load_parity(path: Path) -> tuple[int, dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    prime = next(
        case for case in payload["cases"] if case["name"] == "prime_squares_table"
    )
    rates = {
        mode: float(prime[f"{mode}_match"]["exact_token_match_rate"])
        for mode in ("single", "batched", "chunked")
    }
    return int(payload["triton_recompilations"]), rates


def _median_metric(metrics: list[TierMetric], field: str) -> float:
    return statistics.median(float(getattr(metric, field)) for metric in metrics)


def _validate_positive_finite(
    value: float, label: str, field: str, reasons: list[str]
) -> bool:
    if not math.isfinite(value) or value <= 0.0:
        reasons.append(f"{label} {field} is non-positive or non-finite ({value})")
        return False
    return True


def _safe_geomean_gain(gains: list[float], *, empty_default: float = 0.0) -> float:
    if not gains:
        return empty_default
    if any(not math.isfinite(g) or g <= -1.0 for g in gains):
        return -1.0
    return math.exp(sum(math.log1p(g) for g in gains) / len(gains)) - 1.0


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


def _check_parity_guards(
    parity_path: Path,
    reasons: list[str],
    *,
    max_cross_mode_logit_drift: float = 8.0,
    require_lossless_reference: bool = True,
    require_mixed_canary: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> None:
    if not parity_path.is_file():
        reasons.append(f"parity report missing at {parity_path.name}")
        return
    recompilations, rates = load_parity(parity_path)
    if recompilations:
        reasons.append(f"unexpected Triton recompilations: {recompilations}")
    if require_lossless_reference:
        for mode in ("single", "batched", "chunked"):
            if rates.get(mode) != 1.0:
                reasons.append(f"prime_squares_table {mode} exact match is not 100%")

    payload = json.loads(parity_path.read_text(encoding="utf-8"))
    if payload.get("batched_vs_single_exact_match", True) is not True:
        reasons.append(
            "[Evolith-Parity-01] batched_vs_single_exact_match=false | "
            "candidate diverged between single and batched execution modes | "
            "Fix: restore deterministic batch-composition invariance before promotion."
        )
    if payload.get("chunked_vs_unchunked_exact_match", True) is not True:
        reasons.append(
            "[Evolith-Parity-02] chunked_vs_unchunked_exact_match=false | "
            "candidate diverged between chunked and unchunked prefill modes | "
            "Fix: fix chunked prefill schedule/state parity before promotion."
        )
    if require_lossless_reference and payload.get("all_matched", True) is not True:
        reasons.append(
            "[Evolith-Parity-03] all_matched=false under LOSSLESS precision track | "
            "one or more parity cases failed reference or cross-mode matching | "
            "Fix: resolve every failing parity case or declare an explicit CALIBRATED_LOSSY track."
        )
    if "chunked_schedule" in payload or "unchunked_schedule" in payload:
        chunked_sched = payload.get("chunked_schedule")
        if not isinstance(chunked_sched, dict):
            reasons.append("chunked_schedule missing or null in parity report")
        else:
            cp_steps = int(chunked_sched.get("chunked_prefill_steps", 0))
            mixed_steps = int(chunked_sched.get("decode_steps_with_partial_prefill", 0))
            if cp_steps <= 0 or mixed_steps <= 0:
                reasons.append(
                    "chunked_schedule failed exposure gate: "
                    f"chunked_prefill_steps={cp_steps}, decode_steps_with_partial_prefill={mixed_steps}"
                )

    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_name = str(case.get("name", "unknown"))
        svb = case.get("single_vs_batched_first_mismatch")
        bvc = case.get("batched_vs_chunked_first_mismatch")
        if case_name == "prime_squares_table" and (svb is not None or bvc is not None):
            reasons.append(
                "prime_squares_table violated cross-mode invariance (single/batched/chunked diverged)"
            )
        for pair_label, pair in (("single_vs_batched", svb), ("batched_vs_chunked", bvc)):
            if pair is None:
                continue
            if not isinstance(pair, dict):
                reasons.append(f"case {case_name} {pair_label} has malformed mismatch entry")
                continue
            left = pair.get("left_top2")
            right = pair.get("right_top2")
            if (
                not isinstance(left, dict)
                or not isinstance(right, dict)
                or "top1_logit" not in left
                or "top1_logit" not in right
            ):
                reasons.append(
                    f"case {case_name} {pair_label} mismatch missing top1_logit metadata"
                )
                continue
            left_logit = float(left["top1_logit"])
            right_logit = float(right["top1_logit"])
            if not (math.isfinite(left_logit) and math.isfinite(right_logit)):
                reasons.append(
                    f"case {case_name} {pair_label} produced non-finite top1_logit"
                )
            else:
                drift = abs(left_logit - right_logit)
                if drift > max_cross_mode_logit_drift:
                    reasons.append(
                        f"case {case_name} {pair_label} logit drift {drift:.2f} "
                        f"exceeds limit {max_cross_mode_logit_drift:.2f}"
                    )

    mixed_report = evaluate_heterogeneous_batch_invariance(
        payload,
        max_logit_drift=max_cross_mode_logit_drift,
        require_present=require_mixed_canary,
    )
    if not mixed_report.passed:
        reasons.extend(mixed_report.reasons)

    _check_lachesis_contracts_in_payload(
        payload,
        reasons,
        precision_track=(
            PrecisionTrack.LOSSLESS
            if require_lossless_reference
            else PrecisionTrack.CALIBRATED_LOSSY
        ),
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )


def diagnose_parity_report(
    parity_path: Path,
    *,
    max_cross_mode_logit_drift: float = 8.0,
    require_lossless_reference: bool = True,
    require_mixed_canary: bool = False,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> dict[str, object]:
    """Structured parity & batch-composition invariance debugger (`xengine-debug-parity`, INF-2)."""
    reasons: list[str] = []
    _check_parity_guards(
        parity_path,
        reasons,
        max_cross_mode_logit_drift=max_cross_mode_logit_drift,
        require_lossless_reference=require_lossless_reference,
        require_mixed_canary=require_mixed_canary,
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )
    if not parity_path.is_file():
        return {
            "parity_path": str(parity_path),
            "passed": False,
            "reasons": reasons,
            "cases": [],
            "heterogeneous_mixed_batch": None,
        }

    payload = json.loads(parity_path.read_text(encoding="utf-8"))
    recompilations, rates = load_parity(parity_path)
    mixed = evaluate_heterogeneous_batch_invariance(
        payload,
        max_logit_drift=max_cross_mode_logit_drift,
        require_present=require_mixed_canary,
    )
    case_summaries: list[dict[str, object]] = []
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        mismatches: dict[str, object] = {}
        for key in ("single_vs_batched_first_mismatch", "batched_vs_chunked_first_mismatch"):
            if case.get(key) is not None:
                mismatches[key] = case.get(key)
        case_summaries.append(
            {
                "name": str(case.get("name", "unknown")),
                "mismatches": mismatches,
            }
        )

    return {
        "parity_path": str(parity_path),
        "passed": not reasons,
        "recompilations": recompilations,
        "prime_squares_exact_match_rates": rates,
        "heterogeneous_mixed_batch": {
            "present": mixed.present,
            "passed": mixed.passed,
            "apc_chunked_tokens": mixed.apc_chunked_tokens,
            "decode_requests": mixed.decode_requests,
            "spec_verify_tokens": mixed.spec_verify_tokens,
            "exact_token_match_rate": mixed.exact_token_match_rate,
            "max_logit_drift": mixed.max_logit_drift,
            "reasons": list(mixed.reasons),
        },
        "cases": case_summaries,
        "reasons": reasons,
    }


def evaluate_screen(
    candidate_metrics_path: Path,
    parity_path: Path | None,
    task: XEngineRSITask,
    baseline_metrics_path: Path | None = None,
    *,
    require_parity: bool = False,
) -> ScreenDecision:
    """
    Validates screen-stage correctness, Triton zero-recompilation, and non-regression
    BEFORE committing ~60 minutes of 8xGPU interleaved verification time.
    """
    reasons: list[str] = []
    _check_precision_track_gates(
        task,
        candidate_metrics_path.parent,
        reasons,
        parity_path=parity_path,
    )
    if parity_path is not None and parity_path.is_file():
        _check_parity_guards(
            parity_path,
            reasons,
            max_cross_mode_logit_drift=task.max_cross_mode_logit_drift,
            require_lossless_reference=(task.precision_track == PrecisionTrack.LOSSLESS),
            allowed_output_params=task.allowed_output_params,
            fa4_inputs_sha256=task.fa4_inputs_sha256,
            max_reduction_depth=task.max_reduction_depth,
        )
    elif task.fa4_inputs_sha256 is not None:
        reasons.append("[Evolith-TL-07] Missing screen parity | FA4 samples required | Fix: emit parity with fa4_row_checks.")
    elif require_parity or task.allowed_output_params is not None:
        if task.allowed_output_params is not None:
            reasons.append(
                f"[Evolith-PTX-13] screen parity/PTX report missing while trusted "
                f"`task.allowed_output_params={list(task.allowed_output_params)}` is active "
                "| cannot verify PTX write-set confinement without parity/PTX artifact "
                "| Fix: emit screen parity report with `ptx_source`."
            )
        else:
            reasons.append("screen parity report missing")

    if not candidate_metrics_path.is_file():
        reasons.append("screen benchmark metrics missing")
        return ScreenDecision(passed=False, reasons=reasons)

    candidate = load_benchmark(candidate_metrics_path)
    if not candidate:
        reasons.append("screen benchmark produced no tier metrics")
        return ScreenDecision(passed=False, reasons=reasons)

    for label, rows in sorted(candidate.items()):
        for row in rows:
            for field in (
                "output_throughput_tok_s",
                "median_ttft_ms",
                "mean_tpot_ms",
                "p99_itl_ms",
            ):
                _validate_positive_finite(
                    float(getattr(row, field)), f"screen {label}", field, reasons
                )
            if row.idle_kv_cache_usage is not None and (
                not math.isfinite(row.idle_kv_cache_usage) or row.idle_kv_cache_usage > 0.0
            ):
                reasons.append(
                    f"screen {label} leaked idle KV cache ({row.idle_kv_cache_usage:.4f} > 0.0)"
                )
                break
            if (
                task.max_vram_used_mib is not None
                and row.peak_vram_used_mib is not None
                and (
                    not math.isfinite(row.peak_vram_used_mib)
                    or row.peak_vram_used_mib > task.max_vram_used_mib
                )
            ):
                reasons.append(
                    f"screen {label} peak VRAM {row.peak_vram_used_mib:.1f} MiB exceeds "
                    f"max_vram_used_mib {task.max_vram_used_mib:.1f} MiB"
                )
                break
            if task.max_p99_itl_ms is not None and row.p99_itl_ms > task.max_p99_itl_ms:
                reasons.append(
                    f"screen {label} p99_itl_ms {row.p99_itl_ms:.2f} ms exceeds "
                    f"max_p99_itl_ms {task.max_p99_itl_ms:.2f} ms"
                )
                break
            if task.max_ttft_ms is not None and row.median_ttft_ms > task.max_ttft_ms:
                reasons.append(
                    f"screen {label} median_ttft_ms {row.median_ttft_ms:.2f} ms exceeds "
                    f"max_ttft_ms {task.max_ttft_ms:.2f} ms"
                )
                break

    # Optional screen-stage dispersion early-stop. The verify stage already bounds
    # per-tier throughput CV via ``max_tier_cv``; mirroring a (typically looser)
    # threshold at screen lets high-variance candidates be rejected before the
    # ~60 minute 8xGPU interleaved verify. Disabled by default (``None``).
    if task.screen_cv_threshold is not None:
        # Fail-closed: if a tier was configured for the CV early-stop but the
        # benchmark emitted too few valid samples (e.g. truncated screen-metrics.json),
        # do NOT silently skip the check — reject so the gate cannot be bypassed.
        min_samples = max(2, task.screen_repeats)
        for label, rows in sorted(candidate.items()):
            tp_samples = [
                float(r.output_throughput_tok_s)
                for r in rows
                if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
            ]
            if len(tp_samples) < min_samples:
                reasons.append(
                    f"screen {label} has {len(tp_samples)} valid throughput sample(s) "
                    f"< required {min_samples} for screen_cv_threshold check (fail-closed)"
                )
                continue
            mean_tp = statistics.mean(tp_samples)
            if mean_tp <= 0:
                reasons.append(
                    f"screen {label} non-positive mean throughput {mean_tp} for CV check (fail-closed)"
                )
                continue
            cv = statistics.pstdev(tp_samples) / mean_tp
            if cv > task.screen_cv_threshold:
                reasons.append(
                    f"screen {label} throughput dispersion CV={cv:.2%} exceeds "
                    f"screen_cv_threshold {task.screen_cv_threshold:.2%} (early-stop)"
                )

    gains: list[float] = []
    delta_parts: list[str] = []
    if baseline_metrics_path is not None and baseline_metrics_path.is_file():
        baseline = load_benchmark(baseline_metrics_path)
        for missing_label in sorted(set(baseline) - set(candidate)):
            reasons.append(f"screen candidate missing tier {missing_label}")
        for label in sorted(set(baseline) & set(candidate)):
            base_tp = _median_metric(baseline[label], "output_throughput_tok_s")
            cand_tp = _median_metric(candidate[label], "output_throughput_tok_s")
            if not (
                _validate_positive_finite(base_tp, f"screen baseline {label}", "output_throughput_tok_s", reasons)
                and _validate_positive_finite(cand_tp, f"screen {label}", "output_throughput_tok_s", reasons)
            ):
                continue
            gain = cand_tp / base_tp - 1.0
            gains.append(gain)
            delta_parts.append(f"{label}:{gain:+.2%} ({cand_tp:.1f} tok/s)")
            if gain < -task.max_screen_throughput_regression:
                reasons.append(
                    f"screen {label} throughput regressed {gain:.2%} "
                    f"(limit {-task.max_screen_throughput_regression:.2%})"
                )
            for field in ("median_ttft_ms", "mean_tpot_ms", "p99_itl_ms"):
                base_lat = _median_metric(baseline[label], field)
                cand_lat = _median_metric(candidate[label], field)
                if not (
                    _validate_positive_finite(base_lat, f"screen baseline {label}", field, reasons)
                    and _validate_positive_finite(cand_lat, f"screen {label}", field, reasons)
                ):
                    continue
                reg = cand_lat / base_lat - 1.0
                if reg > task.max_screen_latency_regression:
                    reasons.append(
                        f"screen {label} {field} regressed {reg:.2%} "
                        f"(limit {task.max_screen_latency_regression:.2%})"
                    )
    else:
        for label, rows in sorted(candidate.items()):
            cand_tp = _median_metric(rows, "output_throughput_tok_s")
            if cand_tp <= 0 or not math.isfinite(cand_tp):
                reasons.append(f"screen {label} non-positive throughput {cand_tp}")
            delta_parts.append(f"{label}:{cand_tp:.1f} tok/s")

    geomean_gain = _safe_geomean_gain(gains, empty_default=0.0)
    if (
        baseline_metrics_path is not None
        and baseline_metrics_path.is_file()
        and gains
        and task.min_screen_gain is not None
        and geomean_gain < task.min_screen_gain
    ):
        reasons.append(
            f"screen geomean gain {geomean_gain:+.2%} below required min_screen_gain "
            f"{task.min_screen_gain:+.2%}"
        )
    return ScreenDecision(
        passed=not reasons,
        gain=geomean_gain,
        metric_delta="screen[" + ", ".join(delta_parts) + "]",
        reasons=reasons,
    )


def evaluate_hot_prescreen(
    probe_json_path: Path,
    *,
    min_speedup: float = 1.01,
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    allowed_output_params: Sequence[str] | None = None,
    fa4_inputs_sha256: str | None = None,
    max_reduction_depth: int = DEFAULT_TRUSTED_MAX_REDUCTION_DEPTH,
) -> ScreenDecision:
    """Validate fast isolated GPU operator/collective hot pre-screen before 475 GiB cold loads."""
    if not probe_json_path.is_file():
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=[f"hot pre-screen output missing at {probe_json_path.name}"],
        )
    try:
        payload = json.loads(probe_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=[f"hot pre-screen output malformed JSON: {exc}"],
        )
    if not isinstance(payload, dict):
        return ScreenDecision(
            passed=False,
            gain=-1.0,
            reasons=["hot pre-screen JSON root must be an object"],
        )
    reasons: list[str] = []
    if payload.get("passed") is False:
        err = str(payload.get("error") or payload.get("reason") or "correctness/smoke failed")
        reasons.append(f"hot pre-screen failed check: {err}")

    audits: list[KernelRegisterAudit] = []
    raw_audits = payload.get("register_audits")
    if isinstance(raw_audits, list):
        for idx, item in enumerate(raw_audits):
            if not isinstance(item, dict):
                reasons.append(f"hot pre-screen register_audits[{idx}] must be an object")
                continue
            try:
                audits.append(KernelRegisterAudit.model_validate(item))
            except ValueError as exc:
                reasons.append(f"hot pre-screen malformed register_audits[{idx}]: {exc}")
    raw_ptxas_log = payload.get("ptxas_log")
    if isinstance(raw_ptxas_log, str) and raw_ptxas_log.strip():
        audits.extend(parse_ptxas_verbose_log(raw_ptxas_log))
    if audits:
        max_spill = int(payload.get("max_spill_bytes", 0))
        spill_ok, spill_reasons = evaluate_register_spill_gate(
            audits, max_spill_bytes=max_spill
        )
        if not spill_ok:
            reasons.extend(f"register spill gate failed: {r}" for r in spill_reasons)

    raw_canary = payload.get("canary_audit")
    if isinstance(raw_canary, dict):
        try:
            canary_rep = CanaryAuditReport.model_validate(raw_canary)
            if not canary_rep.passed:
                reasons.extend(
                    canary_rep.reasons
                    or ("canary redzone audit failed with unspecified corruption",)
                )
        except ValueError as exc:
            reasons.append(f"hot pre-screen malformed canary_audit: {exc}")

    _check_lachesis_contracts_in_payload(
        payload,
        reasons,
        precision_track=precision_track,
        allowed_output_params=allowed_output_params,
        fa4_inputs_sha256=fa4_inputs_sha256,
        max_reduction_depth=max_reduction_depth,
    )

    raw_speedup = payload.get("geomean_speedup")
    if not isinstance(raw_speedup, (int, float)) or not math.isfinite(float(raw_speedup)) or float(raw_speedup) <= 0.0:
        reasons.append(f"hot pre-screen missing positive geomean_speedup (got {raw_speedup!r})")
        speedup = 0.0
    else:
        speedup = float(raw_speedup)
        if speedup < min_speedup:
            reasons.append(
                f"hot pre-screen geomean_speedup {speedup:.4f}x below min_hot_prescreen_speedup {min_speedup:.4f}x"
            )
    gain = speedup - 1.0 if speedup > 0.0 else -1.0
    summary = str(payload.get("summary") or f"speedup={speedup:.4f}x")
    return ScreenDecision(
        passed=not reasons,
        gain=gain,
        metric_delta=f"hot_prescreen[{summary}]",
        reasons=reasons,
    )


def evaluate_secondary_guard(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
    parity_path: Path | None,
    task: XEngineRSITask,
    *,
    profile_id: str = "secondary",
) -> VerificationDecision:
    """Enforce zero-regression and greedy parity on secondary guard regimes without requiring primary gain."""
    guard_task = task.model_copy(
        update={
            "min_geomean_gain": -task.max_tier_throughput_regression,
            "complexity_penalty_weight": 0.0,
            "min_paired_se_z": 0.0,
        }
    )
    reasons: list[str] = []
    if not baseline:
        reasons.append(f"{profile_id}: baseline benchmark produced no tier metrics")
    if not candidate:
        reasons.append(f"{profile_id}: candidate benchmark produced no tier metrics")
    labels = sorted(set(baseline) & set(candidate))
    for label in sorted(set(baseline) - set(candidate)):
        reasons.append(f"{profile_id}: candidate missing tier {label}")
    gains: list[float] = []
    deltas: list[str] = []
    latency_limits = {
        "median_ttft_ms": guard_task.max_ttft_regression,
        "mean_tpot_ms": guard_task.max_tpot_regression,
        "p99_itl_ms": guard_task.max_p99_itl_regression,
    }
    for label in labels:
        b_tp = _median_metric(baseline[label], "output_throughput_tok_s")
        c_tp = _median_metric(candidate[label], "output_throughput_tok_s")
        if not (
            _validate_positive_finite(b_tp, f"{profile_id} baseline {label}", "output_throughput_tok_s", reasons)
            and _validate_positive_finite(c_tp, f"{profile_id} {label}", "output_throughput_tok_s", reasons)
        ):
            continue
        gain = c_tp / b_tp - 1.0
        gains.append(gain)
        deltas.append(f"{label}:{gain:+.2%}")
        if gain < -guard_task.max_tier_throughput_regression:
            reasons.append(
                f"{profile_id} {label} throughput regressed {gain:.2%} "
                f"(limit {-guard_task.max_tier_throughput_regression:.2%})"
            )
        for field, limit in latency_limits.items():
            b_lat = _median_metric(baseline[label], field)
            c_lat = _median_metric(candidate[label], field)
            if not (math.isfinite(b_lat) and b_lat > 0 and math.isfinite(c_lat) and c_lat > 0):
                continue
            reg = c_lat / b_lat - 1.0
            if reg > limit:
                reasons.append(f"{profile_id} {label} {field} regressed {reg:.2%} (limit {limit:.2%})")
    if parity_path is not None:
        _check_parity_guards(
            parity_path,
            reasons,
            max_cross_mode_logit_drift=guard_task.max_cross_mode_logit_drift,
            require_lossless_reference=(guard_task.precision_track == PrecisionTrack.LOSSLESS),
            allowed_output_params=guard_task.allowed_output_params,
            fa4_inputs_sha256=guard_task.fa4_inputs_sha256,
            max_reduction_depth=guard_task.max_reduction_depth,
        )
    elif guard_task.fa4_inputs_sha256 is not None:
        reasons.append("[Evolith-TL-07] Missing secondary parity | FA4 samples required | Fix: emit parity with fa4_row_checks.")
    elif guard_task.allowed_output_params is not None:
        reasons.append(
            f"[Evolith-PTX-13] {profile_id}: parity/PTX report missing while trusted "
            f"`task.allowed_output_params={list(guard_task.allowed_output_params)}` is active "
            "| cannot verify PTX write-set confinement on secondary guard without parity/PTX artifact "
            "| Fix: emit secondary parity report with `ptx_source`."
        )
    geomean_gain = _safe_geomean_gain(gains, empty_default=0.0)
    return VerificationDecision(
        accepted=not reasons,
        geomean_gain=geomean_gain,
        net_gate_ratio=1.0 + geomean_gain,
        metric_delta=f"{profile_id}_guard={geomean_gain:+.2%} [{', '.join(deltas)}]",
        reasons=reasons,
    )


def compute_paired_round_stats(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
) -> tuple[float, float, float] | None:
    """Compute paired per-round geomean gain ``(mean_gain, se_gain, lcb_2se)`` (Evolving Infra Eq. 6)."""
    labels = sorted(set(baseline) & set(candidate))
    if not labels:
        return None
    common_repeats: set[int] | None = None
    by_role_label_rep: dict[str, dict[str, dict[int, float]]] = {"b": {}, "c": {}}
    for label in labels:
        b_map = {
            r.repeat: float(r.output_throughput_tok_s)
            for r in baseline[label]
            if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
        }
        c_map = {
            r.repeat: float(r.output_throughput_tok_s)
            for r in candidate[label]
            if math.isfinite(r.output_throughput_tok_s) and r.output_throughput_tok_s > 0.0
        }
        reps = set(b_map) & set(c_map)
        common_repeats = reps if common_repeats is None else (common_repeats & reps)
        by_role_label_rep["b"][label] = b_map
        by_role_label_rep["c"][label] = c_map
    if not common_repeats or len(common_repeats) < 2:
        return None
    round_gains: list[float] = []
    for rep in sorted(common_repeats):
        tier_gains = [
            by_role_label_rep["c"][lbl][rep] / by_role_label_rep["b"][lbl][rep] - 1.0
            for lbl in labels
        ]
        round_gains.append(_safe_geomean_gain(tier_gains, empty_default=0.0))
    m = len(round_gains)
    mean_g = statistics.mean(round_gains)
    std_g = statistics.stdev(round_gains)
    se_g = std_g / math.sqrt(m)
    return mean_g, se_g, mean_g - 2.0 * se_g


def _expected_tier_labels(tier_spec: str) -> tuple[str, ...]:
    labels: list[str] = []
    for item in tier_spec.split(";"):
        part = item.strip()
        if not part:
            continue
        label = part.split(":", 1)[0].strip()
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def build_gate_contract(task: XEngineRSITask) -> tuple[dict[str, object], str]:
    """Build a canonical immutable gate-threshold contract and its SHA256 digest before measurement."""
    contract: dict[str, object] = {
        "repeats": task.repeats,
        "screen_tiers": task.screen_tiers,
        "verify_tiers": task.verify_tiers,
        "min_geomean_gain": task.min_geomean_gain,
        "max_tier_throughput_regression": task.max_tier_throughput_regression,
        "max_ttft_regression": task.max_ttft_regression,
        "max_tpot_regression": task.max_tpot_regression,
        "max_p99_itl_regression": task.max_p99_itl_regression,
        "max_vram_used_mib": task.max_vram_used_mib,
        "max_p99_itl_ms": task.max_p99_itl_ms,
        "max_ttft_ms": task.max_ttft_ms,
        "max_tier_cv": task.max_tier_cv,
        "min_paired_se_z": task.min_paired_se_z,
        "complexity_free_lines": task.complexity_free_lines,
        "complexity_penalty_weight": task.complexity_penalty_weight,
        "max_changed_lines": task.max_changed_lines,
        "precision_track": task.precision_track.value,
        "max_cross_mode_logit_drift": task.max_cross_mode_logit_drift,
        "allowed_output_params": (
            sorted({format_canonical_output_param_grant(p) for p in task.allowed_output_params})
            if task.allowed_output_params is not None
            else None
        ),
        "max_reduction_depth": task.max_reduction_depth,
        "secondary_benchmark_profiles": list(task.secondary_benchmark_profiles),
        "lossy_quality_gate": (
            task.lossy_quality_gate.model_dump() if task.lossy_quality_gate is not None else None
        ),
        "stall_gate_contract_sha256": (
            hashlib.sha256(task.stall_gate_contract_path.read_bytes()).hexdigest()
            if task.stall_gate_contract_path is not None
            and task.stall_gate_contract_path.is_file()
            else None
        ),
        "require_policy_execution_evidence": task.require_policy_execution_evidence,
        "forced_replay_spec": (
            task.forced_replay_spec.model_dump() if task.forced_replay_spec is not None else None
        ),
    }
    if task.stock_noise_floor_path is not None:
        contract["stock_noise_floor_sha256"] = hashlib.sha256(
            task.stock_noise_floor_path.read_bytes()
        ).hexdigest()
        contract["stock_noise_max_drift"] = STOCK_MAX_DRIFT
        contract["stock_noise_max_cv"] = STOCK_MAX_CV
    if task.fa4_execution is not None:
        contract["fa4_execution"] = {**task.fa4_execution.model_dump(mode="json", exclude_defaults=True), "image": task.image}
    if task.fa4_inputs_sha256 is not None:
        contract["fa4_inputs_sha256"] = task.fa4_inputs_sha256
    if task.agent_replay_contract is not None:
        contract["agent_replay_contract"] = task.agent_replay_contract.model_dump(mode="json")
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return contract, digest


def write_gate_contract(task: XEngineRSITask, evidence_dir: Path) -> str:
    """Persist the pre-measurement gate contract and SHA256 into `evidence_dir/gate-contract.json`."""
    contract, digest = build_gate_contract(task)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "gate-contract.json").write_text(
        json.dumps({"sha256": digest, "contract": contract}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return digest


def verify_gate_contract(
    task: XEngineRSITask,
    evidence_dir: Path,
    *,
    expected_sha256: str = "",
) -> str:
    """Verify that the active task gate thresholds match the pre-measurement locked contract."""
    contract_path = evidence_dir / "gate-contract.json"
    if not contract_path.is_file():
        raise RuntimeError(f"locked gate contract missing at {contract_path}")
    try:
        payload = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"locked gate contract malformed JSON: {exc}") from exc
    saved_sha = str(payload.get("sha256") or "")
    saved_contract = payload.get("contract")
    if not saved_sha or not isinstance(saved_contract, dict):
        raise RuntimeError("locked gate contract missing sha256 or contract object")
    rehashed = hashlib.sha256(
        json.dumps(saved_contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if rehashed != saved_sha:
        raise RuntimeError("locked gate contract file was modified (sha256 mismatch)")
    if expected_sha256 and saved_sha != expected_sha256:
        raise RuntimeError(
            f"locked gate contract sha256 {saved_sha[:12]} does not match archive record {expected_sha256[:12]}"
        )
    _, active_sha = build_gate_contract(task)
    if active_sha != saved_sha:
        raise RuntimeError(
            f"active gate thresholds ({active_sha[:12]}) do not match pre-measurement locked "
            f"gate contract ({saved_sha[:12]})"
        )
    return active_sha


def _contract_float(value: object, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"Gate contract field `{key}` must be numeric, got {type(value).__name__}")
    return float(value)


def validate_monotonic_gate_contract(
    previous_contract: dict[str, object],
    next_contract: dict[str, object],
) -> tuple[bool, list[str]]:
    """
    Verify that trusted admission gate thresholds only tighten (never relax) across
    incumbent evolution unless explicitly overridden by a human operator.
    """
    violations: list[str] = []
    if not previous_contract:
        return True, violations

    # Lower-bounded thresholds (must not decrease)
    for key in ("repeats", "min_geomean_gain", "min_paired_se_z"):
        if key in previous_contract and key in next_contract:
            prev_v = _contract_float(previous_contract[key], key=key)
            next_v = _contract_float(next_contract[key], key=key)
            if next_v < prev_v:
                violations.append(f"gate relaxed `{key}` from {prev_v} to {next_v}")

    # Upper-bounded thresholds (must not increase)
    for key in (
        "max_tier_throughput_regression",
        "max_ttft_regression",
        "max_tpot_regression",
        "max_p99_itl_regression",
        "max_tier_cv",
        "max_cross_mode_logit_drift",
    ):
        if key in previous_contract and key in next_contract:
            prev_v = _contract_float(previous_contract[key], key=key)
            next_v = _contract_float(next_contract[key], key=key)
            if next_v > prev_v:
                violations.append(f"gate relaxed `{key}` from {prev_v} to {next_v}")

    if previous_contract.get("stock_noise_floor_sha256") and not next_contract.get("stock_noise_floor_sha256"):
        violations.append("gate removed stock A/A calibration")

    # Optional hard ceilings (once set, cannot be removed or raised)
    for key in (
        "max_vram_used_mib", "max_p99_itl_ms", "max_ttft_ms", "max_reduction_depth",
        "stock_noise_max_drift", "stock_noise_max_cv",
    ):
        prev_raw = previous_contract.get(key)
        next_raw = next_contract.get(key)
        if prev_raw is not None:
            if next_raw is None:
                violations.append(f"gate removed hard ceiling `{key}` (was {prev_raw})")
            elif _contract_float(next_raw, key=key) > _contract_float(prev_raw, key=key):
                violations.append(f"gate relaxed hard ceiling `{key}` from {prev_raw} to {next_raw}")

    execution = previous_contract.get("fa4_execution")
    if execution is not None and next_contract.get("fa4_execution") != execution:
        violations.append("gate changed or removed trusted `fa4_execution`")
    pinned = previous_contract.get("fa4_inputs_sha256")
    if pinned is not None and next_contract.get("fa4_inputs_sha256") != pinned:
        violations.append("gate changed or removed pinned `fa4_inputs_sha256`")

    prev_out_params = previous_contract.get("allowed_output_params")
    next_out_params = next_contract.get("allowed_output_params")
    if prev_out_params is not None:
        if not isinstance(prev_out_params, (list, tuple)):
            raise TypeError(
                f"Gate contract field `allowed_output_params` must be list/tuple, got {type(prev_out_params).__name__}"
            )
        prev_out_set = {format_canonical_output_param_grant(str(p)) for p in prev_out_params}
        if next_out_params is None:
            violations.append(
                f"gate removed `allowed_output_params` write-confinement whitelist (was {sorted(prev_out_set)})"
            )
        elif not isinstance(next_out_params, (list, tuple)):
            raise TypeError(
                f"Gate contract field `allowed_output_params` must be list/tuple, got {type(next_out_params).__name__}"
            )
        else:
            next_out_set = {format_canonical_output_param_grant(str(p)) for p in next_out_params}
            widened_out = sorted(
                p for p in next_out_set if not is_output_param_grant_subsumed(p, prev_out_set)
            )
            if widened_out:
                violations.append(
                    f"gate widened `allowed_output_params` with {widened_out} (was {sorted(prev_out_set)})"
                )

    prev_track = str(previous_contract.get("precision_track") or "").strip().lower()
    next_track = str(next_contract.get("precision_track") or "").strip().lower()
    if prev_track == PrecisionTrack.LOSSLESS.value and next_track == PrecisionTrack.CALIBRATED_LOSSY.value:
        violations.append("gate weakened `precision_track` from lossless to calibrated_lossy")

    prev_stall_sha = previous_contract.get("stall_gate_contract_sha256")
    next_stall_sha = next_contract.get("stall_gate_contract_sha256")
    if prev_stall_sha is not None and next_stall_sha != prev_stall_sha:
        violations.append(
            f"gate removed or altered locked `stall_gate_contract_sha256` ({prev_stall_sha} -> {next_stall_sha})"
        )
    if bool(previous_contract.get("require_policy_execution_evidence")) and not bool(
        next_contract.get("require_policy_execution_evidence")
    ):
        violations.append("gate disabled `require_policy_execution_evidence`")

    previous_replay = previous_contract.get("agent_replay_contract")
    if previous_replay is not None and next_contract.get("agent_replay_contract") != previous_replay:
        violations.append("Registered replay contract removed or changed")
    prev_fr = previous_contract.get("forced_replay_spec")
    next_fr = next_contract.get("forced_replay_spec")
    if isinstance(prev_fr, dict):
        violations.extend(
            validate_forced_replay_spec_monotonicity(
                prev_fr,
                next_fr if isinstance(next_fr, dict) else None,
            )
        )

    return not violations, violations


def _check_extended_verification_gates(
    task: XEngineRSITask,
    evidence_dir: Path,
    reasons: list[str],
    source_hash: str = "",
) -> None:
    """Enforce pre-registered streaming stall, cross-rank policy execution, and replay validity gates (`P0-3`)."""
    if task.stall_gate_contract_path is not None:
        if not task.stall_gate_contract_path.is_file():
            reasons.append(
                f"[StallGate] pre-registered stall contract missing at {task.stall_gate_contract_path}"
            )
        else:
            try:
                stall_spec, _, _ = load_preregistered_contract(task.stall_gate_contract_path)
            except Exception as exc:
                reasons.append(f"[StallGate] invalid pre-registered stall contract: {exc}")
                stall_spec = None
            inc_file = evidence_dir / "stall-incumbent.json"
            cand_file = evidence_dir / "stall-candidate.json"
            if stall_spec is not None:
                if not inc_file.is_file() or not cand_file.is_file():
                    reasons.append(
                        "[StallGate] missing `stall-incumbent.json` or `stall-candidate.json` in evidence_dir (fail-closed)"
                    )
                else:
                    try:
                        inc_raw = json.loads(inc_file.read_text(encoding="utf-8"))
                        cand_raw = json.loads(cand_file.read_text(encoding="utf-8"))
                        inc_rounds = inc_raw if isinstance(inc_raw, list) else inc_raw.get("rounds", [])
                        cand_rounds = cand_raw if isinstance(cand_raw, list) else cand_raw.get("rounds", [])
                        stall_dec = evaluate_stall_gate(inc_rounds, cand_rounds, stall_spec)
                        (evidence_dir / "stall-gate-decision.json").write_text(
                            stall_dec.model_dump_json(indent=2) + "\n",
                            encoding="utf-8",
                        )
                        if not stall_dec.promotable:
                            reasons.extend(
                                f"[StallGate:{stall_dec.verdict}] {r}" for r in stall_dec.reasons
                            )
                    except Exception as exc:
                        reasons.append(f"[StallGate] evaluation failed: {exc}")

    if task.require_policy_execution_evidence:
        audit_path = evidence_dir / "exec-audit-merged.json"
        if not audit_path.is_file():
            reasons.append(
                "[ExecEvidence] `exec-audit-merged.json` missing in evidence_dir (fail-closed)"
            )
        else:
            try:
                merged_audit = json.loads(audit_path.read_text(encoding="utf-8"))
                ws = int(task.resolved_hardware_profile().world_size)
                pol_verdict = evaluate_policy_execution_evidence(
                    merged_audit,
                    expected_world_size=ws,
                    target_ops=task.policy_target_ops,
                )
                (evidence_dir / "policy-execution-verdict.json").write_text(
                    pol_verdict.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                if not pol_verdict.promotable:
                    reasons.extend(f"[ExecEvidence] {r}" for r in pol_verdict.reasons)
            except Exception as exc:
                reasons.append(f"[ExecEvidence] evaluation failed: {exc}")

    replay_path = task.agent_replay_receipt_path or (evidence_dir / "agent-replay-receipt.json")
    spec = task.agent_replay_contract
    if spec is not None or task.agent_replay_receipt_path is not None or replay_path.is_file():
        if spec is None:
            reasons.append("[AgentReplay] missing pre-registered replay contract")
        elif not replay_path.is_file():
            reasons.append("[AgentReplay] required replay receipt missing")
        else:
            try:
                receipt = ReplayReceipt.model_validate_json(replay_path.read_bytes())
                errors = receipt.check(spec, evidence_dir.name, source_hash)
                reasons.extend(f"[AgentReplay] {error}" for error in errors)
            except (OSError, ValueError) as exc:
                reasons.append(f"[AgentReplay] malformed replay receipt: {exc}")

    default_fr_jsonl = evidence_dir / "forced-replay-audit.jsonl"
    default_fr_json = evidence_dir / "forced-replay-audit.json"
    fr_path: Path | None = task.forced_replay_audit_path
    if fr_path is None:
        if default_fr_jsonl.is_file():
            fr_path = default_fr_jsonl
        elif default_fr_json.is_file():
            fr_path = default_fr_json
    if (
        task.forced_replay_audit_path is not None
        or task.forced_replay_spec is not None
        or fr_path is not None
    ):
        if fr_path is None or not fr_path.is_file():
            expected_loc = (
                str(task.forced_replay_audit_path)
                if task.forced_replay_audit_path is not None
                else str(default_fr_jsonl)
            )
            reasons.append(
                f"[ForcedReplay] configured forced-replay audit missing at {expected_loc} (fail-closed)"
            )
        else:
            try:
                fr_audits = load_forced_replay_audits(fr_path)
                fr_verdict = evaluate_forced_replay_audit(
                    fr_audits, spec=task.forced_replay_spec
                )
                (evidence_dir / "forced-replay-verdict.json").write_text(
                    fr_verdict.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                if not fr_verdict.promotable:
                    reasons.extend(f"[ForcedReplay] {r}" for r in fr_verdict.reasons)
            except Exception as exc:
                reasons.append(f"[ForcedReplay] malformed forced-replay audit: {exc}")


def evaluate_candidate(
    baseline: dict[str, list[TierMetric]],
    candidate: dict[str, list[TierMetric]],
    parity_path: Path,
    task: XEngineRSITask,
    *,
    changed_lines: int = 0,
    source_hash: str = "",
    fa4_probe: Probe | None = None,
    stock_noise_floor: StockNoiseFloorReport | None = None,
    stock_noise_floor_sha256: str | None = None,
) -> VerificationDecision:
    reasons: list[str] = []
    if not baseline:
        reasons.append("baseline benchmark produced no tier metrics")
    if not candidate:
        reasons.append("candidate benchmark produced no tier metrics")

    expected_labels = _expected_tier_labels(task.verify_tiers)
    if not expected_labels:
        reasons.append("task verify_tiers configured no tier labels")
    expected_label_set = set(expected_labels)
    expected_repeats = set(range(task.repeats))

    for role_name, grouped in (("baseline", baseline), ("candidate", candidate)):
        for label in expected_labels:
            if label not in grouped:
                reasons.append(f"{role_name} missing configured verify tier {label}")
                continue
            rows = grouped[label]
            rep_list = [r.repeat for r in rows]
            rep_set = set(rep_list)
            if len(rep_list) != len(rep_set):
                reasons.append(f"{role_name} {label} has duplicate repeat entries ({rep_list})")
            missing_reps = sorted(expected_repeats - rep_set)
            if missing_reps:
                reasons.append(
                    f"{role_name} {label} missing repeat(s) {missing_reps} "
                    f"(expected {task.repeats} repeats)"
                )
            extra_reps = sorted(rep_set - expected_repeats)
            if extra_reps:
                reasons.append(
                    f"{role_name} {label} has unexpected repeat(s) {extra_reps} "
                    f"(expected 0..{task.repeats - 1})"
                )
        for unexpected_label in sorted(set(grouped) - expected_label_set):
            reasons.append(f"{role_name} reported unconfigured verify tier {unexpected_label}")

    labels = sorted(set(baseline) & set(candidate))
    for label in sorted(set(baseline) - set(candidate)):
        reasons.append(f"candidate missing tier {label}")
    for label in sorted(set(candidate) - set(baseline)):
        reasons.append(f"baseline missing tier {label}")
    for role_name, grouped in (("baseline", baseline), ("candidate", candidate)):
        for label, rows in sorted(grouped.items()):
            for row in rows:
                for field in (
                    "output_throughput_tok_s",
                    "median_ttft_ms",
                    "mean_tpot_ms",
                    "p99_itl_ms",
                ):
                    _validate_positive_finite(
                        float(getattr(row, field)), f"{role_name} {label}", field, reasons
                    )
    for label, rows in sorted(candidate.items()):
        for row in rows:
            if row.idle_kv_cache_usage is not None and (
                not math.isfinite(row.idle_kv_cache_usage) or row.idle_kv_cache_usage > 0.0
            ):
                reasons.append(
                    f"{label} leaked idle KV cache ({row.idle_kv_cache_usage:.4f} > 0.0)"
                )
                break
            if (
                task.max_vram_used_mib is not None
                and row.peak_vram_used_mib is not None
                and (
                    not math.isfinite(row.peak_vram_used_mib)
                    or row.peak_vram_used_mib > task.max_vram_used_mib
                )
            ):
                reasons.append(
                    f"{label} peak VRAM {row.peak_vram_used_mib:.1f} MiB exceeds "
                    f"max_vram_used_mib {task.max_vram_used_mib:.1f} MiB"
                )
                break
            if task.max_p99_itl_ms is not None and row.p99_itl_ms > task.max_p99_itl_ms:
                reasons.append(
                    f"{label} p99_itl_ms {row.p99_itl_ms:.2f} ms exceeds "
                    f"max_p99_itl_ms {task.max_p99_itl_ms:.2f} ms"
                )
                break
            if task.max_ttft_ms is not None and row.median_ttft_ms > task.max_ttft_ms:
                reasons.append(
                    f"{label} median_ttft_ms {row.median_ttft_ms:.2f} ms exceeds "
                    f"max_ttft_ms {task.max_ttft_ms:.2f} ms"
                )
                break

    gains: list[float] = []
    tier_deltas: list[str] = []
    latency_limits = {
        "median_ttft_ms": task.max_ttft_regression,
        "mean_tpot_ms": task.max_tpot_regression,
        "p99_itl_ms": task.max_p99_itl_regression,
    }
    for label in labels:
        base_throughput = _median_metric(baseline[label], "output_throughput_tok_s")
        candidate_throughput = _median_metric(candidate[label], "output_throughput_tok_s")
        if not (
            math.isfinite(base_throughput)
            and base_throughput > 0.0
            and math.isfinite(candidate_throughput)
            and candidate_throughput > 0.0
        ):
            continue
        if len(candidate[label]) >= 2:
            tp_samples = [float(m.output_throughput_tok_s) for m in candidate[label]]
            mean_tp = statistics.mean(tp_samples)
            if mean_tp > 0:
                cv = statistics.pstdev(tp_samples) / mean_tp
                if cv > task.max_tier_cv:
                    reasons.append(
                        f"{label} throughput dispersion CV={cv:.2%} exceeds limit {task.max_tier_cv:.2%}"
                    )
        gain = candidate_throughput / base_throughput - 1.0
        gains.append(gain)
        base_ttft = _median_metric(baseline[label], "median_ttft_ms")
        cand_ttft = _median_metric(candidate[label], "median_ttft_ms")
        base_tpot = _median_metric(baseline[label], "mean_tpot_ms")
        cand_tpot = _median_metric(candidate[label], "mean_tpot_ms")
        tier_deltas.append(
            f"{label}:{gain:+.2%}(TTFT {cand_ttft:.1f} vs {base_ttft:.1f}ms, "
            f"TPOT {cand_tpot:.2f} vs {base_tpot:.2f}ms)"
        )
        if gain < -task.max_tier_throughput_regression:
            reasons.append(f"{label} throughput regressed {gain:.2%}")
        for field, limit in latency_limits.items():
            base_value = _median_metric(baseline[label], field)
            candidate_value = _median_metric(candidate[label], field)
            if not (
                math.isfinite(base_value)
                and base_value > 0.0
                and math.isfinite(candidate_value)
                and candidate_value > 0.0
            ):
                continue
            regression = candidate_value / base_value - 1.0
            if regression > limit:
                reasons.append(f"{label} {field} regressed {regression:.2%}")

    geomean_gain = _safe_geomean_gain(gains, empty_default=-1.0)
    if geomean_gain < task.min_geomean_gain:
        reasons.append(f"geomean throughput gain {geomean_gain:.2%} below required minimum")

    passed_occam, net_gate_ratio = occams_razor_gate(
        candidate_score=max(0.0, 1.0 + geomean_gain),
        baseline_score=1.0,
        candidate_loc=changed_lines,
        target_loc=task.complexity_free_lines,
        loc_penalty_weight=task.complexity_penalty_weight,
        min_margin=task.min_geomean_gain,
    )
    if geomean_gain >= task.min_geomean_gain and not passed_occam:
        reasons.append(
            f"Occam's Razor complexity gate failed: net_ratio={net_gate_ratio:.4f} "
            f"for {changed_lines} changed lines (target<={task.complexity_free_lines})"
        )

    _check_parity_guards(
        parity_path,
        reasons,
        max_cross_mode_logit_drift=task.max_cross_mode_logit_drift,
        require_lossless_reference=(task.precision_track == PrecisionTrack.LOSSLESS),
        allowed_output_params=task.allowed_output_params,
        fa4_inputs_sha256=task.fa4_inputs_sha256,
        max_reduction_depth=task.max_reduction_depth,
    )
    _check_precision_track_gates(
        task,
        parity_path.parent,
        reasons,
        parity_path=parity_path,
    )
    _check_extended_verification_gates(
        task,
        parity_path.parent,
        reasons,
        source_hash,
    )

    paired = compute_paired_round_stats(baseline, candidate)
    paired_lcb_2se = paired[2] if paired is not None else None
    if task.min_paired_se_z > 0.0:
        if paired is None:
            reasons.append(
                f"paired round statistics unavailable for min_paired_se_z={task.min_paired_se_z:.2f} "
                f"(requires >=2 complete paired repeats across all tiers)"
            )
        else:
            mean_g, se_g, _ = paired
            threshold = task.min_paired_se_z * se_g
            if mean_g <= threshold:
                reasons.append(
                    f"paired round mean gain {mean_g:+.2%} <= {task.min_paired_se_z:.1f}*SE ({threshold:.2%})"
                )

    if task.stock_noise_floor_path is not None or stock_noise_floor_sha256 is not None:
        try:
            if task.stock_noise_floor_path is None or not stock_noise_floor_sha256:
                raise ValueError("missing report path or locked digest")
            raw = task.stock_noise_floor_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != stock_noise_floor_sha256:
                raise ValueError("report digest differs from the locked contract")
            stock_noise_floor = StockNoiseFloorReport.model_validate_json(raw)
        except (OSError, ValueError):
            reasons.append(
                "[Evolith-Noise-05] invalid or changed A/A report | calibration must match the "
                "pre-measurement contract | Fix: restore the locked report or restart calibration."
            )
            stock_noise_floor = None
    if stock_noise_floor is not None:
        if not stock_noise_floor.passed:
            if stock_noise_floor.reasons:
                reasons.extend(stock_noise_floor.reasons)
            else:
                reasons.append(
                    "[Evolith-Noise-01] stock-vs-stock noise floor calibration failed "
                    "(passed=False with empty reasons) | unstable host cannot authorize promotion | "
                    "Fix: re-run host A/A noise calibration until passed=True."
                )
        else:
            reasons.extend(stock_noise_floor.admission_errors())
            missing_noise_tiers = sorted(
                set(expected_labels) - set(stock_noise_floor.shared_tiers)
            )
            if missing_noise_tiers:
                reasons.append(
                    f"[Evolith-Noise-04] stock-vs-stock calibration missing verification tier(s): "
                    f"{missing_noise_tiers} | noise floor must cover every verify tier | "
                    "Fix: calibrate A/A noise across all configured verify_tiers."
                )
            elif geomean_gain <= stock_noise_floor.max_abs_drift_ratio:
                reasons.append(
                    f"[Evolith-Noise-03] candidate geomean gain {geomean_gain:+.2%} <= "
                    f"stock-vs-stock noise floor {stock_noise_floor.max_abs_drift_ratio:+.2%} | "
                    "measured improvement is indistinguishable from baseline host noise | "
                    "Fix: achieve gain exceeding the calibrated A/A noise floor or stabilize the host."
                )

    if not reasons and task.fa4_execution is not None:
        reasons.extend(check_fa4_execution(task, source_hash, fa4_probe, parity_path.parent))

    lcb_suffix = f", lcb_2se={paired_lcb_2se:+.2%}" if paired_lcb_2se is not None else ""
    metric_delta = (
        f"geomean={geomean_gain:+.2%} (net_gate={net_gate_ratio:.4f}{lcb_suffix}) "
        f"[{', '.join(tier_deltas)}]"
    )
    return VerificationDecision(
        accepted=not reasons,
        geomean_gain=geomean_gain,
        net_gate_ratio=net_gate_ratio,
        paired_lcb_2se=paired_lcb_2se,
        metric_delta=metric_delta,
        reasons=reasons,
    )


STOCK_MAX_DRIFT = 0.015
STOCK_MAX_CV = 0.05


class StockNoiseFloorReport(BaseModel):
    """Result of a `stock vs stock` (A vs A) baseline noise calibration gate (Issue #150 Phase A)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    passed: bool
    shared_tiers: tuple[str, ...]
    max_abs_drift_ratio: float
    geomean_drift_ratio: float
    max_observed_cv: float
    per_tier_drift: dict[str, float]
    reasons: tuple[str, ...] = ()

    def admission_errors(self) -> list[str]:
        """Independently check a claimed pass, including mutable per-tier data."""
        errors = []
        tiers = set(self.shared_tiers)
        if not tiers or len(tiers) != len(self.shared_tiers) or tiers != self.per_tier_drift.keys():
            errors.append("inconsistent tier coverage")
        if self.reasons:
            errors.append("passing report contains rejection reasons")
        if not 0 <= self.max_observed_cv <= STOCK_MAX_CV:
            errors.append("CV outside calibration budget")
        values = tuple(self.per_tier_drift.values())
        if not values or any(not math.isfinite(v) or abs(v) > STOCK_MAX_DRIFT for v in values):
            errors.append("invalid or excessive tier drift")
        else:
            if self.max_abs_drift_ratio != max(map(abs, values)):
                errors.append("maximum drift disagrees with tiers")
            geometric = math.expm1(statistics.mean(math.log1p(v) for v in values))
            # The producer rounds the individual and aggregate ratios separately to six decimals.
            if not math.isclose(self.geomean_drift_ratio, geometric, rel_tol=0, abs_tol=1.01e-6):
                errors.append("geomean drift disagrees with tiers")
        if not errors:
            return []
        return [
            f"[Evolith-Noise-06] {', '.join(errors)} | inconsistent A/A evidence cannot authorize "
            "promotion | Fix: regenerate calibration from paired stock runs."
        ]


def evaluate_stock_noise_floor(
    arm_a: dict[str, list[TierMetric]],
    arm_b: dict[str, list[TierMetric]],
    *,
    max_abs_drift_ratio: float = STOCK_MAX_DRIFT,
    max_tier_cv: float = STOCK_MAX_CV,
    min_repeats: int = 2,
) -> StockNoiseFloorReport:
    """Measure host/harness noise floor from an identical-source `stock vs stock` A/A run.

    Fails closed on unmatched tiers, non-positive/non-finite throughput samples,
    unequal arm sample counts, or fewer than `min_repeats` valid samples per arm.
    """
    keys_a = set(arm_a)
    keys_b = set(arm_b)
    shared = tuple(sorted(keys_a & keys_b))
    missing_in_b = sorted(keys_a - keys_b)
    missing_in_a = sorted(keys_b - keys_a)
    reasons: list[str] = []
    if missing_in_b:
        reasons.append(
            f"[Evolith-Noise-01] stock-vs-stock tier mismatch: missing in arm_b={missing_in_b} | "
            "unmatched tiers cannot be silently discarded during noise calibration | "
            "Fix: run identical tier suites on both arms."
        )
    if missing_in_a:
        reasons.append(
            f"[Evolith-Noise-01] stock-vs-stock tier mismatch: missing in arm_a={missing_in_a} | "
            "unmatched tiers cannot be silently discarded during noise calibration | "
            "Fix: run identical tier suites on both arms."
        )
    if not shared:
        reasons.append(
            "[Evolith-Noise-01] stock-vs-stock calibration has 0 shared tiers | "
            "cannot bound measurement noise floor without paired tiers | "
            "Fix: run identical tier labels on both arms."
        )
        return StockNoiseFloorReport(
            passed=False,
            shared_tiers=(),
            max_abs_drift_ratio=1.0,
            geomean_drift_ratio=1.0,
            max_observed_cv=1.0,
            per_tier_drift={},
            reasons=tuple(reasons),
        )

    req_repeats = max(2, int(min_repeats))
    per_tier: dict[str, float] = {}
    ratios: list[float] = []
    max_cv = 0.0

    for label in shared:
        reps_a = [m.repeat for m in arm_a[label]]
        reps_b = [m.repeat for m in arm_b[label]]
        if len(set(reps_a)) != len(reps_a) or len(set(reps_b)) != len(reps_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` contains duplicate repeat IDs "
                f"(arm_a={reps_a}, arm_b={reps_b}) | duplicated repeats distort median/CV calibration | "
                "Fix: ensure every repeat index is unique per arm."
            )
            continue
        if set(reps_a) != set(reps_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` repeat IDs do not match across arms "
                f"(arm_a={sorted(reps_a)}, arm_b={sorted(reps_b)}) | "
                "unpaired repeats cannot establish an A/A noise floor | "
                "Fix: pair identical repeat indices across both arms."
            )
            continue
        raw_a = [m.output_throughput_tok_s for m in arm_a[label]]
        raw_b = [m.output_throughput_tok_s for m in arm_b[label]]
        invalid_a = [v for v in raw_a if not math.isfinite(v) or v <= 0.0]
        invalid_b = [v for v in raw_b if not math.isfinite(v) or v <= 0.0]
        if invalid_a or invalid_b:
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` contains non-positive or non-finite "
                f"throughput samples (arm_a_invalid={len(invalid_a)}, arm_b_invalid={len(invalid_b)}) | "
                "invalid samples cannot be silently dropped | "
                "Fix: investigate failed benchmark repeats before calibration."
            )
            continue
        if len(raw_a) < req_repeats or len(raw_b) < req_repeats or len(raw_a) != len(raw_b):
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` has insufficient or unbalanced "
                f"repeats (arm_a={len(raw_a)}, arm_b={len(raw_b)}, required>={req_repeats}) | "
                "cannot estimate CV or paired drift reliably | "
                f"Fix: collect at least {req_repeats} equal repeats per arm."
            )
            continue

        med_a = statistics.median(raw_a)
        med_b = statistics.median(raw_b)
        drift = (med_b - med_a) / med_a
        per_tier[label] = round(drift, 6)
        ratios.append(med_b / med_a)

        for tag, vals in (("arm_a", raw_a), ("arm_b", raw_b)):
            mean_v = statistics.mean(vals)
            cv = statistics.pstdev(vals) / mean_v if mean_v > 0.0 else 0.0
            max_cv = max(max_cv, cv)
            if cv > max_tier_cv:
                reasons.append(
                    f"[Evolith-Noise-02] stock-vs-stock tier `{label}` {tag} CV={cv:.2%} > {max_tier_cv:.2%} | "
                    "host jitter exceeds calibration budget | "
                    "Fix: check thermal throttling, background jobs, or clock locks."
                )
        if abs(drift) > max_abs_drift_ratio:
            reasons.append(
                f"[Evolith-Noise-01] stock-vs-stock tier `{label}` drift={drift:+.2%} exceeds "
                f"+/-{max_abs_drift_ratio:.2%} | identical builds drifted beyond noise floor | "
                "Fix: stabilize host environment before accepting candidate speedups."
            )

    max_abs = max((abs(v) for v in per_tier.values()), default=1.0)
    geomean_drift = (
        math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0 if ratios else 1.0
    )
    return StockNoiseFloorReport(
        passed=not reasons,
        shared_tiers=shared,
        max_abs_drift_ratio=round(max_abs, 6),
        geomean_drift_ratio=round(geomean_drift, 6),
        max_observed_cv=round(max_cv, 6),
        per_tier_drift=per_tier,
        reasons=tuple(reasons),
    )


class PhysicalCeilingBreakdown(BaseModel):
    """SpecPilot-style 3-factor physical ceiling breakdown (Issue #150 Phase A)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_step_us: float
    compute_floor_us: float
    memory_floor_us: float
    comm_floor_us: float
    physical_floor_us: float
    overhead_us: float
    remaining_headroom_pct: float
    dominant_factor: Literal["compute", "memory", "communication"]
    modeled_kernel_coverage: float = 1.0
    coverage_sufficient: bool = True
    physical_wall_reached: bool


def compute_three_factor_ceiling(
    *,
    observed_step_us: float,
    compute_floor_us: float,
    memory_floor_us: float,
    comm_floor_us: float = 0.0,
    wall_headroom_threshold: float = 0.03,
    modeled_kernel_coverage: float = 1.0,
    min_coverage_for_wall: float = 0.5,
) -> PhysicalCeilingBreakdown:
    """Decompose observed latency into compute / memory / communication floors and remaining headroom."""
    obs = max(1e-6, float(observed_step_us))
    comp = max(0.0, float(compute_floor_us))
    mem = max(0.0, float(memory_floor_us))
    comm = max(0.0, float(comm_floor_us))
    cov = min(1.0, max(0.0, float(modeled_kernel_coverage)))
    cov_ok = cov >= max(0.0, float(min_coverage_for_wall))
    factors: tuple[tuple[Literal["compute", "memory", "communication"], float], ...] = (
        ("compute", comp),
        ("memory", mem),
        ("communication", comm),
    )
    dominant_name, floor_us = max(factors, key=lambda kv: kv[1])
    overhead = max(0.0, obs - floor_us)
    headroom = overhead / obs
    return PhysicalCeilingBreakdown(
        observed_step_us=round(obs, 3),
        compute_floor_us=round(comp, 3),
        memory_floor_us=round(mem, 3),
        comm_floor_us=round(comm, 3),
        physical_floor_us=round(floor_us, 3),
        overhead_us=round(overhead, 3),
        remaining_headroom_pct=round(headroom, 6),
        dominant_factor=dominant_name,
        modeled_kernel_coverage=round(cov, 4),
        coverage_sufficient=cov_ok,
        physical_wall_reached=cov_ok and (headroom < max(0.0, float(wall_headroom_threshold))),
    )

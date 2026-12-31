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
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from evolith.core.topology import LossyQualityGateSpec, PrecisionTrack
from evolith.xengine.evokernels import frozen_wheel
from evolith.xengine.task import (
    TierMetric,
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


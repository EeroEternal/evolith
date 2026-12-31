"""Bind frozen experiment inputs to the candidate before any remote measurement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from evolith.xengine.research import scope_key
from evolith.xengine.task import XEngineRSITask


def _configuration(task: XEngineRSITask, baseline_hash: str) -> dict[str, Any]:
    hw = task.resolved_hardware_profile()
    return {
        "scope_sha256": scope_key(task, baseline_hash),
        "model_id_sha256": hashlib.sha256(task.model_id.encode()).hexdigest(),
        "profile": hw.profile_id,
        "gpu_arch": hw.gpu_arch,
        "world_size": hw.world_size,
        "topology": hw.canonical_topology_key(),
        "precision": task.precision_track.value,
    }


def write_frozen_run(
    directory: Path,
    task: XEngineRSITask,
    *,
    candidate_id: str,
    parent_id: str | None,
    upstream_sha: str,
    upstream_commit: str | None,
    baseline_hash: str,
    source_hash: str,
    patch: bytes,
    gate_sha: str,
    wheels: dict | None,
) -> str:
    record = {
        "schema": 1,
        "candidate_id": candidate_id,
        "parent_id": parent_id,
        "upstream_sha": upstream_sha,
        "upstream_commit": upstream_commit,
        "baseline_sha256": baseline_hash,
        "candidate_sha256": source_hash,
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "gate_contract_sha256": gate_sha,
        "configuration": _configuration(task, baseline_hash),
        "evokernels": wheels,
    }
    data = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    (directory / "frozen-run.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class FrozenRunError(RuntimeError):
    """Archived evidence and candidate row disagree."""


def verified_artifacts(directory: Path, row: dict[str, Any]) -> dict[str, Any] | None:
    expected = row.get("frozen_run_sha256")
    if not expected:
        return None
    path = directory / "frozen-run.json"
    if not path.is_file() or hashlib.sha256(data := path.read_bytes()).hexdigest() != expected:
        raise FrozenRunError("frozen-run.json missing or digest mismatch")
    record: dict[str, Any] = json.loads(data)
    fields = {
        "schema": 1,
        "candidate_id": row["candidate_id"],
        "parent_id": row["parent_id"],
        "upstream_sha": row["upstream_sha"],
        "baseline_sha256": row["baseline_hash"],
        "candidate_sha256": row["source_hash"],
        "patch_sha256": hashlib.sha256(row["patch"]).hexdigest(),
        "gate_contract_sha256": row["gate_contract_sha256"],
    }
    for name, value in fields.items():
        if record.get(name) != value:
            raise FrozenRunError(f"frozen run {name} mismatch")
    return record


def verify_frozen_run(directory: Path, task: XEngineRSITask, row: dict[str, Any]) -> None:
    record = verified_artifacts(directory, row)
    if record is not None and record["configuration"] != _configuration(task, row["baseline_hash"]):
        raise FrozenRunError("frozen run configuration mismatch on resume")

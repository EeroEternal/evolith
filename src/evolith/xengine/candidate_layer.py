"""Reproducible offline OCI changeset for a frozen Python worker and EvoKernels."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field

from evolith.xengine.evokernels import frozen_wheel
from evolith.xengine.wheel_pin import PIN, checked_wheel

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ROOT = "opt/evolith"
WORKER = "worker/xengine_worker/"


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class LayerManifest(StrictRecord):
    schema_version: Literal["worker-layer-v1"] = "worker-layer-v1"
    mediaType: Literal["application/vnd.oci.image.layer.v1.tar"] = (
        "application/vnd.oci.image.layer.v1.tar"
    )
    base_manifest_sha256: Digest
    config_sha256: Digest
    source_sha256: Digest
    worker_sha256: Digest
    wheel_sha256: Digest
    layer_sha256: Digest
    size: int = Field(gt=0)

    def fingerprint(self) -> str:
        return _hash(json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":")).encode())


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe(path: str) -> None:
    if any(not part or part.startswith(".") or "\\" in part for part in path.split("/")):
        raise ValueError("Unsafe candidate path")


def build_layer(
    source: Path, output: Path, *, base_manifest_sha256: str, config_sha256: str
) -> LayerManifest:
    """Input is XEngineWorkspace.freeze_source output, never a live checkout."""
    raw = source.read_bytes()
    entries = {}
    with TemporaryDirectory() as tmp, tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        root = Path(tmp)
        for member in archive:
            name = member.name
            if member.isdir():
                continue
            if not (
                name.startswith((WORKER, "worker/third_party/evokernels-"))
                or name in (PIN, "worker/pyproject.toml")
            ):
                continue
            _safe(name)
            if not member.isfile() or name in entries:
                raise ValueError("Expected a unique regular candidate file")
            if name.startswith(WORKER) and Path(name).suffix not in {
                ".py",
                ".cu",
                ".cuh",
                ".cpp",
                ".hip",
                ".h",
                ".hpp",
                ".json",
                ".cc",
                ".c",
                ".inl",
                ".md",
                ".toml",
                ".txt",
                ".jinja",
                ".typed",
            }:
                raise ValueError(f"Unsupported worker asset {name}")
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ValueError(f"Unreadable worker asset {name}")
            data = extracted.read()
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
            entries[name] = data
        wheel = checked_wheel(root)
        if not wheel or any(entries[name] != data for name, data in frozen_wheel(root).items()):
            raise ValueError("Frozen worker source and wheel disagree")
        if WORKER + "__init__.py" not in entries:
            raise ValueError("Missing worker package")
        with ZipFile(io.BytesIO(wheel.raw)) as z:
            for name in z.namelist():
                if not name.startswith("evokernels/") or name.endswith("/"):
                    continue
                _safe(name)
                entries["worker/" + name] = z.read(name)
        if "worker/evokernels/__init__.py" not in entries:
            raise ValueError("Missing EvoKernels package")
    inventory = {k: _hash(v) for k, v in sorted(entries.items()) if k.startswith(WORKER)}
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as layer:
        for name, data in sorted(entries.items()):
            info = tarfile.TarInfo(f"{ROOT}/{name}")
            info.size = len(data)
            layer.addfile(info, io.BytesIO(data))
    result = blob.getvalue()
    manifest = LayerManifest(
        base_manifest_sha256=base_manifest_sha256,
        config_sha256=config_sha256,
        source_sha256=_hash(raw),
        worker_sha256=_hash(json.dumps(inventory, sort_keys=True).encode()),
        wheel_sha256=_hash(wheel.raw),
        layer_sha256=_hash(result),
        size=len(result),
    )
    with output.open("xb") as f:
        f.write(result)
    return manifest


def _layer_inventory(manifest: LayerManifest, layer: Path) -> dict[str, str]:
    blob = layer.read_bytes()
    if len(blob) != manifest.size or _hash(blob) != manifest.layer_sha256:
        raise ValueError("Layer differs from manifest")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as stream:
        inv: dict[str, str] = {}
        for m in stream:
            if not m.isfile():
                continue
            extracted = stream.extractfile(m)
            if extracted is None:
                raise ValueError(f"Unreadable layer entry {m.name}")
            inv[m.name] = _hash(extracted.read())
        return inv


def verify_installed_worker(manifest: LayerManifest, layer: Path, snapshot: Path) -> None:
    """Compare a read-only export of /opt/evolith/worker without importing worker code."""
    expected = _layer_inventory(manifest, layer)
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("Missing or indirect worker snapshot")
    actual = {}
    for path in snapshot.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected worker link")
        if path.is_dir():
            continue
        name = f"{ROOT}/worker/{path.relative_to(snapshot).as_posix()}"
        if name not in expected or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Unexpected worker file")
        actual[name] = _hash(path.read_bytes())
    if actual != expected:
        raise ValueError("Installed worker differs from frozen layer")


class RankObservation(StrictRecord):
    rank: int = Field(ge=0)
    manifest_sha256: Digest
    observed_worker_sha256: Digest
    observed_wheel_sha256: Digest
    observed_config_sha256: Digest
    observed_layer_sha256: Digest
    worker_origin: Literal["/opt/evolith/worker/xengine_worker/__init__.py"]
    kernels_origin: Literal["/opt/evolith/worker/evokernels/__init__.py"]
    executed_paths: tuple[str, ...]


def require_rank_coverage(
    manifest: LayerManifest,
    observations: tuple[RankObservation, ...],
    *,
    layer: Path,
    world_size: int,
    required_paths: frozenset[str],
) -> None:
    """Only a prerequisite. Independent serving audit and admission gates still apply."""
    if (
        type(world_size) is not int
        or world_size < 1
        or sorted(o.rank for o in observations) != list(range(world_size))
    ):
        raise ValueError("Missing or duplicate rank")
    if not required_paths:
        raise ValueError("No target paths")
    inventory = _layer_inventory(manifest, layer)
    for path in required_paths:
        _safe(path)
        if f"{ROOT}/worker/{path}" not in inventory or not path.startswith(
            ("xengine_worker/", "evokernels/")
        ):
            raise ValueError("Unknown runtime path")
    for o in observations:
        if (
            o.observed_worker_sha256,
            o.observed_wheel_sha256,
            o.observed_config_sha256,
            o.observed_layer_sha256,
        ) != (
            manifest.worker_sha256,
            manifest.wheel_sha256,
            manifest.config_sha256,
            manifest.layer_sha256,
        ):
            raise ValueError("Runtime does not match layer")
        if o.manifest_sha256 != manifest.fingerprint() or not required_paths.issubset(
            o.executed_paths
        ):
            raise ValueError("Rank mismatch or target not executed")

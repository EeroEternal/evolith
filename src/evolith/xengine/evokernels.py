"""Reversible SM120 source projection for the isolated xengine candidate workspace."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from base64 import urlsafe_b64encode
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from evolith.xengine.wheel_pin import PIN, checked_wheel

LIB = "src/evokernels/sm120/"
ENGINE = "worker/xengine_worker/kernels_sm120/"
_FILE = re.compile(r"(?:primitives/\w+\.py|csrc/\w+\.(?:cpp|cu)|\w+\.py)", re.ASCII)


def library_source(text: str) -> str:
    return (
        text.replace("xengine_worker.kernels_sm120", "evokernels.sm120")
        .replace("xengine_worker", "evokernels")
        .replace("XENGINE", "EVOKERNELS")
        .replace("xengine", "evokernels")
        .replace("2026 evokernels Contributors", "2026 xengine Contributors")
    )


def engine_source(text: str) -> str:
    return (
        text.replace("evokernels.sm120", "xengine_worker.kernels_sm120")
        .replace("from evokernels.", "from xengine_worker.")
        .replace("EVOKERNELS", "XENGINE")
        .replace("evokernels", "xengine")
    )


def _files(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise ValueError(f"Missing SM120 tree: {root}")
    files = {}
    for path in root.rglob("*"):
        if path.suffix in {".py", ".cpp", ".cu", ".cuh"}:
            rel = path.relative_to(root).as_posix()
            if not _FILE.fullmatch(rel) or path.resolve() != root.resolve() / rel:
                raise ValueError(f"Unsupported SM120 path: {rel}")
            files[rel] = path
    if not files:
        raise ValueError("Empty SM120 tree")
    return files


def check_sources(repo: Path, engine: Path) -> dict[str, str]:
    library = _files(repo / LIB)
    other = _files(engine / ENGINE)
    if library.keys() != other.keys():
        raise ValueError(f"SM120 inventory drift: {sorted(library.keys() ^ other.keys())}")
    hashes = {}
    for rel, path in sorted(library.items()):
        raw = other[rel].read_bytes().decode()
        data = path.read_bytes()
        if library_source(raw).encode() != data or engine_source(data.decode()) != raw:
            raise ValueError(f"SM120 source drift: {rel}")
        hashes[rel] = hashlib.sha256(data).hexdigest()
    return hashes


def translate_patch(patch: bytes, *, candidate_dir: Path | None = None) -> bytes:
    """Translate regular tracked source edits only. Never extract a partial candidate."""
    incoming = candidate_dir is not None
    src, dst = (LIB, ENGINE) if incoming else (ENGINE, LIB)
    rewrite, inverse = (
        (engine_source, library_source) if incoming else (library_source, engine_source)
    )
    blocks = re.split(r"(?m)^diff --git ", patch.decode())
    if blocks[0] or len(blocks) < 2:
        raise ValueError("Expected a git diff")
    result = []
    seen = set()
    for block in blocks[1:]:
        lines = block.splitlines(keepends=True)
        header = re.fullmatch(r"([a-z]/|)(\S+) ([a-z]/|)\2\n", lines[0]) if lines else None
        if not header or not header[2].startswith(src):
            raise ValueError("Mixed or unsupported source paths")
        path = header[2]
        rel = path[len(src) :]
        if not _FILE.fullmatch(rel) or rel in seen:
            raise ValueError(f"Unsupported or repeated SM120 path: {rel}")
        seen.add(rel)
        if len(lines) < 5 or lines[2:4] != [f"--- {header[1]}{path}\n", f"+++ {header[3]}{path}\n"]:
            raise ValueError("Expected ordinary edits to tracked SM120 files")
        index = re.fullmatch(r"index ([a-f0-9]+)\.\.([a-f0-9]+) 100644\n", lines[1])
        if not index or not lines[4].startswith("@@ "):
            raise ValueError("Unsupported mode, binary or missing hunk")
        target = dst + rel
        if candidate_dir is not None:
            file = candidate_dir / target
            if file.resolve() != candidate_dir.resolve() / target:
                raise ValueError(f"Unexpected symlink: {target}")
            base = library_source(file.read_bytes().decode())
            digest = (
                subprocess.check_output(
                    ["git", "hash-object", "--stdin"], input=base.encode(), cwd=candidate_dir
                )
                .decode()
                .strip()
            )
            if digest != index[1]:
                raise ValueError(
                    f"EvoKernels base mismatch for {rel}. Use git diff --full-index against the incumbent."
                )
        result.append(f"diff --git a/{target} b/{target}\n--- a/{target}\n+++ b/{target}\n")
        for line in lines[4:]:
            if not line.startswith((" ", "+", "-", "@@ ", "\\ No newline")):
                raise ValueError("Unsupported diff metadata")
            mapped = rewrite(line)
            if inverse(mapped) != line:
                raise ValueError("Ambiguous engine identifier mapping")
            result.append(mapped)
    return "".join(result).encode()


def export_kernel_patch(patch: bytes, evidence: Path, candidate_id: str) -> None:
    if ENGINE.encode() not in patch:
        return
    receipt = {"candidate_id": candidate_id, "xengine_sha256": hashlib.sha256(patch).hexdigest()}
    try:
        translated = translate_patch(patch)
    except ValueError as exc:
        receipt.update(status="unsupported", reason=str(exc))
    else:
        (evidence / "candidate.evokernels.patch").write_bytes(translated)
        receipt.update(status="review_required", sha256=hashlib.sha256(translated).hexdigest())
    (evidence / "evokernels.json").write_text(json.dumps(receipt, indent=2) + "\n")


def frozen_wheel(root: Path) -> dict[str, bytes]:
    """Produce a deterministic offline wheel for this exact candidate or replayed parent."""
    checked = checked_wheel(root)
    project = root / "worker/pyproject.toml"
    dependencies = []
    if project.exists() or project.is_symlink():
        if not project.is_file() or project.resolve() != root.resolve() / "worker/pyproject.toml":
            raise ValueError("Unsafe worker dependency manifest")
        with project.open("rb") as stream:
            extras = tomllib.load(stream).get("project", {}).get("optional-dependencies", {})
        dependencies = [
            dep.strip()
            for dep in extras.get("gpu", [])
            if re.match(r"(?i)^evokernels(?![a-z0-9_.-])", dep.strip())
        ]
    if not checked and not dependencies:
        return {}
    if not checked or dependencies != [f"evokernels=={checked.version}"]:
        raise ValueError("EvoKernels wheel version must match the exact worker GPU dependency")
    wheel_path, raw, manifest, version = checked
    wheel = wheel_path.relative_to(root).as_posix()
    sources = _files(root / ENGINE)
    with ZipFile(BytesIO(raw)) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    prefix = "evokernels/sm120/"
    if {name[len(prefix) :] for name in files if name.startswith(prefix)} != sources.keys():
        raise ValueError("EvoKernels template and candidate file inventories differ")
    changed = False
    for rel, path in sources.items():
        text = path.read_bytes().decode()
        normalized = library_source(text)
        if engine_source(normalized) != text:
            raise ValueError(f"Non-reversible EvoKernels source mapping: {rel}")
        data = normalized.encode()
        changed |= files[prefix + rel] != data
        files[prefix + rel] = data
    if not changed:
        return {wheel: raw, PIN: manifest}

    record = f"evokernels-{version}.dist-info/RECORD"
    del files[record]
    rows = []
    for name, data in sorted(files.items()):
        digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append((name, "sha256=" + digest, len(data)))
    table = StringIO()
    csv.writer(table).writerows([*rows, (record, "", "")])
    files[record] = table.getvalue().encode()
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    candidate = output.getvalue()
    checksum = f"{hashlib.sha256(candidate).hexdigest()}  {wheel_path.name}\n"
    return {wheel: candidate, PIN: checksum.encode()}

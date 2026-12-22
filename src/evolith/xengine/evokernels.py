"""Reversible multi-backend EvoKernels source projection for isolated XEngine candidates."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from base64 import urlsafe_b64encode
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from evolith.xengine.wheel_pin import PIN, checked_wheel


@dataclass(frozen=True)
class EvoKernelsBackendSpec:
    """Canonical projection mapping between EvoKernels and XEngine for one hardware backend."""

    backend: str
    csrc_extensions: frozenset[str]
    source_path_patterns: tuple[re.Pattern[str], ...]
    new_file_path_patterns: tuple[re.Pattern[str], ...]

    @property
    def lib_prefix(self) -> str:
        return f"src/evokernels/{self.backend}/"

    @property
    def engine_prefix(self) -> str:
        return f"worker/xengine_worker/kernels_{self.backend}/"

    @property
    def wheel_prefix(self) -> str:
        return f"evokernels/{self.backend}/"

    @property
    def lib_module(self) -> str:
        return f"evokernels.{self.backend}"

    @property
    def engine_module(self) -> str:
        return f"xengine_worker.kernels_{self.backend}"

    @property
    def allowed_suffixes(self) -> frozenset[str]:
        return frozenset({".py"}) | self.csrc_extensions


def _ext_pattern(exts: frozenset[str]) -> str:
    return "|".join(re.escape(e.lstrip(".")) for e in sorted(exts))


def _standard_patterns(
    csrc_exts: frozenset[str], *, extra_csrc_subdirs: tuple[str, ...] = ()
) -> tuple[re.Pattern[str], ...]:
    ext_alt = _ext_pattern(csrc_exts)
    patterns: list[re.Pattern[str]] = [
        re.compile(r"\w+\.py", re.ASCII),
        re.compile(r"primitives/\w+\.py", re.ASCII),
        re.compile(rf"csrc/\w+\.(?:{ext_alt})", re.ASCII),
    ]
    for sub in extra_csrc_subdirs:
        patterns.append(re.compile(rf"csrc/{re.escape(sub)}/\w+\.(?:{ext_alt})", re.ASCII))
    return tuple(patterns)


_CUDA_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".cu", ".cuh"})
_DCU_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".hip", ".cu", ".cuh", ".h", ".hpp"})
_ASCEND_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".h", ".hpp"})
_SAIL_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".cu", ".cuh", ".h", ".hpp"})

_CUDA_PATTERNS = _standard_patterns(_CUDA_CSRC_EXTS)
_DCU_PATTERNS = _standard_patterns(_DCU_CSRC_EXTS)
_ASCEND_PATTERNS = _standard_patterns(_ASCEND_CSRC_EXTS)
_SAIL_SOURCE_PATTERNS = _standard_patterns(_SAIL_CSRC_EXTS, extra_csrc_subdirs=("kernels",))
_SAIL_NEW_FILE_PATTERNS = _standard_patterns(_SAIL_CSRC_EXTS, extra_csrc_subdirs=("kernels",))

BACKEND_SPECS: dict[str, EvoKernelsBackendSpec] = {
    "sm120": EvoKernelsBackendSpec("sm120", _CUDA_CSRC_EXTS, _CUDA_PATTERNS, _CUDA_PATTERNS),
    "sm90": EvoKernelsBackendSpec("sm90", _CUDA_CSRC_EXTS, _CUDA_PATTERNS, _CUDA_PATTERNS),
    "sm100": EvoKernelsBackendSpec("sm100", _CUDA_CSRC_EXTS, _CUDA_PATTERNS, _CUDA_PATTERNS),
    "dcu": EvoKernelsBackendSpec("dcu", _DCU_CSRC_EXTS, _DCU_PATTERNS, _DCU_PATTERNS),
    "ascend": EvoKernelsBackendSpec("ascend", _ASCEND_CSRC_EXTS, _ASCEND_PATTERNS, _ASCEND_PATTERNS),
    "sail": EvoKernelsBackendSpec(
        "sail", _SAIL_CSRC_EXTS, _SAIL_SOURCE_PATTERNS, _SAIL_NEW_FILE_PATTERNS
    ),
}
SUPPORTED_BACKENDS: tuple[str, ...] = tuple(BACKEND_SPECS.keys())
DEFAULT_BACKEND = "sm120"

# Portable shared modules provided at top level by EvoKernels (`src/evokernels/<mod>.py`).
# Imports of any other `xengine_worker.<mod>` indicate engine-coupled L2 dependencies.
PORTABLE_SHARED_MODULES: frozenset[str] = frozenset(
    {"env_config", "kv_lossless_codec", "mxfp8", "numa_pin"}
)

LIB = BACKEND_SPECS[DEFAULT_BACKEND].lib_prefix
ENGINE = BACKEND_SPECS[DEFAULT_BACKEND].engine_prefix

_ENGINE_DIR_RE = re.compile(r"^worker/xengine_worker/kernels_([a-z0-9_]+)/?$")
_DIFF_HEADER_RE = re.compile(r"([a-z]/|)(\S+) ([a-z]/|)\2\n")
_ZERO_OID_RE = re.compile(r"^0+$")
_ENGINE_IMPORT_RE = re.compile(
    r"\b(?:from|import)\s+xengine_worker\.([A-Za-z_][A-Za-z0-9_]*)",
    re.ASCII,
)


def backend_spec(backend: str = DEFAULT_BACKEND) -> EvoKernelsBackendSpec:
    clean = backend.strip().lower()
    spec = BACKEND_SPECS.get(clean)
    if spec is None:
        raise ValueError(
            f"Unsupported EvoKernels backend `{backend}`; expected one of {list(SUPPORTED_BACKENDS)}"
        )
    return spec


def backend_from_engine_dir(kernel_backend_dir: str) -> EvoKernelsBackendSpec:
    clean = kernel_backend_dir.strip().replace("\\", "/")
    match = _ENGINE_DIR_RE.fullmatch(clean)
    if not match:
        raise ValueError(
            f"Unsupported XEngine kernel backend directory `{kernel_backend_dir}` for EvoKernels projection"
        )
    return backend_spec(match.group(1))


def _is_valid_source_relpath(rel: str, spec: EvoKernelsBackendSpec) -> bool:
    return any(pattern.fullmatch(rel) for pattern in spec.source_path_patterns)


def _is_valid_new_relpath(rel: str, spec: EvoKernelsBackendSpec) -> bool:
    return any(pattern.fullmatch(rel) for pattern in spec.new_file_path_patterns)


def find_non_portable_engine_imports(
    text: str, *, backend: str = DEFAULT_BACKEND
) -> tuple[str, ...]:
    """Return engine-coupled `xengine_worker.<mod>` imports that are not portable to EvoKernels."""
    spec = backend_spec(backend)
    allowed_top = PORTABLE_SHARED_MODULES | {f"kernels_{spec.backend}"}
    found: list[str] = []
    seen: set[str] = set()
    for match in _ENGINE_IMPORT_RE.finditer(text):
        mod = match.group(1)
        if mod not in allowed_top:
            full = f"xengine_worker.{mod}"
            if full not in seen:
                seen.add(full)
                found.append(full)
    return tuple(found)


def library_source(text: str, *, backend: str = DEFAULT_BACKEND) -> str:
    spec = backend_spec(backend)
    text = re.sub(
        rf"(?<![A-Za-z0-9_]){re.escape(spec.engine_module)}(?![A-Za-z0-9_])",
        spec.lib_module,
        text,
    )
    return (
        text.replace("xengine_worker", "evokernels")
        .replace("XENGINE", "EVOKERNELS")
        .replace("xengine", "evokernels")
        .replace("2026 evokernels Contributors", "2026 xengine Contributors")
    )


def engine_source(text: str, *, backend: str = DEFAULT_BACKEND) -> str:
    spec = backend_spec(backend)
    text = re.sub(
        rf"(?<![A-Za-z0-9_]){re.escape(spec.lib_module)}(?![A-Za-z0-9_])",
        spec.engine_module,
        text,
    )
    text = re.sub(r"\b(from|import)(\s+)evokernels\.", r"\1\2xengine_worker.", text)
    return text.replace("EVOKERNELS", "XENGINE").replace("evokernels", "xengine")


def _files(root: Path, *, backend: str = DEFAULT_BACKEND) -> dict[str, Path]:
    spec = backend_spec(backend)
    if not root.is_dir():
        raise ValueError(f"Missing {spec.backend.upper()} tree: {root}")
    files: dict[str, Path] = {}
    resolved_root = root.resolve()
    for path in root.rglob("*"):
        if path.suffix in spec.allowed_suffixes:
            rel = path.relative_to(root).as_posix()
            if not _is_valid_source_relpath(rel, spec) or path.resolve() != resolved_root / rel:
                raise ValueError(f"Unsupported {spec.backend.upper()} path: {rel}")
            files[rel] = path
    if not files:
        raise ValueError(f"Empty {spec.backend.upper()} tree")
    return files


def check_sources(
    repo: Path, engine: Path, *, backend: str = DEFAULT_BACKEND
) -> dict[str, str]:
    if backend.strip().lower() == "auto":
        discovered = [
            name
            for name in SUPPORTED_BACKENDS
            if (repo / BACKEND_SPECS[name].lib_prefix).is_dir()
        ]
        if not discovered:
            raise ValueError(f"No supported EvoKernels backend directories found under {repo}")
        combined: dict[str, str] = {}
        for name in discovered:
            for rel, digest in check_sources(repo, engine, backend=name).items():
                combined[f"{name}/{rel}"] = digest
        return combined

    spec = backend_spec(backend)
    library = _files(repo / spec.lib_prefix, backend=spec.backend)
    other = _files(engine / spec.engine_prefix, backend=spec.backend)
    if library.keys() != other.keys():
        raise ValueError(
            f"{spec.backend.upper()} inventory drift: {sorted(library.keys() ^ other.keys())}"
        )
    hashes: dict[str, str] = {}
    for rel, path in sorted(library.items()):
        raw = other[rel].read_bytes().decode()
        data = path.read_bytes()
        if (
            library_source(raw, backend=spec.backend).encode() != data
            or engine_source(data.decode(), backend=spec.backend) != raw
        ):
            raise ValueError(f"{spec.backend.upper()} source drift: {rel}")
        hashes[rel] = hashlib.sha256(data).hexdigest()
    return hashes


def detect_patch_backends(
    patch: bytes, *, incoming: bool = False
) -> tuple[EvoKernelsBackendSpec, ...]:
    """Return all supported EvoKernels backends referenced in `diff --git` headers of `patch`."""
    try:
        text = patch.decode()
    except UnicodeDecodeError:
        return ()
    found: list[EvoKernelsBackendSpec] = []
    seen: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line[len("diff --git ") :].split(" ", 1)
        if len(parts) != 2:
            continue
        for raw_side in parts:
            side = re.sub(r"^[a-z]/", "", raw_side.strip())
            for spec in BACKEND_SPECS.values():
                prefix = spec.lib_prefix if incoming else spec.engine_prefix
                if side.startswith(prefix) and spec.backend not in seen:
                    seen.add(spec.backend)
                    found.append(spec)
    return tuple(found)


def patch_touches_evokernels(patch: bytes, *, incoming: bool = False) -> bool:
    return bool(detect_patch_backends(patch, incoming=incoming))


def _assert_safe_new_target(
    candidate_dir: Path, spec: EvoKernelsBackendSpec, target: str
) -> None:
    target_path = candidate_dir / target
    if target_path.exists() or target_path.is_symlink():
        raise ValueError(f"New EvoKernels target already exists: {target}")
    resolved_candidate = candidate_dir.resolve()
    expected_root = (resolved_candidate / spec.engine_prefix).resolve()
    if not expected_root.is_relative_to(resolved_candidate):
        raise ValueError(f"Unexpected symlink in backend root: {spec.engine_prefix}")
    cur = target_path.parent
    while cur != candidate_dir and cur != cur.parent:
        if cur.is_symlink():
            raise ValueError(f"Unexpected symlink parent: {cur}")
        cur = cur.parent
    if target_path.resolve() != resolved_candidate / target:
        raise ValueError(f"Unexpected symlink: {target}")


def _translate_patch_with_meta(
    patch: bytes,
    *,
    candidate_dir: Path | None = None,
    backend: str | None = None,
) -> tuple[bytes, EvoKernelsBackendSpec, tuple[str, ...]]:
    incoming = candidate_dir is not None
    if backend is not None:
        spec = backend_spec(backend)
    else:
        detected = detect_patch_backends(patch, incoming=incoming)
        if len(detected) != 1:
            raise ValueError("Mixed or unsupported source paths")
        spec = detected[0]

    src, dst = (spec.lib_prefix, spec.engine_prefix) if incoming else (spec.engine_prefix, spec.lib_prefix)
    rewrite = (
        (lambda line: engine_source(line, backend=spec.backend))
        if incoming
        else (lambda line: library_source(line, backend=spec.backend))
    )
    inverse = (
        (lambda line: library_source(line, backend=spec.backend))
        if incoming
        else (lambda line: engine_source(line, backend=spec.backend))
    )
    blocks = re.split(r"(?m)^diff --git ", patch.decode())
    if blocks[0] or len(blocks) < 2:
        raise ValueError("Expected a git diff")
    result: list[str] = []
    seen: set[str] = set()
    added_files: list[str] = []
    for block in blocks[1:]:
        lines = block.splitlines(keepends=True)
        header = _DIFF_HEADER_RE.fullmatch(lines[0]) if lines else None
        if not header or not header[2].startswith(src):
            raise ValueError("Mixed or unsupported source paths")
        path = header[2]
        rel = path[len(src) :]
        is_new_file = len(lines) >= 2 and lines[1] == "new file mode 100644\n"
        path_valid = (
            _is_valid_new_relpath(rel, spec)
            if is_new_file
            else _is_valid_source_relpath(rel, spec)
        )
        if not path_valid or rel in seen:
            raise ValueError(f"Unsupported or repeated {spec.backend.upper()} path: {rel}")
        seen.add(rel)
        target = dst + rel

        if is_new_file:
            if (
                len(lines) < 7
                or lines[3:5] != ["--- /dev/null\n", f"+++ {header[3]}{path}\n"]
            ):
                raise ValueError(
                    f"Expected non-empty regular new {spec.backend.upper()} file diff"
                )
            new_index = re.fullmatch(r"index ([a-f0-9]+)\.\.([a-f0-9]+)\n", lines[2])
            if (
                not new_index
                or not _ZERO_OID_RE.fullmatch(new_index[1])
                or not lines[5].startswith("@@ -0,0 +1")
            ):
                raise ValueError("Unsupported mode, binary or missing hunk for new file")
            if candidate_dir is not None:
                _assert_safe_new_target(candidate_dir, spec, target)
            added_files.append(rel)
            result.append(
                f"diff --git a/{target} b/{target}\n"
                f"new file mode 100644\n"
                f"--- /dev/null\n"
                f"+++ b/{target}\n"
                f"{lines[5]}"
            )
            has_added_line = False
            for line in lines[6:]:
                if not line.startswith(("+", "\\ No newline")):
                    raise ValueError("Unsupported diff metadata in new file")
                if line.startswith("+"):
                    has_added_line = True
                    if not incoming:
                        non_portable = find_non_portable_engine_imports(
                            line[1:], backend=spec.backend
                        )
                        if non_portable:
                            raise ValueError(
                                f"Engine-coupled import(s) {list(non_portable)} are not portable to EvoKernels"
                            )
                mapped = rewrite(line)
                if inverse(mapped) != line:
                    raise ValueError("Ambiguous engine identifier mapping")
                result.append(mapped)
            if not has_added_line:
                raise ValueError("Empty new operator file is unsupported")
            continue

        if len(lines) < 5 or lines[2:4] != [f"--- {header[1]}{path}\n", f"+++ {header[3]}{path}\n"]:
            raise ValueError(
                f"Expected ordinary edits or controlled new files under {spec.backend.upper()}"
            )
        index = re.fullmatch(r"index ([a-f0-9]+)\.\.([a-f0-9]+) 100644\n", lines[1])
        if not index or not lines[4].startswith("@@ "):
            raise ValueError("Unsupported mode, binary or missing hunk")
        if candidate_dir is not None:
            file = candidate_dir / target
            if not file.is_file() or file.resolve() != candidate_dir.resolve() / target:
                raise ValueError(f"Unexpected symlink or missing target: {target}")
            base = library_source(file.read_bytes().decode(), backend=spec.backend)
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
            if not incoming and line.startswith("+"):
                non_portable = find_non_portable_engine_imports(line[1:], backend=spec.backend)
                if non_portable:
                    raise ValueError(
                        f"Engine-coupled import(s) {list(non_portable)} are not portable to EvoKernels"
                    )
            mapped = rewrite(line)
            if inverse(mapped) != line:
                raise ValueError("Ambiguous engine identifier mapping")
            result.append(mapped)
    return "".join(result).encode(), spec, tuple(added_files)


def translate_patch(
    patch: bytes,
    *,
    candidate_dir: Path | None = None,
    backend: str | None = None,
) -> bytes:
    """Translate tracked source edits and controlled new operator files. Never extract a partial candidate."""
    translated, _, _ = _translate_patch_with_meta(
        patch, candidate_dir=candidate_dir, backend=backend
    )
    return translated


def export_kernel_patch(patch: bytes, evidence: Path, candidate_id: str) -> None:
    touched = detect_patch_backends(patch, incoming=False)
    if not touched:
        return
    receipt: dict[str, object] = {
        "candidate_id": candidate_id,
        "xengine_sha256": hashlib.sha256(patch).hexdigest(),
    }
    try:
        translated, spec, added_files = _translate_patch_with_meta(patch)
    except ValueError as exc:
        receipt.update(
            status="unsupported",
            reason=str(exc),
            backends=[s.backend for s in touched],
        )
    else:
        (evidence / "candidate.evokernels.patch").write_bytes(translated)
        receipt.update(
            backend=spec.backend,
            status="review_required",
            sha256=hashlib.sha256(translated).hexdigest(),
            added_files=list(added_files),
        )
    (evidence / "evokernels.json").write_text(json.dumps(receipt, indent=2) + "\n")


def _extract_evokernels_deps(project_toml: Path, root: Path) -> list[str]:
    if not (project_toml.exists() or project_toml.is_symlink()):
        return []
    if not project_toml.is_file() or project_toml.resolve() != root.resolve() / "worker/pyproject.toml":
        raise ValueError("Unsafe worker dependency manifest")
    with project_toml.open("rb") as stream:
        project_cfg = tomllib.load(stream).get("project", {})
    raw_deps: list[str] = list(project_cfg.get("dependencies", []))
    extras = project_cfg.get("optional-dependencies", {})
    if isinstance(extras, dict):
        for group_deps in extras.values():
            if isinstance(group_deps, list):
                raw_deps.extend(str(d) for d in group_deps)
    matched = sorted(
        {
            dep.strip()
            for dep in raw_deps
            if re.match(r"(?i)^evokernels(?![a-z0-9_.-])", dep.strip())
        }
    )
    return matched


def frozen_wheel(root: Path) -> dict[str, bytes]:
    """Produce a deterministic offline wheel for this exact candidate or replayed parent."""
    checked = checked_wheel(root)
    dependencies = _extract_evokernels_deps(root / "worker/pyproject.toml", root)
    if not checked and not dependencies:
        return {}
    if not checked or dependencies != [f"evokernels=={checked.version}"]:
        raise ValueError("EvoKernels wheel version must match the exact worker GPU dependency")
    wheel_path, raw, manifest, version = checked
    wheel = wheel_path.relative_to(root).as_posix()
    with ZipFile(BytesIO(raw)) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}

    wheel_backends = sorted(
        {
            parts[1]
            for name in files
            if (parts := name.split("/"))
            and len(parts) >= 3
            and parts[0] == "evokernels"
            and parts[1] in BACKEND_SPECS
        }
    )
    if not wheel_backends:
        raise ValueError("EvoKernels template wheel contains no supported backend packages")

    changed = False
    for backend_name in wheel_backends:
        spec = BACKEND_SPECS[backend_name]
        prefix = spec.wheel_prefix
        sources = _files(root / spec.engine_prefix, backend=spec.backend)
        wheel_rels = {name[len(prefix) :] for name in files if name.startswith(prefix)}
        deleted = wheel_rels - sources.keys()
        if deleted:
            raise ValueError(
                f"EvoKernels template and candidate file inventories differ: deleted {sorted(deleted)}"
            )
        for rel, path in sorted(sources.items()):
            if rel not in wheel_rels and not _is_valid_new_relpath(rel, spec):
                raise ValueError(
                    f"Unsupported new {spec.backend.upper()} operator path for wheel: {rel}"
                )
            text = path.read_bytes().decode()
            non_portable = find_non_portable_engine_imports(text, backend=spec.backend)
            if non_portable:
                raise ValueError(
                    f"Non-portable engine import(s) {list(non_portable)} in {rel}"
                )
            normalized = library_source(text, backend=spec.backend)
            if engine_source(normalized, backend=spec.backend) != text:
                raise ValueError(f"Non-reversible EvoKernels source mapping: {rel}")
            data = normalized.encode()
            target_entry = prefix + rel
            if target_entry not in files or files[target_entry] != data:
                changed = True
                files[target_entry] = data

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

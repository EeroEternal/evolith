"""Static Python import edges from immutable source archives or checkout trees."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from hashlib import sha256
import tarfile


def _sources(root: Path, package: str) -> Iterator[tuple[str, bytes]]:
    if root.is_dir():
        directory = root / package
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError("missing or linked worker package")

        def fail(error: OSError) -> None:
            raise error

        for parent, dirs, files in os.walk(directory, onerror=fail):
            dirs[:] = sorted(set(dirs) - {".venv", "__pycache__"})
            for filename in dirs + sorted(files):
                path = Path(parent) / filename
                if path.is_symlink():
                    raise ValueError("linked worker source")
                if filename in files and path.suffix == ".py":
                    yield path.relative_to(root).as_posix(), path.read_bytes()
    else:
        with tarfile.open(root, "r|*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not name.is_relative_to(package) or ".venv" in name.parts:
                    continue
                if member.issym() or member.islnk():
                    raise ValueError("linked worker source")
                if member.isfile() and name.suffix == ".py":
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError("missing source bytes")
                    yield name.as_posix(), stream.read()


def build_python_import_reverse_graph(
    source_root: Path,
    python_pkg_root: str = "worker",
    *,
    changed: tuple[str, ...] = (),
    parsed: dict[tuple[str, bytes], set[str]] | None = None,
) -> dict[str, set[str]]:
    modules: dict[str, str] = {}
    imports: dict[str, set[str]] = {}
    for path, data in _sources(source_root, python_pkg_root):
        name = PurePosixPath(path).relative_to(python_pkg_root).with_suffix("")
        package = name.parent.parts
        module = ".".join(package if name.name == "__init__" else name.parts)
        if module in modules:
            raise ValueError(f"ambiguous worker module {module}")
        modules[module] = path
        key = (path, sha256(data).digest())
        if parsed is not None and key in parsed:
            imports[path] = parsed[key]
            continue
        targets = imports[path] = set()
        for node in ast.walk(ast.parse(data)):
            if isinstance(node, ast.Import):
                targets.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                if node.level:
                    if node.level > len(package) + 1:
                        raise ValueError(f"invalid relative import in {path}")
                    anchor = package[: len(package) + 1 - node.level]
                    prefix = ".".join(filter(None, (*anchor, prefix)))
                targets.add(prefix)
                targets.update(f"{prefix}.{alias.name}".strip(".") for alias in node.names)
            elif isinstance(node, ast.Call) and (
                getattr(node.func, "attr", "") == "import_module"
                or getattr(node.func, "id", "") in {"__import__", "import_module"}
            ):
                arg = node.args[0] if node.args else None
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and not arg.value.startswith(".")
                ):
                    targets.add(arg.value)
                elif path in changed:
                    raise ValueError(f"unresolved dynamic import in {path}")
        if parsed is not None:
            parsed[key] = targets
    if not modules:
        raise ValueError("empty worker source inventory")
    graph: dict[str, set[str]] = {path: set() for path in imports}
    for importer, targets in imports.items():
        for target in targets:
            parts = target.removeprefix(python_pkg_root + ".").split(".")
            for size in range(1, len(parts) + 1):
                dependency = modules.get(".".join(parts[:size]))
                if dependency and dependency != importer:
                    graph[dependency].add(importer)
    return graph


def revision_graph(base: Path, candidate: Path, changed: tuple[str, ...]) -> dict[str, set[str]]:
    parsed: dict[tuple[str, bytes], set[str]] = {}
    graph = build_python_import_reverse_graph(base, changed=changed, parsed=parsed)
    updated = build_python_import_reverse_graph(candidate, changed=changed, parsed=parsed)
    for path, consumers in updated.items():
        graph.setdefault(path, set()).update(consumers)
    for path in changed:
        if path.startswith("worker/") and path.endswith(".py") and path not in graph:
            raise ValueError(f"missing changed module {path}")
    return graph


def reachable(graph: dict[str, set[str]], files: tuple[str, ...]) -> set[str]:
    visited = set(files)
    pending = list(files)
    while pending:
        for neighbor in graph.get(pending.pop(), ()):
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


def check_composition(base: Path, candidate: Path, groups: list[tuple[str, ...]]) -> None:
    changed = tuple(path for group in groups for path in group)
    if not any(path.startswith("worker/") and path.endswith(".py") for path in changed):
        return
    try:
        graph = revision_graph(base, candidate, changed)
    except (OSError, SyntaxError, EOFError, tarfile.TarError) as exc:
        raise ValueError("Cannot establish patch dependency closure") from exc
    forward: dict[str, set[str]] = {}
    for path, consumers in graph.items():
        for consumer in consumers:
            forward.setdefault(consumer, set()).add(path)
    previous: set[str] = set()
    for group in groups:
        closure = reachable(graph, group) | reachable(forward, group)
        overlap = previous & closure
        if overlap:
            raise ValueError(f"Shared Python dependency closure: {sorted(overlap)}")
        previous.update(closure)

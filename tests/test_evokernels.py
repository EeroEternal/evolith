from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from evolith.xengine.promotion import export_patch
from evolith.xengine.evokernels import ENGINE, LIB, check_sources, engine_source
from evolith.xengine.proposer import PatchProposer


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def checkout(root: Path, path: str, source: str) -> Path:
    file = root / path
    file.parent.mkdir(parents=True)
    file.write_text(source)
    git(root, "init", "-q")
    git(root, "add", ".")
    return file


@pytest.mark.parametrize("rel", ["norm_quant.py", "csrc/ops.cu", "primitives/example.py"])
def test_library_to_sandbox_and_back(tmp_path: Path, rel: str) -> None:
    lib, engine, evidence = (tmp_path / k for k in ("lib", "engine", "evidence"))
    base = "from evokernels.sm120 import norm_quant\nSTAGES = 2\n"
    src = checkout(lib, LIB + rel, base)
    target = checkout(engine, ENGINE + rel, engine_source(base))
    assert list(check_sources(lib, engine)) == [rel]
    src.write_text(base.replace("2\n", "4\n"))
    patch = tmp_path / "source.diff"
    prefixes = {
        "norm_quant.py": ["--src-prefix=a/", "--dst-prefix=b/"],
        "csrc/ops.cu": ["--src-prefix=i/", "--dst-prefix=w/"],
        "primitives/example.py": ["--no-prefix"],
    }
    patch.write_bytes(git(lib, "diff", "--full-index", *prefixes[rel]))
    proposer = PatchProposer(patch, hypothesis="test projection")
    proposer.propose(engine, "", evidence)
    assert (evidence / "submitted.evokernels.patch").read_bytes() == patch.read_bytes()
    assert target.read_text() == engine_source(src.read_text())
    zpatch = git(engine, "diff", "--full-index")
    export_patch("example", zpatch, evidence)
    assert json.loads((evidence / "evokernels.json").read_text())["status"] == "review_required"
    expected = src.read_bytes()
    git(lib, "restore", ".")
    git(lib, "apply", str(evidence / "candidate.evokernels.patch"))
    assert src.read_bytes() == expected
    with pytest.raises(ValueError, match="base mismatch"):
        proposer.propose(engine, "", evidence)
    target.write_text("drift")
    with pytest.raises(ValueError, match="source drift"):
        check_sources(lib, engine)


def test_mixed_changes_do_not_emit_partial_library_candidate(tmp_path: Path) -> None:
    engine = tmp_path / "engine"
    first = checkout(engine, ENGINE + "router.py", "a = 2\n")
    second = engine / "worker/xengine_worker/runtime_loop.py"
    second.write_text("b = 2\n")
    git(engine, "add", ".")
    first.write_text("a = 1\n")
    second.write_text("b = 1\n")
    export_patch("mixed", git(engine, "diff"), tmp_path)
    assert not (tmp_path / "candidate.evokernels.patch").exists()
    assert (tmp_path / "candidate.xengine.patch").exists()
    assert json.loads((tmp_path / "evokernels.json").read_text())["status"] == "unsupported"


@pytest.mark.parametrize("version", ["0.2.0", "0.2.1", "1.12.3"])
def test_candidate_wheel_is_rebuilt_in_frozen_archive(tmp_path: Path, version: str) -> None:
    import hashlib
    from io import BytesIO
    import tarfile
    from zipfile import ZipFile

    from evolith.core.xengine_hot_reload import classify_xengine_patch_from_archive
    from evolith.xengine.evokernels import PIN, frozen_wheel
    from evolith.xengine.remote import _install_evokernels
    from evolith.xengine.task import XEngineRSITask
    from evolith.xengine.workspace import XEngineWorkspace

    root = tmp_path / "candidate"
    path = f"worker/third_party/evokernels-{version}-py3-none-any.whl"
    wheel = root / path
    wheel.parent.mkdir(parents=True)
    project = root / "worker/pyproject.toml"
    project.write_text(f'[project.optional-dependencies]\ngpu = ["evokernels=={version}"]\n')
    info = f"evokernels-{version}.dist-info"
    with ZipFile(wheel, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", f"Name: evokernels\nVersion: {version}\n")
        bundle.writestr("evokernels/__init__.py", "")
        bundle.writestr("evokernels/sm120/op.py", "STAGES = 2\n")
        bundle.writestr(f"{info}/RECORD", "")
    raw = wheel.read_bytes()
    pin = root / PIN
    pin.write_text(f"{hashlib.sha256(raw).hexdigest()}  {wheel.name}\n")
    op = root / ENGINE / "op.py"
    op.parent.mkdir(parents=True)
    op.write_text("STAGES = 2\n")
    (root / "worker/xengine_worker/__init__.py").touch()
    assert frozen_wheel(root)[path] == raw
    command = """
set -euo pipefail
worker_python() {
    if [ "$1" = "-I" ]; then
        python3 "$@"
    else
        echo "$@"
    fi
}
""" + _install_evokernels("worker_python").replace("/workspace", ".")
    output = subprocess.check_output(["bash", "-c", command], cwd=root, text=True)
    assert output.split()[-1] == path
    op.write_text("STAGES = 4\n")
    task = XEngineRSITask(project_root=tmp_path, source_repo=root)
    workspace = XEngineWorkspace(task)
    first = workspace.freeze_source(root, tmp_path / "a.tar.gz")
    second = workspace.freeze_source(root, tmp_path / "b.tar.gz")
    assert first.read_bytes() == second.read_bytes()
    from evolith.xengine.candidate_layer import build_layer, RankObservation, require_rank_coverage

    opts = dict(base_manifest_sha256="a" * 64, config_sha256="b" * 64)
    target = tmp_path / "first.tar"
    manifest = build_layer(first, target, **opts)
    assert manifest == build_layer(second, tmp_path / "second.tar", **opts)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == manifest.layer_sha256
    with tarfile.open(target) as layer:
        assert (
            layer.extractfile("opt/evolith/worker/evokernels/sm120/op.py").read() == b"STAGES = 4\n"
        )
    with pytest.raises(FileExistsError):
        build_layer(second, target, **opts)
    paths = frozenset({"evokernels/sm120/op.py"})
    observations = tuple(
        RankObservation(
            rank=i,
            manifest_sha256=manifest.fingerprint(),
            observed_worker_sha256=manifest.worker_sha256,
            observed_wheel_sha256=manifest.wheel_sha256,
            observed_config_sha256=manifest.config_sha256,
            observed_layer_sha256=manifest.layer_sha256,
            worker_origin="/opt/evolith/worker/xengine_worker/__init__.py",
            kernels_origin="/opt/evolith/worker/evokernels/__init__.py",
            executed_paths=tuple(paths),
        )
        for i in range(2)
    )
    require_rank_coverage(manifest, observations, layer=target, world_size=2, required_paths=paths)
    for bad in (
        observations[:1],
        observations[:1] * 2,
        (observations[0], observations[1].model_copy(update={"observed_wheel_sha256": "0" * 64})),
        (observations[0], observations[1].model_copy(update={"manifest_sha256": "0" * 64})),
        (observations[0], observations[1].model_copy(update={"executed_paths": ()})),
    ):
        with pytest.raises(ValueError):
            require_rank_coverage(manifest, bad, layer=target, world_size=2, required_paths=paths)

    from evolith.xengine.candidate_layer import verify_installed_worker

    snapshot = tmp_path / "snapshot"
    with tarfile.open(target) as stream:
        for member in stream:
            installed = snapshot / member.name.removeprefix("opt/evolith/worker/")
            installed.parent.mkdir(parents=True, exist_ok=True)
            installed.write_bytes(stream.extractfile(member).read())
    verify_installed_worker(manifest, target, snapshot)
    installed_op = snapshot / "evokernels/sm120/op.py"
    installed_op.write_text("STAGES = 2")
    with pytest.raises(ValueError, match="Installed worker differs"):
        verify_installed_worker(manifest, target, snapshot)
    installed_op.unlink()
    installed_op.symlink_to(op)
    with pytest.raises(ValueError, match="Unexpected worker link"):
        verify_installed_worker(manifest, target, snapshot)
    target.write_bytes(b"")
    with pytest.raises(ValueError, match="Layer differs"):
        require_rank_coverage(
            manifest, observations, layer=target, world_size=2, required_paths=paths
        )
    plan = classify_xengine_patch_from_archive([ENGINE + "op.py"], first, root)
    assert not plan.is_hot_eligible
    assert "EvoKernels" in plan.cold_reasons[0]
    assert wheel.read_bytes() == raw
    with tarfile.open(first) as archive:
        packed = archive.extractfile(path).read()
        assert (
            archive.extractfile(PIN).read().decode().split()[0]
            == hashlib.sha256(packed).hexdigest()
        )
    with ZipFile(BytesIO(packed)) as bundle:
        assert bundle.read("evokernels/sm120/op.py") == b"STAGES = 4\n"
        assert b"op.py,sha256=" in bundle.read(f"{info}/RECORD")
    valid = pin.read_text()
    for invalid in (valid * 2, valid.replace(wheel.name, "../" + wheel.name), "incorrect"):
        pin.write_text(invalid)
        with pytest.raises(ValueError, match="checksum"):
            frozen_wheel(root)
    pin.write_text(f"{'0' * 64}  {wheel.name}\n")
    with pytest.raises(ValueError, match="digest"):
        frozen_wheel(root)
    failed = subprocess.run(["bash", "-c", command], cwd=root, capture_output=True)
    assert failed.returncode != 0 and not failed.stdout
    pin.write_text(valid)
    project.write_text('[project.optional-dependencies]\ngpu = ["evokernels==0.0.1"]\n')
    with pytest.raises(ValueError, match="version"):
        frozen_wheel(root)
    with ZipFile(wheel, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", "Name: evokernels\nVersion: 0.0.1\n")
        bundle.writestr(f"{info}/RECORD", "")
    pin.write_text(f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}\n")
    with pytest.raises(ValueError, match="name or version"):
        frozen_wheel(root)
    pin.unlink()
    with pytest.raises(ValueError, match="checksum"):
        frozen_wheel(root)

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from evolith.xengine.evokernels import ENGINE, LIB, check_sources, engine_source
from evolith.xengine.promotion import export_patch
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
    export_patch("example", zpatch, evidence, source_root=engine)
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
    import tarfile
    from io import BytesIO
    from zipfile import ZipFile

    from evolith.core.xengine_hot_reload import classify_xengine_patch_from_archive
    from evolith.xengine.evokernels import PIN, baseline_identity, frozen_wheel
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
    library = tmp_path / "library"
    src = checkout(library, LIB + "op.py", op.read_text())
    (library / "pyproject.toml").write_text('[project]\nname="evokernels"\nversion="1.2.4"\n')
    base = baseline_identity(library, root, backend="sm120")
    assert base["library_version"] == "1.2.4"
    assert base["wheel"] == {
        "version": version,
        "template_sha256": hashlib.sha256(raw).hexdigest(),
        "projected_sha256": hashlib.sha256(raw).hexdigest(),
        "changed_entries": [],
    }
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
    with pytest.raises(ValueError, match="source drift"):
        baseline_identity(library, root, backend="sm120")
    src.write_text(op.read_text())
    projected = baseline_identity(library, root, backend="sm120")
    assert projected["wheel"]["changed_entries"] == ["evokernels/sm120/op.py"]
    assert projected["wheel"]["projected_sha256"] == hashlib.sha256(frozen_wheel(root)[path]).hexdigest()
    assert projected["wheel"]["projected_sha256"] != projected["wheel"]["template_sha256"]
    assert wheel.read_bytes() == raw
    first = workspace.freeze_source(root, tmp_path / "a.tar.gz")
    second = workspace.freeze_source(root, tmp_path / "b.tar.gz")
    assert workspace.archived_wheel(first) == {
        "filename": wheel.name,
        "sha256": projected["wheel"]["projected_sha256"],
    }
    assert first.read_bytes() == second.read_bytes()
    from evolith.xengine.candidate_layer import RankObservation, build_layer, require_rank_coverage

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


@pytest.mark.parametrize(
    ("backend", "rel"),
    [
        ("dcu", "csrc/skinny_gemv.hip"),
        ("ascend", "primitives/rmsnorm.py"),
        ("sail", "topk_router.py"),
    ],
)
def test_multibackend_projection_and_cli_check(
    tmp_path: Path, backend: str, rel: str
) -> None:
    from typer.testing import CliRunner

    from evolith.cli import app
    from evolith.xengine.evokernels import backend_spec

    spec = backend_spec(backend)
    lib, engine, evidence = (tmp_path / k for k in ("lib", "engine", "evidence"))
    base = f"from {spec.lib_module} import ops\nSTAGES = 2\n"
    src = checkout(lib, spec.lib_prefix + rel, base)
    target = checkout(engine, spec.engine_prefix + rel, engine_source(base, backend=backend))

    assert list(check_sources(lib, engine, backend=backend)) == [rel]
    assert list(check_sources(lib, engine, backend="auto")) == [f"{backend}/{rel}"]

    res = CliRunner().invoke(
        app, ["evokernels-check", str(lib), str(engine), "--backend", backend]
    )
    assert res.exit_code == 0, res.stdout
    assert rel in json.loads(res.stdout)
    details = CliRunner().invoke(
        app, ["evokernels-check", str(lib), str(engine), "--backend", backend, "--identity"]
    )
    assert details.exit_code == 0, details.stdout
    report = json.loads(details.stdout)
    assert report["files"] == json.loads(res.stdout)
    assert report["wheel"] is None

    src.write_text(base.replace("2\n", "4\n"))
    patch = tmp_path / "source.diff"
    patch.write_bytes(git(lib, "diff", "--full-index"))
    proposer = PatchProposer(patch, hypothesis=f"{backend} projection")
    proposer.propose(engine, "", evidence)
    assert target.read_text() == engine_source(src.read_text(), backend=backend)

    zpatch = git(engine, "diff", "--full-index")
    export_patch(f"{backend}-cand", zpatch, evidence, source_root=engine)
    receipt = json.loads((evidence / "evokernels.json").read_text())
    assert receipt["status"] == "review_required"
    assert receipt["backend"] == backend
    assert receipt["added_files"] == []

    expected = src.read_bytes()
    git(lib, "restore", ".")
    git(lib, "apply", str(evidence / "candidate.evokernels.patch"))
    assert src.read_bytes() == expected


def test_cross_backend_mixed_patch_is_rejected_without_partial_export(tmp_path: Path) -> None:
    from evolith.xengine.evokernels import backend_spec

    engine = tmp_path / "engine"
    sm = backend_spec("sm120")
    dcu = backend_spec("dcu")
    f1 = checkout(engine, sm.engine_prefix + "a.py", "x = 1\n")
    f2 = engine / (dcu.engine_prefix + "b.py")
    f2.parent.mkdir(parents=True)
    f2.write_text("y = 1\n")
    git(engine, "add", ".")
    f1.write_text("x = 2\n")
    f2.write_text("y = 2\n")
    export_patch("cross-backend", git(engine, "diff"), tmp_path)
    assert not (tmp_path / "candidate.evokernels.patch").exists()
    receipt = json.loads((tmp_path / "evokernels.json").read_text())
    assert receipt["status"] == "unsupported"
    assert sorted(receipt["backends"]) == ["dcu", "sm120"]


@pytest.mark.parametrize(
    ("backend", "new_rel"),
    [
        ("sm120", "primitives/fused_topk.py"),
        ("dcu", "csrc/hsw_allreduce.hip"),
        ("ascend", "fused_moe.py"),
    ],
)
def test_controlled_new_operator_file_roundtrip_and_wheel_repack(
    tmp_path: Path, backend: str, new_rel: str
) -> None:
    import hashlib
    from io import BytesIO
    from zipfile import ZipFile

    from evolith.core.xengine_hot_reload import classify_xengine_patch_from_archive
    from evolith.xengine.evokernels import PIN, backend_spec, frozen_wheel, translate_patch

    spec = backend_spec(backend)
    lib, engine, evidence = (tmp_path / k for k in ("lib", "engine", "evidence"))
    base_op = f"from {spec.lib_module} import helpers\nVERSION = 1\n"
    checkout(lib, spec.lib_prefix + "base_op.py", base_op)
    git(lib, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")
    checkout(engine, spec.engine_prefix + "base_op.py", engine_source(base_op, backend=backend))
    git(
        engine,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-q",
        "-m",
        "base",
    )

    # Add a new whitelisted operator file in library and project it to engine sandbox.
    new_lib_file = lib / (spec.lib_prefix + new_rel)
    new_lib_file.parent.mkdir(parents=True, exist_ok=True)
    new_lib_content = f"from {spec.lib_module} import base_op\nNEW_VAL = 42\n"
    new_lib_file.write_text(new_lib_content)
    git(lib, "add", spec.lib_prefix + new_rel)
    patch = tmp_path / "new_op.diff"
    patch.write_bytes(git(lib, "diff", "--cached", "--full-index"))

    proposer = PatchProposer(patch, hypothesis="add new L1 operator")
    proposer.propose(engine, "", evidence)
    new_engine_file = engine / (spec.engine_prefix + new_rel)
    assert new_engine_file.is_file()
    assert new_engine_file.read_text() == engine_source(new_lib_content, backend=backend)

    # Re-applying the same new-file patch must fail closed (already exists).
    with pytest.raises(ValueError, match="already exists"):
        proposer.propose(engine, "", evidence)

    # Export candidate patch back to library format and apply to clean library checkout.
    git(engine, "add", spec.engine_prefix + new_rel)
    zpatch = git(engine, "diff", "--cached", "--full-index")
    export_patch("new-op-cand", zpatch, evidence)
    receipt = json.loads((evidence / "evokernels.json").read_text())
    assert receipt["status"] == "review_required"
    assert receipt["backend"] == backend
    assert receipt["added_files"] == [new_rel]

    git(lib, "reset", "--hard", "-q")
    assert not new_lib_file.exists()
    git(lib, "apply", str(evidence / "candidate.evokernels.patch"))
    assert new_lib_file.read_text() == new_lib_content

    # Deterministic frozen_wheel packs the newly added whitelisted operator and updates RECORD.
    version = "0.3.0"
    wheel_rel = f"worker/third_party/evokernels-{version}-py3-none-any.whl"
    wheel_path = engine / wheel_rel
    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    (engine / "worker/pyproject.toml").write_text(
        f'[project.optional-dependencies]\n{backend} = ["evokernels=={version}"]\n'
    )
    info = f"evokernels-{version}.dist-info"
    with ZipFile(wheel_path, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", f"Name: evokernels\nVersion: {version}\n")
        bundle.writestr("evokernels/__init__.py", "")
        bundle.writestr(spec.wheel_prefix + "base_op.py", base_op)
        bundle.writestr(f"{info}/RECORD", "")
    raw = wheel_path.read_bytes()
    (engine / PIN).write_text(f"{hashlib.sha256(raw).hexdigest()}  {wheel_path.name}\n")

    rebuilt = frozen_wheel(engine)
    assert rebuilt[wheel_rel] != raw
    with ZipFile(BytesIO(rebuilt[wheel_rel])) as bundle:
        assert bundle.read(spec.wheel_prefix + new_rel) == new_lib_content.encode()
        record_text = bundle.read(f"{info}/RECORD").decode()
        assert f"{spec.wheel_prefix}{new_rel},sha256=" in record_text

    # Deleting a tracked wheel file must still fail closed.
    (engine / (spec.engine_prefix + "base_op.py")).unlink()
    with pytest.raises(ValueError, match="deleted"):
        frozen_wheel(engine)

    # Hot-reload classifier must require COLD_RESTART for any EvoKernels backend dir.
    plan = classify_xengine_patch_from_archive([spec.engine_prefix + new_rel], None, engine)
    assert not plan.is_hot_eligible
    assert "EvoKernels" in plan.cold_reasons[0]

    # Disallowed paths, executable mode, and deletions in translate_patch must fail closed.
    bad_ext_patch = (
        f"diff --git a/{spec.engine_prefix}csrc/bad.sh b/{spec.engine_prefix}csrc/bad.sh\n"
        "new file mode 100644\n"
        f"index {'0' * 40}..{'a' * 40}\n"
        "--- /dev/null\n"
        f"+++ b/{spec.engine_prefix}csrc/bad.sh\n"
        "@@ -0,0 +1,1 @@\n"
        "+echo hi\n"
    ).encode()
    with pytest.raises(ValueError, match="Unsupported"):
        translate_patch(bad_ext_patch, backend=backend)

    bad_mode_patch = (
        f"diff --git a/{spec.engine_prefix}exec_op.py b/{spec.engine_prefix}exec_op.py\n"
        "new file mode 100755\n"
        f"index {'0' * 40}..{'a' * 40}\n"
        "--- /dev/null\n"
        f"+++ b/{spec.engine_prefix}exec_op.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+x = 1\n"
    ).encode()
    with pytest.raises(ValueError):
        translate_patch(bad_mode_patch, backend=backend)

    delete_patch = (
        f"diff --git a/{spec.engine_prefix}base_op.py b/{spec.engine_prefix}base_op.py\n"
        "deleted file mode 100644\n"
        f"index {'a' * 40}..{'0' * 40}\n"
        f"--- a/{spec.engine_prefix}base_op.py\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-VERSION = 1\n"
    ).encode()
    with pytest.raises(ValueError):
        translate_patch(delete_patch, backend=backend)

    # Renaming an operator file must be detected and rejected as unsupported (never silently skipped).
    rename_patch = (
        f"diff --git a/{spec.engine_prefix}base_op.py b/{spec.engine_prefix}renamed_op.py\n"
        "similarity index 100%\n"
        f"rename from {spec.engine_prefix}base_op.py\n"
        f"rename to {spec.engine_prefix}renamed_op.py\n"
    ).encode()
    rename_ev = tmp_path / f"rename_ev_{backend}"
    rename_ev.mkdir(parents=True)
    export_patch("rename-cand", rename_patch, rename_ev)
    assert not (rename_ev / "candidate.evokernels.patch").exists()
    assert json.loads((rename_ev / "evokernels.json").read_text())["status"] == "unsupported"


@pytest.mark.parametrize(
    "hw_profile", ["bw1000-8xhcu-tp8", "ascend-8x950pr-tp8", "ppu-8xzw810e-tp8"]
)
def test_non_nvidia_remote_scripts_include_evokernels_install(
    tmp_path: Path, hw_profile: str
) -> None:
    from evolith.xengine.remote import XEngineRemoteRunner
    from evolith.xengine.task import XEngineRSITask

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        remote_host="dummy-host",
        hardware_profile=hw_profile,
    )
    runner = XEngineRemoteRunner(task)
    for cmd in (
        runner.benchmark_script(
            "/tmp/src",
            "/tmp/res/metrics.json",
            tiers="in512_c1:1:4:512:32",
            repeats=1,
            parity_path="/tmp/res/parity.json",
        ),
        runner.probe_script("/tmp/src", "probe.py", "results/probe.json"),
        runner.gpu_smoke_script("/tmp/src", ("worker/tests/test_smoke.py",)),
    ):
        assert "evokernels.sha256" in cmd
        assert "--no-index --no-deps --force-reinstall" in cmd


def test_p1_1_non_sm120_submit_and_workspace_capture_with_git_add_n(tmp_path: Path) -> None:
    """Reproduces PR #204 P1-1 & P2: BW1000 default allowed_roots + `git add -N` new DCU operator capture."""
    from evolith.xengine.evokernels import backend_spec
    from evolith.xengine.task import XEngineRSITask
    from evolith.xengine.workspace import XEngineWorkspace

    spec = backend_spec("dcu")
    lib = tmp_path / "lib"
    repo = tmp_path / "xengine"
    evidence = tmp_path / "evidence"
    base_op = "from evokernels.dcu import helpers\nSTAGES = 2\n"
    checkout(lib, spec.lib_prefix + "base_op.py", base_op)
    git(lib, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")
    checkout(repo, spec.engine_prefix + "base_op.py", engine_source(base_op, backend="dcu"))
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")

    # Add an untracked new DCU operator using the documented `git add -N` + `git diff --full-index HEAD` flow.
    new_lib = lib / (spec.lib_prefix + "new_op.py")
    new_lib.write_text("from evokernels.dcu import base_op\nVALUE = 7\n")
    git(lib, "add", "-N", "--", spec.lib_prefix + "new_op.py")
    patch_bytes = git(lib, "diff", "--full-index", "HEAD")
    assert patch_bytes.strip()
    patch_file = tmp_path / "trial.patch"
    patch_file.write_bytes(patch_bytes)

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        hardware_profile="bw1000-8xhcu-tp8",
    )
    assert "worker/xengine_worker/kernels_dcu" in task.allowed_roots
    assert "worker/xengine_worker/kernels_sm120" not in task.allowed_roots
    assert "crates/xe-kv/src/ledger.rs" in task.pinned_spec_files

    # Explicit allowed_roots override is still respected untouched.
    explicit_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        hardware_profile="bw1000-8xhcu-tp8",
        allowed_roots=("worker/xengine_worker/runtime_loop.py",),
    )
    assert explicit_task.allowed_roots == ("worker/xengine_worker/runtime_loop.py",)

    ws = XEngineWorkspace(task)
    proposer = PatchProposer(patch_file, hypothesis="add new DCU kernel")
    proposer.propose(repo, "", evidence)
    stats = ws.capture_patch_stats(
        repo,
        kernel_backend_dir=task.resolved_hardware_profile().kernel_backend_dir,
    )
    assert stats.changed_files == ("worker/xengine_worker/kernels_dcu/new_op.py",)

    # Editing an unrelated SM120 path under a BW1000 task must still be forbidden.
    sm120_file = repo / "worker/xengine_worker/kernels_sm120/other.py"
    sm120_file.parent.mkdir(parents=True, exist_ok=True)
    sm120_file.write_text("x = 1\n")
    with pytest.raises(ValueError, match="forbidden path"):
        ws.capture_patch_stats(repo)


def test_p1_2_dcu_module_boundary_reversibility_and_engine_import_guard(tmp_path: Path) -> None:
    """Reproduces PR #204 P1-2: `xengine_worker.dcu_config` must never corrupt to `kernels_dcu_config`."""
    from evolith.xengine.evokernels import (
        backend_spec,
        find_non_portable_engine_imports,
        library_source,
    )

    sample = (
        "from xengine_worker.dcu_config import DcuRuntimeConfig\n"
        "import xengine_worker.dcu_config\n"
        "from xengine_worker.kernels_dcu.primitives import gemv\n"
        "from xengine_worker.env_config import get_flag\n"
    )
    lib_text = library_source(sample, backend="dcu")
    assert "evokernels.dcu_config" in lib_text
    assert "evokernels.dcu.primitives" in lib_text
    roundtrip = engine_source(lib_text, backend="dcu")
    assert roundtrip == sample
    assert "kernels_dcu_config" not in roundtrip

    # Distinguish engine-coupled imports from portable EvoKernels imports.
    assert find_non_portable_engine_imports(sample, backend="dcu") == (
        "xengine_worker.dcu_config",
    )
    portable_only = (
        "from xengine_worker.kernels_dcu import ops\n"
        "from xengine_worker.env_config import get_flag\n"
        "from xengine_worker.numa_pin import pin_process_to_device_numa\n"
    )
    assert find_non_portable_engine_imports(portable_only, backend="dcu") == ()

    # Exporting a diff that introduces an engine-coupled import must fail closed (no broken patch).
    spec = backend_spec("dcu")
    engine = tmp_path / "engine"
    ev = tmp_path / "ev"
    ev.mkdir()
    dcu_ops = checkout(engine, spec.engine_prefix + "dcu_ops.py", "X = 1\n")
    dcu_ops.write_text("from xengine_worker.dcu_config import DcuRuntimeConfig\nX = 2\n")
    export_patch("dcu-coupled", git(engine, "diff", "--full-index"), ev, source_root=engine)
    assert not (ev / "candidate.evokernels.patch").exists()
    receipt = json.loads((ev / "evokernels.json").read_text())
    assert receipt["status"] == "unsupported"
    assert "xengine_worker.dcu_config" in receipt["reason"]


def test_p1_3_sail_real_csrc_kernels_directory_layout(tmp_path: Path) -> None:
    """Reproduces PR #204 P1-3: SAIL real layout `csrc/kernels/00_common.cuh` & `10_icn_collectives.cu`."""
    from evolith.xengine.evokernels import backend_spec, translate_patch

    spec = backend_spec("sail")
    lib, engine, evidence = (tmp_path / k for k in ("lib", "engine", "evidence"))
    common_rel = "csrc/kernels/00_common.cuh"
    coll_rel = "csrc/kernels/10_icn_collectives.cu"

    checkout(lib, spec.lib_prefix + common_rel, "#pragma once\n#define SAIL_VER 1\n")
    (lib / (spec.lib_prefix + coll_rel)).write_text("#include \"00_common.cuh\"\n")
    git(lib, "add", ".")
    git(lib, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")

    checkout(engine, spec.engine_prefix + common_rel, "#pragma once\n#define SAIL_VER 1\n")
    (engine / (spec.engine_prefix + coll_rel)).write_text("#include \"00_common.cuh\"\n")
    git(engine, "add", ".")
    git(engine, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")

    hashes = check_sources(lib, engine, backend="sail")
    assert sorted(hashes.keys()) == [common_rel, coll_rel]

    # Editing real SAIL kernel files and adding a new SAIL kernel under csrc/kernels/ works cleanly.
    (lib / (spec.lib_prefix + common_rel)).write_text("#pragma once\n#define SAIL_VER 2\n")
    new_rel = "csrc/kernels/20_fused_norm.cu"
    (lib / (spec.lib_prefix + new_rel)).write_text("// new sail kernel\n")
    git(lib, "add", "-N", "--", spec.lib_prefix + new_rel)
    patch_file = tmp_path / "sail.diff"
    patch_file.write_bytes(git(lib, "diff", "--full-index", "HEAD"))

    proposer = PatchProposer(patch_file, hypothesis="sail kernel update")
    proposer.propose(engine, "", evidence)
    assert (engine / (spec.engine_prefix + new_rel)).read_text() == "// new sail kernel\n"

    git(engine, "add", "-N", "--", spec.engine_prefix + new_rel)
    export_patch("sail-cand", git(engine, "diff", "--full-index", "HEAD"), evidence)
    receipt = json.loads((evidence / "evokernels.json").read_text())
    assert receipt["status"] == "review_required"
    assert receipt["backend"] == "sail"
    assert receipt["added_files"] == [new_rel]

    # Disallowed arbitrary subdirs or `csrc/kernels/` on SM120 remain strictly rejected.
    bad_sm120 = (
        "diff --git a/worker/xengine_worker/kernels_sm120/csrc/kernels/00_common.cuh "
        "b/worker/xengine_worker/kernels_sm120/csrc/kernels/00_common.cuh\n"
        "new file mode 100644\n"
        f"index {'0' * 40}..{'a' * 40}\n"
        "--- /dev/null\n"
        "+++ b/worker/xengine_worker/kernels_sm120/csrc/kernels/00_common.cuh\n"
        "@@ -0,0 +1,1 @@\n"
        "+#pragma once\n"
    ).encode()
    with pytest.raises(ValueError, match="Unsupported"):
        translate_patch(bad_sm120, backend="sm120")


def test_2nd_review_p1_relative_imports_caught_by_ast_in_export_and_wheel(tmp_path: Path) -> None:
    """Reproduces PR #204 2nd-review P1: `from ..runtime_loop import RuntimeLoop` must be rejected."""
    import hashlib
    from zipfile import ZipFile

    from evolith.xengine.evokernels import (
        PIN,
        backend_spec,
        find_non_portable_engine_imports,
        frozen_wheel,
    )

    # Portable relative imports stay allowed; engine-coupled relative/absolute imports are flagged.
    assert (
        find_non_portable_engine_imports(
            "from . import helpers\nfrom ..env_config import get_flag\n",
            rel="new_op.py",
            backend="sm120",
        )
        == ()
    )
    assert (
        find_non_portable_engine_imports(
            "from ..norm_quant import fn\nfrom ...env_config import get_flag\n",
            rel="primitives/new_op.py",
            backend="sm120",
        )
        == ()
    )
    assert find_non_portable_engine_imports(
        "from ..runtime_loop import RuntimeLoop\n",
        rel="new_op.py",
        backend="sm120",
    ) == ("xengine_worker.runtime_loop",)
    assert find_non_portable_engine_imports(
        "from ...runtime_loop import RuntimeLoop\n",
        rel="primitives/new_op.py",
        backend="sm120",
    ) == ("xengine_worker.runtime_loop",)
    assert find_non_portable_engine_imports(
        "from .. import runtime_loop\nfrom xengine_worker import dcu_config\n",
        rel="new_op.py",
        backend="dcu",
    ) == ("xengine_worker.runtime_loop", "xengine_worker.dcu_config")

    # End-to-end: new SM120 operator with `from ..runtime_loop import RuntimeLoop`
    # must fail BOTH `export_patch` AND `frozen_wheel`.
    spec = backend_spec("sm120")
    engine = tmp_path / "engine"
    ev = tmp_path / "ev"
    ev.mkdir()
    checkout(engine, spec.engine_prefix + "base_op.py", "X = 1\n")
    git(engine, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")

    bad_op = engine / (spec.engine_prefix + "bad_rel_op.py")
    bad_op.write_text("from ..runtime_loop import RuntimeLoop\nY = 1\n")
    git(engine, "add", "-N", "--", spec.engine_prefix + "bad_rel_op.py")
    patch = git(engine, "diff", "--full-index", "HEAD")

    export_patch("rel-import-cand", patch, ev, source_root=engine)
    assert not (ev / "candidate.evokernels.patch").exists()
    receipt = json.loads((ev / "evokernels.json").read_text())
    assert receipt["status"] == "unsupported"
    assert "xengine_worker.runtime_loop" in receipt["reason"]

    # Also verify `frozen_wheel` refuses to pack it into the wheel.
    version = "0.2.5"
    wheel_path = engine / f"worker/third_party/evokernels-{version}-py3-none-any.whl"
    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    (engine / "worker/pyproject.toml").write_text(
        f'[project.optional-dependencies]\ngpu = ["evokernels=={version}"]\n'
    )
    info = f"evokernels-{version}.dist-info"
    with ZipFile(wheel_path, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", f"Name: evokernels\nVersion: {version}\n")
        bundle.writestr("evokernels/__init__.py", "")
        bundle.writestr("evokernels/sm120/base_op.py", "X = 1\n")
        bundle.writestr(f"{info}/RECORD", "")
    raw = wheel_path.read_bytes()
    (engine / PIN).write_text(f"{hashlib.sha256(raw).hexdigest()}  {wheel_path.name}\n")

    with pytest.raises(ValueError, match="xengine_worker.runtime_loop"):
        frozen_wheel(engine)


def test_2nd_review_p2_existing_engine_dependency_in_unmodified_top_lines_blocks_export(
    tmp_path: Path,
) -> None:
    """Reproduces PR #204 2nd-review P2: editing only the tail of a file with top-of-file `dcu_config` import."""
    import tarfile

    from evolith.xengine.evokernels import backend_spec

    spec = backend_spec("dcu")
    engine = tmp_path / "engine"
    top = "from xengine_worker.dcu_config import DcuRuntimeConfig\n"
    filler = "".join(f"V_{i} = {i}\n" for i in range(25))
    dcu_ops = checkout(engine, spec.engine_prefix + "dcu_ops.py", top + filler + "BLOCK = 128\n")
    git(engine, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")

    # Edit ONLY the last line so the diff hunk does not contain `dcu_config`.
    dcu_ops.write_text(top + filler + "BLOCK = 256\n")
    patch = git(engine, "diff", "--full-index", "HEAD")
    assert b"dcu_config" not in patch

    # 1. Post-patch directory source_root catches existing top-of-file `dcu_config`.
    ev_dir = tmp_path / "ev_dir"
    export_patch("dcu-tail-dir", patch, ev_dir, source_root=engine)
    assert not (ev_dir / "candidate.evokernels.patch").exists()
    r_dir = json.loads((ev_dir / "evokernels.json").read_text())
    assert r_dir["status"] == "unsupported"
    assert "xengine_worker.dcu_config" in r_dir["reason"]

    # 2. Frozen .tar.gz archive source_root catches it too.
    tar_path = tmp_path / "cand.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(dcu_ops, arcname=spec.engine_prefix + "dcu_ops.py")
    ev_tar = tmp_path / "ev_tar"
    export_patch("dcu-tail-tar", patch, ev_tar, source_root=tar_path)
    assert not (ev_tar / "candidate.evokernels.patch").exists()
    r_tar = json.loads((ev_tar / "evokernels.json").read_text())
    assert r_tar["status"] == "unsupported"
    assert "xengine_worker.dcu_config" in r_tar["reason"]

    # 3. Pre-patch checkout source_root reconstructs post-patch file and catches it too.
    git(engine, "checkout", "--", spec.engine_prefix + "dcu_ops.py")
    ev_pre = tmp_path / "ev_pre"
    export_patch("dcu-tail-pre", patch, ev_pre, source_root=engine)
    assert not (ev_pre / "candidate.evokernels.patch").exists()
    r_pre = json.loads((ev_pre / "evokernels.json").read_text())
    assert r_pre["status"] == "unsupported"
    assert "xengine_worker.dcu_config" in r_pre["reason"]

    # 4. Omitting source_root on a modified .py file also fails closed instead of claiming review_required.
    ev_nosrc = tmp_path / "ev_nosrc"
    export_patch("dcu-tail-nosrc", patch, ev_nosrc)
    assert not (ev_nosrc / "candidate.evokernels.patch").exists()
    r_nosrc = json.loads((ev_nosrc / "evokernels.json").read_text())
    assert r_nosrc["status"] == "unsupported"
    assert "source_root" in r_nosrc["reason"]


def test_3rd_review_projected_namespace_multiline_import_and_tar_blob_identity(
    tmp_path: Path,
) -> None:
    """Reproduces PR #204 3rd-review P1 (`..kernels_sm120`), P2-1 (multiline import), and P2-2 (tar blob check)."""
    import hashlib
    import tarfile
    from zipfile import ZipFile

    from evolith.xengine.evokernels import PIN, backend_spec, frozen_wheel

    spec = backend_spec("sm120")

    # P1: `from ..kernels_sm120 import qwen35_ops` projects to invalid `evokernels.kernels_sm120`
    # in library namespace -> MUST be rejected in BOTH export_patch AND frozen_wheel!
    engine_p1 = tmp_path / "engine_p1"
    checkout(engine_p1, spec.engine_prefix + "base_op.py", "X = 1\n")
    git(engine_p1, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")
    bad_rel = engine_p1 / (spec.engine_prefix + "bad_self_rel.py")
    bad_rel.write_text("from ..kernels_sm120 import qwen35_ops\nY = 1\n")
    git(engine_p1, "add", "-N", "--", spec.engine_prefix + "bad_self_rel.py")
    p1_patch = git(engine_p1, "diff", "--full-index", "HEAD")

    ev_p1 = tmp_path / "ev_p1"
    export_patch("self-rel-cand", p1_patch, ev_p1, source_root=engine_p1)
    assert not (ev_p1 / "candidate.evokernels.patch").exists()
    r_p1 = json.loads((ev_p1 / "evokernels.json").read_text())
    assert r_p1["status"] == "unsupported"
    assert "evokernels.kernels_sm120" in r_p1["reason"]

    version = "0.2.5"
    wheel_path = engine_p1 / f"worker/third_party/evokernels-{version}-py3-none-any.whl"
    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    (engine_p1 / "worker/pyproject.toml").write_text(
        f'[project.optional-dependencies]\ngpu = ["evokernels=={version}"]\n'
    )
    info = f"evokernels-{version}.dist-info"
    with ZipFile(wheel_path, "w") as bundle:
        bundle.writestr(f"{info}/METADATA", f"Name: evokernels\nVersion: {version}\n")
        bundle.writestr("evokernels/__init__.py", "")
        bundle.writestr("evokernels/sm120/base_op.py", "X = 1\n")
        bundle.writestr(f"{info}/RECORD", "")
    raw = wheel_path.read_bytes()
    (engine_p1 / PIN).write_text(f"{hashlib.sha256(raw).hexdigest()}  {wheel_path.name}\n")
    with pytest.raises(ValueError, match="evokernels.kernels_sm120"):
        frozen_wheel(engine_p1)

    # P2-1: Legitimate multi-line relative import `from . import (\n    topk_canon,\n)` MUST export cleanly!
    engine_ml = tmp_path / "engine_ml"
    op_ml = checkout(engine_ml, spec.engine_prefix + "op.py", "X = 1\n")
    git(engine_ml, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "base")
    op_ml.write_text("from . import (\n    topk_canon,\n)\nX = 2\n")
    ml_patch = git(engine_ml, "diff", "--full-index", "HEAD")

    ev_ml = tmp_path / "ev_ml"
    export_patch("multiline-cand", ml_patch, ev_ml, source_root=engine_ml)
    assert (ev_ml / "candidate.evokernels.patch").is_file()
    r_ml = json.loads((ev_ml / "evokernels.json").read_text())
    assert r_ml["status"] == "review_required"

    # P2-2: Frozen .tar.gz archive whose file content disagrees with the patch blob ID MUST fail closed!
    stale_file = tmp_path / "stale_op.py"
    stale_file.write_text("X = 999\n")
    bad_tar = tmp_path / "mismatch.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        tf.add(stale_file, arcname=spec.engine_prefix + "op.py")
    ev_bad_tar = tmp_path / "ev_bad_tar"
    export_patch("tar-mismatch", ml_patch, ev_bad_tar, source_root=bad_tar)
    assert not (ev_bad_tar / "candidate.evokernels.patch").exists()
    r_bad_tar = json.loads((ev_bad_tar / "evokernels.json").read_text())
    assert r_bad_tar["status"] == "unsupported"
    assert "pre-image nor post-image" in r_bad_tar["reason"]


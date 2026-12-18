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


def test_candidate_wheel_is_rebuilt_in_frozen_archive(tmp_path: Path) -> None:
    import hashlib
    from io import BytesIO
    import tarfile
    from zipfile import ZipFile

    from evolith.core.xengine_hot_reload import classify_xengine_patch_from_archive
    from evolith.xengine.evokernels import PIN, WHEEL, frozen_wheel
    from evolith.xengine.task import XEngineRSITask
    from evolith.xengine.workspace import XEngineWorkspace

    root = tmp_path / "candidate"
    wheel = root / WHEEL
    wheel.parent.mkdir(parents=True)
    with ZipFile(wheel, "w") as bundle:
        bundle.writestr("evokernels/sm120/op.py", "STAGES = 2\n")
        bundle.writestr("evokernels-0.2.1.dist-info/RECORD", "")
    raw = wheel.read_bytes()
    pin = root / PIN
    pin.write_text(f"{hashlib.sha256(raw).hexdigest()}  {wheel.name}\n")
    op = root / ENGINE / "op.py"
    op.parent.mkdir(parents=True)
    op.write_text("STAGES = 2\n")
    assert frozen_wheel(root)[WHEEL] == raw
    op.write_text("STAGES = 4\n")
    task = XEngineRSITask(project_root=tmp_path, source_repo=root)
    workspace = XEngineWorkspace(task)
    first = workspace.freeze_source(root, tmp_path / "a.tar.gz")
    second = workspace.freeze_source(root, tmp_path / "b.tar.gz")
    assert first.read_bytes() == second.read_bytes()
    plan = classify_xengine_patch_from_archive([ENGINE + "op.py"], first, root)
    assert not plan.is_hot_eligible
    assert "EvoKernels" in plan.cold_reasons[0]
    assert wheel.read_bytes() == raw
    with tarfile.open(first) as archive:
        packed = archive.extractfile(WHEEL).read()
        assert (
            archive.extractfile(PIN).read().decode().split()[0]
            == hashlib.sha256(packed).hexdigest()
        )
    with ZipFile(BytesIO(packed)) as bundle:
        assert bundle.read("evokernels/sm120/op.py") == b"STAGES = 4\n"
        assert b"op.py,sha256=" in bundle.read("evokernels-0.2.1.dist-info/RECORD")
    pin.write_text("incorrect")
    with pytest.raises(ValueError, match="checksum"):
        frozen_wheel(root)

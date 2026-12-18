import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def test_agentic_bundle_binds_images_and_excludes_local_settings(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "deploy/agentic/bundle.py"
    refs = {
        name: f"registry.invalid/team/{name}@sha256:{digit * 64}"
        for name, digit in (("nebula", "a"), ("xengine", "b"))
    }

    def build(engine: str, out: Path):
        return subprocess.run(
            [
                sys.executable,
                str(script),
                "--nebula",
                refs["nebula"],
                "--xengine",
                engine,
                "--output",
                str(out),
            ],
            capture_output=True,
        )

    output = tmp_path / "bundle.zip"
    assert build("registry.invalid/team/xengine:latest", output).returncode != 0
    assert build(refs["nebula"], output).returncode != 0
    assert not output.exists()
    assert build(refs["xengine"], output).returncode == 0
    with ZipFile(output) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["images"] == refs
        assert set(archive.namelist()) == {
            "manifest.json",
            ".env.example",
            "compose.yaml",
            "README.md",
        }
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        compose = archive.read("compose.yaml").decode()
        for ref in refs.values():
            assert f"image: {ref}" in compose
        assert "_IMAGE" not in compose
    second = tmp_path / "copy.zip"
    assert build(refs["xengine"], second).returncode == 0
    assert output.read_bytes() == second.read_bytes()
    assert build(refs["xengine"], output).returncode != 0

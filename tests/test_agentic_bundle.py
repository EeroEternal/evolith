import hashlib
import json
import subprocess
import sys
from pathlib import Path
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
            "gpu_metrics.py",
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


def test_agentic_bundle_applies_evolith_deployment_manifest(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "deploy/agentic/bundle.py"
    refs = {
        name: f"registry.invalid/team/{name}@sha256:{digit * 64}"
        for name, digit in (("nebula", "a"), ("xengine", "b"))
    }
    deployment = tmp_path / "nebula-deployment.json"
    deployment.write_text(
        json.dumps(
            {
                "profile": "sm120_6000d_dsv41_xengine",
                "model_uid": "dsv41-chat",
                "model_name": "/models/DeepSeek-V4.1-Flash",
                "engine_type": "xengine",
                "model_family": "deepseek_v41",
                "replicas": 1,
                "extra_args": [
                    "--world-size",
                    "8",
                    "--page-block-tokens",
                    "128",
                    "--enable-prefix-caching",
                    "--max-prefill-chunk",
                    "4096",
                    "--speculative-method",
                    "dspark",
                    "--num-speculative-tokens",
                    "5",
                ],
                "env": {"XENGINE_BACKEND": "cuda", "XENGINE_NUM_SPEC_TOKENS": "5"},
            }
        )
    )
    output = tmp_path / "profile.zip"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--nebula",
            refs["nebula"],
            "--xengine",
            refs["xengine"],
            "--deployment",
            str(deployment),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    with ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            ".env.example",
            "compose.yaml",
            "compose.override.yaml",
            "gpu_metrics.py",
            "README.md",
        }
        manifest = json.loads(archive.read("manifest.json"))
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        override = archive.read("compose.override.yaml").decode()
        assert '"--max-prefill-chunk"' in override
        assert '"--speculative-method"' in override
        assert '"dspark"' in override
        assert '"--world-size"' in override
        assert '"--page-block-tokens"' in override
        assert 'XENGINE_BACKEND: "cuda"' in override
        sample = archive.read(".env.example").decode()
        assert "MODEL_UID=dsv41-chat" in sample
        assert "WORLD_SIZE=8" in sample
        assert "NEBULA_XENGINE_TOKENIZER_MODE=deepseek_v41" in sample
    bad = tmp_path / "bad.zip"
    deployment.write_text(json.dumps({"engine_type": "vllm", "model_uid": "x"}))
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--nebula",
            refs["nebula"],
            "--xengine",
            refs["xengine"],
            "--deployment",
            str(deployment),
            "--output",
            str(bad),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not bad.exists()

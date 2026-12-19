"""Produce a reproducible, digest-pinned deployment archive without publishing images."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
MODEL_UID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
RESERVED_SERVE_FLAGS = ("--host", "--port", "--model-dir", "--served-model-name", "--api-key")


def _yaml_list(items: list[str]) -> str:
    return "".join(f"      - {json.dumps(item)}\n" for item in items)


def _validate_deployment(deployment: object) -> dict:
    if not isinstance(deployment, dict):
        raise ValueError("Deployment manifest must be a JSON object")
    if deployment.get("engine_type") != "xengine":
        raise ValueError("Deployment manifest must use engine_type=xengine")
    if deployment.get("replicas", 1) != 1:
        raise ValueError("Single-host compose bundle requires replicas=1")
    if "topology" in deployment:
        raise ValueError("Single-host compose bundle does not support topology overrides")
    model_uid = deployment.get("model_uid")
    if not isinstance(model_uid, str) or not MODEL_UID_RE.fullmatch(model_uid):
        raise ValueError("Deployment model_uid must match ^[a-z0-9][a-z0-9-]{0,62}$")
    extra_args = deployment.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(isinstance(arg, str) for arg in extra_args):
        raise ValueError("Deployment extra_args must be a list of strings")
    for arg in extra_args:
        if arg.split("=", 1)[0] in RESERVED_SERVE_FLAGS:
            raise ValueError(
                f"Deployment extra_args must not override container contract flag {arg}"
            )
        if "\n" in arg or "\r" in arg or "\0" in arg:
            raise ValueError("Deployment extra_args must not contain control characters")
    env = deployment.get("env", {})
    if not isinstance(env, dict):
        raise ValueError("Deployment env must be an object")
    for key, value in env.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid deployment env key: {key!r}")
        if not isinstance(value, str):
            raise ValueError(f"Deployment env value for {key} must be a string")
        if any(ch in value for ch in "\n\r\0"):
            raise ValueError(f"Deployment env value for {key} must not contain control characters")
    return deployment


def _override_compose(deployment: dict) -> str:
    extra_args: list[str] = deployment.get("extra_args", [])
    env: dict[str, str] = deployment.get("env", {})
    command = [
        "serve",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--model-dir",
        "/weights",
        "--served-model-name",
        "${MODEL_UID:?Set MODEL_UID}",
        "--max-model-len",
        "${MAX_MODEL_LEN:-32768}",
        *extra_args,
    ]
    text = "services:\n  xengine:\n    command:\n" + _yaml_list(command)
    if env:
        text += "    environment:\n"
        for key in sorted(env):
            text += f"      {key}: {json.dumps(env[key])}\n"
    return text


def _world_size_from_args(extra_args: list[str]) -> str | None:
    for index, arg in enumerate(extra_args):
        if arg == "--world-size" and index + 1 < len(extra_args):
            return extra_args[index + 1]
        if arg.startswith("--world-size="):
            return arg.split("=", 1)[1]
    return None


def package(
    xengine: str,
    nebula: str,
    output: Path,
    deployment: Path | None = None,
) -> None:
    template = (HERE / "compose.yaml").read_text()
    sample = (HERE / ".env.example").read_text()
    images = {"xengine": xengine, "nebula": nebula}
    for service, image in images.items():
        pattern = rf"(?:[a-z0-9.-]+(?::[0-9]+)?/)(?:[a-z0-9._-]+/)*{service}@sha256:[0-9a-f]{{64}}"
        if not re.fullmatch(pattern, image):
            raise ValueError(
                f"Expected a registry path ending in /{service}@sha256:<64 hex digits>"
            )
        key = f"{service.upper()}_IMAGE"
        template, count = re.subn(r"image: \$\{" + key + r":[^}]+\}", f"image: {image}", template)
        if count == 0 or (service != "xengine" and count != 1):
            raise ValueError(f"Expected Compose services using {key}")
        sample = sample.replace(f"{key}=\n", "")
    files: dict[str, bytes] = {
        "compose.yaml": template.encode(),
        "gpu_metrics.py": (HERE / "gpu_metrics.py").read_bytes(),
    }
    if deployment is not None:
        manifest = _validate_deployment(json.loads(deployment.read_text(encoding="utf-8")))
        files["compose.override.yaml"] = _override_compose(manifest).encode()
        sample = sample.replace("MODEL_UID=\n", f"MODEL_UID={manifest['model_uid']}\n")
        world_size = _world_size_from_args(manifest.get("extra_args", []))
        if world_size is not None:
            sample = sample.replace("WORLD_SIZE=\n", f"WORLD_SIZE={world_size}\n")
        if manifest.get("model_family") == "deepseek_v41":
            sample = sample.replace(
                "NEBULA_XENGINE_TOKENIZER_MODE=\n",
                "NEBULA_XENGINE_TOKENIZER_MODE=deepseek_v41\n",
            )
    files[".env.example"] = sample.encode()
    files["README.md"] = (HERE / "README.md").read_bytes()
    manifest = {
        "schema": "evolith.agentic.v1",
        "images": images,
        "sha256": {key: hashlib.sha256(value).hexdigest() for key, value in files.items()},
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as archive:
        for name, data in files.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xengine", required=True)
    parser.add_argument("--nebula", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--deployment",
        type=Path,
        help="Optional Evolith export-nebula nebula-deployment.json to apply profile flags/env.",
    )
    args = parser.parse_args()
    try:
        package(args.xengine, args.nebula, args.output, args.deployment)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

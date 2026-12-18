"""Produce a reproducible, digest-pinned deployment archive without publishing images."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent


def package(xengine: str, nebula: str, output: Path) -> None:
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
        if count != 1:
            raise ValueError(f"Expected one Compose service using {key}")
        sample = sample.replace(f"{key}=\n", "")
    files = {
        "compose.yaml": template.encode(),
        ".env.example": sample.encode(),
        "README.md": (HERE / "README.md").read_bytes(),
    }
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
    args = parser.parse_args()
    try:
        package(args.xengine, args.nebula, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

"""Standalone verification shared by the controller and offline worker containers."""

import hashlib
import re
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

PIN = "worker/third_party/evokernels.sha256"


class CheckedWheel(NamedTuple):
    path: Path
    raw: bytes
    manifest: bytes
    version: str


def checked_wheel(root: Path) -> CheckedWheel | None:
    pin = root / PIN
    wheels = list(pin.parent.glob("evokernels-*.whl"))
    if not pin.exists() and not pin.is_symlink() and not wheels:
        return None
    if not pin.is_file() or pin.resolve() != root.resolve() / PIN:
        raise ValueError("Missing or unsafe EvoKernels checksum file")
    manifest = pin.read_bytes()
    match = re.fullmatch(
        rb"([0-9a-f]{64}) +(evokernels-([0-9]+\.[0-9]+\.[0-9]+)-py3-none-any\.whl)\n?",
        manifest,
    )
    if not match:
        raise ValueError("Invalid EvoKernels checksum manifest")
    digest, filename, version = (field.decode("ascii") for field in match.groups())
    wheel = pin.with_name(filename)
    if wheels != [wheel] or not wheel.is_file() or wheel.is_symlink():
        raise ValueError("Expected exactly one regular EvoKernels wheel matching the checksum")
    raw = wheel.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("EvoKernels wheel digest mismatch")
    info = f"evokernels-{version}.dist-info"
    with ZipFile(BytesIO(raw)) as archive:
        names = archive.namelist()
        metadata = f"{info}/METADATA"
        if (
            len(names) != len(set(names))
            or [n for n in names if n.endswith(".dist-info/METADATA")] != [metadata]
            or [n for n in names if n.endswith(".dist-info/RECORD")] != [f"{info}/RECORD"]
        ):
            raise ValueError("EvoKernels wheel metadata inventory mismatch")
        headers = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
        if headers.get_all("Name") != ["evokernels"] or headers.get_all("Version") != [version]:
            raise ValueError("EvoKernels wheel name or version mismatch")
    return CheckedWheel(wheel, raw, manifest, version)


if __name__ == "__main__":
    checked = checked_wheel(Path("/workspace"))
    if checked:
        print(checked.path)

"""Standalone offline GPU driver. Only stdlib imports on the coordinator."""

import hashlib
import importlib
import json
import math
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
from zipfile import ZipFile


def challenge_inputs(seed: str, keys: int):
    """Exactly representable fp16 inputs, reproducible without torch or GPU RNG."""
    data = hashlib.shake_256(bytes.fromhex(seed)).digest((4 + 2 * keys) * 128)
    rows = [[(x - 128) / 128 for x in data[i : i + 128]] for i in range(0, len(data), 128)]
    return rows[:4], rows[4 : 4 + keys], rows[4 + keys :]


def capture_fa4_rows(kernel, q, k, v, scale, indices):
    """Invoke an unmasked single-head candidate and snapshot samples outside timing."""
    import torch

    if (
        not q.is_cuda
        or any(
            x.device != q.device
            or x.dtype != torch.float16
            or x.ndim != 4
            or x.shape[0] != 1
            or x.shape[2:] != (1, 128)
            or not x.shape[1]
            for x in (q, k, v)
        )
        or k.shape != v.shape
    ):
        raise ValueError("expected matching CUDA FP16 [1, sequence, 1, 128] inputs")
    indices = tuple(indices)
    if not indices or any(type(i) is not int or not 0 <= i < q.shape[1] for i in indices):
        raise ValueError("expected in-range query indices")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate query index")
    scale = struct.unpack("f", struct.pack("f", scale))[0]
    scale_log2 = struct.unpack("f", struct.pack("f", scale * math.log2(math.e)))[0]
    before = [x.clone() for x in (q, k, v)]
    torch.cuda.synchronize(q.device)
    out, lse = kernel(q, k, v, softmax_scale=scale, causal=False, return_lse=True)
    torch.cuda.synchronize(q.device)
    if any(
        x.device != y.device
        or x.shape != y.shape
        or x.dtype != y.dtype
        or not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        for x, y in zip((q, k, v), before)
    ):
        raise ValueError("candidate changed attention inputs")
    if (
        out.device != q.device
        or lse.device != q.device
        or out.dtype != torch.float16
        or lse.dtype != torch.float32
        or out.shape != q.shape
        or lse.shape != (1, 1, q.shape[1])
    ):
        raise ValueError("unexpected attention output device, shape or dtype")
    if not torch.isfinite(out).all() or not torch.isfinite(lse).all():
        raise ValueError("nonfinite attention output")
    query, keys, values = (x[0, :, 0] for x in before)
    keys, values = keys.tolist(), values.tolist()
    return [
        dict(
            query=query[i].tolist(),
            keys=keys,
            values=values,
            scale_log2=scale_log2,
            candidate_output=out[0, i, 0].tolist(),
            candidate_lse=lse[0, 0, i].item(),
        )
        for i in indices
    ]


def unpack_worker(archive: Path, expected: str, root: Path, wheel: str, pin: str):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("frozen candidate archive digest mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as bundle:
            for member in bundle:
                if member.name.startswith("worker/") and member.isfile():
                    bundle.extract(member, root, filter="data")
    worker = root / "worker"
    if (root / pin).exists() or (root / wheel).exists():
        raw = root / wheel
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        if (root / pin).read_text().split() != [digest, raw.name]:
            raise ValueError("frozen EvoKernels wheel digest mismatch")
        with ZipFile(raw) as package:
            package.extractall(root / "wheel")
    return worker


def main():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("FA4 probe requires one visible CUDA device")
    stage = Path(__file__).parent
    request = json.loads((stage / "request.json").read_text())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        worker = unpack_worker(
            stage / "candidate.tar.gz",
            request["source_hash"],
            root,
            request["wheel"],
            request["pin"],
        )
        module_name, symbol = request["entrypoint"].split(":")
        base = root / "wheel" if module_name.startswith("evokernels.") else worker
        expected = base.joinpath(*module_name.split(".")).with_suffix(".py")
        if not expected.is_file():
            raise ValueError("FA4 entrypoint absent from frozen candidate")
        sys.path[:0] = [str(root / "wheel"), str(worker)]
        module = importlib.import_module(module_name)
        kernel = getattr(module, symbol)
        if Path(module.__file__).resolve() != expected or kernel.__module__ != module_name:
            raise ValueError("FA4 entrypoint must be defined by the frozen module")
        inputs = challenge_inputs(request["seed"], request["keys"])
        q, k, v = [
            torch.tensor(x, dtype=torch.float16, device="cuda")[None, :, None, :] for x in inputs
        ]
        rows = capture_fa4_rows(kernel, q, k, v, 0.125, range(len(inputs[0])))
        result = dict(
            seed=request["seed"],
            source_hash=request["source_hash"],
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            outputs=[[row["candidate_output"], row["candidate_lse"]] for row in rows],
        )
        print("EVOLITH_FA4 " + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

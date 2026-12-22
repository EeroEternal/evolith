"""Standalone offline GPU driver. Only stdlib imports on the coordinator."""

import hashlib
import importlib
import json
import math
import runpy
import struct
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


def challenge_inputs(seed: str, keys: int, query_heads: int = 1, kv_heads: int = 1):
    """Sequence-major, then head-major. Every sample fits both binary formats."""
    nq = 4 * query_heads
    nk = keys * kv_heads
    data = hashlib.shake_256(bytes.fromhex(seed)).digest((nq + 2 * nk) * 128)
    rows = [[(x - 128) / 128 for x in data[i : i + 128]] for i in range(0, len(data), 128)]
    return rows[:nq], rows[nq : nq + nk], rows[nq + nk :]


def invoke(kernel, q, k, v, scale, causal):
    import torch

    dtype = q.dtype
    before = [x.clone() for x in (q, k, v)]
    torch.cuda.synchronize(q.device)
    out, lse = kernel(q, k, v, softmax_scale=scale, causal=causal, return_lse=True)
    torch.cuda.synchronize(q.device)
    if any(
        x.device != y.device
        or x.shape != y.shape
        or x.dtype != y.dtype
        or not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        for x, y in zip((q, k, v), before, strict=True)
    ):
        raise ValueError("candidate changed attention inputs")
    if (
        out.device != q.device
        or lse.device != q.device
        or out.dtype != dtype
        or lse.dtype != torch.float32
        or out.shape != q.shape
        or lse.shape != (q.shape[0], q.shape[2], q.shape[1])
    ):
        raise ValueError("unexpected attention output device, shape or dtype")
    empty = max(0, q.shape[1] - k.shape[1]) if causal else 0
    if not torch.isfinite(out).all() or not torch.isfinite(lse[:, :, empty:]).all():
        raise ValueError("nonfinite attention output")
    if empty and (
        torch.count_nonzero(out[:, :empty]) or not torch.isneginf(lse[:, :, :empty]).all()
    ):
        raise ValueError("fully masked rows must return zero and negative infinity")
    return out, lse


def output_digest(pairs):
    """Losslessly widen half/bfloat to FP32, preserving signed zeros."""
    digest = hashlib.sha256()
    for vector, lse in pairs:
        digest.update(struct.pack("<129f", *vector, float(lse)))
    return digest.hexdigest()


def batch_checks(kernel, q, k, v, causal):
    import torch

    results = {}
    for name, slot in (("repeat", 0), ("first", 0), ("last", 1)):
        batch = []
        for x in (q, k, v):
            if name == "repeat":
                batch.append(x.clone())
            else:
                parts = [x, -x.flip(1)]
                batch.append(torch.cat(parts if slot == 0 else parts[::-1]))
        out, lse = invoke(kernel, *batch, 0.125, causal)
        vectors = out[slot].reshape(-1, 128).tolist()
        logs = lse[slot].T.reshape(-1).tolist()
        results[name] = output_digest(zip(vectors, logs, strict=True))
    return results


def capture_fa4_rows(kernel, q, k, v, scale, indices, *, causal=False):
    """Invoke a single-batch candidate, returning samples ordered by query and head."""
    import torch

    dtype = torch.bfloat16 if causal else torch.float16
    if (
        not q.is_cuda
        or any(
            x.device != q.device
            or x.dtype != dtype
            or x.ndim != 4
            or x.shape[0] != 1
            or x.shape[-1] != 128
            or not x.shape[1]
            or not x.shape[2]
            for x in (q, k, v)
        )
        or k.shape != v.shape
        or q.shape[2] % k.shape[2]
    ):
        raise ValueError("expected matching CUDA [1, sequence, heads, 128] inputs")
    indices = tuple(indices)
    if not indices or any(type(i) is not int or not 0 <= i < q.shape[1] for i in indices):
        raise ValueError("expected in-range query indices")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate query index")
    scale = struct.unpack("f", struct.pack("f", scale))[0]
    scale_log2 = struct.unpack("f", struct.pack("f", scale * math.log2(math.e)))[0]
    out, lse = invoke(kernel, q, k, v, scale, causal)
    empty = max(0, q.shape[1] - k.shape[1]) if causal else 0
    before = (q, k, v)
    queries, keys, values = (x[0].transpose(0, 1).tolist() for x in before)
    outputs, logs = out[0].tolist(), lse[0].tolist()
    group = q.shape[2] // k.shape[2]
    rows = []
    for i in indices:
        for head in range(q.shape[2]):
            kv = head // group
            row = dict(
                query=queries[head][i],
                keys=keys[kv],
                values=values[kv],
                scale_log2=scale_log2,
                candidate_output=outputs[i][head],
                candidate_lse="-inf" if i < empty else logs[head][i],
            )
            if causal:
                row.update(query_index=i, query_length=q.shape[1])
            rows.append(row)
    return rows


def unpack_worker(archive: Path, expected: str, root: Path):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("frozen candidate archive digest mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as bundle:
            for member in bundle:
                if member.name.startswith("worker/") and member.isfile():
                    bundle.extract(member, root, filter="data")
    worker = root / "worker"
    verifier = runpy.run_path(str(Path(__file__).with_name("wheel_pin.py")))
    checked = verifier["checked_wheel"](root)
    if checked:
        with ZipFile(BytesIO(checked.raw)) as package:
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
        heads, kv = request["query_heads"], request["kv_heads"]
        causal = request["mode"] == "bf16_causal"
        dtype = torch.bfloat16 if causal else torch.float16
        inputs = challenge_inputs(request["seed"], request["keys"], heads, kv)
        q, k, v = [
            torch.tensor(x, dtype=dtype, device="cuda").reshape(1, -1, h, 128)
            for x, h in zip(inputs, (heads, kv, kv), strict=True)
        ]
        rows = capture_fa4_rows(kernel, q, k, v, 0.125, range(q.shape[1]), causal=causal)
        result = dict(
            seed=request["seed"],
            source_hash=request["source_hash"],
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            outputs=[[row["candidate_output"], row["candidate_lse"]] for row in rows],
        )
        if request.get("batch_invariance"):
            result["batch_digests"] = batch_checks(kernel, q, k, v, causal)
        if request.get("model_check"):
            import runpy

            verify_model = runpy.run_path(str(stage / "fa4_model.py"))["verify_model"]
            result["model"] = verify_model(kernel, request, invoke)
        print("EVOLITH_FA4 " + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

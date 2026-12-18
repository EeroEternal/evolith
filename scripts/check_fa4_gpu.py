"""Run inside the offline GPU container with flash-attn-4 installed."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import runpy
import struct

import torch
from flash_attn.cute import flash_attn_func


def capture_fa4_rows(kernel, q, k, v, scale, indices):
    """Invoke an unmasked single-head candidate and snapshot samples outside timing."""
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


def main():
    source = Path(__file__).resolve().parents[1] / "src/evolith/formal/fa4.py"
    verify = runpy.run_path(str(source))["verify_fa4_row_checks"]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one GPU")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--measurements-out", type=Path)
    parser.add_argument("--capture-keys", type=int)
    args = parser.parse_args()
    if (args.measurements_out is None) != (args.capture_keys is None):
        parser.error("supply --measurements-out and --capture-keys together")
    seed = args.seed
    torch.manual_seed(seed)
    scale = 0.125
    scale_log2 = struct.unpack("f", struct.pack("f", scale * math.log2(math.e)))[0]
    report = dict(
        gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        flash_attn_4=version("flash-attn-4"),
        verifier_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seed=seed,
        scale_log2=scale_log2,
        cases=[],
    )

    def random_rows(n):
        return torch.empty(1, n, 1, 128, dtype=torch.float16, device="cuda").uniform_(-1, 1)

    cases = [(n, "uniform") for n in (1, 127, 128, 129, 255, 256, 257, 1024, 8192)]
    cases += [(128, "cancel"), (129, "subnormal"), (129, "constant")]
    if args.capture_keys is not None:
        if not 1 <= args.capture_keys <= 8192:
            parser.error("capture key count must be in [1, 8192]")
        cases = [(args.capture_keys, "uniform")]
    for n, kind in cases:
        q, k, v = random_rows(131), random_rows(n), random_rows(n)
        if kind == "cancel":
            q.zero_()
            v[:, 1::2] = -v[:, ::2]
        elif kind == "subnormal":
            q.fill_(2**-24)
            k.fill_(2**-24)
            v.fill_(2**-24)
        elif kind == "constant":
            for x in (q, k, v):
                x.fill_(135 / 256)
        rows = capture_fa4_rows(flash_attn_func, q, k, v, scale, (0, 63, 128, 130))
        result = verify(rows, output_dtype="fp16", max_reduction_depth=8192)
        bad = [
            rows[0] | {"candidate_lse": 99.0},
            rows[-1] | {"candidate_output": rows[-1]["candidate_output"][:-1] + [2.0]},
        ]
        neg = verify(bad, output_dtype="fp16", max_reduction_depth=8192)
        case = dict(
            keys=n,
            kind=kind,
            rows=len(rows),
            inputs_sha256=result.inputs_sha256,
            peak=result.max_bound_utilization,
            violations=result.violations,
            rejected=len(neg.violations),
        )
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    print("FA4_REPORT", json.dumps(report))
    if any(c["violations"] or c["rejected"] != 2 for c in report["cases"]):
        raise SystemExit(1)
    if args.measurements_out is not None:
        with args.measurements_out.open("x", encoding="utf-8") as stream:
            json.dump({"fa4_row_checks": rows}, stream, allow_nan=False)


if __name__ == "__main__":
    main()

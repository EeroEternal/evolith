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


def main():
    source = Path(__file__).resolve().parents[1] / "src/evolith/formal/fa4.py"
    verify = runpy.run_path(str(source))["verify_fa4_row_checks"]
    assert torch.cuda.device_count() == 1
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731)
    seed = parser.parse_args().seed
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
        before = [x.clone() for x in (q, k, v)]
        out, lse = flash_attn_func(q, k, v, softmax_scale=scale, causal=False, return_lse=True)
        torch.cuda.synchronize()
        assert (
            out.is_cuda
            and lse.is_cuda
            and out.dtype == torch.float16
            and lse.dtype == torch.float32
        )
        assert out.shape == q.shape and lse.shape == (1, 1, 131)
        assert torch.isfinite(out).all() and torch.isfinite(lse).all()
        assert all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip((q, k, v), before)
        )
        keys, values = k[0, :, 0].tolist(), v[0, :, 0].tolist()
        rows = [
            dict(
                query=q[0, i, 0].tolist(),
                keys=keys,
                values=values,
                scale_log2=scale_log2,
                candidate_output=out[0, i, 0].tolist(),
                candidate_lse=lse[0, 0, i].item(),
            )
            for i in (0, 63, 128, 130)
        ]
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
            peak=result.max_bound_utilization,
            violations=result.violations,
            rejected=len(neg.violations),
        )
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    print("FA4_REPORT", json.dumps(report))
    if any(c["violations"] or c["rejected"] != 2 for c in report["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

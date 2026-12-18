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


ROOT = Path(__file__).resolve().parents[1] / "src/evolith"
capture_fa4_rows = runpy.run_path(str(ROOT / "xengine/fa4_probe.py"))["capture_fa4_rows"]


def main():
    source = ROOT / "formal/fa4.py"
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

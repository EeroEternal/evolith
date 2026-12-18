"""Generate CUDA samples matching Lachesis FusedAdam expression order."""

import argparse
import json
import struct

import cupy as cp


def fp32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__ void update(float *p, float *m, float *v, const float *g,
        float b1, float b2, float c1, float c2, float eps, float rate, float decay, int adamw) {
    int i = threadIdx.x;
    float grad = adamw ? g[i] : __fmaf_rn(decay,p[i],g[i]);
    float first = __fmaf_rn(b1,m[i],__fmul_rn(__fsub_rn(1.f,b1),grad));
    float second = __fmaf_rn(b2,v[i],__fmul_rn(grad,__fmul_rn(__fsub_rn(1.f,b2),grad)));
    float den = __fadd_rn(eps,sqrtf(__fdividef(second,c2)));
    float direction = __fdividef(__fdividef(first,c1),den);
    float step = adamw ? __fmaf_rn(decay,p[i],direction) : direction;
    p[i] = __fsub_rn(p[i],__fmul_rn(rate,step));
    m[i] = first;
    v[i] = second;
}
""",
    "update",
    options=("--use_fast_math",),
)


def samples():
    if cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    rows = []
    for mode in ("adamw", "l2"):
        p = cp.linspace(-0.1, 0.1, 32, dtype=cp.float32)
        m, v = cp.zeros_like(p), cp.zeros_like(p)
        b1, b2, rate, eps, decay = map(fp32, (0.9, 0.999, 0.001, 1e-8, 0.01))
        for step in range(1, 4):
            g = cp.linspace(0.002, 0.01, 32, dtype=cp.float32) / step
            before = [x.tolist() for x in (p, m, v, g)]
            settings = dict(
                beta1=b1,
                beta2=b2,
                correction1=fp32(1 - b1**step),
                correction2=fp32(1 - b2**step),
                epsilon=eps,
                rate=rate,
                decay=decay,
            )
            _KERNEL(
                (1,),
                (32,),
                (p, m, v, g, *map(cp.float32, settings.values()), cp.int32(mode == "adamw")),
            )
            cp.cuda.runtime.deviceSynchronize()
            if g.tolist() != before[3]:
                raise ValueError("gradient input mutated")
            after = [x.tolist() for x in (p, m, v)]
            for i, (param, first, second, grad) in enumerate(zip(*before, strict=True)):
                rows.append(
                    dict(
                        mode=mode,
                        p=param,
                        m=first,
                        v=second,
                        g=grad,
                        **settings,
                        output=dict(p=after[0][i], m=after[1][i], v=after[2][i]),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    data = json.dumps({"adam_checks": samples()}, allow_nan=False)
    if args.output:
        with open(args.output, "x", encoding="utf-8") as f:
            f.write(data)
    else:
        print(data)

"""Isolated BF16 Qwen4 down-combine tile sweep with synthetic rotating experts."""

import json
import random
import statistics

import torch
from evokernels.sm120.qwen35_ops import _moe_down_combine_gemv_kernel as kernel


def screen(tp, rows, seed):
    width = 512 // tp
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    weights = rand(256, 2048, width)
    ids = torch.randperm(256, device="cuda", dtype=torch.int32).view(-1, 8 * rows)
    x = rand(8 * rows, width)
    mix = torch.softmax(torch.randn(rows, 8, device="cuda"), dim=1)
    shared = rand(rows, 2048)
    scale = torch.rand(rows, device="cuda")
    out = torch.empty_like(shared)
    tiles = [(16, 2), (8, 2), (8, 1), (16, 4), (32, 4), (4, 1)]
    graphs = {}
    samples = {}
    mismatches = {}
    for n, w in tiles:
        key = f"{n}x{w}"

        def launch(idx, n=n, w=w):
            kernel[(rows, 2048 // n)](
                x,
                weights,
                idx,
                mix,
                shared,
                scale,
                out,
                weights.stride(0),
                weights.stride(1),
                rows,
                BLOCK_N=n,
                INTER_LOCAL=width,
                num_warps=w,
            )

        results = []
        for idx in ids:
            out.fill_(float("nan"))
            launch(idx)
            results.append(out.clone())
        values = torch.stack(results)
        if not torch.isfinite(values).all():
            raise ValueError(key)
        if (n, w) == tiles[0]:
            base = values
            for i, idx in enumerate(ids):
                ref = (weights[idx.long()].float() @ x.float().unsqueeze(-1)).reshape(rows, 8, 2048)
                ref = (ref * mix[:, :, None]).sum(1) + shared.float() * scale[:, None]
                if (values[i].float() - ref).norm() / ref.norm() > 0.004:
                    raise ValueError("reference mismatch")
        mismatches[key] = int((values != base).sum())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for idx in ids:
                launch(idx)
        graphs[key] = graph
        samples[key] = []
    rng = random.Random(seed)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(15):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key]
            g.replay()
            start.record()
            for _ in range(32):
                g.replay()
            end.record()
            end.synchronize()
            samples[key].append(round(start.elapsed_time(end) * 1000 / (32 * len(ids)), 5))
    print(
        json.dumps(
            dict(
                tp=tp,
                rows=rows,
                seed=seed,
                mismatches=mismatches,
                us={k: statistics.median(v) for k, v in samples.items()},
                samples=samples,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for tp in (8, 4, 2):
            for rows in (1, 4):
                for seed in (31, 73):
                    screen(tp, rows, seed)

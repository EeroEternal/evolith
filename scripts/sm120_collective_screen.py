"""Offline single-node torchrun screen. One process per visible GPU, no promotion."""

import json
import os
import random
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    tp = dist.get_world_size()
    nccl = dist.new_group(backend="nccl")
    seed = int(os.getenv("SEED", "31"))
    width = int(os.environ["WIDTH"])
    rows = list(map(int, os.getenv("ROWS", "1,8,64,256").split(",")))
    configs = list(map(int, os.getenv("BLOCKS", "16,8,4,2").split(",")))
    if len(set(configs)) != len(configs) or any(
        not (1 <= b <= 64 or (tp == 8 and b in (-1, -2, -4, -16))) for b in configs
    ):
        raise ValueError("Use unique positive flat blocks or TP8 hierarchical probes -1,-2,-4,-16")
    if tp == 8:
        configs.insert(0, -8)
    channels = {
        b: HostMappedShmAllReduce(
            name=f"screen_{b}",
            rank=rank,
            world_size=tp,
            capacity_elements=max(rows) * width,
            blocks=abs(b),
            enable_dual_socket_hier=b < 0,
            threads=256,
            exchange_group=dist.group.WORLD,
        )
        for b in configs
    }
    probes = {b for b in configs if b < 0 and b != -8}
    if probes and not all(channels[b].dual_socket_hier for b in probes):
        raise RuntimeError("hierarchical probes require two ordered NUMA groups")
    rng = random.Random(seed)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for m in rows:
            x = torch.empty((m, width), device="cuda", dtype=torch.bfloat16)
            y = torch.empty_like(x)
            graphs = {}
            samples = {}
            for b in [0, *configs]:

                def run(blocks=b, x=x, y=y):
                    if blocks in probes:
                        # Each grid owns an isolated channel so ring counters never change layout.
                        c = channels[blocks]
                        c._extension.launch_shm_v5_allreduce_hier2s(
                            x,
                            y,
                            c.control,
                            c._rank_shm_ptrs,
                            c.slot_stride_bytes,
                            rank,
                            abs(blocks),
                            256,
                            32,
                            int(x.numel() // 8 > 1280),
                            stream.cuda_stream,
                        )
                    elif blocks:
                        channels[blocks].all_reduce(x, output=y)
                    else:
                        y.copy_(x)
                        dist.all_reduce(y, group=nccl)

                x.fill_(rank)
                for _ in range(8):
                    run()
                stream.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(32):
                        run()
                graphs[b] = graph
                samples[b] = []
            for rnd in range(9):
                # Exact integer sums within BF16 range provide an independent parity oracle.
                gen = torch.Generator().manual_seed(seed + rnd)
                inputs = torch.randint(-8, 9, (tp, m, width), generator=gen, dtype=torch.int32)
                x.copy_(inputs[rank])
                expected = inputs.sum(0).to(device="cuda", dtype=x.dtype)
                order = list(graphs)
                rng.shuffle(order)
                for b in order:
                    y.fill_(float("nan"))
                    graphs[b].replay()
                    stream.synchronize()
                    if not torch.equal(y, expected):
                        raise RuntimeError(f"parity failed {rank=} {b=} {m=}")
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    dist.barrier()
                    start.record()
                    for _ in range(8):
                        graphs[b].replay()
                    end.record()
                    end.synchronize()
                    elapsed = torch.tensor(start.elapsed_time(end) * 1000 / 256)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    samples[b].append(round(elapsed.item(), 4))
            # Non-integer inputs expose rounding differences hidden by the exact oracle.
            gen = torch.Generator().manual_seed(seed + 100)
            floats = torch.randn((tp, m, width), generator=gen).bfloat16()
            x.copy_(floats[rank])
            baseline = -8 if tp == 8 else configs[0]
            graphs[baseline].replay()
            ref = y.clone()
            mismatch = {}
            for b, g in graphs.items():
                y.fill_(float("nan"))
                g.replay()
                if not torch.isfinite(y).all():
                    raise RuntimeError("nonfinite reduction")
                count = torch.tensor(int((ref != y).sum()))
                dist.all_reduce(count, op=dist.ReduceOp.MAX)
                mismatch[b] = count.item()
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            gpu=torch.cuda.get_device_name(),
                            tp=tp,
                            seed=seed,
                            width=width,
                            rows=m,
                            baseline=baseline,
                            bf16_mismatches=mismatch,
                            algorithms={
                                b: f"hier2s(blocks={abs(b)},threads=256)"
                                if b in probes
                                else c.describe_allreduce_audit(x.numel())[1]
                                for b, c in channels.items()
                            },
                            median_us={b: statistics.median(v) for b, v in samples.items()},
                            samples_us=samples,
                        )
                    ),
                    flush=True,
                )
            graphs.clear()
    torch.cuda.synchronize()
    dist.barrier()
    for c in channels.values():
        c.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

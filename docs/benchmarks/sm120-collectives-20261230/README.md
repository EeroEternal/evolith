# SM120 AllReduce screen, 2026-12-30

This isolated operator experiment uses EvoKernels 9f2c7ee5015bb75f20430db0d7f9aafa47841258
and BF16 tensors of width 2048 from the Qwen4-35B-A3B text configuration.
Rows are synthetic workload probes. No checkpoint was loaded for timing.
The XEngine 230143b and EvoKernels inventory check failed on three Qwen3.5 files.
The SM120 AllReduce CUDA files also differ. No promotion or service change.

## Reproduction

Inside a private offline CUDA container with the EvoKernels source on PYTHONPATH,
expose the devices in the order recorded in collectives.jsonl. Use localhost
as the container hostname. For example, on the eight-device 5090 host run

```bash
WIDTH=2048 SEED=101 ROWS=1,2,4,8,64,256 BLOCKS=4,2,-1,-2,-4,-16 \
GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
python3 -m torch.distributed.run --rdzv-backend=static --master-addr=localhost \
  --master-port=29507 --nproc-per-node=8 scripts/sm120_collective_screen.py
```

Each row records nine randomized rounds. Each sample is the maximum across ranks
of elapsed CUDA event time divided by 256 reductions (eight graph replays of 32).
Key 0 includes an input copy for out-of-place NCCL semantics. Positive keys
are flat SHM block counts with 256 threads. Key -8 selects the library default
hierarchical path on the tested TP8 topology. Other negative keys launch the
same hierarchical kernel with the absolute block count and 256 threads.
Each variant owns separate ring state. Do not switch grids on a shared channel.

Integer-valued BF16 inputs were checked against the exact integer sum before
each sample. Where present, bf16_mismatches counts differences from the named
baseline on one additional Gaussian BF16 input, taking the worst rank.
Earlier timing screens omitted this additional check. A zero count cannot
establish model equivalence. Different TP sizes have different compute and
memory costs, and these timings exclude both. Device groups ran separately.

## Search outcomes

On 5090 TP2, holding flat SHM at eight blocks and 256 threads, the same-NUMA
pair (0,1) took 5.61, 7.63 and 31.01 microseconds for 1, 8 and 64 rows,
compared with 6.31, 8.28 and 32.81 on (0,7). This single placement screen
cannot establish scaling of multiple concurrent replicas. At TP4 the same
settings took 6.38, 10.84 and 20.79 microseconds. The 6000D test could
only use a cross-socket pair. At 256 rows, flat 16 blocks beat eight blocks
in both runs (54.58 vs 57.49 and 55.08 vs 58.42 microseconds).

On 5090 TP8 the flat two-block candidate changed 769 of 2048 outputs in
the seed 101 one-row BF16 check. Exclude it from lossless consideration.
The hierarchical two-block candidate preserves the reduction order.
Its grid must use an independent channel for any future mixed-shape test.

| TP8 rows | Seed 101 latency reduction | Seed 173 latency reduction | Seed 173 baseline / candidate (µs) |
|---:|---:|---:|---:|
| 1 | 7.53% | 6.98% | 10.97 / 10.20 |
| 2 | 2.76% | 4.01% | 11.72 / 11.25 |
| 4 | −5.12% | −4.97% | 13.87 / 14.55 |
| 8 | 5.04% | 4.59% | 17.11 / 16.33 |
| 64 | −30.21% | −30.55% | 26.39 / 34.46 |
| 256 | −55.85% | −56.17% | 77.99 / 121.81 |

The six Gaussian checks per seed found zero differing elements for this
candidate. An exploratory bootstrap of nine paired baseline/candidate ratios
per row (20,000 resamples, median, first percentile) yielded lower bounds of
0.995 for one row and 1.032 for eight rows in confirmation. Treat eight rows
as the first candidate for independent engine validation. No global change.

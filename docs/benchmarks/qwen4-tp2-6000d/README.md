# Qwen4-35B-A3B BF16 on RTX 6000D, TP2

XEngine v1.7.9 agentic SM120, one GPU per NUMA node, no speculative decoding.
The measurement covers the engine benchmark on the full checkpoint. It omits HTTP
and client overhead. Only two devices were available. No TP4/TP8 or concurrent
replica scaling inference is warranted.

The loaded Qwen4 runner matches XEngine 230143b and the three loaded SHM
AllReduce files match EvoKernels 9f2c7ee by SHA-256. This scoped check does
not establish inventory parity for the two repositories. The checkpoint
config SHA-256 was 14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba.
The comparison files include the container image digest.

## Reproduction

Set IMAGE to the local XEngine image, MODEL to the absolute checkpoint
directory, DEVICES to the ordered GPU pair and RESULTS to a private absolute
directory on the GPU host. Run from this folder with two idle 6000D GPUs.

```bash
bash run.sh 16
mkdir -m 700 "$RESULTS/fi-cache"
export FI_CACHE="$RESULTS/fi-cache"
bash run.sh 8
bash run.sh 8
bash run.sh 8
```

The first 8-block run populates the empty cache. The next container reuses it.
Use the same trusted image and hardware for each cache. The original experiment
copied the first container's FlashInfer cache after the last JIT compilation
before mounting it into the next run. Each container sees a read-only checkpoint,
private IPC and no external network. Each prints its run directory. To compare
two of them, use `python compare.py FIRST_DIR SECOND_DIR`. Cache reuse only
covers compiled kernels. It does not reuse requests, KV state or generated tokens.

## AllReduce

In blocks.json, a uses 16 blocks and b uses 8, both with 256 threads.
All six paired tiers share seeds and input/output lengths (128/64).
Median output tokens/s across three repeats, including the first run, changed
from 168.99 to 169.47 at concurrency 1 and 779.30 to 777.39 at concurrency 8.
No clear winner. The first concurrency-8 tier in each container encountered
a FlashInfer CuTe-DSL FullyFusedDeltaRule compilation (7.544 and 7.585 seconds).
The Triton recompilation counter alone missed this delay.

## FlashInfer cache reuse

In cache.json and cache-repeat.json, a is the same empty-cache 8-block run.
Each b is a fresh container using the same populated 1.2 MiB FlashInfer cache.

| 8-block run | First C8 median submit-to-first-token (ms) | First C8 output tok/s | Following C8 output tok/s | Engine init (s) |
|---|---:|---:|---:|---:|
| Empty | 7672.21 | 115.14 | 783.92, 777.39 | 85.54 |
| Reuse 1 | 66.12 | 801.01 | 786.40, 782.81 | 63.33 |
| Reuse 2 | 66.24 | 799.63 | 785.69, 781.99 | 62.90 |

Each first C8 tier followed a greedy check, two warmup prompts and a C1 tier.
Neither reuse run logged a CuTe compilation. Both had zero watched Triton
recompilations. All four greedy sequences matched for the one 64-token check.
The improvement removes a first-use compilation stall. Initialization timing
also includes disk and OS cache effects. Ordered runs with one prompt cannot
certify broader accuracy, steady-state gains or deployment readiness.

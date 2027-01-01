# Qwen4-35B-A3B BF16 tensor-parallel screen on RTX 6000D

## Scope

Single-node, offline XEngine v1.7.9 with eight idle devices at launch.
The full XEngine image pull stalled, so all topology tests used the same
read-only XEngine binary, worker and EvoKernels package extracted from
image 8780dc3de9f0 over the SGLang v0.5.23 offline image 2c2fe0fc9521.
The latter supplies PyTorch 2.14.1+cu130 and FlashInfer 0.7.2. Results must
be compared within this matrix. The preceding TP2 experiment used different
libraries and a cross-socket pair. This run selected the nearest PXB pair
for TP2, a single NUMA node for TP4 and both nodes for TP8.

| Component | SHA-256 |
|---|---|
| xe-server | 3ace8253518fafed7f8345b64eed6d2c861068ae71cee8b946b094603caa0c77 |
| Qwen4 runner | 1cb27f20659c3ce0d66a98a41ef1d82ec59820968995488a94aee2f11319f2f7 |
| qwen35_ops.py | 2ccc1e46d239ddf55eff7690d2ffc16745d2e45a1c32ea516adcfa4141081a22 |
| Probe qwen35_ops.py | 9fd9b67529fb75afabb58e89929c6edb064e49bbebad24bd44f32d2609922fe3 |
| Checkpoint config | 14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba |

## MoE screen

Run scripts/sm120_moe_tile_screen.py on one idle GPU with the EvoKernels
9f2c7ee source on PYTHONPATH. The installed down-combine source matched
the local library. The full repository inventory check still reports
Qwen3.5 source drift. tiles.jsonl uses synthetic BF16 activations and
rotates through all 256 experts, with eight experts per token. Each test
uses 15 shuffled rounds, each timing 32 CUDA Graph replays. The full weight
bank is 64 MiB at TP8, so cache reuse can affect these results.
An FP32 reference checks the baseline and the output mismatch count is
relative to that BF16 baseline. The tile keys denote BLOCK_N x num_warps.

At one row, the second seed gave 8.954 to 6.517 µs (TP4, 16x2 to 16x4)
and 3.098 to 2.690 µs (TP8, 16x2 to 8x1). No elements differed on either
seed for these two cases. TP2's fastest tile differed on both seeds.
Only the TP4 candidate was carried into a separate worker copy. The patch
is a screening artifact with no promotion or deployment authorization.

## Engine test

Use ../qwen4-tp2-6000d/run.sh with the offline SGLang image, XE_ROOT pointing
to the extracted xe-server, worker and evokernels tree, REPEATS=4 and block
argument 8. Choose ordered DEVICES for each TP width. Use an isolated copy
of XE_ROOT with screen-only.patch applied using patch -p1 for the TP4 probe.
The run sequence was TP8, TP4, TP4 probe, TP2. CUDA extension builds were
reused. TP8 started with a cold FlashInfer cache. TP4 and later runs had
access to a persistent cache at the SGLang container path. A cache mount
does not guarantee all input shapes hit. First repeats are included in
the raw data but excluded from the following steady-state medians.
Place the four outputs under tp8, tp4, probe and tp2 in a fresh directory
and run python summarize.py DIRECTORY to reproduce topology.json.

Each run tests concurrency 1 with three prompts and concurrency 8 with
16 prompts. Input and output lengths are 128 and 64 tokens. All tests use
the same seeded workload per tier and repeat. Engine throughput includes
prefill. The separate six-ID greedy prompt checks one sequence only.
The jobs ran sequentially. Per-GPU throughput is the measured rate divided
by TP, not a measurement of simultaneous replicas.

| Variant | C1 tok/s | C8 tok/s | C8 tok/s/GPU | C8 mean TPOT, ms |
|---|---:|---:|---:|---:|
| TP2 | 174.78 | 797.71 | 398.86 | 9.30 |
| TP4 | 227.73 | 1140.15 | 285.04 | 6.41 |
| TP4 probe | 229.07 | 1146.13 | 286.53 | 6.38 |
| TP8 | 264.36 | 1484.67 | 185.58 | 4.92 |

The TP4 probe matched 64/64 greedy IDs against TP4 and moved throughput
by +0.59% and +0.52%. This does not meet the 3% target. No independent
kernel dispatch counter was collected. Both TP2 and TP8 differed from
TP4 at token 2. The configurations kept the engine default PXB BFP mode.
No cause for divergence was established. Cross-TP numbers describe
performance only. No replacement is approved.

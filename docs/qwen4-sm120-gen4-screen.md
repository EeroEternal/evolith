# Qwen4 SM120 Generation 4 screening

The incumbent is [Generation 3](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion),
run `20261220T120134Z-3648377a867b`. The 25-token minus 1-token
single-request profile `20261220T123121Z-38457d8db0df` attributed 27.53%
of kernel time to wide input projection, 17.86% to HyperConnection and
16.76% to MoE. Prior input projection trials had already covered cache
policy, vector width and block size. The next screens tested scheduling
in the other two families.

## Cold component comparisons

The following synthetic component tests used seed 31, 19 alternating
rounds and 30 CUDA Graph replays per arm on one RTX 6000D in the offline
container. Times are median microseconds. All six had zero maximum absolute
difference from Gen3. Every lower bound failed the 1.0300 threshold.

| Family | Change | Gen3 | Trial | Speedup | 99% lower bound |
| --- | --- | ---: | ---: | ---: | ---: |
| HC | Load down weights before staging normalized input | 12.5144 | 12.5101 | 1.0004 | 0.9999 |
| HC | Load both projections before staging | 12.5166 | 12.4814 | 1.0028 | 1.0026 |
| HC | Direct activation reads after grid barrier | 12.5096 | 12.7102 | 0.9842 | 0.9840 |
| MoE | Shared down weights before second grid barrier | 24.3191 | 24.6306 | 0.9873 | 0.9869 |
| MoE | Immediately after barrier | 24.3234 | 24.6434 | 0.9870 | 0.9866 |
| MoE | After activation staging | 24.3277 | 24.3277 | 0.9998 | 0.9993 |

Local run archives `20261220T123450Z-e182e4c163a8` and
`20261220T123750Z-33e08bf07f80` retain the patches and raw measurements.
An earlier MoE setup failed CUDA compilation because the load helper was
scoped to the returning branch (`20261220T123721Z-d5165c5959bb`).

## Output projection and greedy selection

Run `20261220T124632Z-22bc6a665f59` exposed 24 long cuBLAS GEMV calls
(18,517.741 µs) and 24 ATen ArgMaxOps reductions (145.504 µs). The
historical `lm_head_sampling` bucket only counted the former. New
profiles report `lm_head_projection` and `greedy_argmax` separately.
Long GEMV attribution remains a duration heuristic. ArgMaxOps accounts
for the reduction alone, excluding the float cast and sampling overhead.

Diagnostic `20261220T124838Z-3a4960a53289` used the frozen checkpoint's
248,320 × 2,048 BF16 head matrix and one synthetic hidden state. Both
arms included BF16 projection, float conversion and greedy argmax. All
three candidates matched the reference token and passed the numerical
checks. They did not qualify for fresh-seed confirmation.

| GEMV | Stock µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: |
| CG | 785.2032 | 772.0320 | 1.0169 | 1.0166 |
| MLP8 | 782.8341 | 769.6587 | 1.0171 | 1.0168 |
| R1 | 782.7755 | 769.7952 | 1.0169 | 1.0167 |

The projection and sampler remain capability gaps. No model hook was
installed for either family. No Gen4 model pair ran and Gen3 remains the
approved incumbent.

Validation run `20261220T125012Z-06096f244abf` with the split classifier
recorded 24 calls per bucket. The projection took 771.45 µs per step
(13.14% of measured kernel time) and argmax took 6.09 µs (0.10%).

## Gated output projection

The Gen3 profile in `20261220T125012Z-06096f244abf` attributed 12.84%
of measured kernel time to the attention output family. The earlier
[Gen3 screen](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion)
favored four early weight vectors over eight. Run
`20261220T125452Z-a6e1b24ec6ca` compared six new schedules directly
with Gen3, which reads four 16-byte vectors per lane ahead of the gate
and processes eight vectors per batch. The last two variants changed
the batch size or specialized the kernel for GDN and QSA while keeping
the four early reads. The activation barrier and accumulation order
stayed fixed.

Each pair used synthetic tensors in the 30 GDN / 10 QSA layer mix,
19 alternating rounds and 30 graph replays per arm on one RTX 6000D.
The table reports median component times and paired speedups.

| Schedule | Seed | Gen3 µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two early vectors | 31 | 13.9738 | 14.6598 | 0.9532 | 0.9529 |
| Six early vectors | 31 | 13.9812 | 14.0020 | 0.9985 | 0.9982 |
| Twelve early vectors | 31 | 13.9841 | 13.8637 | 1.0087 | 1.0084 |
| Sixteen early vectors | 31 | 13.9823 | 15.4494 | 0.9051 | 0.9048 |
| Four early, four per batch | 31 | 13.9807 | 13.9807 | 1.0000 | 0.9997 |
| Four early, specialized gate | 31 | 13.9826 | 14.2768 | 0.9795 | 0.9791 |

All six passed the compositional checks and matched Gen3 exactly on
the checked outputs. Twelve early vectors had the highest lower bound
(1.0084), below the required 1.0300. None advanced to seed 73 or a
full-model comparison. The archive retains the experimental patch,
per-arm timings, verification reports and CPU replay. Gen3 remains
unchanged after 15 Gen4 screens across four families.

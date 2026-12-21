# Qwen4 SM120 Generation 4 screening

**Gen3 remains the incumbent.** The strongest Gen4 combination reached
185.49 tok/s against 182.66 tok/s for Gen3 on the same RTX 6000D.
The paired gain was 1.61% with a 99% lower bound of 1.47%. All five
64-token greedy sequences matched. The lower bound did not exceed 3%.

The [final timing pairs, token IDs and counters](benchmarks/qwen4-sm120-megakernel-gen4/abba.json)
are in the repository. The [Google Drive evidence archive](https://drive.google.com/drive/folders/10TlHmMvm_PGjwiDFYsHECmt1nMc1gPkN)
includes component timings, GPU profiles, experimental patches and
the Gen3 parent evidence. The experimental policies are archived for
research. No experimental backend is enabled by this report.

## Starting point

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

## Joint QSA input projection

The frozen checkpoint has BF16 query, key and value widths of 8192,
512 and 512. The index projection has 640 rows and reads the same
2048-element input. Run `20261220T131516Z-c783cfb1e583` compared two
stock projections on concurrent streams with a single 9856-row projection
split into views. Weights were joined before timing. This measures the
projections alone. The stock indexer can also overlap its downstream
work with QKV preparation during actual decode.

The synthetic ten-layer test used 19 alternating rounds of 30 CUDA
Graph replays. Both outputs for every layer were checked after replay
against Gen3 and FP64. Inputs and weights were unchanged. The maximum
absolute difference from Gen3 was 0.015625.

| Joint kernel | Seed | Dual stream µs | Joint µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 31 | 33.9104 | 33.6503 | 1.0081 | 1.0073 |
| sm120_gemv_cg | 31 | 33.9243 | 32.3805 | 1.0479 | 1.0470 |
| sm120_gemv_cg | 73 | 33.9475 | 32.3789 | 1.0484 | 1.0478 |
| sm120_gemv_mlp8 | 31 | 33.9445 | 32.1211 | 1.0562 | 1.0506 |
| sm120_gemv_mlp8 | 73 | 33.9362 | 32.1211 | 1.0561 | 1.0503 |

MLP8 had the highest confirmed lower bound. The model trial therefore
tested MLP8 alone against Gen3. Its one combined GEMV increments the
QSA index hardware counter. The separate QSA QKV hook stays inactive.
The combined projection runs before the alternate stream waits. Both
views must be consumed once within the same attention call.

Capture attempt `20261220T131857Z-d7d7e9b7b034` stopped before producing
timings. The indexer slices the hidden state to the valid token count,
so Python object identity failed even on a full-length slice. Retry
`20261220T132102Z-c69b6c46db0a` checks storage identity, offset, shape,
strides and dtype for both consumers.

| Pair | Gen3 tok/s | Joint MLP8 tok/s |
| --- | ---: | ---: |
| AB | 182.66 | 180.46 |
| BA | 182.62 | 180.33 |
| AB | 182.63 | 180.60 |
| BA | 182.84 | 180.49 |
| AB | 182.34 | 180.30 |

All five pairs matched on all 64 greedy tokens. The joint path dispatched
630 times per candidate arm and zero times per incumbent arm. Throughput
medians were 182.63 and 180.46 tok/s respectively for Gen3 and MLP8.
Paired speedup was 0.9879 with a 99% lower bound of 0.9872. The candidate
failed promotion. The fusion moves index preparation behind the entire
joint projection. The trial did not isolate how much of the regression
came from reduced overlap. Future trials should measure index preparation
and QKV preparation together before spending a full-model evaluation.

## Correction to kernel attribution

Trace `20261220T131705Z-dc6b5c32ee7c` found 240 QSA index preparation
kernels immediately following cuBLAS GEMVs on the same stream. During
concurrent QKV projection those GEMVs could exceed 13 µs. The earlier
12.84% gated output estimate included that work. The 24 short GEMVs
followed by grouped RMSNorm were incorrectly counted as index projections.

The profiler now sorts GPU events within each device and stream before
subtracting the one-token trace. It uses the next kernel to distinguish
QSA index preparation, logit softcap and grouped RMSNorm. Adjacency
remains a heuristic. Summed kernel times include concurrent work and
do not measure critical-path latency.

Gen3 validation run `20261220T132252Z-e984c2804892` measured 240 QSA
index projections (2.91%) and 960 gated output projections (9.90%)
over 24 decode steps. The latter count matches the gated projection
hardware counter. The index projection alone fell below the configured
3% family selection floor. GDN recurrence and convolution together
accounted for 3.46% and remain an unsupported optimization target.

## GDN convolution and recurrence

Gen3 trace `20261220T132252Z-e984c2804892` attributed 3.46% of summed
kernel time to these operations. For each of 16 key heads, two value
heads consume the same Q and K history. Each recurrence tile owns
distinct V rows. The fusion trials kept Q/K history updates in the
first kernel and moved only the corresponding V updates into recurrence.
Separate trials kept convolution and recurrence in their original order.
BV is the number of value rows per recurrence program. Stock uses 32.

These are offline synthetic component tests on one RTX 6000D. Each arm
cycled through 64 independent BF16 width-four convolution histories and
FP32 recurrent matrices. The active state footprint exceeded L2. The
first step used an independent FP64 output reference. After the first
step and again after graph replay, each candidate had to match stock
exactly on output, Z/B/A, both state tensors and the untouched slot.
The synthetic test uses a single valid request and contiguous history.
It does not establish support for padding, other layouts or batching.
Times are medians over 19 paired rounds of 30 replays per arm.

Run `20261220T132805Z-a63dd2c6de89` screened tile sizes and V fusion.

| Variant | Seed | Gen3 µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate, BV16 | 31 | 8.6558 | 8.9062 | 0.9719 | 0.9718 |
| Fuse V, BV16 | 31 | 8.6621 | 8.4669 | 1.0230 | 1.0228 |
| Fuse V, BV32 | 31 | 8.6609 | 9.1520 | 0.9465 | 0.9458 |
| Separate, BV8 | 31 | 8.6579 | 7.2579 | 1.1930 | 1.1921 |
| Separate, BV8 | 73 | 8.6616 | 7.2622 | 1.1924 | 1.1918 |
| Fuse V, BV8 | 31 | 8.6578 | 7.8185 | 1.1076 | 1.1070 |
| Fuse V, BV8 | 73 | 8.6611 | 7.8108 | 1.1091 | 1.1086 |

Run `20261220T133049Z-4f7e9b2805ac` used a hardware dispatch counter in each candidate.
Views take Z/B/A directly from the input projections. All use BV8.

| Variant | Seed | Gen3 µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate | 31 | 8.6643 | 7.3068 | 1.1859 | 1.1854 |
| Separate | 73 | 8.6643 | 7.3120 | 1.1851 | 1.1847 |
| Separate with views | 31 | 8.6664 | 7.0158 | 1.2348 | 1.2344 |
| Separate with views | 73 | 8.6664 | 7.0040 | 1.2373 | 1.2370 |
| Fuse V with views | 31 | 8.6589 | 7.4538 | 1.1617 | 1.1610 |
| Fuse V with views | 73 | 8.6667 | 7.4542 | 1.1627 | 1.1619 |

The separate BV8 implementation with views had the highest confirmed
lower bound. It uses a 128-channel Conv1D block and reads Z/B/A from
the original projections. The recurrent kernel uses 512 programs for
the measured geometry, compared with 128 at BV32. The counter increments
in the convolution kernel. The component comparison includes both
convolution and recurrence.

### Frozen-model comparison against Gen3

Run `20261220T133312Z-a6bb762344e1` used the same single-request
64-token greedy decode on one RTX 6000D with SGLang v0.5.23.

| Order | Gen3 tok/s | Separate BV8 with views tok/s |
| --- | ---: | ---: |
| AB | 182.64 | 183.71 |
| BA | 182.80 | 183.64 |
| AB | 182.60 | 183.70 |
| BA | 182.58 | 183.44 |
| AB | 182.56 | 183.63 |

All five token sequences matched exactly. The new convolution path
dispatched 1,890 times per candidate arm and zero times per Gen3 arm.
Medians rose from 182.60 to 183.64 tok/s. Paired speedup was 1.0058
with a 99% lower bound of 1.0046, below the required 1.0300.
The isolated patch remains a candidate for composition. Gen3 remains
the approved incumbent. No GDN state backend was enabled in the
production policy or added to the controller's automatic search.

## HyperConnection weight reads before the first grid barrier

Gen3 trace `20261220T132252Z-e984c2804892` attributed 17.87% of kernel
time to HyperConnection. Earlier staging trials moved reads within the
interval between the two grid barriers. Run `20261220T161229Z-4a01b4046bde`
moved immutable weight reads ahead of the first barrier. Four of 128 CTAs
produce normalized residuals. Unless indicated, only the other 124 CTAs
issued early loads or L2 prefetches. All normalized residual reads still
followed the first grid barrier and activation reads followed the second.

The synthetic 64-layer comparison used one RTX 6000D, 19 alternating
rounds and 30 CUDA Graph replays per arm. Each candidate was measured
against Gen3 with the stock GDN state backend. Times are median µs.

| Early reads | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 31 | 12.4728 | 13.1273 | 0.9501 | 0.9499 |
| Down and up | 31 | 12.4707 | 13.2222 | 0.9433 | 0.9430 |
| Down, all CTAs | 31 | 12.4659 | 12.8388 | 0.9710 | 0.9708 |
| L2 prefetch down | 31 | 12.4649 | 12.4382 | 1.0022 | 1.0018 |
| L2 prefetch down and up | 31 | 12.4679 | 12.5275 | 0.9953 | 0.9951 |
| Up | 31 | 12.4659 | 13.8158 | 0.9022 | 0.9021 |

All six passed the compositional checks and matched the checked Gen3
output exactly. No lower bound exceeded 1.0300. The GDN state candidate
therefore remained separate from these schedules.

## Routed NVFP4 weight loads

The same Gen3 trace attributed 16.76% of summed kernel time to the MoE
sublayer. Earlier trials moved shared-expert reads. This screen targeted
the routed experts. Each warp consumes two expert down projections,
with two asynchronous copies of 256 input channels per expert. The
early schedules start those copies after the gate/up copies drain and
before the activation barrier. Only immutable weights move across
the barrier. A separate schedule doubles the gate/up copy pipeline
from two stages to four. Each warp waits for each tile before reading it.

Run `20261220T161624Z-6ffed78219e7` used the 16-layer synthetic MoE
benchmark on one RTX 6000D, 19 alternating rounds and 30 CUDA Graph
replays per arm. Times are median µs against Gen3 with stock GDN state.

| Schedule | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early first down tile pair | 31 | 24.2849 | 24.1427 | 1.0060 | 1.0054 |
| Early both down tile pairs | 31 | 24.2915 | 24.0972 | 1.0081 | 1.0079 |
| Four-stage gate/up | 31 | 24.2893 | 25.3758 | 0.9572 | 0.9567 |
| Four-stage gate/up and both down pairs early | 31 | 24.2868 | 24.7287 | 0.9825 | 0.9821 |

All four passed compositional checks and matched the checked output
exactly. Four stages regressed, so run `20261220T161916Z-89040a5d29ba`
kept two gate/up stages and tested early down scale factors and expert
multipliers. The second variant also issued both down weight tile
pairs early. The same component protocol and Gen3 reference apply.

| Early loads | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scales only | 31 | 24.2924 | 24.2245 | 1.0028 | 1.0024 |
| Scales and down weights | 31 | 24.2985 | 23.8029 | 1.0207 | 1.0198 |

Early scales and weights together had a higher lower bound than
either alone. Run `20261220T162111Z-a088117f004b` used the remaining
search and confirmation allowance to test that schedule with the
gate/up loop fully unrolled. The incumbent kept the original loop.

| Schedule | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early scales and weights, unrolled gate/up | 31 | 24.3084 | 23.7026 | 1.0256 | 1.0247 |

The unrolled schedule had the highest paired speedup of all seven
routed MoE variants. Its 99% lower bound was 1.0247, below 1.0300.
All thirteen HC and MoE trials matched the checked Gen3 output exactly.
None advanced to seed 73. One evaluation remained, insufficient to
reserve both search and confirmation for another candidate. No combined
model pair ran. The approved policy remains Gen3.

## Gate/up scales and pipeline completion

Run `20261220T162636Z-bcff0d51caad` built on the prior unrolled
schedule. Every comparison used Gen3 directly, including its stock
GDN recurrence. The early scale reads precede the first gate/up tile
wait. The drain variant omits the final zero-byte source copy and
waits for all outstanding copies before consuming the last tile.
The shared expert variant unrolls the four-row loop on the 24 shared
expert CTAs. The combined variant applies all three changes.

The synthetic 16-layer MoE benchmark ran on one RTX 6000D with
19 alternating rounds of 30 CUDA Graph replays per arm. Times are
median µs. Speedups and bounds use the paired samples.

| Schedule | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read all 32 scale words early | 31 | 24.2743 | 23.7581 | 1.0218 | 1.0208 |
| Read first eight scale words early | 31 | 24.2914 | 23.6891 | 1.0253 | 1.0245 |
| Drain without zero fill | 31 | 24.2885 | 23.8114 | 1.0200 | 1.0196 |
| Unroll shared expert loop | 31 | 24.2935 | 23.7111 | 1.0245 | 1.0239 |
| All 32, drain and shared unroll | 31 | 24.2977 | 23.8157 | 1.0204 | 1.0195 |

All five schedules matched the checked Gen3 output exactly. None
passed the seed 31 threshold. The next run retained the earlier
unrolled gate/up schedule and changed the work split at routing.

## Parallel input staging during expert selection

Run `20261220T162930Z-02aa20b696fd` left the packed router on warp 0.
Warps 1 and 2 each staged 128 quantized input words. Warp 3 staged
128 scale bytes. Every consumer still waits at the CTA barrier. The
vector schedule copies 16 bytes per input lane and four bytes per
scale lane. Two further variants either keep selected weights in
registers until normalization or read router logits as float4 vectors.
All comparisons used the same synthetic MoE protocol against Gen3.

| Schedule | Seed | Gen3 | Trial | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar copies | 31 | 24.3083 | 23.8825 | 1.0173 | 1.0171 |
| Vector copies | 31 | 24.2863 | 23.8754 | 1.0171 | 1.0167 |
| Vector copies and register weights | 31 | 24.2893 | 23.8606 | 1.0181 | 1.0176 |
| Vector copies and vector logit reads | 31 | 24.2967 | 23.8664 | 1.0181 | 1.0175 |

All four variants matched the checked Gen3 output exactly and failed
the speed threshold. The register variant was fastest by paired ratio.

## Shared expert L2 prefetch

Run `20261220T163208Z-e356aa381caf` used the prior unrolled gate/up
loop without changing the routing work split. Each of 128 threads in
a routed CTA issues one L2 prefetch hint for a distinct 128-byte line
in its 16-row shared expert down projection. The 24 shared expert
CTAs do not execute this code. These hints leave the actual reads,
activation dependencies and synchronization intact. The benchmark
uses the same Gen3 reference, synthetic MoE workload and timing protocol.

| Prefetch point | Seed | Gen3 µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before route barrier | 31 | 24.2947 | 23.3186 | 1.0420 | 1.0417 |
| Before route barrier | 73 | 24.2845 | 23.3099 | 1.0422 | 1.0415 |
| After first gate/up copies | 31 | 24.2752 | 24.1613 | 1.0044 | 1.0041 |
| After down scale reads | 31 | 24.2844 | 23.1908 | 1.0472 | 1.0470 |
| After down scale reads | 73 | 24.2970 | 23.1906 | 1.0480 | 1.0467 |

Both the route and down prefetch points passed both seeds. The down
variant had the higher confirmation lower bound. All twelve candidates
in the three screens above matched the checked output exactly.
Two fresh-seed confirmations brought the total to 14 evaluations.

### Joint MoE and GDN comparison

Run `20261220T163454Z-927046f0e02c` paired `sm120_megamoe_shl2_down`
with the separate BV8 GDN implementation using Z/B/A views from
`20261220T133312Z-a6bb762344e1`. Both arms used the frozen Qwen4
checkpoint, one RTX 6000D and SGLang v0.5.23. The comparison measures
the combination against Gen3. It does not isolate the effect of the
MoE change alone.

| Order | Gen3 tok/s | MoE and GDN tok/s |
| --- | ---: | ---: |
| AB | 182.66 | 185.71 |
| BA | 182.55 | 185.49 |
| AB | 182.68 | 185.40 |
| BA | 182.77 | 185.45 |
| AB | 182.48 | 185.59 |

All five pairs matched all 64 token IDs. Both arms recorded 2,520
MegaMoE calls per pair. This counter is shared by the MoE schedules.
The GDN candidate counter recorded 1,890 calls per candidate arm and
zero per Gen3 arm. Median throughput was 182.66 tok/s for Gen3 and
185.49 tok/s for the combination. Paired speedup was 1.0161 with
a 99% lower bound of 1.0147.
The combination fell short of the 1.0300 admission threshold. Gen3
remains the approved incumbent. The remote worker matched the archived
screen worker byte for byte. The policy selects mode 4, which maps to
the packed kernel with the late L2 prefetch. The shared counter alone
cannot independently identify that specialization.

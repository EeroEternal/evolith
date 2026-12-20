# Qwen4-35B-A3B single-GPU SM120 megakernel evolution, 2026-12-17

## Outcome

Run `20261217T121228Z-40e935e89d69` executed two observation-driven evolution
cycles on a single idle **NVIDIA RTX 6000D** (`SM120` Blackwell GB202, 156 SMs,
84 GB GDDR7, `p3` GPU 0) inside the offline container
`harbor.cloud.com/sglang/sglang:v0.5.23` (`--network=none --ipc=private --shm-size=16g`)
with the 33-shard `Qwen4-35B-A3B` checkpoint mounted read-only (`:ro`) under
SGLang's online `modelopt_fp4` (NVFP4) quantization (25.38 GB model weight VRAM
footprint, compatible with both 84 GB RTX 6000D and 32 GB RTX 5090).

Every persistent megakernel candidate was gated first by the compositional
task-permission checker (`evolith.lab.megaverify`), then by DRAM-cold CUDA-Graph
paired microbenchmarks (`seed=31` search + mandatory `seed=73` confirmation with
magnitude-sensitive relative-L2, max-abs, norm-ratio, and cosine checks against
both the incumbent and an independent FP64 reference), and finally by five
alternating AB/BA full-model 64-token CUDA-Graph decode pairs on frozen
quantized weights under the unchanged `decide()` gate (`99%` one-sided bootstrap
lower bound `> 1.03`, `CV <= 0.10`, exact 64-token greedy agreement, and
per-pair incumbent + candidate hardware dispatch counter verification):

- **Promoted policy (`approved-qwen4-megakernel-policy.json`):**
  `{"version": 1, "moe_backend": "sm120_megamoe_persistent", "hc_backend": "sm120_hc_fused_persistent", "wide_gemv_backend": "stock_cublas"}`
- **Full-model single-GPU decode throughput:** **`139.32 tok/s` $\rightarrow$
  `173.86 tok/s`** median (`7.178 ms/tok` $\rightarrow$ `5.752 ms/tok`, peak
  `174.46 tok/s`)
- **End-to-end paired speedup:** **`1.2489×` (`+24.89%`)**, 99% bootstrap lower
  bound **`1.2439`** (`> 1.0300`), CV **`0.117%`** (incumbent) and **`0.229%`**
  (candidate), **`64/64` greedy tokens identical across all 5 AB/BA pairs**
- **Rejected trials preserved:** both `gdn_wide_inproj` streaming BF16 GEMV
  candidates (`sm120_gemv_r1` at `1.0318×`, 99% LB `1.0291 <= 1.0300`;
  `sm120_gemv_r2` at `1.0282×`, 99% LB `1.0259 <= 1.0300`) were rejected by the
  component gate and archived in `results/runs.sqlite3`. Nothing was installed
  into any persistent service.

## Compositional MegaVerify task-permission gate

`src/evolith/lab/megaverify.py` adapts compositional task decomposition
(inspired by MLC MegaVerify) into Evolith's trusted pre-execution verification
layer:

- Decomposes a persistent megakernel into discrete tasks connected by explicit
  `give` / `take` permission transfers over rational (`Fraction`) buffer slices
  in `READ`, `WRITE` (exclusive `1`), or commutative `ATOMIC_ADD` modes.
- Verifies intra-task temporal bounds (no access before `take` or after `give`,
  no mutation of immutable inputs), inter-task permission conservation,
  wait-for DAG deadlock freedom, monotonic grid-barrier epoch safety (rejecting
  unsafe last-CTA `store(..., 0)` counter resets under CUDA Graph replay), and
  numerical equivalence against an independent FP64 reference.
- Both promoted `SM120` megakernels passed compositional verification before
  spending any GPU evaluation budget:
  - `sm120_qwen4_megamoe_kernel`: 24 task instances, 2 monotonic `GRID_BARRIER`
    contracts, 4,753 traced memory accesses, `max_abs_error = 4.34e-19`.
  - `sm120_hc_combine_norm_mix_kernel`: 24 task instances, 2 monotonic
    `GRID_BARRIER` contracts, 5,024 traced memory accesses,
    `max_abs_error = 4.44e-16`.

## Workload observation across cycles (24-token scheduler CUDA trace)

Cycle 1 automatically re-observed the newly promoted `moe+hc` incumbent rather
than re-measuring the original native baseline. Replacing 13 per-layer MoE
kernels with `sm120_qwen4_megamoe_kernel` (`920` hardware decode launches =
`23 × 40`) and 3 per-transition HyperConnection kernels with
`sm120_hc_combine_norm_mix_kernel` (`1,863` hardware decode launches =
`23 × 81`) cut total traced kernel launches by **54.9%** (`28,410` $\rightarrow$
`12,816`, including unpatched prefill kernels):

| Operator family | Supported | Cycle 0 calls | Cycle 0 (µs / share) | Cycle 1 calls | Cycle 1 (µs / share) |
| --- | --- | ---: | ---: | ---: | ---: |
| `moe_sublayer` | yes | 13,557 | 104,862.6 / 51.67% | 2,517 | 68,808.4 / 44.14% |
| `gdn_wide_inproj` | yes | 1,196 | 38,650.3 / 19.04% | 1,196 | 39,424.0 / 25.29% |
| `hyperconnection` | yes | 5,799 | 35,906.0 / 17.69% | 2,165 | 25,599.0 / 16.42% |
| `qsa_sparse_attn_indexer` | no (`capability_gap`) | 1,463 | 8,866.8 / 4.37% | 1,463 | 8,312.9 / 5.33% |
| `other_runtime_ops` | no (`capability_gap`) | 4,181 | 8,113.5 / 4.00% | 3,261 | 7,293.7 / 4.68% |
| `gdn_recurrence_conv` | no (`capability_gap`) | 2,190 | 6,486.1 / 3.20% | 2,190 | 6,379.1 / 4.09% |
| `ple_ngram_lookup` | no (`capability_gap`) | 24 | 79.0 / 0.04% | 24 | 78.5 / 0.05% |
| **Total** | — | **28,410** | **202,964.4 / 100%** | **12,816** | **155,895.6 / 100%** |

## DRAM-cold CUDA-Graph component trials (19 rounds × 30 iterations)

Each microbenchmark rotates weights exceeding RTX 6000D's L2 cache (`2.7 GB`
across `6 × 256` MoE experts, `258 MB` across `32` HyperConnection layers,
`809 MB` across `16` `12352 × 2048` BF16 projections):

| Cycle | Family | Candidate | Stage | Max diff vs inc | Incumbent med (µs) | Candidate med (µs) | Speedup | 99% LB | Result |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `moe_sublayer` | `sm120_megamoe_persistent` | `seed=31` | `0.015625` | 93.26 | 20.54 | 4.540× | 4.534 | passed |
| 0 | `moe_sublayer` | `sm120_megamoe_persistent` | `seed=73` | `0.015625` | 92.81 | 20.30 | 4.571× | 4.569 | confirmed |
| 0 | `gdn_wide_inproj` | `sm120_gemv_r1` | `seed=31` | `0.001953` | 40.66 | 39.42 | 1.032× | 1.029 | rejected (`LB <= 1.03`) |
| 0 | `gdn_wide_inproj` | `sm120_gemv_r2` | `seed=31` | `0.001953` | 40.65 | 39.55 | 1.028× | 1.026 | rejected (`LB <= 1.03`) |
| 0 | `hyperconnection` | `sm120_hc_fused_persistent` | `seed=31` | `0.000000` | 18.67 | 12.64 | 1.477× | 1.472 | passed |
| 0 | `hyperconnection` | `sm120_hc_fused_persistent` | `seed=73` | `0.000000` | 18.67 | 12.62 | 1.478× | 1.472 | confirmed |
| 1 | `moe_sublayer` | `stock_cutlass` (vs promoted) | `seed=31` | `0.015625` | 20.54 | 93.14 | 0.221× | 0.220 | rejected |
| 1 | `gdn_wide_inproj` | `sm120_gemv_r1` (vs promoted) | `seed=31` | `0.001953` | 40.65 | 39.43 | 1.031× | 1.029 | rejected (`LB <= 1.03`) |
| 1 | `gdn_wide_inproj` | `sm120_gemv_r2` (vs promoted) | `seed=31` | `0.001953` | 40.65 | 39.53 | 1.028× | 1.026 | rejected (`LB <= 1.03`) |
| 1 | `hyperconnection` | `stock_3kernel` (vs promoted) | `seed=31` | `0.000000` | 12.62 | 18.66 | 0.677× | 0.676 | rejected |

*(On all 40 loaded `Qwen4-35B-A3B` MoE layers, `sm120_qwen4_megamoe_kernel`
matched `Qwen2MoeSparseMoeBlock.forward` bitwise on `99.988%` of `655,360`
tested elements and `100.000%` on Layer 0; the `0.015625` component diff reflects
`cmd_micro`'s eager `torch.sigmoid(F.linear(...))` BF16 intermediate cast versus
SGLang's FP32 `_fused_gate_sigmoid_mul_add_kernel`.)*

## Full-model 5-pair AB/BA CUDA-Graph gate (64 greedy tokens)

Both arms executed inside a single `sgl.Engine` process on identical frozen
`modelopt_fp4` weights (`disable_radix_cache=True`), recapturing the `bs=1`
decode CUDA Graph on each untimed arm switch (`5` recaptures recorded) and
counting actual GPU hardware kernel executions via device `atomicAdd` counters
(`2,520` `megamoe` + `5,103` `hc_fused` launches per 64-token candidate trial):

| Pair | Order | Stock decode (s) | Stock (tok/s) | Megakernel decode (s) | Megakernel (tok/s) | 64-token match |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | AB | 0.453060 | 139.05 | 0.362364 | 173.86 | yes (`64/64`) |
| 1 | BA | 0.451839 | 139.43 | 0.361113 | 174.46 | yes (`64/64`) |
| 2 | AB | 0.452479 | 139.23 | 0.363037 | 173.54 | yes (`64/64`) |
| 3 | BA | 0.451756 | 139.46 | 0.363179 | 173.47 | yes (`64/64`) |
| 4 | AB | 0.452192 | 139.32 | 0.362080 | 173.99 | yes (`64/64`) |

## Measurement limits and capability boundaries

- **Single-request `bs=1` decode scope:** `sm120_qwen4_megamoe_kernel` and
  `sm120_hc_combine_norm_mix_kernel` target `M=1` decode (`hidden_states.shape
  == (1, 2048)`, BF16). Prefill and `bs > 1` batches fall back cleanly to
  SGLang's stock kernels.
- **Baseline `_hc_mix_persistent_kernel` non-determinism on high-entropy
  prompts:** SGLang `0.5.23`'s stock `_hc_mix_persistent_kernel`
  (`hc_mix.py:165`) accumulates its `8192 -> 256` projection via unordered
  `tl.atomic_add(..., sem="relaxed", scope="gpu")` across 156 CTAs (and resets
  its barrier counters via a non-monotonic last-CTA store), while enabling
  `enable_deterministic_inference=True` globally fails in FlashInfer's
  `qsa_fast_topk` on `SM120` (100 KiB vs 128 KiB shared memory). On open-ended
  prose prompts with near-tied logits, the stock baseline itself varies across
  replays, whereas our `MegaVerify`-checked `SM120` megakernel policy eliminates
  unordered device atomics and is bitwise self-deterministic across replays.
### Remaining bottlenecks after Generation-1

Cycle 1 observation of Generation-1 showed `moe_sublayer`, `gdn_wide_inproj`
(`25.29%`, where cuBLAS already achieves ~80% of RTX 6000D's 1,568 GB/s GDDR7
bandwidth), `hyperconnection`, `attn_gated_outproj`, and unsupported
`lm_head_sampling` / `qsa_sparse_attn_indexer` / `gdn_recurrence_conv` as the
next targets.

---

## Generation-2 continuation (`20261218T003711Z-7fb1be400f43`, parent `20261217T121228Z-40e935e89d69`)

Starting directly from Generation-1's `approved-qwen4-megakernel-policy.json`
(`--initial-policy-path` + `--parent-run 20261217T121228Z-40e935e89d69`),
Generation-2 replaced mixed prefill+decode observation with a pure-decode
differential CUDA-Graph kernel profile (`(25-tok - 1-tok)`), expanded
`SUPPORTED_QWEN4_FAMILIES` from 3 to 5 (`attn_gated_outproj` and
`qsa_index_proj`), and evolved three next-generation `SM120` persistent/fused
megakernels gated by extended `MegaVerify` contracts:

- `sm120_qwen4_megamoe_asymmetric_kernel` (`152` CTAs = `128` routed CTAs on a
  monotonic sub-grid `GRID_BARRIER` + `24` dedicated shared-expert CTAs
  computing `75%` of `w_sh_gate_up` concurrently with NVFP4 `FC1` before joining
  at an asymmetric `SPLIT_JOIN` `target_152` barrier): `26` task instances,
  `2` contracts, `8,633` traced accesses, `max_abs_error = 1.73e-18`.
- `sm120_hc_2bar_kernel` (`128` CTAs eliminating `barriers[0]` via intra-CTA
  `MLP=4` Combine+RMSNorm before `2`-barrier cross-CTA `Mix`): `20` task
  instances, `2` contracts, `5,024` traced accesses, `max_abs_error = 4.44e-16`.
- `sm120_gated_outproj_v2_kernel` (`256` CTAs fusing GDN `RMSNormGated +
  out_proj` and QSA `fused_sigmoid_mul + o_proj` `[2048 × 4096]` in shared
  memory with zero intermediate global write): `12` task instances, `1`
  intra-CTA `SPLIT_JOIN` contract, `1,200` traced accesses,
  `max_abs_error = 6.94e-17`.

### Archived failed trial caught by 64-token greedy parity (`20261217T154307Z-b39fecf97e76`)

In initial Generation-2 run `20261217T154307Z-b39fecf97e76`, the composed
3-family candidate passed the `> 1.03` timing gate (`1.0337×`, `99%` LB
`1.0312`), **but was rejected by the 64-token greedy parity gate**
(`tokens_identical: false`), which caught a shared-memory write-after-read race
on `s_reduce[0]` inside `sm120_hc_2bar_kernel` (`tid == 0` overwrote
`s_reduce[0]` before Warps `1..7` read the broadcast scalar). Fixing scalar
broadcasts (`s_gate_val`, `s_inv_rms_val`) and adding explicit `.gpu`-scope
producer fences before cross-CTA barriers eliminated the race while preserving
the rejected run in `results/runs.sqlite3`.

### Generation-2 pure-decode differential observation (24 decode tokens)

| Operator family | Supported | Gen-2 Cycle 0 calls | Gen-2 Cycle 0 (µs / share) | Gen-2 Cycle 1 calls | Gen-2 Cycle 1 (µs / share) |
| --- | --- | ---: | ---: | ---: | ---: |
| `gdn_wide_inproj` | yes | 984 | 39,423.4 / 26.60% | 984 | 39,909.5 / 27.66% |
| `hyperconnection` | yes | 2,088 | 26,840.7 / 18.11% | 2,088 | 24,750.2 / 17.15% |
| `moe_sublayer` | yes | 960 | 26,111.1 / 17.62% | 960 | 24,544.2 / 17.01% |
| `attn_gated_outproj` | yes | 2,160 | 20,898.1 / 14.10% | 1,200 | 19,953.9 / 13.83% |
| `lm_head_sampling` | no (`capability_gap`) | 24 | 18,557.3 / 12.52% | 24 | 18,521.2 / 12.84% |
| `qsa_sparse_attn_indexer` | no (`capability_gap`) | 1,704 | 8,764.9 / 5.91% | 1,704 | 9,022.7 / 6.25% |
| `gdn_recurrence_conv` | no (`capability_gap`) | 1,440 | 4,910.3 / 3.31% | 1,440 | 4,870.9 / 3.38% |
| `other_runtime_ops` | no (`capability_gap`) | 1,441 | 2,389.8 / 1.61% | 1,441 | 2,416.7 / 1.67% |
| `qsa_index_proj` | yes | 24 | 232.5 / 0.16% | 24 | 238.7 / 0.17% |
| `ple_ngram_lookup` | no (`capability_gap`) | 24 | 69.6 / 0.05% | 24 | 72.4 / 0.05% |
| **Total (24 pure-decode steps)** | — | **10,849** | **148,197.7 / 100%** | **9,889** | **144,300.2 / 100%** |

### Generation-2 DRAM-cold component trials (`20261218T003711Z-7fb1be400f43`)

*(MoE microbenchmarks in Generation-2 rotate 40 distinct 8-expert routing tables
across `2.74 GB` of weights so routed expert sets do not repeat inside L2.)*

| Cycle | Family | Candidate (vs current incumbent) | Stage | Max diff | Inc med (µs) | Cand med (µs) | Speedup | 99% LB | Result |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `gdn_wide_inproj` | `sm120_gemv_mlp8` | `seed=31` | `0.001953` | 40.64 | 39.42 | 1.031× | 1.028 | rejected (`LB <= 1.03`) |
| 0 | `gdn_wide_inproj` | `sm120_gemv_r1` | `seed=31` | `0.001953` | 40.64 | 39.38 | 1.032× | 1.029 | rejected (`LB <= 1.03`) |
| 0 | `gdn_wide_inproj` | `sm120_gemv_r2` | `seed=31` | `0.001953` | 40.63 | 39.52 | 1.028× | 1.026 | rejected (`LB <= 1.03`) |
| 0 | `hyperconnection` | `sm120_hc_2bar_persistent` | `seed=31` | `0.000000` | 13.01 | 12.16 | 1.069× | 1.069 | passed |
| 0 | `hyperconnection` | `sm120_hc_2bar_persistent` | `seed=73` | `0.000000` | 12.99 | 12.15 | 1.070× | 1.069 | confirmed |
| 0 | `moe_sublayer` | `sm120_megamoe_asymmetric` | `seed=31` | `0.000000` | 26.12 | 25.26 | 1.034× | 1.034 | passed |
| 0 | `moe_sublayer` | `sm120_megamoe_asymmetric` | `seed=73` | `0.000000` | 26.14 | 25.27 | 1.035× | 1.034 | confirmed |
| 0 | `attn_gated_outproj` | `sm120_gated_outproj_v2` | `seed=31` | `0.000000` | 17.35 | 15.64 | 1.109× | 1.106 | passed |
| 0 | `attn_gated_outproj` | `sm120_gated_outproj_v2` | `seed=73` | `0.000004` | 17.35 | 15.65 | 1.108× | 1.106 | confirmed |
| 0 | `qsa_index_proj` | `sm120_qsa_index_gemv` | `seed=31` | `0.000000` | 3.90 | 3.78 | 1.032× | 1.031 | passed |
| 0 | `qsa_index_proj` | `sm120_qsa_index_gemv` | `seed=73` | `0.000000` | 3.90 | 3.78 | 1.031× | 1.030 | rejected (`1.0299 <= 1.03`) |

*(Note how mandatory `seed=73` confirmation filtered out `qsa_index_proj` at
`99% LB = 1.0299 <= 1.0300` after `seed=31` narrowly passed at `1.0309`.)*

### Generation-2 full-model 5-pair AB/BA gate vs Generation-1 incumbent

- **Promoted Generation-2 policy (`results/20261218T003711Z-7fb1be400f43/approved-qwen4-megakernel-policy.json`):**
  `{"version": 1, "moe_backend": "sm120_megamoe_asymmetric", "hc_backend": "sm120_hc_2bar_persistent", "wide_gemv_backend": "stock_cublas", "gated_outproj_backend": "sm120_gated_outproj_v2", "qsa_index_backend": "stock_cublas"}`
- **Paired decode throughput vs Generation-1 incumbent:** **`172.67 tok/s`
  $\rightarrow$ `177.94 tok/s`** median (peak **`178.14 tok/s`**, cumulative
  **`~1.287×` / `+28.7%`** over stock SGLang `139.32 tok/s`)
- **Paired speedup vs Generation-1 incumbent:** **`1.0306×` (`+3.06%`)**, 99%
  bootstrap lower bound **`1.0302` (`> 1.0300`)**, CV **`0.065%`** (Gen-1
  incumbent) and **`0.076%`** (Gen-2 candidate), **`64/64` greedy tokens
  identical across all 5 AB/BA pairs**, hardware counters `megamoe = 2,520`,
  `hc_fused = 5,103`, `gated_outproj = 2,520`:

| Pair | Order | Gen-1 incumbent (s) | Gen-1 (tok/s) | Gen-2 megakernel (s) | Gen-2 (tok/s) | 64-token match |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | AB | 0.364567 | 172.81 | 0.353879 | 178.03 | yes (`64/64`) |
| 1 | BA | 0.364834 | 172.68 | 0.353647 | 178.14 | yes (`64/64`) |
| 2 | AB | 0.365057 | 172.58 | 0.354230 | 177.85 | yes (`64/64`) |
| 3 | BA | 0.364853 | 172.67 | 0.354044 | 177.94 | yes (`64/64`) |
| 4 | AB | 0.365192 | 172.51 | 0.354311 | 177.81 | yes (`64/64`) |

## Generation 3 experiments (December 20)

Parent policy `20261218T003711Z-7fb1be400f43` ran on one RTX 6000D in the
offline SGLang v0.5.23 container. The 25-token minus 1-token trace
`20261220T084338Z-7fd409370753` recorded 960 MegaMoE, 1,944 fused HC and
960 gated projection dispatches with zero graph recaptures. Wide input
projection accounted for 27.37% of kernel time, HC for 17.94% and MoE for
17.30%. All three previous wide GEMV variants lost to cuBLAS, so the next
experiments targeted HC. The LM head (12.71%) remains outside this search.

The Gen2 profile log includes TileLang warnings about concurrent writes to
`Logits`. Their effect is unresolved. The isolated HC tests use generated
inputs and do not exercise that logits path. Profiling throughput is excluded
from promotion evidence.

Each focused trial used the two-barrier permission model and the controller's
paired cold-weight CUDA Graph measurement on 64 layers, 19 rounds of 30
replays. The table gives median microseconds per call and the paired 99%
bootstrap lower bound. Each run directory retains its worker source,
candidate policy, permission reports and measurements.

| Run | Weight schedule | Seed | Gen2 µs | Trial µs | Lower bound | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `20261220T084723Z-df423e05f1e1` | L2 hints for down weights | 31 | 12.9043 | 13.0355 | 0.9889 | Reject |
| `20261220T084857Z-2bbd109947e4` | Load half the down weights before barrier 1 | 31 | 12.9054 | 13.0441 | 0.9891 | Reject |
| `20261220T085031Z-663951c1341b` | Load all up weights alongside down projection | 31 | 12.9128 | 12.6099 | 1.0236 | Reject |
| `20261220T085150Z-a3c5458dd816` | Load half the up weights alongside down projection | 31 | 12.9053 | 12.8244 | 1.0061 | Reject |

All four trials passed component correctness on seed 31 with zero maximum
absolute difference from Gen2 and 0.006022 against FP64. The strongest
schedule gained 2.40% on HC. Its lower bound of 1.0236 fell short of the
required 1.0300, so no trial proceeded to seed 73 or model AB/BA. Gen2
remains the incumbent. Local `results/<run>/experiment.patch` files preserve
each schedule separately against the original Gen2 workspace. No rejected
schedule was added to the default search.

### MegaMoE routing and down projection

The same Gen2 trace attributed 17.30% of kernel time to MoE. In SGLang's
Qwen4 decode path, the attention result passes through HC combine,
normalization and mixing before it reaches MoE. These experiments keep
that dependency and optimize the existing asymmetric MoE kernel.

Run `20261220T091215Z-5fd004dd23ce` used a packed integer key for each
BF16-rounded router logit and its expert ID. Warp-wide maximum reduction
selects the winner, with signed zeros treated equally and smaller expert IDs
winning ties. The original softmax and selected-weight normalization remain
in place. A separate ordering check covered 65,280 finite BF16 encodings.
A GPU harness extracted the two routing branches and compared 4,096
synthetic input vectors against a stable CPU sort and the Gen2 GPU branch.
All IDs agreed and the normalized weights were bitwise equal.

The cold-weight MoE component took 25.8893 → 24.3021 µs (seed 31) and
25.8765 → 24.2947 µs (seed 73). Both trials had zero maximum absolute
difference from Gen2. Five alternating model pairs gave median throughput
175.50 → 177.47 tok/s. The paired speedup was 1.0104× with a 99% lower
bound of 1.0099. All five 64-token sequences and dispatch checks passed.
The throughput gate rejected this candidate. Medians are local to this
pairing and should not be compared directly to the December 18 run.

Run `20261220T091542Z-c449ba0a2e18` paired the packed router with four
warp-private NVFP4 tiles, issuing both expert down-projection reads before
the first matrix multiply. Against Gen2, the component took 25.8935 →
24.4087 µs (seed 31) and 25.8946 → 24.4107 µs (seed 73), again with zero
maximum absolute difference. The five model pairs passed token and dispatch
checks at 175.43 → 177.21 median tok/s. The paired speedup was 1.0112×
with a 99% lower bound of 1.0087. This also failed the 1.0300 gate.

Only the packed router remains available for search from the asymmetric
backend. It had the stronger component result on both seeds and used two
shared-memory tiles per warp. The paired model results do not establish a
winner between the two schedules. Neither supersedes Gen2. The controller
must measure the packed router again before composing it with other changes.

### Gen3 combined search on December 20

Run `20261220T092219Z-7d6e16b3dbba` started from approved Gen2
`20261218T003711Z-7fb1be400f43`. The controller profiled a fresh
25-token minus 1-token trace and selected GDN wide projection (27.28%),
HC (17.85%) and MoE (17.24%). It spent 12 of 14 component evaluations
and one model evaluation. Four GDN candidates failed the first timing gate.
The four-warp experiment had a 1.0237 lower bound and remains in the
archived patch only.

The HC candidate loads up weights during the down projection and stores
the 256 BF16 activations separately so the final mix can reuse normalized
residuals in shared memory. It retains the two original barriers. The two
confirmed changes each matched Gen2 exactly on their component samples.

| Component | Seed | Gen2 µs | Candidate µs | Paired speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| HC shared mix | 31 | 12.9107 | 12.5139 | 1.0317 | 1.0314 |
| HC shared mix | 73 | 12.8960 | 12.5065 | 1.0312 | 1.0310 |
| Packed MoE | 31 | 25.8935 | 24.2978 | 1.0655 | 1.0646 |
| Packed MoE | 73 | 25.8807 | 24.2957 | 1.0651 | 1.0648 |

| Pair | Order | Gen2 tok/s | Combined tok/s | Matching tokens |
| ---: | --- | ---: | ---: | ---: |
| 0 | AB | 175.44 | 178.88 | 64/64 |
| 1 | BA | 175.68 | 178.62 | 64/64 |
| 2 | AB | 175.31 | 179.01 | 64/64 |
| 3 | BA | 175.53 | 178.65 | 64/64 |
| 4 | AB | 175.34 | 179.05 | 64/64 |

Each combined arm recorded 2,520 MegaMoE, 5,103 HC and 2,520 gated
projection dispatches. Median throughput rose from 175.44 to 178.88 tok/s.
The paired speedup was 1.0196× and its 99% bootstrap lower bound was
1.0167, below the required 1.0300. Gen2 remains approved. The controller
and worker snapshots in the run directory include the rejected GDN branch
for reproducibility. The combined policy used stock cuBLAS for that operation.

### GDN weight streaming and three-family search

The preceding profile put wide input projection first at 27.28% of decode
kernel time. The best previous 8-warp, one-row-per-warp implementation
read 50,593,792 weight bytes in 39.3826 µs on the component input, about
1.28 TB/s of effective weight bandwidth. Its 99% lower bound was 1.0292.
Run `20261220T105241Z-6629b9c4f731` screened three schedules against Gen2.

| Schedule | Seed | Gen2 µs | Candidate µs | 99% lower bound |
| --- | ---: | ---: | ---: | ---: |
| 256-bit weight loads | 31 | 40.6159 | 39.4380 | 1.0297 |
| L2-only weight loads | 31 | 40.6263 | 39.3246 | 1.0330 |
| L2-only weight loads | 73 | 40.6278 | 39.3185 | 1.0330 |
| 16 warps per block | 31 | 40.6285 | 39.4167 | 1.0281 |

Only `sm120_gemv_cg` passed both stages. It uses `ld.global.cg.v4.u32`
for streaming weights and keeps the activation staging and FP32 dot order
of the one-row kernel. The worker shares its mode mapping across the
component benchmark and both model projection hooks. The other variants
remain in the screen archive.

Run `20261220T105520Z-e0afabec2f72` restarted the full controller from
Gen2 `20261218T003711Z-7fb1be400f43` with the documented offline container.
Its measured targets were wide projection (27.28%), HC (17.84%) and MoE
(17.25%). The following confirmed candidates were eligible for composition.

| Component | Seed 31 speedup | Seed 73 speedup | Seed 73 lower bound | Seed 73 max absolute difference vs Gen2 |
| --- | ---: | ---: | ---: | ---: |
| Wide GEMV, L2-only | 1.0330 | 1.0334 | 1.0332 | 0.007812 |
| HC shared mix | 1.0314 | 1.0312 | 1.0310 | 0 |
| Packed MoE | 1.0653 | 1.0655 | 1.0650 | 0 |

| Pair | Order | Gen2 tok/s | Three-family tok/s | Matching tokens |
| ---: | --- | ---: | ---: | ---: |
| 0 | AB | 175.33 | 178.54 | 64/64 |
| 1 | BA | 175.60 | 178.44 | 64/64 |
| 2 | AB | 175.26 | 178.39 | 64/64 |
| 3 | BA | 175.52 | 178.02 | 64/64 |
| 4 | AB | 175.17 | 178.28 | 64/64 |

Median throughput rose from 175.33 to 178.39 tok/s. Paired speedup was
1.0178× with a 99% lower bound of 1.0142. Each candidate arm recorded
2,520 wide GEMV dispatches and each incumbent arm recorded zero.
All ten arms passed dispatch checks and all five output sequences matched.
The throughput gate rejected the combination. Gen2 remains approved.

The synthetic wide component covers one 12,352 × 2,048 matrix per layer.
In the model the policy also applies to eligible QSA QKV projections.
The aggregate wide GEMV counter cannot separate those paths. The two-
and three-family runs used separate pairings against Gen2 and cannot
establish the marginal effect of adding this backend.

Diagnostic run `20261220T110418Z-6058f792c3d9` profiled the rejected
candidate followed by Gen2 using the same worker. The 25-token minus
1-token traces gave these aggregate CUDA kernel durations per decode step.

| Family | Gen2 µs | Candidate µs |
| --- | ---: | ---: |
| Wide projection | 1662.89 | 1597.71 |
| HC | 1088.08 | 1047.91 |
| MoE | 1050.96 | 986.05 |

These separate profiler captures cannot replace paired wall-clock timing.
The unmodified sparse attention/indexer family also varied by 116 µs per
step, more than any one targeted family. No causal attribution or promotion
is justified by those traces alone. A separate GDN-only policy would let a
future experiment isolate the shared projection hook's contribution.

### Isolating the two wide projection hooks

Two diagnostic policies change only the wide projection mode relative to
Gen2 `20261218T003711Z-7fb1be400f43`. The other projection remains on
its stock path. The isolated QSA mode is diagnostic only. The GDN-only CG mode is now
the search candidate for the GDN component, with joint CG retained for replay.

The checkpoint tensor headers gave these BF16 widths at input size 2,048.
The component harness uses the corresponding 16-layer cold weight set.

| Policy | Layers | Output width | Hook |
| --- | ---: | --- | --- |
| `sm120_gemv_cg_gdn` | 30 | 8,192 + 4,096 + 32 + 32 = 12,352 | GDN QKV, Z, B and A |
| `sm120_gemv_cg_qsa` | 10 | 8,192 + 512 + 512 = 9,216 | QSA QKV |

The worker records separate hardware counts for `gdn_inproj` and `qsa_qkv`.
Their sum remains available as `wide_gemv`. A scoped policy requires its
selected hook to run, the other count to be zero, and the aggregate to agree.

Run `20261220T111301Z-a4e4df834b7c` screened both scopes and completed
the GDN model trial. The launcher stopped before a second model trial
because the run allowed one. The `model-qsa` file in that directory
records the stop. Run `20261220T111612Z-f1b287d85b50` independently
repeated QSA screening for the QSA model trial.

| Scope | Seed | Gen2 µs | Candidate µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDN only | 31 | 40.6369 | 39.3228 | 1.0332 | 1.0330 |
| GDN only | 73 | 40.6349 | 39.3229 | 1.0333 | 1.0329 |
| QSA only | 31 | 31.1877 | 29.8556 | 1.0446 | 1.0444 |
| QSA only | 73 | 31.1949 | 29.8445 | 1.0455 | 1.0450 |

| Scope | Pair | Order | Gen2 tok/s | Candidate tok/s |
| --- | ---: | --- | ---: | ---: |
| GDN | 0 | AB | 175.88 | 177.05 |
| GDN | 1 | BA | 175.49 | 176.76 |
| GDN | 2 | AB | 175.40 | 177.12 |
| GDN | 3 | BA | 175.38 | 176.77 |
| GDN | 4 | AB | 175.27 | 176.89 |
| QSA | 0 | AB | 175.45 | 173.50 |
| QSA | 1 | BA | 175.52 | 173.51 |
| QSA | 2 | AB | 175.38 | 173.67 |
| QSA | 3 | BA | 175.68 | 173.23 |
| QSA | 4 | AB | 175.23 | 173.69 |

All ten pairs matched on every greedy token. Each GDN-only candidate arm
recorded 1,890 GDN and zero QSA dispatches. Each QSA-only candidate arm
recorded zero GDN and 630 QSA dispatches. Stock arms recorded zero for both.

- GDN alone increased median throughput from 175.40 to 176.89 tok/s.
  The paired speedup was 1.0080× with a 1.0066 lower bound.
- QSA alone reduced median throughput from 175.45 to 173.51 tok/s.
  The paired speedup was 0.9889× with a 0.9861 lower bound.

Both failed the 1.0300 promotion gate. The QSA-only regression occurred
in every pair despite the positive component result. These comparisons
isolate the two changes on Gen2. They do not measure their interaction
with HC shared mix or packed routing.

### GDN-only CG combined with HC and MoE

Focused follow-up `20261220T111936Z-3086faac6dc5` used the three targets
from `20261220T105520Z-e0afabec2f72` and the isolated model results above.
All three components passed new seed 31 and 73 trials against Gen2. Seed 73
speedups were 1.0332× for GDN, 1.0316× for HC and 1.0657× for MoE.
The controller composed the confirmed policies while leaving QSA QKV stock.

| Pair | Order | Gen2 tok/s | Combined tok/s |
| ---: | --- | ---: | ---: |
| 0 | AB | 175.45 | 180.60 |
| 1 | BA | 175.54 | 180.20 |
| 2 | AB | 175.20 | 180.51 |
| 3 | BA | 175.58 | 180.32 |
| 4 | AB | 175.30 | 180.34 |

Median throughput rose from 175.45 to 180.34 tok/s. The paired speedup
was 1.0287× with a 99% bootstrap lower bound of 1.0266. All five 64-token
sequences matched. Each candidate arm recorded 1,890 GDN, zero QSA QKV,
2,520 MegaMoE, 5,103 HC and 2,520 gated projection dispatches.
The timing gate rejected the candidate. The approved policy remains Gen2.
The per-run worker snapshot matches the tested code. The subsequent
controller change selects GDN-only CG for future wide projection searches.

### Overlapping output projection reads with gating

The Gen2 observation in `20261220T105520Z-e0afabec2f72` attributed
13.66% of decode kernel time to the gated output projection family.
The fused V2 kernel waited for the CTA barrier before starting its
projection weight loads. The candidates move only immutable weight
reads ahead of the independent gate computation. All shared activation
reads still follow the original barrier. The FP32 dot-product order and
the GDN normalization and QSA sigmoid contracts are unchanged.

Two setup failures remain in the archive. Run
`20261220T115618Z-5dddc201883e` failed CUDA compilation due to a missing
closing brace. Run `20261220T115659Z-38be18a706c4` stopped when PyTorch
refused to convert a gradient-tracked FP64 reference to NumPy. The
component harness now freezes the synthetic RMSNormGated parameters
before initialization. Both arms still use identical weights and the
same input immutability and FP64 gates.

Screen `20261220T115828Z-832a7e73227d` used the 30 GDN / 10 QSA cold
component mix. All six comparisons had zero maximum absolute difference
against V2 for both paths. Each early vector is a 16-byte load per lane.

| Schedule | Seed | V2 µs | Trial µs | Speedup | 99% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four early vectors | 31 | 15.6743 | 13.9790 | 1.1213 | 1.1210 |
| Four early vectors | 73 | 15.6738 | 13.9790 | 1.1214 | 1.1208 |
| Eight early vectors | 31 | 15.6737 | 14.0455 | 1.1159 | 1.1154 |
| Eight early vectors | 73 | 15.6737 | 14.0472 | 1.1157 | 1.1154 |
| Eight early vectors, L2-only | 31 | 15.6387 | 14.3348 | 1.0916 | 1.0902 |
| Eight early vectors, L2-only | 73 | 15.6404 | 14.3416 | 1.0909 | 1.0901 |

The four-vector schedule had the strongest lower bound on both seeds.
The search can propose it from V2 when the observed cost selects this
family. The two eight-vector schedules remain in the screen archive.

### Generation 3 promotion

The [five raw timing pairs, token IDs and dispatch counts](benchmarks/qwen4-sm120-megakernel-gen3/abba.json)
are replayed by the CPU test suite. The [Gen2](benchmarks/qwen4-sm120-megakernel-gen3/gen2-policy.json)
and [Gen3](benchmarks/qwen4-sm120-megakernel-gen3/gen3-policy.json) policy files
can also be used without a local results archive.

Run `20261220T120134Z-3648377a867b` promoted the following policy from
Gen2 `20261218T003711Z-7fb1be400f43` on one RTX 6000D. The checkpoint
remained read-only. No running service was changed.

```json
{
  "version": 1,
  "moe_backend": "sm120_megamoe_packed",
  "hc_backend": "sm120_hc_2bar_shared_mix",
  "wide_gemv_backend": "sm120_gemv_cg_gdn",
  "gated_outproj_backend": "sm120_gated_outproj_early4",
  "qsa_index_backend": "stock_cublas"
}
```

The full controller took a new differential profile, ran 16 component
evaluations out of 18 allowed, then evaluated one combined policy.
All four components passed the seed 31 and seed 73 gates. The QSA QKV
projection stayed on its stock path. The early output projection ran on
both GDN and QSA layers.

| Family | Profile share | Seed 73 speedup | Seed 73 lower bound |
| --- | ---: | ---: | ---: |
| GDN wide input projection | 27.28% | 1.0331 | 1.0329 |
| HyperConnection | 17.85% | 1.0315 | 1.0313 |
| MoE | 17.24% | 1.0655 | 1.0652 |
| Gated output projection | 13.65% | 1.1208 | 1.1205 |

| Pair | Order | Gen2 tok/s | Gen3 tok/s | Greedy match |
| ---: | --- | ---: | ---: | ---: |
| 0 | AB | 175.60 | 182.74 | 64/64 |
| 1 | BA | 175.56 | 182.57 | 64/64 |
| 2 | AB | 175.51 | 183.02 | 64/64 |
| 3 | BA | 175.53 | 182.47 | 64/64 |
| 4 | AB | 175.41 | 182.94 | 64/64 |

The paired speedup was **1.0407×** with a **1.0395** one-sided 99%
bootstrap lower bound, above 1.0300. Decode time CV was 0.040% for Gen2
and 0.128% for Gen3. Each Gen3 arm recorded 1,890 GDN inputs, zero custom
QSA QKV projections, 2,520 MoE, 5,103 HC and 2,520 gated output dispatches.
Re-evaluating the raw worker payload yielded the same verdict as the
archived report. This result covers the fixed binary-search prompt, batch
size one and 64-token greedy generation in offline SGLang v0.5.23.

To repeat the search against the archived Gen2 policy on an idle device,
set `SM120_HOST` to the SSH host with the documented container and checkpoint.

```bash
parent=20261218T003711Z-7fb1be400f43
uv run evolith qwen4-megakernel-evolve \
  --remote "$SM120_HOST" --gpu 0 --output results \
  --parent-run "$parent" \
  --initial-policy-path docs/benchmarks/qwen4-sm120-megakernel-gen3/gen2-policy.json \
  --cycles 1 --families-per-cycle 4 --observe-tokens 25 \
  --evaluations 18 --model-evaluations 1 --rounds 19 --iterations 30 \
  --model-pairs 5 --time-budget 1800
```

For successor experiments use `20261220T120134Z-3648377a867b` as the
parent and its archived policy as the initial incumbent. The new profile
determines the next targets.

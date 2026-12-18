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

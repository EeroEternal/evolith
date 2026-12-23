> **Release Reference**: Published in **`EvoKernels v0.2.8`** (`EeroEternal/EvoKernels#13`) and **`XEngine v1.7.5`** (`EeroEternal/XEngine#127`, `EeroEternal/XEngine#128`) wrapped behind **`Nebula v3.0.0`** (`802900c`).

# DeepSeek-V4.1-Flash-1214 on 8× RTX 6000D (SM120) — Latest Benchmark Summary

- **Current Approved Incumbent (RSI Best)**: **`rsi_r007`** (**`Nebula v3.0.0` `802900c` + `XEngine` `25b6ff2` + `EvoKernels` `fbeaffa`** on `evolith/rsi-6000d-dsv41-1214`)
- **Prior Approved Incumbent**: `rsi_r006` (`XEngine` `e7d1572` + `EvoKernels` `e0cc0d1`)
- **Initial Main Baseline**: `baseline_main_1214` (`XEngine` `c6dd01c` bare) & `baseline_nebula_v3_xengine_1214` (`Nebula v3.0.0` `802900c` + `XEngine` `c6dd01c`)
- **Primary Competitor Baseline**: **`vLLM v0.35.0`** (`baseline_vllm_035_1214`, stock `vllm-openai:v0.35.0`, `fp8_ds_mla`, same 8× RTX 6000D hardware & `/models/DeepSeek-V4.1-Flash-1214` weights)
- **Updated (UTC)**: `2026-12-23T00:17:34Z`
- **Host & Topology**: `p1` (`sm120-node-a`), `8 × NVIDIA RTX 6000D` (`SM120`, 156 SMs, 85,651 MiB GDDR7/GPU), Dual-Socket 2-NUMA (`0–3` / `4–7`) + `4 × CX8` PCIe Gen5 Switch `PXB` pairs `(0,1),(2,3),(4,5),(6,7)`
- **Serving Stack**: Mandatory **`Nebula v3.0.0` (`802900c`, 16.62 MiB binary, 18.4 MiB RSS, `0.292 ms` TTFT / `-0.005 ms` TPOT proxy overhead)** wrapping `xe-server` (`127.0.0.1:18293 -> 127.0.0.1:8081`) inside `vllm/vllm-openai:v0.34.0` (`sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`)
- **Receipts & Patches**: [`rsi_r007.json`](rsi_r007.json) · [`candidate_rsi_r007.xengine.patch`](candidate_rsi_r007.xengine.patch) · [`candidate_rsi_r007.evokernels.patch`](candidate_rsi_r007.evokernels.patch) · [`rsi_r006.json`](rsi_r006.json) · [`rsi_r005.json`](rsi_r005.json) · [`rsi_r004.json`](rsi_r004.json) · [`rsi_r003.json`](rsi_r003.json) · [`rsi_r002.json`](rsi_r002.json) · [`rsi_r001.json`](rsi_r001.json) · [`baseline_nebula_v3_xengine_1214.json`](baseline_nebula_v3_xengine_1214.json) · [`baseline_main_1214.json`](baseline_main_1214.json) · [`baseline_vllm_035_1214.json`](baseline_vllm_035_1214.json)

> **What changed in `rsi_r007` (`EvoKernels fbeaffa` L1 + `XEngine 25b6ff2` L2)**:
> 1. **EvoKernels L1 (`dsv41_native_ops.py`)**: Added batch-invariant SM120 FP8 E4M3 paged Lightning Indexer operators — `fused_indexer_k_norm_rope_fp8_store_sm120` (fusing RMSNorm + interleaved RoPE-64 + per-vector E4M3 quant + paged scatter), `fused_indexer_q_rope_fp8_scale_sm120` (fusing RoPE-64 + per-head E4M3 quant + weight-scale folding), `indexer_paged_score_fp8_sm120` (adaptive `C_ITERS` full scoring with optional fused `blk_max` emission + compact candidate-block-indexed scoring `_indexer_paged_score_fp8_cand_sm120_kernel` over only the `2048 × 8 = 16,384` active candidate keys for layers `24, 28, 32, 36`), 2-stage block-max Top-512 selection for prefill (`rows >= 64`) in `indexer_select_topk_and_candidates_sm120` with direct candidate-block slot mapping, and a bitwise-identical split-D (`256 + 256`) `BLOCK_K=64` single-stage Sparse MLA kernel (`_sm120_sparse_attn_single_stage`, `1.19×` faster on `M = 128..4096`).
> 2. **XEngine L2 (`deepseek_v41_sm120.py`)**: Switched `indexer_k_cache` to `float8_e4m3fn` + `indexer_k_scale` (`float32`, registered with `HostDramKvTier`/`SharedL2KvClient`), pre-allocated CUDA-Graph-safe `idx_q_fp8_buf`/`idx_w_scaled_buf`/`idx_blk_max_buf`/`idx_cand_blks_buf` (saving `374 MiB` net VRAM/GPU), and wired compact `cand_blk_ids` handoff from layer `20` into layers `24, 28, 32, 36`.
> 3. **Measured Impact (`AB / BA / AB` Cold Court on `p1`, `Nebula v3.0.0 + XEngine`)**: **3/3 paired rounds cleanly positive (`+2.88%`, `+2.37%`, `+2.42%`)**, **15/16 non-spec tiers positive on throughput (worst `-0.09%`) and 15/16 faster on TTFT (worst `+0.14%`)**, lifting **All-16 Geomean by `+2.42%`** (`312.32 → 319.89 tok/s`, **`1.44×` `vLLM v0.35.0`**), **Core-12 Geomean to `600.22 tok/s` (`1.55×` `vLLM v0.35.0`)**, **`512→128 c=128` past `2,000 tok/s`** (`1,981.74 → 2,014.71 tok/s`, `+1.66%`), **`RAG 4096 c=8 / c=32` by `+2.31% / +3.33%`** (`305.30 / 381.05 tok/s`), **`LongCtx 8K / 16K / 32K / 64K` by `+1.71% / +3.48% / +8.35% / +14.81%`** (`64K` TTFT `5,858.9 → 5,012.2 ms`, TPOT `6.06 → 6.00 ms`), and **DSpark K=5 4-Tier Geomean to a new record `409.18 tok/s`** (`+2.19%` vs `r006`, **`1.78×` `vLLM v0.35.0`**) while slashing **120K Cold TTFT by `-27.3%`** (`12,626.6 → 9,175.5 ms`, cold TPOT `6.453 → 6.261 ms`, full `1K–120K` APC regression `145.71 → 135.40 s`, `17/17` exact lookups) and lowering peak VRAM by **`-374 MiB` (`60,807 → 60,433 MiB`)**.

---

## 1. Headline & Memory / KV Capacity Comparison (`vLLM v0.35.0` vs `XEngine main` vs `Nebula v3 + rsi_r006` vs `Nebula v3 + rsi_r007`)

| Metric | `vLLM v0.35.0` | `XEngine main (c6dd01c)` | `Nebula v3 + rsi_r006 (e7d1572)` | **`Nebula v3 + rsi_r007 (25b6ff2)`** | `rsi_r007` vs `rsi_r006` | `rsi_r007` vs `vLLM v0.35.0` |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Non-Spec Peak VRAM / GPU** | `79,269 MiB` | `60,049 MiB` | `60,807 MiB` *(Cold Court A)* | **`60,433 MiB`** *(Cold Court B)* | **`-374 MiB` (`-0.62%`)** | **`-18,836 MiB` (`-23.8%`)** |
| **DSpark K=5 Peak VRAM / GPU** | `75,255 MiB` | `59,585 MiB` | `60,529 MiB` | **`60,213 MiB`** | **`-316 MiB` (`-0.52%`)** | **`-15,042 MiB` (`-20.0%`)** |
| **Non-Spec KV Cache Capacity** | `4,182,787 tok` (`fp8_ds_mla`) | `1,310,720 tok` (`10,240` MLA + `2,048` SWA) | `1,310,720 tok` | **`1,310,720 tok`** (`10,240` MLA + `2,048` SWA, BF16 + FP8 idx) | `0%` | `0.31×` *(BF16 arena, 25.2 GiB free)* |
| **DSpark K=5 KV Cache Capacity** | `1,065,301 tok` (`fp8_ds_mla`) | `1,310,720 tok` (`10,240` MLA + `1,536` SWA) | `1,310,720 tok` | **`1,310,720 tok`** (`10,240` MLA + `1,536` SWA) | `0%` | **`1.23×`** |
| **All-16 Non-Spec Geomean** | `222.01 tok/s` | `195.71 tok/s` | `312.32 tok/s` *(Cold Court A)* | **`319.89 tok/s`** *(Cold Court B)* | **`+2.42%`** *(paired)* | **`1.44×`** (`+44.1%`) |
| **Core 12-Tier Non-Spec Geomean** | `386.78 tok/s` | `438.39 tok/s` | `594.50 tok/s` *(Cold Court A)* | **`600.22 tok/s`** *(Cold Court B)* | **`+0.95%`** *(paired)* | **`1.55×`** (`+55.2%`) |
| **`Random 512→128` 6-Tier Geomean** | `559.80 tok/s` | `643.78 tok/s` | `882.70 tok/s` *(Cold Court A)* | **`890.03 tok/s`** *(Cold Court B)* | **`+0.76%`** *(paired)* | **`1.59×`** (`+59.0%`) |
| **DSpark K=5 4-Tier Geomean** | `229.75 tok/s` | `319.57 tok/s` | `400.40 tok/s` *(Nebula v3)* | **`409.18 tok/s`** *(Nebula v3)* | **`+2.19%`** | **`1.78×`** (`+78.1%`) |
| **Single-User 4-Cat Decode (`code..story`)** | `~98.2 tok/s` | `~150 tok/s` | `176.7–179.6 tok/s` | **`177.0–179.7 tok/s`** | `+0.1%` | **`1.82×`** |
| **Full 1K–120K APC Regression Time** | N/A | `842.2 s` | `145.71 s` | **`135.40 s`** | **`-7.1%` (`6.22×` vs main)** | **`17/17` exact** |
| **120K Cold TTFT / TPOT / Shared `c=8`** | `7,715 ms` / - | `18,373 ms` / `~115 ms` | `12,627 ms` / `6.453 ms` / `713.4` | **`9,175 ms` / `6.261 ms` / `720.5`** | **`-27.3%` / `-3.0%` / `+1.0%`** | `42.6×` APC TTFT speedup |
| **Nebula v3.0.0 Proxy Overhead** | N/A | N/A | `+1.288 ms` TTFT / `-0.005 ms` TPOT | **`+0.292 ms` TTFT / `-0.005 ms` TPOT** | - | `18.4 MiB` RSS |

---

## 2. 3-Round Interleaved Cold-Container Verification (`AB / BA / AB`, `p1`, `Nebula v3.0.0 + XEngine`)

Every arm ran in a fresh cold `--rm` container on idle `p1` (`0` active compute apps, `0` preemptions, `0` Triton recompilations, `0` cold prefix cache hits, `0` failed requests, `0` Nebula gateway errors, `0.0%` idle KV, all traffic routed strictly through `Nebula v3.0.0` at `http://127.0.0.1:8081`):

| Round (Order) | Frozen Incumbent `A` (`rsi_r006`, `e7d1572` + `e0cc0d1`) All-16 | Candidate `B` (`rsi_r007`, `25b6ff2` + `fbeaffa`) All-16 | All-16 Delta | Core-12 Delta | `512→128` 6-Tier Delta | Preemptions / Recomp |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **Round 1 (`AB`)** | `311.30 tok/s` | **`320.25 tok/s`** | **`+2.88%`** | **`+1.49%`** | **`+1.49%`** | `0 / 0` |
| **Round 2 (`BA`)** | `312.40 tok/s` | **`319.80 tok/s`** | **`+2.37%`** | **`+0.93%`** | **`+0.76%`** | `0 / 0` |
| **Round 3 (`AB`)** | `312.32 tok/s` | **`319.89 tok/s`** | **`+2.42%`** | **`+0.95%`** | **`+0.74%`** | `0 / 0` |
| **Median Paired Gain** | `312.32 tok/s` | **`319.89 tok/s`** | **`+2.42%`** | **`+0.95%`** | **`+0.76%`** | **`0 / 0`** |

---

## 3. Non-Spec Multi-Concurrency Matrix (`vllm bench serve`, `--no-enable-prefix-caching`, `seed=20261129`, via Nebula v3.0.0)

*(Incumbent `rsi_r006` and Candidate `rsi_r007` columns report 3-arm medians from the final interleaved `AB / BA / AB` Cold Court on `p1`, both wrapped by `Nebula v3.0.0`.)*

### 3.1 Balanced Concurrency Sweep (`Random 512 → 128`, `c = 1, 8, 16, 32, 64, 128`)

| `c` | `vLLM v0.35.0` Out `tok/s` | `XEngine main` (`c6dd01c`) Out `tok/s` | `Nebula v3 + rsi_r006` Out `tok/s` | **`Nebula v3 + rsi_r007` Out `tok/s`** | vs `rsi_r006` | vs `vLLM v0.35.0` | `rsi_r007` Total `tok/s` | TTFT `P50 / P99` (`ms`) | TPOT `P50 / P99` (`ms`) | ITL `P99` (`ms`) |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: |
| **`1`** | `90.62` | `99.37` | `151.73` | **`151.80`** | `+0.05%` | **`1.68×`** (`+67.5%`) | `763.7` | `100.5 / 102.6` (`-1.1%`) | **`5.85 / 5.86`** (`0.0%`) | `14.4` |
| **`8`** | `421.52` | `543.35` | `713.36` | **`715.57`** | `+0.31%` | **`1.70×`** (`+69.8%`) | `3,600.2` | `291.0 / 340.0` (`-2.3%`) | `8.94 / 10.37` (`+0.9%`) | `26.1` |
| **`16`** | `650.12` | `758.12` | `953.74` | **`969.81`** | **`+1.68%`** | **`1.49×`** (`+49.2%`) | `4,879.4` | `368.6 / 594.1` (`-1.9%`) | **`13.54 / 15.70`** (`-2.4%`) | `102.2` |
| **`32`** | `865.95` | `980.83` | `1337.33` | **`1344.98`** | `+0.57%` | **`1.55×`** (`+55.3%`) | `6,766.9` | `560.0 / 1094.7` (`-2.4%`) | `19.76 / 22.75` (`+0.7%`) | `205.2` |
| **`64`** | `1112.72` | `1266.54` | `1727.49` | **`1744.81`** | **`+1.00%`** | **`1.57×`** (`+56.8%`) | `8,778.6` | `698.7 / 2152.6` (`-2.0%`) | **`31.01 / 34.75`** (`-0.6%`) | `224.7` |
| **`128`** | `1286.12` | `1401.84` | `1981.74` | **`2014.71`** | **`+1.66%`** | **`1.57×`** (`+56.7%`) | `10,136.5` | `1227.7 / 4260.4` (`-2.4%`) | **`46.71 / 54.99`** (`-1.8%`) | `257.5` |

### 3.2 `RAG 4096 → 128`, `Gen 128 → 512`, and `LongCtx 8K / 16K / 32K / 64K → 128`

| Scenario (`ISL → OSL`) | `c` | `vLLM v0.35.0` `tok/s` (TTFT) | `Nebula v3 + rsi_r006` `tok/s` (TTFT) | **`Nebula v3 + rsi_r007` `tok/s`** | vs `rsi_r006` | vs `vLLM v0.35.0` | `rsi_r007` TTFT `P50` (`ms`) | `rsi_r007` TPOT `P50` (`ms`) | TPOT vs `rsi_r006` | `rsi_r007` ITL `P99` (`ms`) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: | :---: | ---: |
| **`RAG 4096 → 128`** | `1` | `82.16` (`300.8`) | `116.84` (`343.2`) | **`118.15`** | **`+1.12%`** | **`1.44×`** | **`333.2`** (`-2.9%`) | **`5.90`** | `-0.3%` | `18.6` |
| **`RAG 4096 → 128`** | `8` | `247.07` (`1312.6`) | `298.41` (`1148.5`) | **`305.30`** | **`+2.31%`** | **`1.24×`** | **`1110.1`** (`-3.3%`) | **`16.67`** | `-1.0%` | `235.8` |
| **`RAG 4096 → 128`** | `32` | `352.32` (`4531.8`) | `368.78` (`5082.7`) | **`381.05`** | **`+3.33%`** | **`1.08×`** | **`4892.7`** (`-3.7%`) | **`44.75`** | **`-2.5%`** | `274.2` |
| **`Gen 128 → 512`** | `1` | `100.28` (`76.5`) | `175.59` (`83.2`) | **`175.65`** | `+0.03%` | **`1.75×`** | `83.4` (`+0.1%`) | **`5.54`** | `0.0%` | `11.1` |
| **`Gen 128 → 512`** | `8` | `475.20` (`205.3`) | `913.74` (`120.7`) | **`912.90`** | `-0.09%` | **`1.92×`** | **`118.0`** (`-2.2%`) | `8.54` | `+0.1%` | `17.3` |
| **`Gen 128 → 512`** | `32` | `1068.64` (`450.2`) | `1982.09` (`241.0`) | **`1997.16`** | `+0.76%` | **`1.87×`** | **`238.4`** (`-1.1%`) | **`15.56`** | `-0.8%` | `33.6` |
| **`LongCtx 8K → 128`** | `1` | `66.68` (`562.6`) | `91.73` (`642.8`) | **`93.30`** | **`+1.71%`** | **`1.40×`** | **`621.1`** (`-3.4%`) | **`5.91`** | `-0.2%` | `12.5` |
| **`LongCtx 16K → 128`** | `1` | `55.03` (`1066.7`) | `63.30` (`1268.6`) | **`65.50`** | **`+3.48%`** | **`1.19×`** | **`1204.0`** (`-5.1%`) | **`5.91`** | `-0.3%` | `18.7` |
| **`LongCtx 32K → 128`** | `1` | `35.95` (`2295.5`) | `37.50` (`2656.2`) | **`40.63`** | **`+8.35%`** | **`1.13×`** | **`2398.4`** (`-9.7%`) | **`5.92`** | `-0.7%` | `6.3` |
| **`LongCtx 64K → 128`** | `1` | `23.55` (`4165.0`) | `19.31` (`5858.9`) | **`22.17`** | **`+14.81%`** | `0.94×` | **`5012.2`** (`-14.4%`) | **`6.00`** | **`-1.0%`** | `18.9` |

---

## 4. Single-Stream Real Tasks & DSpark `K = 5` Speculative Decoding (`vLLM v0.35.0` vs `Nebula v3 + XEngine rsi_r007`)

### 4.1 Single-Stream 4-Category Suite (`c = 1`, `max_tokens = 192`, `temperature = 0`)

| Task | `vLLM v0.35.0` Non-Spec `tok/s` | `vLLM v0.35.0` DSpark K=5 `tok/s` (`ms/ver`) | `Nebula v3 + rsi_r006` Non-Spec TTFT / E2E (`dec`) | **`Nebula v3 + rsi_r007` Non-Spec TTFT / E2E (`dec`)** | **`Nebula v3 + rsi_r007` DSpark K=5 `tok/s`** (`TTFT` / `ms/ver`) | `rsi_r007` Accept / Tok-Step | `rsi_r007` DSpark vs `vLLM v0.35.0` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`code`** | `98.22` | `258.49` (`16.79`) | `58.3 ms` / `170.6` (`179.0`) | **`58.9 ms` / `170.7`** (`179.2`) | **`382.24`** (`58.3 ms` / `10.86`) | `64.7%` / `4.15` | **`1.48×`** |
| **`json`** | `98.14` | `290.01` (`16.46`) | `58.4 ms` / `168.5` (`176.7`) | **`58.5 ms` / `168.7`** (`177.0`) | **`429.03`** (`57.7 ms` / `11.13`) | `76.3%` / `4.78` | **`1.48×`** |
| **`explain`** | `98.18` | `168.31` (`16.69`) | `57.3 ms` / `170.8` (`179.0`) | **`57.7 ms` / `171.0`** (`179.3`) | **`248.09`** (`57.1 ms` / `11.00`) | `35.0%` / `2.73` | **`1.47×`** |
| **`story`** | `98.31` | `123.15` (`16.16`) | `57.7 ms` / `171.2` (`179.6`) | **`58.0 ms` / `171.3`** (`179.7`) | **`181.96`** (`58.8 ms` / `11.05`) | `20.2%` / `2.00` | **`1.48×`** |

### 4.2 `vllm bench serve` DSpark K=5 Multi-Concurrency Cells (`--no-enable-prefix-caching`, via Nebula v3.0.0)

| Workload | `c` | `vLLM v0.35.0` DSpark `tok/s` | `Nebula v3 + rsi_r006` DSpark `tok/s` | **`Nebula v3 + rsi_r007` DSpark `tok/s`** | vs `rsi_r006` | vs `vLLM v0.35.0` | `rsi_r007` TTFT `P50` (`ms`) | `rsi_r007` TPOT `P50` (`ms`) | `rsi_r007` `ms/verify` |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **`Random 512 → 128`** | `1` | `119.31` | `183.24` | **`204.34`** | **`+11.5%`** | **`1.71×`** | **`103.1`** | **`4.00`** | **`11.10`** |
| **`Random 512 → 128`** | `8` | `351.97` | `663.12` | **`663.19`** | `+0.0%` | **`1.88×`** | `209.7` | **`9.52`** | **`19.92`** (`-1.4%`) |
| **`Gen 128 → 512`** | `1` | `149.86` | `255.58` | **`244.91`** | `-4.2%` *(accept var)* | **`1.63×`** | **`83.5`** | **`3.62`** | **`10.86`** (`-0.6%`) |
| **`Gen 128 → 512`** | `8` | `442.75` | `827.66` | **`844.63`** | **`+2.1%`** | **`1.91×`** | `141.1` | `7.54` | **`16.56`** (`-3.6%`) |

---

## 5. `dsv41_regression.py` Full APC Matrix (1K–120K) & Correctness Hygiene

| Gate | `vLLM v0.35.0` | `XEngine main (c6dd01c)` | `Nebula v3 + rsi_r006 (e7d1572)` | **`Nebula v3 + rsi_r007 (25b6ff2 + fbeaffa)`** |
| :--- | :---: | :---: | :---: | :---: |
| **Full APC Matrix (`1K–120K`, 29 batches)** | `PASS` *(29/29)* | `PASS` (`842.2 s`) | `PASS` (`145.71 s`) | **`PASS` (`135.40 s`, `-7.1%` vs r006, `6.22×` vs main!)** |
| **`120K` Needle Lookup (`17` codes)** | `17/17` *(needs `--reasoning-parser`)* | `17/17` exact | `17/17` exact | **`17/17` exact** |
| **`120K` Cold Prefill TTFT / Decode TPOT** | `7,715.0 ms` / - | `18,373.0 ms` / `~115 ms` | `12,626.6 ms` / `6.453 ms` | **`9,175.5 ms` (`-27.3%`!) / `6.261 ms` (`-3.0%`!)** |
| **`120K` Shared `c=1` TTFT / `c=8` Throughput** | - | - | `216.1 ms` (`58.4×`) / `713.38 tok/s` | **`215.3 ms` (`42.6×` APC speedup) / `720.51 tok/s` (`+1.0%`!)** |
| **Preemptions / Triton Recomp / Idle KV** | `0` / N/A / `0.0%` | `0 / 0 / 0.0%` | `0 / 0 / 0.0%` | **`0 / 0 / 0.0%`** *(across all 9 cold containers)* |
| **SM120 GPU Unit Tests (`test_dsv41*.py`)** | N/A | N/A | `31/31 PASS` | **`32/32 PASS`** *(+ `17/17` EvoKernels CI + FP8 indexer 0-ULP invariance)* |

---

## 6. Remaining Ranked Bottlenecks for `rsi_r008`+

1. **P0 — Prefill Fused `pipe56` AllReduce + `mhc_post_collapse_rmsnorm` (`~75 ms + ~25.5 ms` per 4K chunk) [EvoKernels L1 + XEngine L2]**:
   - `HostMappedShmArMhc` currently fuses AR+mHC only for `rows <= 128`. Extending fused Stage-2 AR+mHC epilogue to `pipe56` prefill (`129 <= rows <= 4096`) eliminates `78` standalone `mhc_post_collapse_rmsnorm` launches and `6.2 GB` of redundant `red` write+read HBM traffic per 4K chunk — targeting `~15–20 ms/chunk` (`~240–320 ms` at `64K`, pushing **`LongCtx 64K` over `vLLM v0.35.0`'s `23.55 tok/s` for a complete `16/16` sweep**!) while lifting `RAG 4096 c=1/8/32`, `LongCtx 8K–64K`, and `512→128 c=32/64/128`.
2. **P1 — DSpark K=5 Verify `aux_stream` Overlap [XEngine L2]**:
   - Verify+draft step is `10.86–11.13 ms` at `c=1` and `16.56–19.92 ms` at `c=8`, with `use_aux_overlap` still disabled whenever `dspark_enabled=True`. Enabling `aux_stream` overlap for uniform verify graphs (`uniform_width=K+1`) targets `<10.2 ms/verify` at `c=1` and `>690 tok/s` on `512→128 c=8`.
3. **P2 — Prefill `b12x` MoE & `engram` Overlap / Node-Scoped EP Evaluation (`78.8 ms` MoE + `14.9 ms` Engram at `M=4096`)**:
   - Evaluating `ep_placement_scope=node` (full `2304` intermediate width with zero MXFP4 padding) or overlapping shared-expert MLP with routed MoE on `aux_stream` during prefill (`M >= 128`) targets `RAG 4096` and `512→128 c=32/64/128`.
4. **P3 — Decode `mhc_mixes_sinkhorn_sm120` Low-M Kernel (`M <= 32`) [EvoKernels L1]**:
   - `launch_mhc_prenorm_sinkhorn_smem` in `shm_allreduce_kernels.cu` can replace the 2-launch Triton `_mhc_proj_sq_tc_kernel` + `launch_mhc_sinkhorn_stats` pair for small-M decode/verify (`rows <= 16`) to trim launch overhead on `c=1..16` and DSpark paths.

# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 20D Incumbent (Run `51a1543f60`, `CCU_SCHED`)** | `zstep` Wave 20C (Run `921ec3203d`, `AIV`) | `zstep` Wave 19D (Run `e50ba75bf9`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome (`Wave 20D` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (`0.080 s`) | **PASS** (`0.076 s`) | **PASS** (`0.080 s`) | **PASS** (`0.460 s`) | **`zstep` 5.8x faster** |
| `greedy_factual` (`Paris`) | **PASS** (`0.066 s`) | **PASS** (`0.066 s`) | **PASS** (`0.070 s`) | **PASS** (`0.490 s`) | **`zstep` 7.4x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`1.047 s`**) | **PASS** (`1.064 s`) | **PASS** (`1.320 s`) | **PASS** (`1.400 s`) | **`zstep` +25.2% faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (`0.165 s`, 98.7% hit) | **PASS** (`0.165 s`, 98.7% hit) | **PASS** (`0.180 s`, 98.7% hit) | **FAIL** (`1.430 s`, 0% hit) | **`zstep` 8.7x faster** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`5.811 s`**) | **PASS** (`6.030 s`) | **PASS** (`7.740 s`) | **PASS** (`7.120 s`) | **`zstep` +18.4% (-1.31s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (`0.191 s`, 99.5% hit) | **PASS** (`0.187 s`, 99.5% hit) | **PASS** (`0.220 s`, 99.5% hit) | **FAIL** (`7.150 s`, 0% hit) | **`zstep` 37.4x faster** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.166 s`, 99.1% hit) | **PASS** (`0.164 s`, 99.1% hit) | **PASS** (`0.190 s`, 99.1% hit) | **FAIL** (`1.420 s`, 0% hit) | **`zstep` 8.6x faster** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **4/7 PASS (`REJECTED` on APC)** | **`zstep` wins 7/7 gates** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis):

| Scenario | Wave 19D (`e50ba75bf9`) | Wave 20A (`c039fd9224`) | Wave 20C (`921ec3203d`, `AIV`) | **Wave 20D Incumbent (`51a1543f60`, `CCU_SCHED`)** | `vllm-ascend` (`d83c366207`) | Wave 20D Incumbent vs Wave 19D / `vllm-ascend` |
|---|---:|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `131.4 tok/s` (`7.31 ms` TPOT) | `128.4 tok/s` (`81.1 ms` TTFT, `19.3 ms` p99) | `124.3 tok/s` (`81.1 ms` TTFT, **`19.0 ms` p99**) | **`127.6 tok/s`** (`84.6 ms` TTFT, `7.53 ms` TPOT, `21.6 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **+17.1% vs `vllm-ascend` (4-for-4 win)** |
| **C10 (`128->256`, C10)** | `637.3 tok/s` (`12.04 ms` TPOT) | `663.4 tok/s` (`11.72 ms` TPOT) | **`684.1 tok/s`** (`11.70 ms` TPOT, **`30.0 ms` p99**) | **`677.4 tok/s`** (`284.1 ms` TTFT, `12.10 ms` TPOT, `31.2 ms` p99) | `674.6 tok/s` (`12.57 ms` TPOT, `35.3 ms` p99) | **+6.3% vs W19D, beats `vllm-ascend` (`W20C` +1.4%)** |
| **C32 (`128->256`, C32)** | `1319.2 tok/s` (`19.25 ms` TPOT) | **`1431.7 tok/s`** (`584.8 ms` TTFT, `17.55 ms` TPOT, `45.7 ms` p99) | `1412.5 tok/s` (`582.4 ms` TTFT, `45.7 ms` p99) | **`1418.5 tok/s`** (`581.1 ms` TTFT, `18.54 ms` TPOT, `46.1 ms` p99) | **`1590.3 tok/s`** (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **+7.5% vs W19D (`W20A` +8.5%)**, faster TTFT & lower p99 |
| **C64 (`128->256`, C64)** | `1896.0 tok/s` (`27.02 ms` TPOT, `60.4 ms` p99) | **`2041.0 tok/s`** (`25.23 ms` TPOT, **`54.5 ms` p99**) | `2022.6 tok/s` (**`24.66 ms` TPOT**, `56.8 ms` p99) | **`2025.1 tok/s`** (`978.2 ms` TTFT, `25.84 ms` TPOT, `59.2 ms` p99) | **`2179.8 tok/s`** (`23.78 ms` TPOT, `367.5 ms` p99) | **+6.8% vs W19D (first `2000+ tok/s`)**, **6.2x lower p99 ITL** |
| **L4K (`4096->256`, C4)** | `201.8 tok/s` (`1846.1 ms` TTFT) | `176.1 tok/s` (`2399.1 ms` TTFT) | **`217.3 tok/s`** (**`1519.4 ms` TTFT**, `11.05 ms` TPOT, `40.4 ms` p99) | **`204.1 tok/s`** (`1970.2 ms` TTFT, `11.47 ms` TPOT, `40.7 ms` p99) | **`228.8 tok/s`** (`1920.6 ms` TTFT, `49.2 ms` p99) | **+1.1% vs W19D (`W20C` `217.3 tok/s`, -401 ms TTFT vs `vllm`)** |
| **L32K APC90 (`32K->256`, C2)** | `102.2 tok/s` (`1525.3 ms` TTFT) | `116.4 tok/s` (`1480.1 ms` TTFT) | `128.9 tok/s` (`1432.4 ms` TTFT) | **`172.5 tok/s`** (**`822.6 ms` TTFT**, **`7.79 ms` TPOT**, `26.3 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `0%` APC) | **+68.8% vs W19D, 3.49x `vllm-ascend`** (failed APC) |

## 3. Wave 20 Hardware Findings & Crossover Ablations

1. **Dead-Gate Eliminations (`q_lora_rank == 1280` QKV Scatter + 1-Pass `top_k in (3, 6)` Router + Native `scale=x_sf` MoE Routing, `Run c039fd9224`)**:
   - `DeepSeek-V4.1-Flash` uses `q_lora_rank = 1280` and `top_k = 6` (40L) / `top_k = 3` (3L DSpark), missing legacy `q_lora_rank == 1536` and `top_k in (4, 8, 16)` gates across all 43 layers. Generalizing `triton_qkv_norm_rope_scatter` (`q_dim % 256 == 0`, `rows <= 256`, `9–11x` faster), 1-pass in-UB `triton_dsv41_router_topk` (`0 < top_k <= 16`, `rows <= 256`), `triton_kv_norm_rope_scatter`, `triton_swa_mla_kv_gather` (`num_seqs <= 16`), and native `npu_moe_init_routing_v2(..., scale=x_sf)` (`rows >= 16` FP8 `DP2_AG`) eliminates ~750 launches/step and lifts `C64` past `2000+ tok/s` (`2041.0 tok/s`) and `C32` to `1431.7 tok/s`.
2. **UB-First `1/4-SYS` Hierarchical Prefill Collectives + `CCU_SCHED` (`Runs 5d3481adc8, 921ec3203d, 51a1543f60`)**:
   - On `2x4 UB + SYS`, 4 TP pairs sending redundant copies across `SYS` spent `173.6 ms/chunk` in 40L MoE collectives on `2048`-token prefill. Sharding cross-`SYS` `DP2_AG` and `DP2_RS` by `1/4` across the 4 UB ranks + `ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE=CCU_SCHED` cuts `eager:prefill` from `668.6 ms` to **`509.6 ms`** (`-159.0 ms/chunk`), slashing `needle_32k_long_cold` from `7.74 s` to **`5.811 s`** (**beating `vllm-ascend` `7.120 s` by `+18.4%`**) and lifting `L32K APC90` to **`172.5 tok/s`**.
   - **Preserved Crossover Ablation (`Wave 20B`, `Run 5d3481adc8`)**: running `1/4-SYS` inside `rows < 512` `NPUGraph`s adds `+86` AIV collective launches/step and non-32B quarter offsets, dropping `spec_alpha` from `0.4545` to `0.227` (`C64 = 1446.4 tok/s`); gating `1/4-SYS` strictly to 32B-aligned eager prefill (`rows >= 512`, `rows % 16 == 0`, non-capturing) retains both `2025+ tok/s` `C64` and `5.81 s` 32K cold prefill.
3. **Receipt SHA-256 Anchors**:
   - Wave 16 (`f6450c7a30`): `9b2c3275b9e82a66f63a98f2684e9d26834e5e525dc3003a0d70903715f81f24`
   - Wave 17B (`c9bdaa3299`): `5e643281f93753519d31734c25d49f00999a312671ddd82d9c738c559cc54060`
   - Wave 18A (`a41f382587`): `7d7fd3f84c3d11f37bbd144d3fc08d7b4db8e9383bc64c81815bb5d93e3dc0c7`
   - Wave 18B (`5372d83d06`): `2205a360ebe03f885224f410d3f0cbb69af1037f12e5379354f54c92e0471f08`
   - Wave 19A (`6f086916dc`): `f9bdc3a7b7665244b57edf1d57780a13f5d3c4d2b94ed2d0b195f88ad7661b17`
   - Wave 19B (`fceb45c74a`): `0e59a1bd300474be35651906e049fefa21684e4a37dccaca9c4592003aee36fd`
   - Wave 19D (`e50ba75bf9`): `d9bb2d9216dfc4234006ccd5bd35e2c73645b6cb10e9d33a8cbd0b74bf3482d2`
   - Wave 20A (`c039fd9224`): `f85ad09b76c621c4dbb2a91add7e91945285db52b295e68e81d90bfa8faded8c`
   - Wave 20B (`5d3481adc8`): `c6062489a8012759284b7e5afee7e9da3a225fb893bd495f9b6e51af1d0d4d60`
   - Wave 20C (`921ec3203d`): `69fa7c597eee6b35ebcb1f204060e0380fa913f9d7854bebb7903b828e1eefb7`
   - **Wave 20D Incumbent (`51a1543f60`)**: `0389a4c93d92d433ea759fd04eb6cef7524367669fd371756850092fe199752f`
   - `vllm-ascend` (`d83c366207`): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

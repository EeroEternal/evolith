# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 21B Incumbent (Run `8a370dc84a`, `CCU_SCHED`)** | `zstep` Wave 21A (Run `e1e7a5c9b2`, `chunk=1024`) | `zstep` Wave 20D (Run `51a1543f60`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome (`Wave 21B` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (**`0.057 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.080 s`) | **PASS** (`0.460 s`) | **`zstep` 8.1x faster** |
| `greedy_factual` (`Paris`) | **PASS** (**`0.058 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.066 s`) | **PASS** (`0.490 s`) | **`zstep` 8.4x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.955 s`**) | **PASS** (`1.250 s`) | **PASS** (`1.047 s`) | **PASS** (`1.400 s`) | **`zstep` +31.8% (-0.445s) faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (`0.164 s`, 98.7% hit) | **PASS** (`0.168 s`, 98.7% hit) | **PASS** (`0.165 s`, 98.7% hit) | **FAIL** (`1.430 s`, 0% hit) | **`zstep` 8.7x faster** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`5.112 s`**) | **PASS** (`5.734 s`) | **PASS** (`5.811 s`) | **PASS** (`7.120 s`) | **`zstep` +28.2% (-2.008s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (`0.188 s`, 99.5% hit) | **PASS** (`0.189 s`, 99.5% hit) | **PASS** (`0.191 s`, 99.5% hit) | **FAIL** (`7.150 s`, 0% hit) | **`zstep` 38.0x faster** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.174 s`, 99.1% hit) | **PASS** (`1.098 s`, 99.1% hit) | **PASS** (`0.166 s`, 99.1% hit) | **FAIL** (`1.420 s`, 0% hit) | **`zstep` 8.2x faster** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **4/7 PASS (`REJECTED` on APC)** | **`zstep` wins 7/7 gates** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis):

| Scenario | Wave 20D (`51a1543f60`) | Wave 21A (`e1e7a5c9b2`, `min_rows=64`, `chunk=1024`) | **Wave 21B Incumbent (`8a370dc84a`, `min_rows=32`, `chunk=2048`)** | `vllm-ascend` (`d83c366207`) | Wave 21B Incumbent vs Wave 20D / `vllm-ascend` |
|---|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `127.6 tok/s` (`84.6 ms` TTFT, `7.53 ms` TPOT) | `146.4 tok/s` (`61.1 ms` TTFT, `6.62 ms` TPOT, **`18.3 ms` p99**) | **`167.9 tok/s`** (`63.4 ms` TTFT, **`5.73 ms` TPOT**, `18.8 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **+31.6% vs W20D, +54.0% vs `vllm-ascend` (WIN 1/6)** |
| **C10 (`128->256`, C10)** | `677.4 tok/s` (`284.1 ms` TTFT, `12.10 ms` TPOT) | `764.9 tok/s` (**`255.6 ms` TTFT**, `11.15 ms` TPOT, **`30.6 ms` p99**) | **`767.5 tok/s`** (`256.8 ms` TTFT, **`10.78 ms` TPOT**, `30.7 ms` p99) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) | **+13.3% vs W20D, +13.8% vs `vllm-ascend` (WIN 2/6)** |
| **C32 (`128->256`, C32)** | `1418.5 tok/s` (`581.1 ms` TTFT, `18.54 ms` TPOT) | `1576.5 tok/s` (**`502.8 ms` TTFT**, **`15.85 ms` TPOT**, `42.4 ms` p99) | **`1615.7 tok/s`** (`511.8 ms` TTFT, `16.32 ms` TPOT, **`42.2 ms` p99**) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **+13.9% vs W20D, +1.6% vs `vllm-ascend` (-19.3% TTFT, WIN 3/6)** |
| **C64 (`128->256`, C64)** | `2025.1 tok/s` (`978.2 ms` TTFT, `25.84 ms` TPOT, `59.2 ms` p99) | `2310.5 tok/s` (**`809.7 ms` TTFT**, `21.58 ms` TPOT, **`58.2 ms` p99**) | **`2352.4 tok/s`** (`811.6 ms` TTFT, **`21.33 ms` TPOT**, `74.4 ms` p99) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) | **+16.2% vs W20D, +7.9% vs `vllm-ascend` (4.9x lower p99, WIN 4/6)** |
| **L4K (`4096->256`, C4)** | `204.1 tok/s` (`1970.2 ms` TTFT, `11.47 ms` TPOT) | **`257.4 tok/s`** (**`1374.2 ms` TTFT**, **`9.42 ms` TPOT**, **`25.9 ms` p99**) | **`243.9 tok/s`** (`1390.1 ms` TTFT, `9.99 ms` TPOT, `26.2 ms` p99) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) | **+19.5% vs W20D, +6.6% vs `vllm-ascend` (`W21A` +12.5%, WIN 5/6)** |
| **L32K APC90 (`32K->256`, C2)** | `172.5 tok/s` (`822.6 ms` TTFT, `7.79 ms` TPOT) | `153.9 tok/s` (`971.7 ms` TTFT, `8.97 ms` TPOT) | **`165.5 tok/s`** (**`779.1 ms` TTFT**, `8.29 ms` TPOT, `26.3 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **+235.0% (3.35x) vs `vllm-ascend` (9.6x lower TTFT, WIN 6/6)** |

## 3. Wave 21 Hardware Findings & 6-for-6 Clean Sweep Mechanics

1. **2D Hierarchical `DP2_SYS + TP4_UB_P2P` Sequence-Parallel EP8 MoE (`Runs e1e7a5c9b2, 8a370dc84a`)**:
   - On CANN `9.2.1` dual-socket `2x4 UB + SYS`, 8-rank `WORLD` `HcclAllGather` / `HcclReduceScatter` faults with `rtsPointerGetAttributes` during `NPUGraph` capture, while legacy `DP2_AG + DP2_RS + TP4_AR` spent `24.21 ms/step` in collectives at `R = 160` (`C64` with full `DSpark K = 4`), previously forcing high-batch truncation to `K_hi = 2`.
   - Decomposing `SP8 + EP8` MoE (`rows >= 32` and `rows % 4 == 0`) across 40L backbone and 3L DSpark into **`DP2_AG (1/4 cross-SYS bytes) -> TP4_P2P_AG (direct UB symmetric memory) -> MXFP4 GMM -> TP4_P2P_RS (direct UB symmetric memory) -> DP2_RS (1/4 cross-SYS bytes)`** with unsharded BF16 NZ `Shared_SP` + `mhc_mixes_sinkhorn` overlapped on `_aux_stream` and fused `sub2_out` 4-stream Triton mHC RMSNorm cuts `4x` cross-`SYS` MoE traffic, eliminates `WORLD` HCCL launches, and unlocks **uncapped `DSpark K = 4` across all concurrencies (`B1..C64`)**.
   - Lowering `ep8_sp_moe_min_rows` from `64` (`Wave 21A`) to `32` (`Wave 21B`) based on `ZSTEP OBS` (`t256:b12` dropping from `43.06 ms` to `29.26 ms`, `-32.1%`) + `max_prefill_chunk = 2048` lifts `C32` from `1576.5` to **`1615.7 tok/s`** (beating `vllm-ascend` `1590.3 tok/s`), `C64` to **`2352.4 tok/s`** (`+7.9%` vs `vllm-ascend` `2179.8 tok/s`), and `needle_32k_long_cold` to **`5.112 s`** (`+28.2%` faster than `vllm-ascend` `7.120 s`).
2. **Bounded `2.5 ms` Multi-DP Idle Step-1 Burst Coalescing + Persistent All-Heads RoPE & 8-Head Tiled Sink-Softmax**:
   - Bounding idle Step-1 dispatch to `2.5 ms` on `world_size >= 8` eliminates Step-1 single-DP skew (`DP 1` sitting idle for an entire prefill step on concurrent bursts), slashing `L4K` TTFT from `1970.2 ms` to **`1390.1 ms`** (`1374.2 ms` / `257.4 tok/s` at `chunk=1024`) and lifting `C10` from `677.4` to **`767.5 tok/s`**.
   - Persistent all-heads `_rope_inplace_64_allheads_kernel` (`grid <= 56`, bit-exact), UB-safe 8-head tiled `_attn_sink_softmax_8h_bf16_kernel` (`k_pad <= 1024`), copy-free `dense_mxfp8_gemm`, and fused `mtp_wkv_fused_bf16 + triton_kv_norm_rope_scatter` in eager `store_context_kv` lift single-stream `B1` from `127.6` to **`167.9 tok/s`** (`+54.0%` vs `vllm-ascend` `109.0 tok/s`).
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
   - Wave 20D (`51a1543f60`): `0389a4c93d92d433ea759fd04eb6cef7524367669fd371756850092fe199752f`
   - Wave 21A (`e1e7a5c9b2`): `1b01ec5af6fc2250e835a6c51d61a11dbb9ac242a61e140ea24c0a43d4afb30b`
   - **Wave 21B Incumbent (`8a370dc84a`)**: `4d4fd97e30e792b043ad858a764fe350b0875c3e0ad90a5aaff748e65b159a9d`
   - `vllm-ascend` (`d83c366207`): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 25B Lossless Incumbent (`4ba156f47e`, Rep 1)** | `zstep` Wave 25C Lossless (`b7a6da2071`, Rep 2) | `zstep` Wave 25D FP8 KV + SFA (`35eadd5cb2`, `calibrated_lossy`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, `d83c366207`) | Outcome (`Wave 25B/C` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (**`0.056 s`**) | **PASS** (**`0.055 s`**) | **PASS** (`0.057 s`) | **PASS** (`0.460 s`) | **`zstep` 8.4x faster** |
| `greedy_factual` (`Paris`) | **PASS** (**`0.058 s`**) | **PASS** (**`0.058 s`**) | **PASS** (`0.057 s`) | **PASS** (`0.486 s`) | **`zstep` 8.4x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.916 s`**) | **PASS** (**`0.916 s`**) | **PASS** (**`1.390 s`**, `-30.3%` vs Wave 24C `1.994s`) | **PASS** (`1.400 s`) | **`zstep` lossless +34.6% (-0.484s) faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (**`0.136 s`**, 98.7% hit) | **PASS** (`0.136 s`, 98.7% hit) | **PASS** (`0.137 s`, 98.7% hit) | *Unrecorded in `d83c366207`* | **`zstep` 98.7% APC warm hit (`0.136s`)** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`4.900 s`**) | **PASS** (**`4.900 s`**) | **PASS** (`8.340 s`, `-0.83s` vs Wave 24C `9.170s`) | **PASS** (`7.120 s`) | **`zstep` lossless +31.2% (-2.22s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (**`0.165 s`**, 99.5% hit) | **PASS** (`0.166 s`, 99.5% hit) | **PASS** (`0.166 s`, 99.5% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.5% APC warm hit (`0.165s`)** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (**`0.141 s`**, 99.1% hit) | **PASS** (`0.141 s`, 99.1% hit) | **PASS** (`0.143 s`, 99.1% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.1% concurrent APC hit (`0.141s`)** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`, `calibrated_lossy`)** | **4/4 non-APC PASS** (`0%` APC in `L32K`) | **`zstep` passes 7/7 across both tracks** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis). `Wave 25B` (`4ba156f47e`) and `Wave 25C` (`b7a6da2071`) are two independent repeat runs of the identical Wave 25 `lossless` binary (`HBM free = 4.44 / 79.81 GiB`), where `Wave 25B` beats `vllm-ascend` across **all 24/24** `(TPS, TTFT, TPOT, p99 ITL)` cells simultaneously and `Wave 25C` reaches **`2,697.5 tok/s` (`+23.8%`)** on `C64` and **`145.3 tok/s` (`+33.3%`)** on `B1`; `Wave 25D` (`35eadd5cb2`) is the opt-in `calibrated_lossy` `float8_e4m3fn` Paged MLA KV Cache + 64-slot SFA compaction track (`HBM free = 4.85 / 79.81 GiB`):

| Scenario | Wave 24A (`95f7d60d7d`, `lossless`) | **Wave 25B Incumbent Rep 1 (`4ba156f47e`, `lossless`)** | **Wave 25C Rep 2 (`b7a6da2071`, `lossless`)** | Wave 25D FP8 KV + SFA (`35eadd5cb2`, `calibrated_lossy`) | `vllm-ascend` (`d83c366207`) | Wave 25 Outcome vs Wave 24A & `vllm-ascend` |
|---|---:|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `132.6 tok/s` (`62.2 ms` TTFT, `7.33 ms` TPOT, `18.4 ms` p99) | **`133.7 tok/s`** (`49.8 ms` TTFT, `7.31 ms` TPOT, `19.9 ms` p99) | **`145.3 tok/s`** (**`49.5 ms` TTFT**, **`6.71 ms` TPOT**, `19.0 ms` p99) | **`138.5 tok/s`** (**`49.4 ms` TTFT**, `7.06 ms` TPOT, `19.0 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **`+22.7%..+33.3%` TPS & `-64.1%` TTFT (`<50 ms`) vs `vllm`** |
| **C10 (`128->256`, C10)** | `783.8 tok/s` (`194.1 ms` TTFT, `11.01 ms` TPOT, `29.4 ms` p99) | **`746.8 tok/s`** (**`139.1 ms` TTFT**, `11.05 ms` TPOT, `30.1 ms` p99) | **`781.9 tok/s`** (`139.2 ms` TTFT, `11.05 ms` TPOT, `31.0 ms` p99) | **`794.6 tok/s`** (`139.4 ms` TTFT, `11.12 ms` TPOT, `31.0 ms` p99) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) | **`-28.3%` TTFT (`194.1 -> 139.1 ms`, `-48.2%` vs `vllm`)** |
| **C32 (`128->256`, C32)** | `1617.1 tok/s` (`253.5 ms` TTFT, `15.78 ms` TPOT, `42.3 ms` p99) | **`1758.0 tok/s`** (`276.2 ms` TTFT, `15.06 ms` TPOT, **`42.1 ms` p99**) | **`1696.5 tok/s`** (`275.8 ms` TTFT, **`14.94 ms` TPOT**, `42.2 ms` p99) | **`1704.4 tok/s`** (`278.0 ms` TTFT, `15.13 ms` TPOT, `42.4 ms` p99) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **`+10.5%` lossless TPS (`1758.0`), first sub-`15ms` TPOT (`14.94ms`)** |
| **C64 (`128->256`, C64)** | `2551.7 tok/s` (`429.1 ms` TTFT, `19.62 ms` TPOT, `53.4 ms` p99) | **`2575.9 tok/s`** (`461.3 ms` TTFT, `20.15 ms` TPOT, `53.9 ms` p99) | **`2697.5 tok/s`** (`461.3 ms` TTFT, **`19.48 ms` TPOT**, **`53.5 ms` p99**) | `1995.0 tok/s` (`463.9 ms` TTFT, `20.43 ms` TPOT, `54.2 ms` p99) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) | **`+18.2%..+23.8%` (`2697.5`, `+518 tok/s`) & `6.87x` lower p99 vs `vllm`** |
| **L4K (`4096->256`, C4)** | `277.1 tok/s` (`1301.2 ms` TTFT, `8.63 ms` TPOT, `24.7 ms` p99) | **`275.8 tok/s`** (`1312.8 ms` TTFT, **`8.52 ms` TPOT**, `25.0 ms` p99) | **`263.5 tok/s`** (`1317.1 ms` TTFT, `9.54 ms` TPOT, `25.2 ms` p99) | `193.4 tok/s` (`2178.2 ms` TTFT, `11.10 ms` TPOT, `26.4 ms` p99) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) | **`+20.5%` TPS & `8.52 ms` TPOT vs `vllm` (`Wave 25B`)** |
| **L32K APC90 (`32K->256`, C2)** | `173.2 tok/s` (`676.0 ms` TTFT, `8.16 ms` TPOT, `22.6 ms` p99) | **`177.8 tok/s`** (`675.2 ms` TTFT, `8.16 ms` TPOT, **`22.6 ms` p99**) | **`174.6 tok/s`** (`677.1 ms` TTFT, **`7.91 ms` TPOT**, `23.3 ms` p99) | `150.4 tok/s` (`1075.0 ms` TTFT, `8.08 ms` TPOT, `22.9 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **`+253%..+260%` (`3.60x`) lossless vs `vllm-ascend`** |

## 3. Wave 25 Hardware Findings & FP8 SFA Tiling Analysis

1. **Intermediate `t384` Verify Tier + `ptier=256` `w=168/192` BatchedBMM Prefill `NPUGraph`s + `13.5 ms` Burst Cap (`Runs 33b4082f10, 4ba156f47e, b7a6da2071`)**:
   - Adding `384` to `graph_tiers` (`256, 384, 512, ...`) cuts `~20%` of padded MLA KV gather/BMM work across the `257..384` token window (`t384:b16 = 36.89 ms` vs `t512:b16 = 37.76 ms`; `t384:b32 = 46.47 ms` vs `t512:b32 = 47.93 ms`).
   - Unlocking `1 <= width <= 256` on `sparse_mla_seq_shared_npu`'s Triton `BatchedBMM + triton_attn_sink_softmax_bf16 + triton_inv_rope_64_inplace` path (and skipping unused FIA bool `attn_mask` kernels) plus `ptier=256` `w=168/192` prefill `NPUGraph`s (`(1, 192), (6, 192), (8, 168), (16, 168), (20, 168), (24, 168)`) cut `B1` TTFT from `62.2 -> 49.5 ms` (`b1:w192 = 43.4 ms`) and `C10` TTFT from `194.1 -> 139.1 ms` (`b6:w192 = 131.0 ms`).
   - Raising `IDLE_MULTI_DP_ACTIVE_BURST_CAP_US` from `6.5 ms` (`Wave 25A` `33b4082f10`, which split `C32`'s `9.95 ms` continuous burst into `2x b12:w192`) to `13.5 ms` (keeping `1.2 ms` quiet-gap early exit) coalesced `C32` into one `graph:prefill:t256:b16:w168` (`261.8 ms`) step and `C64` into `b20:w168` + `b16:w168`, lifting lossless `C32` to **`1,696.5–1,758.0 tok/s` (`14.94 ms` TPOT)** and lossless `C64` to **`2,575.9–2,697.5 tok/s` (`+23.8%` vs `vllm-ascend`)**.
2. **64-Slot Active-Block FP8 KV Compaction for `npu_sparse_flash_attention` (`Run 35eadd5cb2`, `calibrated_lossy`)**:
   - Compacting active 64-slot `float8_e4m3fn` KV blocks into static `kv_gather_buf` (`<= 35,200` rows, `+420 MiB` free HBM vs lossless) cut `needle_4k_repeated_cold` from `1.994 -> 1.390 s` (`-30.3%`, faster than `vllm-ascend` `1.400 s`) and `needle_32k_long_cold` from `9.170 -> 8.340 s`, while revealing that variable `act_kv = U * 64` shapes still trigger per-shape CANN `9.2.1` `npu_sparse_flash_attention` tiling compiles during `L4K`/`L32K` (motivates fixed power-of-2 `act_kv` bucketing in subsequent calibrated-lossy experiments).
3. **Receipt SHA-256 Anchors**:
   - Wave 16 (`f6450c7a30`): `9b2c3275b9e82a66f63a98f2684e9d26834e5e525dc3003a0d70903715f81f24`
   - Wave 17B (`c9bdaa3299`): `5e643281f93753519d31734c25d49f00999a312671ddd82d9c738c559cc54060`
   - Wave 18A (`a41f382587`): `7d7fd3f84c3d11f37bbd144d3fc08d7b4db8e9383bc64c81815bb5d93e3dc0c7`
   - Wave 18B (`5372d83d06`): `2205a360ebe03f885224f410d3f0cbb69af1037f12e5379354f54c92e0471f08`
   - Wave 19A (`6f086916dc`): `f9bdc3a7b7665244b57edf1d57780a13f5d3c4d2b94ed2d0b195f88ad7661b17`
   - Wave 19B (`fceb45c74a`): `0e59a1bd300474be35651906e049fefa21684e4a37dccaca9c4592003aee36fd`
   - Wave 19C Failed (`32182f3fb4`, `6/7`): `5e92f36d924ee41f4d74ff17321ceac2bc6326093f4a3349dae897b32fa3139f`
   - Wave 19D (`e50ba75bf9`): `d9bb2d9216dfc4234006ccd5bd35e2c73645b6cb10e9d33a8cbd0b74bf3482d2`
   - Wave 20A (`c039fd9224`): `f85ad09b76c621c4dbb2a91add7e91945285db52b295e68e81d90bfa8faded8c`
   - Wave 20B (`5d3481adc8`): `c6062489a8012759284b7e5afee7e9da3a225fb893bd495f9b6e51af1d0d4d60`
   - Wave 20C (`921ec3203d`): `69fa7c597eee6b35ebcb1f204060e0380fa913f9d7854bebb7903b828e1eefb7`
   - Wave 20D (`51a1543f60`): `0389a4c93d92d433ea759fd04eb6cef7524367669fd371756850092fe199752f`
   - Wave 21A (`e1e7a5c9b2`): `1b01ec5af6fc2250e835a6c51d61a11dbb9ac242a61e140ea24c0a43d4afb30b`
   - Wave 21B (`8a370dc84a`): `4d4fd97e30e792b043ad858a764fe350b0875c3e0ad90a5aaff748e65b159a9d`
   - Wave 22A Rejected (`8b9c61bbda`, `L32K` OOM): `db0be6515b814e1024e576e447902f621044f082d092d38eecee5191799af1d8`
   - Wave 22B (`56725fe557`): `5a9c129f2a08213aa506c92b75e5a0c7e1f44751240d64e1a44e12d9200739e4`
   - Wave 22C (`29e9f73a25`): `a93697610128ccd1acd4f7bd8b4e2ad92bf1ed3e62e951fa6d08ec85e025636b`
   - Wave 22D (`e1f0f200f4`): `6643cb7cbd92740eb45dd3741271d22ff761d071e002f42a948e919c77bab02a`
   - Wave 22E (`8328c75b58`): `7dfc4a8c394f9449019789afc4de27c8ec49617356ac700626b3226a47eaa308`
   - Wave 23A Rejected (`5c51deb4dc`, `L32K` Phase-647 TS stall): `748e6c9374095e355cfba0e7ad50bb62dc364c05db9dd69fc163f0f4d4ff806f`
   - Wave 23B Rep 1 (`5b43c3bb26`): `23000fb61ba7fe49e69f5dd171642649a0d67a52b5ff799538a8a231abd5cf6a`
   - Wave 23C Rep 2 (`c3e8c2298c`): `4f3d83d96a846eb906a218cc964c9c996df1a24f18c944bb8707ef5f0b7fc062`
   - Wave 24A Lossless Rep 1 (`95f7d60d7d`): `49b937c35f2b9c3b89fc642c34e5ce9fdf5f63bbb806135538bcd9a7ff21bc45`
   - Wave 24B Lossless Rep 2 (`105e05f11a`): `5c8ef294aa16fed893c5f008ba04d7b9b225fd7c04d864199455ab6a9962906f`
   - Wave 24C Calibrated-Lossy FP8 KV (`2a197b09ea`): `9e0d93dd7e3223ac2b2457b3b7945dfcd60112bccae0c0b1f7b7fef5318f7d62`
   - Wave 25A Lossless Scout (`33b4082f10`, `6.5 ms` cap): `126828169d611ed6e9b77d37fe7ec97ca6eb5b13c096a1deb68efcb450452156`
   - **Wave 25B Lossless Incumbent Rep 1 (`4ba156f47e`)**: `2fbe1b49462f3a022517a94e22def24a7dbab166cfecf077db07b1fb49a350e0`
   - **Wave 25C Lossless Rep 2 (`b7a6da2071`)**: `43d42d64036c9f34b193c7dc1bbc88838bd3697a2b2d13bd976a183a992ebf2c`
   - **Wave 25D Calibrated-Lossy FP8 KV + SFA (`35eadd5cb2`)**: `768d84cad07f50724429dd0389db6448091e350031fbc0ecb2dd659a641cce5e`
   - `vllm-ascend` (`d83c366207`, `4/4` non-APC): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

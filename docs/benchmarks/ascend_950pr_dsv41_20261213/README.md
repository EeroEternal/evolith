# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 24A Lossless Incumbent (`95f7d60d7d`, Rep 1)** | `zstep` Wave 24B Lossless (`105e05f11a`, Rep 2) | `zstep` Wave 24C FP8 KV (`2a197b09ea`, `calibrated_lossy`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, `d83c366207`) | Outcome (`Wave 24A/B` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (**`0.057 s`**) | **PASS** (`0.058 s`) | **PASS** (`0.056 s`) | **PASS** (`0.460 s`) | **`zstep` 8.1x faster** |
| `greedy_factual` (`Paris`) | **PASS** (**`0.058 s`**) | **PASS** (`0.058 s`) | **PASS** (`0.058 s`) | **PASS** (`0.486 s`) | **`zstep` 8.4x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.903 s`**) | **PASS** (`0.916 s`) | **PASS** (`1.994 s`) | **PASS** (`1.400 s`) | **`zstep` lossless +35.5% (-0.497s) faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (**`0.136 s`**, 98.7% hit) | **PASS** (`0.134 s`, 98.7% hit) | **PASS** (`0.136 s`, 98.7% hit) | *Unrecorded in `d83c366207`* | **`zstep` 98.7% APC warm hit (`0.134-0.136s`)** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`4.904 s`**) | **PASS** (**`4.900 s`**) | **PASS** (`9.170 s`) | **PASS** (`7.120 s`) | **`zstep` lossless +31.2% (-2.22s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (**`0.162 s`**, 99.5% hit) | **PASS** (`0.163 s`, 99.5% hit) | **PASS** (`0.165 s`, 99.5% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.5% APC warm hit (`0.162-0.165s`)** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (**`0.138 s`**, 99.1% hit) | **PASS** (`0.145 s`, 99.1% hit) | **PASS** (`0.145 s`, 99.1% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.1% concurrent APC hit (`0.138-0.145s`)** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`, `calibrated_lossy`)** | **4/4 non-APC PASS** (`0%` APC in `L32K`) | **`zstep` passes 7/7 across both tracks** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis). `Wave 24A` (`95f7d60d7d`) and `Wave 24B` (`105e05f11a`) are two independent repeat runs of the identical Wave 24 `lossless` binary (`HBM free = 5.29 / 79.81 GiB`), where `Wave 24A` beats `vllm-ascend` across **all 24/24** `(TPS, TTFT, TPOT, p99 ITL)` cells simultaneously; `Wave 24C` (`2a197b09ea`) is the opt-in `calibrated_lossy` `float8_e4m3fn` Paged MLA KV Cache track (`ZSTEP_ASCEND_KV_C8_QUANT=1`, `HBM free = 5.71 / 79.81 GiB`):

| Scenario | Wave 23C (`c3e8c2298c`, `lossless`) | **Wave 24A Incumbent Rep 1 (`95f7d60d7d`, `lossless`)** | **Wave 24B Rep 2 (`105e05f11a`, `lossless`)** | Wave 24C FP8 KV (`2a197b09ea`, `calibrated_lossy`) | `vllm-ascend` (`d83c366207`) | Wave 24 Outcome vs Wave 23C & `vllm-ascend` |
|---|---:|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `131.7 tok/s` (`62.3 ms` TTFT, `7.38 ms` TPOT, `19.3 ms` p99) | **`132.6 tok/s`** (`62.2 ms` TTFT, **`7.33 ms` TPOT**, **`18.4 ms` p99**) | `129.0 tok/s` (**`61.7 ms` TTFT**, `7.54 ms` TPOT, `18.6 ms` p99) | `127.7 tok/s` (`62.0 ms` TTFT, `7.62 ms` TPOT, `19.0 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **`+21.7%` TPS & `-55.2%` TTFT vs `vllm-ascend`** |
| **C10 (`128->256`, C10)** | `788.1 tok/s` (`256.5 ms` TTFT, `10.56 ms` TPOT, `30.8 ms` p99) | **`783.8 tok/s`** (**`194.1 ms` TTFT**, `11.01 ms` TPOT, `29.4 ms` p99) | **`818.4 tok/s`** (`194.5 ms` TTFT, **`10.27 ms` TPOT**, **`29.3 ms` p99**) | **`812.3 tok/s`** (`195.4 ms` TTFT, `10.48 ms` TPOT, `29.5 ms` p99) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) | **`+16.2%..+21.3%` TPS & `-24.3%` TTFT (`194.1 ms` vs `256.5 ms`)** |
| **C32 (`128->256`, C32)** | `1654.2 tok/s` (`345.5 ms` TTFT, `15.71 ms` TPOT, `42.0 ms` p99) | **`1617.1 tok/s`** (**`253.5 ms` TTFT**, `15.78 ms` TPOT, `42.3 ms` p99) | **`1641.7 tok/s`** (`267.3 ms` TTFT, `16.53 ms` TPOT, `42.4 ms` p99) | **`1703.2 tok/s`** (`262.3 ms` TTFT, **`15.52 ms` TPOT**, **`42.0 ms` p99**) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **`-26.6%` TTFT (`253.5 ms`, `-60.0%` vs `vllm`); FP8 KV hits `1703.2 tok/s` (`+7.1%`)** |
| **C64 (`128->256`, C64)** | `2378.1 tok/s` (`718.0 ms` TTFT, `20.66 ms` TPOT, `54.5 ms` p99) | **`2551.7 tok/s`** (`429.1 ms` TTFT, **`19.62 ms` TPOT**, **`53.4 ms` p99**) | **`2590.2 tok/s`** (**`412.3 ms` TTFT**, `20.02 ms` TPOT, `54.4 ms` p99) | **`2632.5 tok/s`** (`427.0 ms` TTFT, `19.70 ms` TPOT, `54.1 ms` p99) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) | **`+17.1%..+18.8%` lossless (`2590.2`), `+20.8%` FP8 KV (`2632.5`), `-42.6%` TTFT & `6.88x` lower p99** |
| **L4K (`4096->256`, C4)** | `263.9 tok/s` (`1313.3 ms` TTFT, `8.76 ms` TPOT, `24.6 ms` p99) | **`277.1 tok/s`** (**`1301.2 ms` TTFT**, **`8.63 ms` TPOT**, `24.7 ms` p99) | **`249.8 tok/s`** (`1301.8 ms` TTFT, `9.73 ms` TPOT, `24.9 ms` p99) | `198.0 tok/s` (`2362.6 ms` TTFT, `10.13 ms` TPOT, `26.6 ms` p99) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) | **`+21.1%` TPS & `-32.2%` TTFT vs `vllm-ascend` (`Wave 24A`)** |
| **L32K APC90 (`32K->256`, C2)** | `172.4 tok/s` (`674.0 ms` TTFT, `8.35 ms` TPOT, `22.8 ms` p99) | **`173.2 tok/s`** (`676.0 ms` TTFT, `8.16 ms` TPOT, **`22.6 ms` p99**) | **`172.4 tok/s`** (**`672.8 ms` TTFT**, **`8.07 ms` TPOT**, `22.6 ms` p99) | `145.6 tok/s` (`1114.3 ms` TTFT, `8.76 ms` TPOT, `39.0 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **`+249%..+251%` (`3.51x`) lossless & `+195%` FP8 KV vs `vllm-ascend`** |

## 3. Wave 24 Hardware Findings & Calibrated-Lossy FP8 KV Crossover

1. **Async Non-Blocking Request Admission + Gap-Aware Multi-DP Burst Coalescing (`Runs 95f7d60d7d, 105e05f11a`)**:
   - Request arrival nanosecond timestamps in Wave 23C revealed that `zs-server` (`worker_threads = 8`) called synchronous `ServeLoopHandle::submit(...)` (`mpsc::Receiver::recv()`) inside `async` HTTP handlers, freezing all 8 Tokio threads behind in-flight engine steps so `C64`'s 64 simultaneous requests trickled into `serve_loop` across **7 waves of 8 over `819 ms`** (`6 x graph:prefill:t512:b8:w256 = 1,427 ms` of serial prefill interruptions).
   - Introducing RAII `SubmitReplySlot` + `ServeLoopHandle::submit_with_reply` (`tokio::sync::oneshot`), `[Server-NoBlockingSubmit]` static guard, `1.2 ms` inter-arrival / `6.5 ms` active-burst coalescing (without the premature `max_step_tokens / 2` cutoff), `ptier=256 (w=256)` prefill graphs, vectorized `cr=2` ragged pooling, and 56-AIV persistent 1-row-per-iteration Triton QKV/KV scatter (`rows >= 1`, `ext is None`), `moe_unpermute_ep` & `bf16_top2_pack`/`bf16_add_top1_pack` compressed `C64` request arrival to **`59 ms`** (`0` `t512:b8:w256` waves), cutting `C10 / C32 / C64` TTFT to **`194.1 ms / 253.5 ms / 412.3 ms` (`-24%..-43%`)** and lifting `lossless` `C64` to **`2,551.7–2,590.2 tok/s`** and `C10` to **`818.4 tok/s`** (`TRITON_RECOMPILATIONS = 0`).
2. **Calibrated-Lossy `float8_e4m3fn` Paged MLA KV Cache (`Run 2a197b09ea`, `ZSTEP_ASCEND_KV_C8_QUANT=1`)**:
   - Fused per-slot `amax / 448.0` `tl.float8e4nv` quantization directly into `_qkv_norm_rope_scatter_kernel` and `_kv_norm_rope_scatter_kernel` and dequantization into `_swa_mla_kv_gather_fp8_kernel` and `_gather_dequant_fp8_kv_kernel`, passing **7/7** correctness/needle/APC gates (`spec_alpha = 0.3859`, `+430 MiB` free HBM at `1024` pages), and pushing short-context concurrency to **`C32 = 1,703.2 tok/s` (`15.52 ms` TPOT)** and **`C64 = 2,632.5 tok/s` (`+20.8%` vs `vllm-ascend`)**.
   - Exposed an explicit CANN `9.2.1` capability boundary on `>= 1024`-row long-context eager prefill: `torch_npu.npu_sparse_flash_attention` and `aclnnFusedInferAttentionScore` only accept BF16 `D=512` KV, so `float8_e4m3fn` `kv_arena` falls back to 256-row chunked gather+dequant (`eager:prefill` `431.5 -> 810.7 ms`, `L4K` `277.1 -> 198.0 tok/s`). Consequently, `Wave 24A/B` (`lossless` BF16 KV) remains the default production incumbent while `Wave 24C` (`calibrated_lossy` FP8 KV) is archived as an opt-in high-concurrency short/medium-context policy.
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
   - **Wave 24A Lossless Incumbent Rep 1 (`95f7d60d7d`)**: `49b937c35f2b9c3b89fc642c34e5ce9fdf5f63bbb806135538bcd9a7ff21bc45`
   - **Wave 24B Lossless Rep 2 (`105e05f11a`)**: `5c8ef294aa16fed893c5f008ba04d7b9b225fd7c04d864199455ab6a9962906f`
   - **Wave 24C Calibrated-Lossy FP8 KV (`2a197b09ea`)**: `9e0d93dd7e3223ac2b2457b3b7945dfcd60112bccae0c0b1f7b7fef5318f7d62`
   - `vllm-ascend` (`d83c366207`, `4/4` non-APC): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

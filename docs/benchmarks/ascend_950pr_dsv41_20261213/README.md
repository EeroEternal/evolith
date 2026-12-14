# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 22E Incumbent (Run `8328c75b58`, Rep 2)** | `zstep` Wave 22D (Run `e1f0f200f4`, Rep 1) | `zstep` Wave 21B (Run `8a370dc84a`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome (`Wave 22E` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (**`0.060 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.057 s`) | **PASS** (`0.460 s`) | **`zstep` 7.7x faster** |
| `greedy_factual` (`Paris`) | **PASS** (**`0.060 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.058 s`) | **PASS** (`0.486 s`) | **`zstep` 8.1x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.920 s`**) | **PASS** (`0.920 s`) | **PASS** (`0.955 s`) | **PASS** (`1.400 s`) | **`zstep` +34.3% (-0.480s) faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (**`0.140 s`**, 98.7% hit) | **PASS** (`0.140 s`, 98.7% hit) | **PASS** (`0.164 s`, 98.7% hit) | *Unrecorded in `d83c366207`* | **`zstep` 98.7% APC warm hit** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`4.940 s`**) | **PASS** (**`4.940 s`**) | **PASS** (`5.112 s`) | **PASS** (`7.120 s`) | **`zstep` +30.6% (-2.180s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (**`0.170 s`**, 99.5% hit) | **PASS** (`0.170 s`, 99.5% hit) | **PASS** (`0.188 s`, 99.5% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.5% APC warm hit** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (**`0.140 s`**, 99.1% hit) | **PASS** (`0.140 s`, 99.1% hit) | **PASS** (`0.174 s`, 99.1% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.1% concurrent APC hit** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **4/4 non-APC PASS** (`0%` APC in `L32K`) | **`zstep` passes 7/7 gates** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis). `Wave 22D` (`e1f0f200f4`) and `Wave 22E` (`8328c75b58`) are two independent repeat runs of the identical Wave 22 binary:

| Scenario | Wave 21B (`8a370dc84a`, `max_step=4096`) | Wave 22D Rep 1 (`e1f0f200f4`, `max_step=8192`) | **Wave 22E Incumbent Rep 2 (`8328c75b58`, `max_step=8192`)** | `vllm-ascend` (`d83c366207`) | Wave 22 Paired Outcome vs Wave 21B & `vllm-ascend` |
|---|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `167.9 tok/s` (`63.4 ms` TTFT, `5.73 ms` TPOT, `18.8 ms` p99) | `114.5 tok/s` (`71.9 ms` TTFT, `8.48 ms` TPOT, `19.0 ms` p99) | **`129.4 tok/s`** (`63.6 ms` TTFT, `7.50 ms` TPOT, `18.8 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **`+18.7%` TPS & `-53.8%` TTFT vs `vllm-ascend`** (`t256:b1=15.95ms`) |
| **C10 (`128->256`, C10)** | `767.5 tok/s` (`256.8 ms` TTFT, `10.78 ms` TPOT, `30.7 ms` p99) | **`792.7 tok/s`** (`264.5 ms` TTFT, **`10.39 ms` TPOT**, **`28.8 ms` p99**) | **`755.8 tok/s`** (`265.1 ms` TTFT, `10.91 ms` TPOT, **`29.4 ms` p99**) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) | **`+12.0%..+17.5%` TPS & `-17%..-18%` p99 ITL vs `vllm-ascend`** |
| **C32 (`128->256`, C32)** | `1615.7 tok/s` (`511.8 ms` TTFT, `16.32 ms` TPOT, `42.2 ms` p99) | `1541.5 tok/s` (`444.8 ms` TTFT, `16.88 ms` TPOT, `44.5 ms` p99) | **`1585.2 tok/s`** (**`354.2 ms` TTFT**, `16.82 ms` TPOT, `44.5 ms` p99) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **`-30.8%` TTFT vs W21B, `-44.1%` TTFT & `-7.7%` p99 vs `vllm-ascend`** |
| **C64 (`128->256`, C64)** | `2352.4 tok/s` (`811.6 ms` TTFT, `21.33 ms` TPOT, `74.4 ms` p99) | **`2328.2 tok/s`** (`750.4 ms` TTFT, `21.94 ms` TPOT, `57.4 ms` p99) | **`2316.1 tok/s`** (**`640.5 ms` TTFT**, `22.16 ms` TPOT, **`56.9 ms` p99**) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) | **`+6.3%..+6.8%` TPS vs `vllm-ascend`, `-23.5%` p99 ITL vs W21B (`6.5x` vs `vllm`)** |
| **L4K (`4096->256`, C4)** | `243.9 tok/s` (`1390.1 ms` TTFT, `9.99 ms` TPOT, `26.2 ms` p99) | `253.2 tok/s` (**`1322.8 ms` TTFT**, `9.76 ms` TPOT, **`24.8 ms` p99**) | **`254.9 tok/s`** (`1326.8 ms` TTFT, **`9.43 ms` TPOT**, `25.0 ms` p99) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) | **`+4.5%` vs W21B, `+11.4%` TPS & `-30.9%` TTFT vs `vllm-ascend`** |
| **L32K APC90 (`32K->256`, C2)** | `165.5 tok/s` (`779.1 ms` TTFT, `8.29 ms` TPOT, `26.3 ms` p99) | `168.0 tok/s` (**`708.0 ms` TTFT**, `8.61 ms` TPOT, **`22.6 ms` p99**) | **`186.0 tok/s`** (`710.9 ms` TTFT, **`7.64 ms` TPOT**, `23.4 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **`+12.4%` vs W21B, `+276.5%` (`3.77x`) end-to-end vs `vllm-ascend` (`89.9%` vs `0%` APC)** |

## 3. Wave 22 Hardware Findings, Correctness Hardening & Preserved Negative Trials

1. **Per-DP Step Token Budgeting (`max_step_tokens = 8192` / `4096` per DP) + Batched Ragged Prefill MLA (`Runs e1f0f200f4, 8328c75b58`)**:
   - Auto-resolving `attention_dp_width = 2` on 8x Ascend 950PR (`0x19e5:0xd806`) schedules up to `4096` prefill tokens per `slot % dp_width` group (`8192` global tokens/step) while keeping per-DP NPU workspace allocations at `_local_max_r = 4096` (`5.27 GiB` free HBM). Combined with `BatchedBMM` multi-sequence ragged prefill MLA and router-tail-masked `SP8-EP8 MoE` for non-multiple-of-4 prefill sums, `C32` TTFT drops from `511.8 ms` to **`354.2 ms`** (`-30.8%`), `C64` TTFT drops from `811.6 ms` to **`640.5 ms`** (`-21.1%`), and `C64` P99 ITL drops from `74.41 ms` to **`56.9 ms`** (`-23.5%`).
2. **Per-Row `_sparse_mla_eager_npu` `BMM + Triton` Fast Path + Zero-Alloc Block-Level Indexer Mask**:
   - Replacing `FIA` + 8 unfused post-ops in `_sparse_mla_eager_npu` (`1 <= rows <= 64, max_topk <= 768`) with `BMM + triton_attn_sink_softmax_bf16 (512+256 2-seg) + BMM + triton_inv_rope_64_inplace` cuts `graph:verify:t65536:b1` from `21.23 ms` to **`19.89 ms`** and `t8192:b2` from `23.32 ms` to **`22.03 ms`**, lifting `L4K` to **`254.9 tok/s`** and `L32K APC90` to **`186.0 tok/s`**.
   - Caching `cr=1` Indexer `k_seq` strictly outside `NPUGraph` capture (preventing `-604 MiB` private graph pool growth observed in preserved failed trial `8b9c61bbda`) and masking Indexer `scores_red` in-place via `[rows, num_blk]` compact candidate drop masks (`256x` smaller) saves `>2.1 GiB` peak HBM on 32K prefill and cuts `needle_32k_long_cold` to **`4.94 s`**.
   - Preserved ablation `29e9f73a25` (`Wave 22C`) established that `rpp=16` `tl.static_range` unrolling on `triton_qkv_norm_rope_scatter` for `rows > 256` spills Ascend 950PR UB SRAM (`graph:prefill:t512:b8:w256` `246 ms -> 550.6 ms`); keeping Triton QKV/KV scatter at `rpp=1` (`rows <= 256`) avoids UB spill.
3. **Fallback & Numerical Hardening**:
   - Fixed `use_hier_sys` 4-TP shared-expert reduction (`tp_comm.reduce_scatter_bf16(sh_out)`), gated `SP8-EP8` on `is_triton_mhc_available()` and synthetic MXFP4 NZ weights, bounded 2.5 ms burst coalescing by `attention_dp_width >= 2`, `waiting_len < max_waiting`, and `queued_prefill_tokens < max_step_tokens`, invalidated `live_mla_buf_key` across all `_mla_gather_kv_buf` writers, and eliminated FP32 router `softplus` underflow via `log1p(u) = u * (1 - 0.5 * u)` for `u < 1e-4`.
4. **Receipt SHA-256 Anchors**:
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
   - Wave 22D Rep 1 (`e1f0f200f4`): `6643cb7cbd92740eb45dd3741271d22ff761d071e002f42a948e919c77bab02a`
   - **Wave 22E Incumbent Rep 2 (`8328c75b58`)**: `7dfc4a8c394f9449019789afc4de27c8ec49617356ac700626b3226a47eaa308`
   - `vllm-ascend` (`d83c366207`, `4/4` non-APC): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

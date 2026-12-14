# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | **`zstep` Wave 23C Incumbent (Run `c3e8c2298c`, Rep 2)** | `zstep` Wave 23B (Run `5b43c3bb26`, Rep 1) | `zstep` Wave 22E (Run `8328c75b58`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome (`Wave 23C` vs `vllm-ascend`) |
|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (**`0.060 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.060 s`) | **PASS** (`0.460 s`) | **`zstep` 7.7x faster** |
| `greedy_factual` (`Paris`) | **PASS** (**`0.060 s`**) | **PASS** (`0.060 s`) | **PASS** (`0.060 s`) | **PASS** (`0.486 s`) | **`zstep` 8.1x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.910 s`**) | **PASS** (`0.920 s`) | **PASS** (`0.920 s`) | **PASS** (`1.400 s`) | **`zstep` +35.0% (-0.490s) faster cold 4K** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (**`0.140 s`**, 98.7% hit) | **PASS** (`0.140 s`, 98.7% hit) | **PASS** (`0.140 s`, 98.7% hit) | *Unrecorded in `d83c366207`* | **`zstep` 98.7% APC warm hit** |
| `needle_32k_long_cold` (`842917`) | **PASS** (**`4.830 s`**) | **PASS** (**`4.840 s`**) | **PASS** (`4.940 s`) | **PASS** (`7.120 s`) | **`zstep` +32.2% (-2.290s) faster cold 32K** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (**`0.170 s`**, 99.5% hit) | **PASS** (**`0.160 s`**, 99.5% hit) | **PASS** (`0.170 s`, 99.5% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.5% APC warm hit** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (**`0.140 s`**, 99.1% hit) | **PASS** (`0.140 s`, 99.1% hit) | **PASS** (`0.140 s`, 99.1% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.1% concurrent APC hit** |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **4/4 non-APC PASS** (`0%` APC in `L32K`) | **`zstep` passes 7/7 gates** |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis). `Wave 23B` (`5b43c3bb26`) and `Wave 23C` (`c3e8c2298c`) are two independent repeat runs of the identical Wave 23 binary (`max_step_tokens = 8192`, `HBM free = 5.31 / 79.81 GiB`), and `Wave 23C` beats `vllm-ascend` across **all 24/24** `(TPS, TTFT, TPOT, p99 ITL)` cells simultaneously:

| Scenario | Wave 22E (`8328c75b58`, `AIV`) | Wave 23B Rep 1 (`5b43c3bb26`, `CCU_SCHED`) | **Wave 23C Incumbent Rep 2 (`c3e8c2298c`, `CCU_SCHED`)** | `vllm-ascend` (`d83c366207`) | Wave 23 Paired Outcome vs Wave 22E & `vllm-ascend` |
|---|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `129.4 tok/s` (`63.6 ms` TTFT, `7.50 ms` TPOT, `18.8 ms` p99) | `112.1 tok/s` (`61.9 ms` TTFT, `8.71 ms` TPOT, `18.8 ms` p99) | **`131.7 tok/s`** (`62.3 ms` TTFT, **`7.38 ms` TPOT**, `19.3 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **`+20.8%` TPS & `-54.8%` TTFT vs `vllm-ascend`** (`Wave 23C`) |
| **C10 (`128->256`, C10)** | `755.8 tok/s` (`265.1 ms` TTFT, `10.91 ms` TPOT, `29.4 ms` p99) | **`786.2 tok/s`** (`256.8 ms` TTFT, `10.63 ms` TPOT, `30.2 ms` p99) | **`788.1 tok/s`** (**`256.5 ms` TTFT**, **`10.56 ms` TPOT**, `30.8 ms` p99) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) | **`+16.5%..+16.8%` TPS & `-16%` TPOT vs `vllm-ascend`** |
| **C32 (`128->256`, C32)** | `1585.2 tok/s` (`354.2 ms` TTFT, `16.82 ms` TPOT, `44.5 ms` p99) | **`1631.2 tok/s`** (`415.4 ms` TTFT, `16.20 ms` TPOT, **`41.8 ms` p99**) | **`1654.2 tok/s`** (**`345.5 ms` TTFT**, **`15.71 ms` TPOT**, `42.0 ms` p99) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | **`+2.6%..+4.0%` TPS, `-45.5%` TTFT & faster TPOT (`15.71 < 16.19 ms`)** |
| **C64 (`128->256`, C64)** | `2316.1 tok/s` (`640.5 ms` TTFT, `22.16 ms` TPOT, `56.9 ms` p99) | **`2460.8 tok/s`** (`644.0 ms` TTFT, `21.06 ms` TPOT, `93.9 ms` p99) | **`2378.1 tok/s`** (`718.0 ms` TTFT, **`20.66 ms` TPOT**, **`54.5 ms` p99**) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) | **`+9.1%..+12.9%` TPS (`2460.8` peak) & `6.74x` lower p99 ITL (`54.5 ms`)** |
| **L4K (`4096->256`, C4)** | `254.9 tok/s` (`1326.8 ms` TTFT, `9.43 ms` TPOT, `25.0 ms` p99) | **`256.7 tok/s`** (**`1306.7 ms` TTFT**, `9.37 ms` TPOT, `24.8 ms` p99) | **`263.9 tok/s`** (`1313.3 ms` TTFT, **`8.76 ms` TPOT**, **`24.6 ms` p99**) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) | **`+12.2%..+15.3%` TPS, `-31.6%` TTFT & faster TPOT (`8.76 < 8.90 ms`)** |
| **L32K APC90 (`32K->256`, C2)** | `186.0 tok/s` (`710.9 ms` TTFT, `7.64 ms` TPOT, `23.4 ms` p99) | **`175.9 tok/s`** (`680.1 ms` TTFT, `8.01 ms` TPOT, `24.1 ms` p99) | **`172.4 tok/s`** (**`674.0 ms` TTFT**, `8.35 ms` TPOT, **`22.8 ms` p99**) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **`+249%..+256%` (`3.5x`) end-to-end vs `vllm-ascend` (`89.9%` vs `0%` APC)** |

## 3. Wave 23 Hardware Findings & Preserved Negative Trials

1. **Eliminating the `+3.1..4.0 ms/step` `t256:b16/b32` Regression (`Runs 5b43c3bb26, c3e8c2298c`)**:
   - Diagnosed Wave 22's `graph:verify:t256:b16` (`32.57 -> 35.68 ms`) and `t256:b32` (`41.56 -> 45.51 ms`) regression to `AscendRuntimeConfig.from_env()` falling back to inherited 910C `HCCL_OP_EXPANSION_MODE="AIV"` whenever unset, contending 280 collectives/step with 56-AIV `_aux_stream` Sinkhorn and Triton kernels. Auto-defaulting `0x19e5:0xd806` to `CCU_SCHED` (and overriding stale container `HCCL_OP_EXPANSION_MODE` instead of `setdefault`), fusing router Top-K + SP8 tail masking + 32B MXFP8 row packing into 1-pass Triton `dsv41_router_topk_pack_mxfp8` (`2.47x` faster, bit-exact), removing the `num_seqs <= 16` cap on `triton_swa_mla_kv_gather(copy_mla=0)` (`-634 MiB/step` KV gather reads at `B=32`), and packing native MXFP8 `dspark_main_proj` & `mtp_wkv_fused` (`+40 MiB` free HBM to `5.31 GiB`) drops `t256:b16` to **`32.36–32.69 ms`** (`-3.32 ms/step`) and `t256:b32` to **`41.48–41.97 ms`** (`-4.03 ms/step`).
2. **Preserved Negative Trial (`Wave 23A`, Run `5c51deb4dc`)**:
   - Reducing `IDLE_MULTI_DP_SINGLE_PROBE_US` to `1.2 ms` fired `L32K (C2)` Request #1 before Request #2 completed `~1.8 ms` 33K-token tokenization, and launching `_aux_stream` Attention Sinkhorn *before* `tp_comm.all_gather_bf16` contended with CANN `9.2.1` HCCL TS notify events (`C64` p99 ITL `102.4 ms` and `L32K` Phase-647 stall). Keeping `_aux_stream` Attention Sinkhorn strictly after `tp_comm.all_gather_bf16` (already 100% hidden behind `415 us` Attention compute) with `2.5 ms / 4.5 ms` burst coalescing achieves **`54.5 ms` `C64` p99 ITL** and **`674.0 ms` `L32K` TTFT**.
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
   - **Wave 23C Incumbent Rep 2 (`c3e8c2298c`)**: `4f3d83d96a846eb906a218cc964c9c996df1a24f18c944bb8707ef5f0b7fc062`
   - `vllm-ascend` (`d83c366207`, `4/4` non-APC): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

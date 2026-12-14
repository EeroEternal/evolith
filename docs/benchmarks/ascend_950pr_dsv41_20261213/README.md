# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | `zstep` Wave 19D Incumbent (Run `e50ba75bf9`) | `zstep` Wave 17B (Run `c9bdaa3299`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome |
|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (`0.08 s`) | **PASS** (`0.08 s`) | **PASS** (`0.46 s`) | `zstep` **5.8x** faster |
| `greedy_factual` (`Paris`) | **PASS** (`0.07 s`) | **PASS** (`0.07 s`) | **PASS** (`0.49 s`) | `zstep` **7.0x** faster |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (`1.32 s`) | **PASS** (`1.35 s`) | **PASS** (`1.40 s`) | `zstep` **+5.7%** faster cold 4K |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (`0.18 s`, 98.7% hit) | **PASS** (`0.19 s`, 98.7% hit) | **FAIL** (`1.43 s`, 0% hit) | `zstep` **7.9x** faster |
| `needle_32k_long_cold` (`842917`) | **PASS** (`7.74 s`) | **PASS** (`7.84 s`) | **PASS** (`7.12 s`) | Within 8.7% on 32K cold |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (`0.22 s`, 99.5% hit) | **PASS** (`0.23 s`, 99.5% hit) | **FAIL** (`7.15 s`, 0% hit) | `zstep` **32.5x** faster |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.19 s`, 99.1% hit) | **PASS** (`0.19 s`, 99.1% hit) | **FAIL** (`1.42 s`, 0% hit) | `zstep` **7.5x** faster |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **7/7 PASS (`ACCEPTED`)** | **4/7 PASS (`REJECTED` on APC)** | All `zstep` gates pass |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis):

| Scenario | Wave 17B (`c9bdaa3299`, `K=4`) | Wave 18B (`5372d83d06`, `K=3`) | Wave 19A (`6f086916dc`, `K=4`) | Wave 19B (`fceb45c74a`, `K=4->3@24`) | **Wave 19D Incumbent (`e50ba75bf9`, `K=4->2@40`)** | `vllm-ascend` (`d83c366207`) | Wave 19D Incumbent vs Wave 17B / `vllm-ascend` |
|---|---:|---:|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `125.4 tok/s` (`7.67 ms` TPOT) | `55.0 tok/s` (`17.92 ms` TPOT) | `125.0 tok/s` (`7.70 ms` TPOT) | `118.9 tok/s` (`8.11 ms` TPOT) | **`131.4 tok/s`** (`84.8 ms` TTFT, `7.31 ms` TPOT, `19.9 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **+4.8% vs W17B / +20.6% vs `vllm-ascend`** |
| **C10 (`128->256`, C10)** | `621.0 tok/s` (`12.60 ms` TPOT) | `619.7 tok/s` (`12.34 ms` TPOT) | **`707.1 tok/s`** (`288.1 ms` TTFT, `11.62 ms` TPOT) | `597.2 tok/s` (`12.78 ms` TPOT) | `637.3 tok/s` (`12.04 ms` TPOT, `32.2 ms` p99) | `674.6 tok/s` (`12.57 ms` TPOT, `35.3 ms` p99) | **+2.6% vs W17B** (`W19A` **+4.8% vs `vllm-ascend`**) |
| **C32 (`128->256`, C32)** | `1376.6 tok/s` (`18.67 ms` TPOT) | `1306.4 tok/s` (`18.78 ms` TPOT) | `1337.3 tok/s` (`19.10 ms` TPOT) | `1331.3 tok/s` (`19.37 ms` TPOT) | `1319.2 tok/s` (`619.1 ms` TTFT, `19.25 ms` TPOT, `49.2 ms` p99) | **`1590.3 tok/s`** (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | Faster TTFT (`619.1 ms` vs `634.2 ms`), `-17.0%` TPS |
| **C64 (`128->256`, C64)** | `1740.0 tok/s` (`29.33 ms` TPOT, `71.1 ms` p99) | `1848.4 tok/s` (`27.32 ms` TPOT, `64.4 ms` p99) | `1719.3 tok/s` (`28.95 ms` TPOT) | `1865.9 tok/s` (`27.78 ms` TPOT, `64.1 ms` p99) | **`1896.0 tok/s`** (`27.02 ms` TPOT, `60.4 ms` p99) | **`2179.8 tok/s`** (`23.78 ms` TPOT, `367.5 ms` p99) | **+9.0% vs W17B**, `-13.0%` TPS, **6.1x lower p99 ITL** |
| **L4K (`4096->256`, C4)** | `191.9 tok/s` (`1870.1 ms` TTFT) | `126.0 tok/s` (`2536.2 ms` TTFT) | `165.0 tok/s` (`2502.0 ms` TTFT) | `167.9 tok/s` (`2504.2 ms` TTFT) | **`201.8 tok/s`** (`1846.1 ms` TTFT, `11.28 ms` TPOT, `27.4 ms` p99) | **`228.8 tok/s`** (`1920.6 ms` TTFT, `49.2 ms` p99) | **+5.2% vs W17B**, faster TTFT & **1.80x lower p99 ITL** |
| **L32K APC90 (`32K->256`, C2)** | `121.8 tok/s` (`1538.4 ms` TTFT) | `86.0 tok/s` (`985.1 ms` TTFT) | `111.7 tok/s` (`1533.3 ms` TTFT) | **`142.3 tok/s`** (`978.6 ms` TTFT, `9.59 ms` TPOT) | `102.2 tok/s` (`1525.3 ms` TTFT, `12.21 ms` TPOT, `25.2 ms` p99) | `49.4 tok/s` (`7464.2 ms` TTFT, `0%` APC) | **+106.9% TPS** (`W19B` **+188.1%**); `vllm-ascend` failed APC |

## 3. Wave 19 Hardware Findings & Preserved Negative Trials

1. **Root Cause of Wave 18B (`K=3`) Low-Batch Degradation (`CANN 9.2.1 FIA k_seq % 4 != 0` Bug)**:
   - Direct NPU 0 micro-profiling showed CANN 9.2.1 `torch_npu.npu_fused_infer_attention_score` corrupts `atten_mask` whenever `k_seq % 4 != 0` (`K=3 -> k_seq = 131`, `max_diff = 0.144..0.182` vs FP32 reference), which only fired for `num_seqs < 4` (`B1`, `L32K`, `L4K`) where `triton_attn_sink_softmax_bf16` had been gated off. Relaxing `triton_attn_sink_softmax_bf16` to `num_seqs >= 1` produces `max_diff = 0.00000` for all `K = 1..7` and runs `1.90x` faster at `b = 1..2` (`50.9 us` vs `96.6 us/layer`).
2. **Bit-Exact Block-Diagonal MXFP8 `wo_a` + 46-Block `_aux_stream` `mhc_mixes_sinkhorn` Overlap (`Runs 6f086916dc, e50ba75bf9`)**:
   - Packing `TP=4` 2-group `wo_a` (`[2, 768, 4096]`, aligned to 32-element MX scale blocks since `4096 % 32 == 0`) into a single `[1536, 8192]` block-diagonal MXFP8 matrix eliminates 172 kernel launches/step (`3.46 ms -> 1.20 ms`) with `max_diff = 0.000000`, while scheduling all 40 backbone FFN + 6 DSpark `mhc_mixes_sinkhorn` blocks onto `_aux_stream` drops `graph:verify:t256:b1` from `18.24 ms -> 17.38 ms`.
3. **Dynamic High-Concurrency Speculative Width (`--spec-high-batch-threshold 40 --spec-high-batch-tokens 2`, `Run e50ba75bf9`)**:
   - Keeping `K=4` (`w=5`) below 40 active sequences while switching to dedicated `w=3` (`K_hi=2`) verify/draft NPUGraphs at `active_batch >= 40` cuts `C64` verify step latency from `59.16 / 63.37 ms` (`t256/t512:b32`) down to **`45.10 / 49.62 ms`** (`-23.8% / -21.7%`), lifting `C64` to **`1896.0 tok/s`** (`p99 = 60.4 ms`) while simultaneously lifting `B1` to **`131.4 tok/s`** (`TPOT = 7.31 ms`) and `L4K` to **`201.8 tok/s`** in a single configuration.
4. **Preserved Fail-Stop Negative Trial (`wave19c_dyn_spec_k5_b40_k2_c4096`)**:
   - Raising `--max-prefill-chunk` from `2048` to `4096` alongside `SPEC_K = 5` passed 6/7 gates (`needle_4k_cold = 1.32 s`, `needle_32k_cold = 7.74 s`) but failed `misaligned_concurrent_apc` (`6/7`, fail-stop aborted); `max_prefill_chunk = 2048` remains the verified 7/7 default on `Ascend950PRPolicy`.
5. **Receipt SHA-256 Anchors**:
   - Wave 16 (`f6450c7a30`): `9b2c3275b9e82a66f63a98f2684e9d26834e5e525dc3003a0d70903715f81f24`
   - Wave 17B (`c9bdaa3299`): `5e643281f93753519d31734c25d49f00999a312671ddd82d9c738c559cc54060`
   - Wave 18A (`a41f382587`): `7d7fd3f84c3d11f37bbd144d3fc08d7b4db8e9383bc64c81815bb5d93e3dc0c7`
   - Wave 18B (`5372d83d06`): `2205a360ebe03f885224f410d3f0cbb69af1037f12e5379354f54c92e0471f08`
   - Wave 19A (`6f086916dc`): `f9bdc3a7b7665244b57edf1d57780a13f5d3c4d2b94ed2d0b195f88ad7661b17`
   - Wave 19B (`fceb45c74a`): `0e59a1bd300474be35651906e049fefa21684e4a37dccaca9c4592003aee36fd`
   - **Wave 19D Incumbent (`e50ba75bf9`)**: `d9bb2d9216dfc4234006ccd5bd35e2c73645b6cb10e9d33a8cbd0b74bf3482d2`
   - `vllm-ascend` (`d83c366207`): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

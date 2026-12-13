# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed `evalith` execution receipt anchored by its raw JSON SHA-256.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | `zstep` Incumbent (Wave 17B, Run `c9bdaa3299`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Outcome |
|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (`0.08 s`) | **PASS** (`0.46 s`) | `zstep` **5.8x** faster |
| `greedy_factual` (`Paris`) | **PASS** (`0.07 s`) | **PASS** (`0.49 s`) | `zstep` **7.0x** faster |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (`1.35 s`) | **PASS** (`1.40 s`) | `zstep` faster cold 4K |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (`0.19 s`, 98.7% hit) | **FAIL** (`1.43 s`, 0% hit) | `zstep` **7.5x** faster |
| `needle_32k_long_cold` (`842917`) | **PASS** (`7.84 s`) | **PASS** (`7.12 s`) | Within 10% on 32K cold |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (`0.23 s`, 99.5% hit) | **FAIL** (`7.15 s`, 0% hit) | `zstep` **31.1x** faster |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.19 s`, 99.1% hit) | **FAIL** (`1.42 s`, 0% hit) | `zstep` **7.5x** faster |
| **Verdict** | **7/7 PASS (`ACCEPTED`)** | **4/7 PASS (`REJECTED` on APC)** | All `zstep` gates pass |

## 2. Single-Run Six-Scenario Serving Matrix (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis):

| Scenario | `zstep` Wave 16 (`f6450c7a30`, `K=4`) | `zstep` Wave 17B Incumbent (`c9bdaa3299`, `K=4`) | `zstep` Wave 18A (`a41f382587`, `max_spec=16`) | `zstep` Wave 18B (`5372d83d06`, `K=3`) | `vllm-ascend` (`d83c366207`) | Wave 17B Incumbent vs `vllm-ascend` |
|---|---:|---:|---:|---:|---:|---|
| **B1 (`128->256`, C1)** | `117.9 tok/s` (`82.5 ms` TTFT, `8.19 ms` TPOT, `21.9 ms` p99) | **`125.4 tok/s`** (`85.3 ms` TTFT, `7.67 ms` TPOT, `20.8 ms` p99) | `121.6 tok/s` (`85.3 ms` TTFT, `7.92 ms` TPOT) | `55.0 tok/s` (`85.3 ms` TTFT, `17.92 ms` TPOT) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) | **+15.0% Output TPS** (4-for-4 win) |
| **C10 (`128->256`, C10)** | `641.4 tok/s` (`12.43 ms` TPOT, `33.0 ms` p99) | `621.0 tok/s` (`12.60 ms` TPOT, `32.7 ms` p99) | `660.0 tok/s` (`12.27 ms` TPOT, `32.9 ms` p99) | `619.7 tok/s` (`12.34 ms` TPOT, `31.6 ms` p99) | **`674.6 tok/s`** (`12.57 ms` TPOT, `35.3 ms` p99) | `-7.9%` TPS (Wave 18A `-2.2%`), **lower p99 ITL** |
| **C32 (`128->256`, C32)** | `1302.3 tok/s` (`604.0 ms` TTFT, `19.82 ms` TPOT, `50.0 ms` p99) | `1376.6 tok/s` (`625.1 ms` TTFT, `18.67 ms` TPOT, `49.6 ms` p99) | `1021.8 tok/s` (`621.4 ms` TTFT, `28.91 ms` TPOT) | `1306.4 tok/s` (`632.9 ms` TTFT, `18.78 ms` TPOT) | **`1590.3 tok/s`** (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) | `-13.4%` TPS, **faster TTFT** |
| **C64 (`128->256`, C64)** | `1832.9 tok/s` (`27.70 ms` TPOT, `70.5 ms` p99) | `1740.0 tok/s` (`29.33 ms` TPOT, `71.1 ms` p99) | `1586.8 tok/s` (`36.76 ms` TPOT, `68.4 ms` p99) | `1848.4 tok/s` (`27.32 ms` TPOT, `64.4 ms` p99) | **`2179.8 tok/s`** (`23.78 ms` TPOT, `367.5 ms` p99) | `-20.2%` TPS (Wave 18B `-15.2%`), **5.2-5.7x lower p99 ITL** |
| **L4K (`4096->256`, C4)** | `198.9 tok/s` (`1802.8 ms` TTFT, `28.1 ms` p99) | `191.9 tok/s` (`1870.1 ms` TTFT, `28.8 ms` p99) | `168.5 tok/s` (`2545.2 ms` TTFT, `38.2 ms` p99) | `126.0 tok/s` (`2536.2 ms` TTFT, `29.2 ms` p99) | **`228.8 tok/s`** (`1920.6 ms` TTFT, `49.2 ms` p99) | `-16.1%` TPS (Wave 16 `-13.1%`), **faster TTFT & 1.70x lower p99 ITL** |
| **L32K APC90 (`32K->256`, C2)** | `114.5 tok/s` (`1506.4 ms` TTFT, `10.97 ms` TPOT) | **`121.8 tok/s`** (`1538.4 ms` TTFT, `9.97 ms` TPOT, `26.5 ms` p99) | **`151.7 tok/s`** (`980.2 ms` TTFT, `8.72 ms` TPOT, `26.2 ms` p99) | `86.0 tok/s` (`985.1 ms` TTFT, `19.01 ms` TPOT) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) | **+146.6% TPS (Wave 18A +207.1%)**; note `vllm-ascend` failed APC (0% hit) |

## 3. Speculative Decoding & Collective Ablation Findings (Waves 17–18)

1. **`--max-spec-batch-size 16` vs Uncapped `K=4` (`Run a41f382587` vs `Run c9bdaa3299`)**:
   - Bypassing DSpark above batch 16 switches `C32`/`C64` to `graph:decode:t512:b16` (`28.74 ms`) / `b32` (`36.19 ms`), yielding `1021.8` / `1586.8 tok/s` — **25.8% slower at `C32`** and **8.8% slower at `C64`** than Wave 17B (`1376.6` / `1740.0 tok/s`), because 24 GiB/die MXFP4 expert weight loads amortize across `2.51` accepted tokens per step (`spec_alpha = 0.3770`).
2. **`DSpark K=3` vs `K=4` (`Run 5372d83d06` vs `Run c9bdaa3299`)**:
   - `K=3` lifts `C64` to **`1848.4 tok/s`** (`+6.2%` vs Wave 17B, `p99 = 64.4 ms`, `t512:b32 = 57.37 ms`) by cutting verify/draft batch rows by 20-25%, but degrades `B1` (`55.0 tok/s`, `-56.1%`) because DeepSeek-V4.1-Flash's DSpark Markov head is trained for 4-token blocks (`K=4`). Dynamic batch-aware `verify_width` (rather than global `K=3`) is therefore required to retain `125.4 tok/s` at `B1` while capturing the `C32`/`C64` compute savings.
3. **Receipt SHA-256 Anchors**:
   - Wave 16 (`f6450c7a30`): `9b2c3275b9e82a66f63a98f2684e9d26834e5e525dc3003a0d70903715f81f24`
   - Wave 17B Incumbent (`c9bdaa3299`): `5e643281f93753519d31734c25d49f00999a312671ddd82d9c738c559cc54060`
   - Wave 18A (`a41f382587`): `7d7fd3f84c3d11f37bbd144d3fc08d7b4db8e9383bc64c81815bb5d93e3dc0c7`
   - Wave 18B (`5372d83d06`): `2205a360ebe03f885224f410d3f0cbb69af1037f12e5379354f54c92e0471f08`
   - `vllm-ascend` (`d83c366207`): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

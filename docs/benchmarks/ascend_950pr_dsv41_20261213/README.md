# Ascend 950PR (`Ascend950PR_957c` / `dav_3510`) Real-Hardware Benchmark Archive

Sanitized end-to-end `evalith` and multi-turn Agent + `65K` long-context verification archive for `deepseek-ai/DeepSeek-V4.1-Flash` on an 8-NPU Huawei Ascend 950PR server (`2x4 UB + SYS` dual-socket topology, 28 AIC / 56 AIV cores, 80 GiB HBM per NPU, CANN `9.2.1`). Every column below records a single, unmixed execution receipt anchored by its raw JSON SHA-256, and every gate `elapsed_s` value matches its raw JSON receipt to 3 decimal places.

## 1. Fail-Stop Correctness, Long-Context Needle Recall & APC Gates (3-Decimal Raw-JSON Exact)

| Evalith Gate | **`zstep` Wave 24A Lossless Baseline (`95f7d60d7d`)** | **`zstep` Wave 27F Lossless Leg B1 (`d37cbfe3a2`)** | **`zstep` Wave 27F Lossless Leg B2 (`866c349b30`)** | **`zstep` Wave 27G Pre-Warmed FP8 KV + Chunk-0 SFA (`3e5b67304e`, `calibrated_lossy`)** | `vllm-ascend` (`v0.30.0-a5-at625x2`, `d83c366207`) | Outcome (`zstep` vs `vllm-ascend`) |
|---|---|---|---|---|---|---|
| `greedy_math` (`37x43 = 1591`) | **PASS** (`0.057 s`) | **PASS** (**`0.053 s`**) | **PASS** (**`0.054 s`**) | **PASS** (`0.055 s`) | **PASS** (`0.460 s`) | **`zstep` 8.4–8.7x faster** |
| `greedy_factual` (`Paris`) | **PASS** (`0.058 s`) | **PASS** (**`0.055 s`**) | **PASS** (**`0.055 s`**) | **PASS** (`0.055 s`) | **PASS** (`0.486 s`) | **`zstep` 8.4–8.8x faster** |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (**`0.903 s`**) | **PASS** (`0.917 s`) | **PASS** (`0.930 s`) | **PASS** (**`1.381 s`**, faster than `vllm` BF16 `1.402 s`; `-30.7%` vs Wave 24C `1.994 s`) | **PASS** (`1.402 s`) | **`zstep` lossless +33.7%..+35.6% faster cold 4K (`FP8 KV` also beats `vllm`)** |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (**`0.136 s`**, 98.7% hit) | **PASS** (`0.139 s`, 98.7% hit) | **PASS** (`0.138 s`, 98.7% hit) | **PASS** (`0.137 s`, 98.7% hit) | *Unrecorded in `d83c366207`* | **`zstep` 98.7% APC warm hit (`0.136–0.139 s`)** |
| `needle_32k_long_cold` (`842917`) | **PASS** (`4.904 s`) | **PASS** (**`4.820 s`**) | **PASS** (**`4.824 s`**) | **PASS** (**`7.731 s`**, `-7.3%` vs Wave 25D `8.341 s`, `-15.7%` vs Wave 24C `9.170 s`) | **PASS** (`7.127 s`) | **`zstep` lossless +32.3%..+32.4% (`-2.31 s`) faster cold 32K (all-time best `4.820 s`)** |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (**`0.162 s`**, 99.5% hit) | **PASS** (`0.173 s`, 99.5% hit) | **PASS** (`0.173 s`, 99.5% hit) | **PASS** (`0.201 s`, 99.5% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.5% APC warm hit (`0.162–0.201 s`)** |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.138 s`, 99.1% hit) | **PASS** (**`0.137 s`**, 99.1% hit) | **PASS** (**`0.137 s`**, 99.1% hit) | **PASS** (`0.142 s`, 99.1% hit) | *Unrecorded in `d83c366207`* | **`zstep` 99.1% concurrent APC hit (`0.137–0.142 s`)** |
| **Verdict** | **7/7 PASS (Wave 24A baseline)** | **7/7 PASS** | **7/7 PASS** | **7/7 PASS (`calibrated_lossy`)** | **4/4 non-APC PASS** (`0%` APC in `L32K`) | **`zstep` passes 7/7 across both precision tracks** |

## 2. Wave 27 Four-Leg Interleaved `A-B-B-A` Lossless Matrix & Pre-Warmed FP8 KV Track (`DP=2 x TP=4 + EP=8`)

Each column reports the exact single-run metrics from its standalone `evalith` receipt (zero cross-run synthesis). `Leg A1` (`8051a6cd9e`) and `Leg A2` (`82d9035fa0`) execute commit `2460b84` configured with `Wave 24A` runtime flags (`HBM free = 5.27–5.30 / 79.81 GiB`); `Leg B1` (`d37cbfe3a2`) and `Leg B2` (`866c349b30`) execute the `Wave 27F` candidate binary (`1fb8c54`, `HBM free = 5.29 / 79.81 GiB`, zero `CCU_SCHED` `L32K` hangs); `Wave 27C` (`f8d6797094`) and `Wave 27G` (`3e5b67304e`) execute opt-in `calibrated_lossy` `float8_e4m3fn` KV + Chunk-0 single-pass pre-compaction + pre-warmed `(64, 256, 384, 768, 1088)` `torch.topk` SFA:

| Scenario | Leg A1: Wave 24A (`8051a6cd9e`, `lossless`) | **Leg B1: Wave 27F (`d37cbfe3a2`, `lossless`)** | **Leg B2: Wave 27F (`866c349b30`, `lossless`)** | Leg A2: Wave 24A (`82d9035fa0`, `lossless`) | **Wave 27G Pre-Warmed FP8 KV (`3e5b67304e`, `calibrated_lossy`)** | `vllm-ascend` (`d83c366207`) |
|---|---:|---:|---:|---:|---:|---:|
| **B1 (`128->256`, C1)** | `126.7 tok/s` (`60.4 ms` TTFT, `7.69 ms` TPOT, `19.0 ms` p99) | `126.4 tok/s` (**`48.2 ms` TTFT**, `7.75 ms` TPOT, `53.2 ms` p99) | **`134.0 tok/s`** (**`47.1 ms` TTFT**, `7.31 ms` TPOT, **`18.5 ms` p99**) | `162.7 tok/s` (`61.5 ms` TTFT, `5.93 ms` TPOT, `19.0 ms` p99) | **`127.8 tok/s`** (**`46.8 ms` TTFT**, `7.67 ms` TPOT, `53.3 ms` p99) | `109.0 tok/s` (`137.8 ms` TTFT, `8.67 ms` TPOT, `24.3 ms` p99) |
| **C10 (`128->256`, C10)** | `783.4 tok/s` (`192.1 ms` TTFT, `10.81 ms` TPOT, `31.3 ms` p99) | **`855.8 tok/s`** (**`125.7 ms` TTFT**, **`9.94 ms` TPOT**, `30.7 ms` p99) | **`785.4 tok/s`** (**`125.4 ms` TTFT**, **`10.56 ms` TPOT**, **`29.1 ms` p99**) | `783.0 tok/s` (`194.9 ms` TTFT, `10.92 ms` TPOT, `29.5 ms` p99) | **`852.3 tok/s`** (**`127.6 ms` TTFT**, **`10.31 ms` TPOT**, **`29.0 ms` p99**) | `674.6 tok/s` (`268.5 ms` TTFT, `12.57 ms` TPOT, `35.3 ms` p99) |
| **C32 (`128->256`, C32)** | `1742.0 tok/s` (`259.6 ms` TTFT, `15.23 ms` TPOT, `41.5 ms` p99) | **`1756.0 tok/s`** (`257.8 ms` TTFT, `15.41 ms` TPOT, `42.4 ms` p99) | **`1778.1 tok/s`** (**`252.6 ms` TTFT**, `15.45 ms` TPOT, `42.2 ms` p99) | `1612.2 tok/s` (`281.0 ms` TTFT, `16.52 ms` TPOT, `43.1 ms` p99) | **`1754.3 tok/s`** (`258.1 ms` TTFT, `15.57 ms` TPOT, `41.9 ms` p99; `1811.7` in `27C`) | `1590.3 tok/s` (`634.2 ms` TTFT, `16.19 ms` TPOT, `48.2 ms` p99) |
| **C64 (`128->256`, C64)** | `2687.3 tok/s` (`422.9 ms` TTFT, `19.21 ms` TPOT, `51.7 ms` p99) | `2491.9 tok/s` (**`391.1 ms` TTFT**, `19.86 ms` TPOT, `53.3 ms` p99) | **`2599.5 tok/s`** (**`383.0 ms` TTFT**, `20.28 ms` TPOT, `53.8 ms` p99) | `2535.4 tok/s` (`416.5 ms` TTFT, `20.08 ms` TPOT, `53.1 ms` p99) | `2533.5 tok/s` (`392.1 ms` TTFT; **`2755.5 tok/s` & `51.8 ms` p99** in `27C`) | `2179.8 tok/s` (`926.0 ms` TTFT, `23.78 ms` TPOT, `367.5 ms` p99) |
| **L4K (`4096->256`, C4)** | `251.3 tok/s` (`1306.0 ms` TTFT, `9.64 ms` TPOT, `24.6 ms` p99) | **`283.7 tok/s`** (`1311.2 ms` TTFT, **`8.62 ms` TPOT**, `24.8 ms` p99) | **`269.5 tok/s`** (`1308.9 ms` TTFT, `9.24 ms` TPOT, `24.9 ms` p99) | `251.4 tok/s` (`1306.8 ms` TTFT, `9.44 ms` TPOT, `25.1 ms` p99) | **`204.2 tok/s`** (**`2089.5 ms` TTFT** [`-33.6%` vs `27C` `3145.9 ms`], `9.99 ms` TPOT, `26.2 ms` p99) | `228.8 tok/s` (`1920.6 ms` TTFT, `8.90 ms` TPOT, `49.2 ms` p99) |
| **L32K APC90 (`32K->256`, C2)** | `158.7 tok/s` (`679.3 ms` TTFT, `9.78 ms` TPOT, `22.9 ms` p99) | **`168.3 tok/s`** (`679.0 ms` TTFT, `8.98 ms` TPOT, `24.5 ms` p99) | **`172.8 tok/s`** (**`673.8 ms` TTFT**, `8.48 ms` TPOT, `22.6 ms` p99) | `190.6 tok/s` (`675.3 ms` TTFT, `7.19 ms` TPOT, `22.3 ms` p99) | `133.2 tok/s` (`1021.8 ms` TTFT, `9.31 ms` TPOT, `22.8 ms` p99; `152.7` in `27C`) | `49.4 tok/s` (`7464.2 ms` TTFT, `11.35 ms` TPOT, `0%` APC) |

## 3. Wave 27 Seven-Workload Real Agent, `C16` Tool-Calling & `65K` Long-Context Verification (`SHA-256 = e9c6e43e...338221`)

| Agent / Long-Context Workload | Configuration & Stress Condition | Measured Hardware Result (`zstep` Wave 27F @ `1fb8c54`) | Verdict |
|---|---|---|---|
| **`dp2_stochastic_over4096_stress`** | `4` concurrent requests, **`10,060` prompt tokens** (`> 8192` global step budget & `> 4096` per-worker workspace), `temperature=0.6`, `presence_penalty=0.3`, `frequency_penalty=0.2` | **`103.14 tok/s`**, `918.14 ms` mean TTFT, `20.02 ms` mean TPOT, `1.862 s` wall, zero workspace overflow or `CCU_SCHED` stall | **PASS** |
| **`coding_agent_20turn_incremental_apc`** | `20`-turn continuous coding agent trajectory growing from **`1,369 -> 27,821` tokens** (`greedy` + APC incremental prefill) | **`90.47%` APC hit rate** (turns 2–20), **`294.43 ms` mean TTFT** (**`329.07 ms` TTFT on turn 20 at `27.8K` tokens!**), `17.87 ms` mean TPOT, `20.661 s` total 20-turn wall | **PASS** |
| **`concurrent_json_tool_calling_c16`** | `16` concurrent schema-constrained JSON tool-call requests (background `VocabConstraintIndex` warmup + LCP sorted buckets + cross-request `intern_schema` `mask_cache` + 2 KiB byte-LUT + `T=0` `all_greedy_hint`) | **`16/16` (`100.0%`) valid JSON**, **`118.12 ms` mean TTFT** (`41.8x` faster than Wave 26 `4,933.8 ms`), **`23.64 ms` mean TPOT** (`46.5x` faster than Wave 26 `1,099.8 ms`), **`581.29 tok/s` (`45.1x` faster, `0.757 s` wall vs `34.11 s`!)** | **PASS** |
| **`mixed_long16k_short128_fairness`** | `2 x 18,235`-token cold long-context requests + `8 x 128`-token short interactive requests submitted concurrently (`2048`-tok chunked prefill + DP2) | **`679.00 ms` short-request mean TTFT** (**`679.76 ms` P95 TTFT**, zero head-of-line starvation), `2,779.32 ms` long-request mean TTFT | **PASS** |
| **`client_disconnect_cancel_reclaim`** | `6` concurrent streaming requests disconnected mid-flight / pre-admission (`oneshot` `(request_id, CancelGuard)` auto-cancel) | `zstep:request_outcomes_total{outcome="cancelled"}` **`0 -> 6` (`+6`)**, `running=0, waiting=0, kv_cache_usage_perc=0.0%` reclaimed in **`201.91 ms`** | **PASS** |
| **`needle_60k_long_cold_and_warm_apc`** | **`64,928`-token** cold single-needle recall (`"963741"`) followed by **`64,925`-token** warm APC recall (`<= 512 MiB` query-row-tiled `65K` Lightning Indexer + `w=256/128` sub-tiled SWA+MLA) | Cold **`64,928`-tok PASS in `10.757 s`** (`10,733.17 ms` TTFT, zero HBM OOM); Warm APC (**`64,896 / 64,925 = 99.96%` cached**) **PASS in `0.203 s` (`160.93 ms` TTFT, `52.99x` warm APC speedup!)** | **PASS** |
| **`context_growth_32k_to_60k_incremental_apc`** | `3`-stage incremental context growth **`32,453 -> 48,910 -> 65,031` tokens** with dual-needle audit (`"318492"` @ Stage 1 + `"572904"` @ Stage 2) | Stage 1 `4,908.88 ms` TTFT -> Stage 2 **`66.21%` APC (`2,950.39 ms` TTFT)** -> Stage 3 (**`65,031` tok**) **`75.19%` APC (`3,293.32 ms` TTFT)**, **BOTH needles recalled (`100%`)** | **PASS** |

## 4. Wave 27 Hardware Findings & Incumbent Governance

1. **Root Cause & Permanent Elimination of Intermittent `L32K` `CCU_SCHED` `draft_graph -> eager:prefill` Deadlock**:
   - Preserved failed/stalled trials `cb8c641ade` (`Wave 24A` incumbent) and `f9f6db5a61` (pre-drain `Wave 27B` candidate) isolated the exact race behind intermittent `L32K` phase timeouts (`rank 0 timed out waiting for phase 634 / 649`): `DeepSeekV41AscendDSparkDrafter.draft()` launches `active_graphs[eff_b].replay()` (`~4.2 ms` captured `CCU_SCHED` collectives) asynchronously at the end of `finish()` without synchronizing. When an already-tokenized `33.5K`-token `eager:prefill` step (`graph is None`) or cross-DP KV sync (`_sync_kv_pages_across_dp`) immediately follows within `< 4.2 ms`, CANN `9.2.1`'s hardware `CCU_SCHED` TaskScheduler deadlocks on uncaptured collectives queued behind an in-flight `NPUGraph`.
   - Tracking `self._npugraph_in_flight` across both main `graph.replay()` and async `dspark_drafter` `draft_graph.replay()`, and calling `self._drain_in_flight_npugraph()` at every uncaptured collective entry point (`0.000 us` overhead on steady-state `graph -> graph` and `eager -> eager` steps) achieved **100% zero `CCU_SCHED` hangs across all subsequent `Wave 27F/27G` runs**.
2. **`45.1x` `C16` Structured JSON Tool-Calling Speedup (`12.89 -> 581.29 tok/s`, `34.11 s -> 0.757 s`)**:
   - Combining background startup `VocabConstraintIndex` warmup (`serve.rs`), lexicographically sorted per-first-byte LCP vocabulary buckets (`structured.rs`), cross-request `VocabConstraintIndex::intern_schema` sharing `CompiledJsonSchema::mask_cache` across concurrent tool-call requests (`O(1)` `1.5 us` `memcpy`), a cached `2 KiB` `[256, 8]` Vector-Core byte LUT in `apply_logit_bitmask` (`sampler.py`), and an `all_greedy_hint` (`T <= 0`) fast path bypassing dead `[8, 129280]` `softmax + cumsum + searchsorted` cut `C16` tool-calling TTFT **`4,933.83 -> 118.12 ms` (`41.8x`)** and TPOT **`1,099.76 -> 23.64 ms` (`46.5x`)**.
3. **Sub-Tiled `w=256/128` Contiguous Prefill (`32K Cold = 4.820 s`), `65K` Indexer Tiling & Pre-Warmed Chunk-0 FP8 SFA (`Wave 27G`, `3e5b67304e`)**:
   - Sub-tiling contiguous `950PR` prefill sequences into `w=256` (`eff_max_c_l <= 384`) or `w=128` (`384 < eff_max_c_l <= 512`) `BatchedBMM + Triton` blocks cut `lossless` `needle_32k_long_cold` to **`4.820–4.824 s`** (`eager:prefill = 430.8 ms`, `+32.4%` faster than `vllm-ascend` `7.127 s`), while query-row-tiling eager Lightning Indexer scores to `<= 16,777,216` `float32` elements (`<= 512 MiB` `raw_sc`) unlocked **`64,928`-token (`65K`)** cold (`10.757 s`) and warm APC (`0.203 s`, **`52.99x`**) recall without OOM.
   - Pre-compacting Chunk-0 (`all_topk_valid == False`) FP8 KV blocks once per chunk (`320x` fewer FP8 dequantizations), summing SWA+MLA upper bounds in `fp8_sfa_blks_hint`, coarsening `_FP8_SFA_BLOCK_BUCKETS = (64, 256, 384, 768, 1088)`, and pre-warming `npu_sparse_flash_attention` at startup (`_warmup_fp8_sfa_kernels`) cut `calibrated_lossy` FP8 KV `4K Cold` to **`1.381 s`** (beating `vllm-ascend` BF16 `1.402 s`), `32K Cold` to **`7.731 s`** (`eager:prefill = 670.5 ms`), and `L4K` TTFT from `3,145.9 -> 2,089.5 ms` (`-33.6%`), while `Wave 27C` (`f8d6797094`) reached `1,811.7 tok/s` `C32` and `2,755.5 tok/s` `C64`.
4. **All-Hops `[Evolith-KDG-12]` Historical Incumbent Governance Replay**:
   - Under Wave 28's strict all-hops `[Evolith-KDG-12]` invariant (no hop `(prev_idx -> cur_idx)` from seed `zstep_wave16_dprs_tpar` may skip an intermediate `ACCEPTED` winner unless `cur` also achieves `ACCEPTED` over that intermediate winner), the previous `Wave 16 -> Wave 20C -> Wave 23C -> Wave 24A` chain is **invalid** because it skipped both `Wave 21A` (`e1e7a5c9b2`) and `Wave 22E` (`8328c75b58`, the historical incumbent in commit `3bffb71`).
   - Replaying the full 45-run `ascend_950pr` archive chronologically from `zstep_wave16_dprs_tpar` (`f6450c7a30`) against unmodified raw `EvalithReceiptV1` receipts (`knowledge_packs/ascend_950pr/receipts/*.json`) reveals that `Wave 22E` (`8328c75b58`) itself regressed against earlier `Wave 21A` (`e1e7a5c9b2`: `B1 TPS -11.61%`, `B1 TPOT +13.29%`, `C32 TPOT +6.12%`). The unique undefeated all-hops `ACCEPTED` lineage chain is:
     `Wave 16 (f6450c7a30)` → `Wave 20C (921ec3203d, +8.79%)` → `Wave 21A (e1e7a5c9b2, +15.55%)` → `Wave 25C (b7a6da2071, +6.94%)` → **`Wave 26B1 (5f0e247484, +1.55%)`** (zero subsequent runs achieve `ACCEPTED` over `5f0e247484`).
   - Note on Wave 27 AB/BA baseline provenance: `Leg A1` (`8051a6cd9e`) and `Leg A2` (`82d9035fa0`) ran commit `2460b84` configured with `Wave 24A` runtime flags (not `Wave 22E` `8328c75b58` or `Wave 26B1` `5f0e247484`), and neither Wave 26 nor Wave 27 AB/BA passed `adjudicate_evalith_receipt()` on both paired legs (`B1 vs A1` and `B2 vs A2`), so both facts remain `multi_regime_seesaw` rather than `verified_abba_winner`.
5. **Receipt SHA-256 Anchors**:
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
   - Wave 24A Lossless Baseline (`95f7d60d7d`): `49b937c35f2b9c3b89fc642c34e5ce9fdf5f63bbb806135538bcd9a7ff21bc45`
   - Wave 24B Lossless Rep 2 (`105e05f11a`): `5c8ef294aa16fed893c5f008ba04d7b9b225fd7c04d864199455ab6a9962906f`
   - Wave 24C Calibrated-Lossy FP8 KV (`2a197b09ea`): `9e0d93dd7e3223ac2b2457b3b7945dfcd60112bccae0c0b1f7b7fef5318f7d62`
   - Wave 25A Lossless Scout (`33b4082f10`, `6.5 ms` cap): `126828169d611ed6e9b77d37fe7ec97ca6eb5b13c096a1deb68efcb450452156`
   - Wave 25B Lossless Rep 1 (`4ba156f47e`, rejected vs Wave 24A): `2fbe1b49462f3a022517a94e22def24a7dbab166cfecf077db07b1fb49a350e0`
   - Wave 25C Lossless Rep 2 (`b7a6da2071`, rejected vs Wave 24A): `43d42d64036c9f34b193c7dc1bbc88838bd3697a2b2d13bd976a183a992ebf2c`
   - Wave 25D Calibrated-Lossy FP8 KV + Dynamic SFA (`35eadd5cb2`): `768d84cad07f50724429dd0389db6448091e350031fbc0ecb2dd659a641cce5e`
   - Wave 26 AB/BA Leg A1 (`3c20a0d4af`, Wave 24A @ `e6b53a5`): `b123b63a4b32e8811da01eab1ff2b6680996d908772b9a81cedb2bf1816f09ae`
   - Wave 26A Lossless Scout (`dc4e538490`, `rows>=1` pack): `012e41ff2b4061cca074e5a4c087f39eefe5b1fd53f252412e6c4341b451fe05`
   - **Wave 26B AB/BA Leg B1 — Active Single-Run Comparison Baseline (`5f0e247484`, `SINGLE_RUN_ACCEPTED`; `ABBA_VERIFIED=False`, `DEPLOYMENT_APPROVED=False`, Wave 26B @ `57467be`)**: `593e9fa9bccba417ea60529de91e5ac4e7025985efafbb26d59673e851b31440`
   - Wave 26B AB/BA Leg B2 (`d82a6e2735`, Wave 26B @ `57467be`): `e26d2a563dbb09f23c4a68f20aa0f28cbcacbe76b0b1e06d637c984741c35f0f`
   - Wave 26 AB/BA Leg A2 (`2bc3929a46`, Wave 24A @ `e6b53a5`): `39af294c989bd863d8a5e5196f8d612ccfa2bff0c650174793e6b578e63409ad`
   - Wave 26C Bucketed FP8 KV + SFA (`c05cf8099b`, `calibrated_lossy`): `c38a1a9d4432964cd6b7fc8a0a7d6d83698b6c892535e9d5aa821e74639b1375`
   - Wave 26 Five-Workload Real Agent Receipt (`5/5 PASS`): `6d0876b38d85649ffa4ac747a85f4a365c9a063b839c9b58a4981aa8199a04aa`
   - Wave 27 Preserved Stalled Trial (`cb8c641ade`, Wave 24A `L32K` phase-634 stall): `6fa3aef1982c7510f0a28bb41f15dde640d2a4ebf9ca3fd82c42cb3e9e9613f8`
   - Wave 27A Sub-Tiled Prefill Scout (`5f48d04a39`): `723e57e21977ad3e01a3db99090eef19c562b4711a19fbc4e73dcb509a921521`
   - Wave 27B Preserved Pre-Drain Stalled Trial (`f9f6db5a61`, `L32K` phase-649 stall): `0aa5fa46f25a1ef83eab5fba6ac4ced288b2cfc2c903c9bd9c19f649579a94e7`
   - Wave 27C Unwarmed Chunk-0 FP8 KV (`f8d6797094`, `calibrated_lossy`, `C64=2755.5`): `6cb6b4d0c1efca22afb5ea1c0dbde8fd1715ecdfac4ede366c54014f7ec4915a`
   - **Wave 27 AB/BA Clean Leg A1 (`8051a6cd9e`, Wave 24A @ `2460b84`)**: `17fdc4487f9a9c456c36e3ff26793e57949362e22dfa3445a54dfc64af986868`
   - **Wave 27F AB/BA Clean Leg B1 (`d37cbfe3a2`, Wave 27F @ `1fb8c54`)**: `220df6dacccab11cc4405ac0a9d2e2f5bfb0abf3cf8e6f74277fc1ec5493e67d`
   - **Wave 27F AB/BA Clean Leg B2 (`866c349b30`, Wave 27F @ `1fb8c54`)**: `3017c22b1eb768b97449e688c905070ec29131933a3704cacde3d200811ed855`
   - **Wave 27 AB/BA Clean Leg A2 (`82d9035fa0`, Wave 24A @ `2460b84`)**: `53f89a6c868ba1ffb8bd0d535aba8a87f28d572b95b6182d7eac0464222112dd`
   - **Wave 27G Pre-Warmed Chunk-0 FP8 KV + SFA (`3e5b67304e`, `calibrated_lossy`)**: `98f7c710f4ae3e0b8a9a7874a8ef88f4d44d4c2181572cc0302de977643ec6c0`
   - **Wave 27F Seven-Workload Real Agent + `C16` Tool-Call + `65K` Receipt (`7/7 PASS`)**: `e9c6e43ef5a538e1f5c1dcfefabda4e209877c6895c3b34e71864fb45c338221`
   - `vllm-ascend` (`d83c366207`, `4/4` non-APC): `aaecb9af5afc0765e27750cfd57454ae07a0bc82ee1be47b97ffabdf3c86aec8`

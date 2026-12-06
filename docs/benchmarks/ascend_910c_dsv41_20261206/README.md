# `DeepSeek-V4.1-Flash` (`476 GiB`) — `16 × Huawei Ascend 910C` 对比 `vllm-ascend` 实测归档

- **评测日期**：`2026-12-06`
- **代码基线**：`zstep` `main` @ `1430835`（PR `#136`–`#175`：原生 Atlas A3 主干 + `DSpark` 3 层 `MegaMoE W4A8` 位拆解偏移代数消去、`dsv41_swa_mla_kv_gather` 融合核、`HostDramKvTier` 跨请求 DRAM 前缀缓存、`19.2×` `FlashOffloading` MLA 卸载引擎、全路径 MTE2 一致 4 槽 `HCCS P2P` 集合通信与多档 `NPUGraph`）
- **对标基线**：`vllm-ascend`（`v0.30.0-a3` Atlas A3 基线）
- **硬件拓扑**：`16 × Huawei Ascend 910C Dies`（8 张双 Die 910C 卡，`20 AIC + 40 AIV / Die`，`61.27 GiB` HBM/Die，HCCS 全互联 P2P，`CANN 9.3.0-beta.1`），默认拓扑 `DP=2 / TP=8` Attention + `EP=16` MoE（可选 `DP=4 / TP=4 / EP=16`）
- **归档文件**：
  - 四宫格矢量对比图：[`ascend_910c_dsv41_vs_vllm_ascend_20261206.svg`](./ascend_910c_dsv41_vs_vllm_ascend_20261206.svg)
  - 完整结构化实测数据：[`ascend_910c_dsv41_vs_vllm_ascend_20261206.json`](./ascend_910c_dsv41_vs_vllm_ascend_20261206.json)

---

## 1. 四宫格全景对比图

![zstep vs vllm-ascend on 16x Huawei Ascend 910C](./ascend_910c_dsv41_vs_vllm_ascend_20261206.svg)

---

## 2. 同口径 `3×256` 无缓存服务对标（`C=10`, `ISL=128, OSL=100`, `--no-enable-prefix-caching`, `K=4`）

| 阶段 / 引擎版本 | 3 轮中位 Mean TPOT (`ms`) | 单轮最优 TPOT (`ms`) | 3 轮中位输出吞吐 (`tok/s`) | 单轮峰值吞吐 (`tok/s`) | 每 Die 空闲 HBM (`GiB`) | 相对 `vllm-ascend` 收益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`vllm-ascend` (`v0.30.0-a3`)** | `33.07` | — | `279.56` | — | — | `1.00×` 基准 |
| `zstep` PR `#160`（Prefill `NPUGraph`） | `35.30` | — | `251.40` | — | — | `-10.07%` 吞吐 |
| `zstep` PR `#162`（`--spec-mixed-prefill` 双区混跑图） | `32.94` | `32.79` (P50) | `280.87` | — | — | **`+0.47%` 吞吐 / `-0.39%` TPOT**（首次双指标反超，`0` Eager 步） |
| `zstep` PR `#164`（5 个融合 Ascend C 核 + SWA 修正） | `30.59` | `29.79` | `296.47` | `304.52` | `6.59 / 61.27` | **`+6.05%` 吞吐 / `-7.50%` TPOT** |
| `zstep` PR `#166`（全路径 4 槽 `HCCS P2P` + `vb=5`） | `29.63` | `28.87` | `305.32` | `315.06` | `6.38 / 61.27` | **`+9.21%` 中位 / `+12.70%` 峰值吞吐** |
| `zstep` PR `#170`（P2P 安全 `_aux_stream` 重叠 + `tier=256`） | `28.81` | `27.99` | `316.19` | `323.56` | `6.66 / 61.27` | **`+13.10%` 中位 / `+15.74%` 峰值吞吐**（TPOT `-12.88%`） |
| `zstep` PR `#172`（原生 `MegaMoE W4A8` + `DSpark` 快路径） | `26.75` | `26.44` | `338.34` | `341.49` | `20.81 / 61.27` | `+21.03%` 中位 / `+22.15%` 峰值吞吐，TPOT `-19.11%`，整机省 `+226.4 GiB` HBM |
| **`zstep` PR `#175`（`DSpark W4A8` + 融合 `swa_mla_kv_gather` + `HostDramKvTier` + `FlashOffloading`）** | **`26.30`** | **`26.05`** | **`341.07`** | **`345.99`** | **`21.92 / 61.27`** | **`+22.00%` 中位 / `+23.76%` 峰值吞吐，TPOT `-20.47%`（峰值 `-21.23%` / 解码快 `+26.95%`），整机省 `+244.2 GiB` HBM** |

---

## 3. 全场景并发扩展（`B=1` 交互 → `4K` 长上下文 → `B=384` 大批吞吐）

| 负载档位 | 并行与投机模式 | 输出吞吐 (`tok/s`) | 首字 / 步进延迟 | 关键验证指标 |
| :--- | :--- | :---: | :---: | :--- |
| **`B=1` 初始基线（PR `#136`）** | `TP8×EP2` MXFP4 Eager | `4.22` | TPOT `237.1 ms` | 首版 8 个自定义 Ascend C 算子打通真权重 |
| **`B=1` 单流终局（PR `#157/#160`）** | `DP2/TP8/EP16` + `DSpark` + Prefill 图 | **`42.83`** | **TPOT `23.35 ms` / TTFT `109.7 ms`** | 较初始基线跃升 **`10.15×`**；Prefill 图较 Eager 快 **`3.17×`** |
| **`B=4` 在线交互（PR `#160`）** | `DP4/TP4/EP16` (`K=3`) | **`142.50`** | TTFT `130.6 ms` | 支持任意 `DP=2/4` 均衡槽位分配 |
| **`B=16` 在线并发（PR `#160`）** | `DP2/TP8/EP16` (`K=4`) | **`375.60`** | TPOT `34.63 ms` | 100% `NPUGraph` 命中 |
| **`B=32` 在线并发（PR `#160`）** | `DP2/TP8/EP16` (`K=5`) | **`584.30`** | TPOT `42.58 ms` | 零 Eager 回退 |
| **`B=64` 高并发服务（PR `#160`）** | `DP4/TP4/EP16` (`K=3`) | **`856.80`** | P50 TPOT `53.90 ms` / TTFT `1,646.6 ms` | P99 ITL `397.9 ms` |
| **`B=384` 离线/批吞吐（PR `#139`）** | `DP2×TP8 + EP16` (`spec=none`) | **`1,059.10` E2E / `1,319.60` 稳态解码** | — | **`384/384` 序列严格隔离验证通过** |
| **`4,210` tok 长上下文（PR `#157/#160`）** | 多档 `tier=8192 NPUGraph` | — | **TPOT `28.68 ms`** | 较 `96–114 ms` Eager 回退提速 **`~3.66×`** |

---

## 4. 核心工程机制归因

1. **原生 Atlas A3 `MegaMoE W4A8` 位拆解偏移代数消去（PR `#172`）**：利用 `quant_per_row_mse_s4 -> FRACTAL_NZ -> npu_convert_weight_to_int4pack` 压缩 40 层路由专家权重，并通过 `l1_bias / l2_bias = 8.0 * sum_k(W_q[k, n]) * s_w[n]` 代数精确消去 Atlas A3 动态 INT8 位拆解固有 `+8` 偏置，在提升吞吐的同时每 Die 释放 **`+14.15 GiB`** HBM（16 Die 合计 **`+226.4 GiB`**）；另有可选单核 `MIX_AIC_1_2` 原生 `mad_s4` 核（PR `#168`，40 层 Cube 仅 `17.75 ms` / `956.8 GB/s`，每 Die 空闲达 `23.16 GiB`）。
2. **全路径 MTE2 一致 `HCCS P2P` 集合通信与双流重叠（PR `#166/#170/#172`）**：4 槽 8 MB 乒乓缓冲绕过 Scalar D-Cache 轮询远端标志（`53.1 µs` AllGather / `63.3 µs` AllReduce，连续 50,000 次 16-Die 压测 `0` 死锁），并将 80 次 `mhc_mixes_sinkhorn` 与 `shared_experts` 安全隐藏在非 P2P 窗口及 `MegaMoE` 背后。
3. **自定义 `Ascend C (__aicore__)` 融合核与全区 `NPUGraph`（PR `#160/#162/#164/#175`）**：`dsv41_swa_mla_kv_gather` 将每层 5 次 KV 索引/收集融为 1 次纯 DMA 核（每步少发射 175 个核，35 层压缩 MLA 中 **27 层完全跳过 HBM Gather** 直接复用 L2 缓存）；`dsv41_comp_cr2_pool_norm_rope_scatter`（`4.75 → 0.25 ms`, **`19×`**）、`dsv41_qkv_norm_rope_scatter`（`2.76 → 0.58 ms`, **`4.75×`**）、`dsv41_router_topk_bf16`（`3.21 → 1.05 ms`, **`3.06×`**）、`dsv41_mhc_gemv_bf16_f32`（`13.55 → 4.68 ms`, **`2.90×`**），配合 `verify + prefill + mixed` 多档 `NPUGraph` 实现全程 `0` Eager 回退。
4. **`HostDramKvTier` 跨请求 DRAM 缓存与 `FlashOffloading` 分层卸载（PR `#175`）**：`aclrtMallocHost` 异步流支持 `none / lossless (ZKV1 0-ULP) / int8 (1.99×)` 三种编码，跨请求驱逐重载 **100% 逐 bit 精确一致** 并将冷预填充由 `460.1 ms` 缩短至 **`267.2 ms`**（**`1.72×`**）；`AscendFlashOffloadEngine` 仅卸载 4 个共享压缩 MLA 源层（每页 **`320 KiB`** vs 全量 KV `6.00 MiB`，体积缩小 **`19.2×`**），在 `1,536`-token 热缓存容纳 `2,985`-token（并发 `DP=2` 共 `5,970` tok，`2.46 s` E2E）三针大海捞针测试中实现 **100% 精确召回** 且 `dirty_evictions_d2h = 0`。

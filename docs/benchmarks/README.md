# Benchmark 单一事实源说明 (Single Source of Truth)

本目录是 Evolith 精选实测结果的**归档事实源**。为避免"双份维护漂移"，明确两类 benchmark 目录的职责与权威性：

## 1. 顶层 `docs/benchmarks/`（本目录，git 跟踪，权威）

Evolith 自身产出的精选 campaign 报告，是**对外引用的单一事实源**：

- [Qwen4 TP2/4/8 与 MoE 分块筛选](qwen4-6000d-topology/README.md) — RTX 6000D 全模型结果和跨 TP 输出差异。
- [Qwen4 TP2 编译缓存实验](qwen4-tp2-6000d/README.md) — 首次并发与稳定吞吐分开记录。
- [SM120 AllReduce](sm120-collectives-20261230/README.md) — 算子级通信延迟与数值检查。
- `sm120_6000d_rsi_20261127/` — SM120 6000D DeepSeek-V4.1-Flash RSI 多轮 campaign（round1–8）实测结果。
- `sm120_6000d_dsv41_v160_20261207/` — SM120 6000D `DeepSeek-V4.1-Flash` `TP=8` 在 `zstep v1.6.0 (@ 8cf2ae4)` 下的最新在线服务基线复测（`10,240` KV 页 = `1.31M` tokens、`66.0 GiB/GPU`、对比 `vLLM 0.31.0` / 历史 `@ 8e6832e` / 强制 `LOC` 无 P2P 消融），含四宫格矢量图（`vllm_bench_serve_6000d_dsv41_v160_tp8_20261207.svg`）、结构化数据（`vllm_bench_serve_6000d_dsv41_v160_tp8_20261207.json`）与评测报告（`README.md`）。
- `sm120_6000d_hy4_flash_20261206/` — SM120 6000D `Hy4-flash-FP8 (267B)` `TP=8` Phase-2 演化验证（`hy4_flash_phase2_abba_dfly2_verify.json`）及官方 `vllm bench serve` 对比标准 `vLLM 0.31.0` / 上游 `vLLM 0.34` SM120 的四宫格矢量图（`vllm_bench_serve_6000d_hy4_flash_tp8_20261206.svg`）、结构化数据（`vllm_bench_serve_6000d_hy4_flash_tp8_20261206.json`）与评测报告（`README.md`）。
- `sm120_6000d_qwen4_20261206/` — SM120 6000D `Qwen4-35B-A3B` `TP=8` + `MTP k=3` 共享原语冷启动 `AB/BA` 验证结果。
- `sm120_6000d_qwen4_dual_epoch_rsi_20261225/` — SM120 `8× RTX 6000D` `Qwen4-35B-A3B`（TP=2, MTP-3）在 `evolith@6a715bf` + `XEngine@c887042` 上无人值守 **80 代 / 23.43 GPU-h 双 Epoch 自托管 RSI 实测归档**（`80/80` 认证自托管率 `100%`，其中 70 成功 / 10 补丁格式失败；接受赢家 `g0056-3baf036e` `+3.64%` geomean / `lcb_2se=+3.41%`；真实蓝绿受控升级 `canary_parity=1.0`，切流前 Canary 解码吞吐 `-1.41%` / 平均延迟 `+1.18%`、切流后复验延迟 `-2.84%`；Epoch 2 继承赢家运行 24 代）。
- `ascend_910c_dsv41_20261206/` — `16 × Huawei Ascend 910C (Atlas A3, CANN 9.3.0-beta.1)` `DeepSeek-V4.1-Flash` 对比 `vllm-ascend v0.30.0-a3` 四宫格矢量图（`ascend_910c_dsv41_vs_vllm_ascend_20261206.svg`）、结构化数据（`.json`）与报告（`README.md`）。
- `ascend_910c_dsv41_wave7_wave8_20261208/` — `16 × Huawei Ascend910_9392` `DeepSeek-V4.1-Flash` Wave-5 → Wave-6（PR `#192`）→ Wave-7（PR `#194` `MIX_AIC_1_2` MLA 融合）→ Wave-8（PR `#197` 纯 AIV FP32 Indexer TopK-512 & ReLU 加权求和）在 `DP=2/TP=8`（`b1..l16k`）与 `DP=4/TP=4`（`b1..l4k`）上的同构建 A/B 实测归档（`l4k` `43.37 → 192.37 tok/s` `4.44×`、`l16k` `+21.0%`、`eager:prefill` `-21.1%`），含四宫格矢量图（`ascend_910c_dsv41_wave7_wave8_20261208.svg`）、Die-0 设备侧真时微基准、被证伪机制与结构化数据（`.json`）。
- `ascend_910c_qwen38_flash_next_20261208/` — `16 × Huawei Ascend910_9392`（CANN `9.3.0-beta.1`）`Qwen3.8-Flash-Next`（`zstep` PR `#207` `mix_w8a8` + 内联 HCCS P2P AllReduce + `T=1024` prefill + MTP-3）对比 `vllm-ascend 0.34.0` 的 8-Die TP=8 全项实测归档（冷启动 `10.5×`、`c=1` `2.11×`、`c=8` `6.43×`、`c=32` `1.51×`、`c=64` `1.32×`，HBM `-6.5 GiB/die`）与 16-Die `2 × TP=8` 满卡扩展结果（`c=128` 聚合 `3,692.4 tok/s`）。
- `ppu_zw810e_sail_20261128/` 与 `approved-sail-policy-gen6.json` — PPU-ZW810E SAIL 策略演化与晋升报告。
- `ppu_zw810e_qwen4_mtp3_20261207/` — `8 × T-Head PPU-ZW810E` `Qwen4-35B-A3B` MTP-3 对比 PPU 官方 `vLLM` MTP-3（15/16 全面领先 `1.09×–1.94×`，无崩溃扩展至 `c=64` `3,180.1 tok/s`，`120K` 领先 `1.88×`）及 `DeepSeek-V4.1-Flash`（`476 GiB` MXFP4）对比官方 `vLLM` / `SGLang` 能力边界实证，含四宫格矢量图（`sail_zw810e_qwen4_mtp3_highconc_20261207.svg`）、脱敏结构化数据（`.json`）与报告（`README.md`）。
- `dsv41_cross_hw_vs_vllm_20261207/` — `DeepSeek-V4.1-Flash` 跨三平台（`8 × RTX 6000D` / `16 × Ascend 910C` Wave 4 / `8 × PPU-ZW810E`）对比 `vLLM` 标准的 Xinfer 配色对比图（`01_dsv41_all_hw_overview_xinfer.svg`、`02_dsv41_longctx_and_scaling_xinfer.svg`）、结构化数据（`.json`）与报告（`README.md`）。
- `summary_20261208/` — **最新多硬件多模型实测基准总览（2026-12-08）**，含完整报告（`README.md`）、统一结构化数据（`benchmark_summary_20261208.json`）与 5 张 Xinfer 配色矢量图（`charts/01..05.svg`），同步纳入 `16 × Ascend 910C` Wave-7/Wave-8、`8 × RTX 6000D` `v1.6.0` / `Hy4-flash-FP8` / `Qwen4` / `Qwen3.5`、`8 × PPU-ZW810E` SAIL Gen-6 与 `810E vs vLLM / SGLang` 实测对标。
- `summary_20261206/` — 历史多硬件多模型优化数据总览归档（`optimization-summary.md` 与 `charts/01..07.svg`，保留不改）。
- `vllm-bench-matrix-standard.md`、`ppu-zw810e-sail-gen6-rsi-2026-11-30.md` — 评测标准与阶段总结。

这些文件被文档与测试引用为权威来源（如 `tests/test_multi_hw_structure.py` 读取
`ppu_zw810e_sail_20261128/approved_sail_policy.json`）。**晋升/对外引用的实测数字以本目录为准。**

## 2. `targets/zstep/candidates/*/docs/benchmarks/`（git 忽略，非权威）

这些是 [`zstep`](https://github.com/EeroEternal/zstep) **上游源码树自带的 benchmark ledger**
在每个候选工作区（冻结的源码副本）中的本地快照。它们：

- **不被 git 跟踪**（`/targets/` 在 `.gitignore` 中），仅用于本地 profiling / redteam 反射卡读取
  （见 `src/evolith/zstep/profiling.py`、`src/evolith/zstep/redteam.py`）。
- 是上游产物，**不是** Evolith 精选结果的副本，命名与内容均与本目录不重复。
- 不应被当作对外引用的事实源；它们的存在是为让候选源码树保持上游结构完整。

## 维护规则

- 新增对外引用的实测结果 → 归档到本目录对应子目录，并在本 README 登记。
- 不要把本目录的文件复制到 `targets/` 候选树，也不要反向从候选树提升数字到本目录（晋升须经
  `evaluate_candidate` 的实测门控，再人工精选至此）。
- 历史失败 trials 与完整 evidence 留在 `.evolith/zstep-rsi/.../evidence/`，本目录只放精选结论。

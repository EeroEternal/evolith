# SM120 8× RTX 6000D `Qwen4-35B-A3B` 80 代双 Epoch 自托管 RSI 实测归档（2026-12-25）

本目录归档了 Evolith（`6a715bf`，含 PR #209 强自托管认证/受控升级与 PR #210 Dispatch Verifier）在 `8× NVIDIA RTX 6000D`（SM120）上，针对 `XEngine@c887042`（含本地 TP=2 batch/chunk-invariant `qwen4_bi_linear` 无损基线 `752e911`）执行的 **80 代 / 23.43 GPU-h 无人值守双 Epoch 自托管 RSI 实测**（Issue #208 P1-2）。

## 1. 实验拓扑与未削弱门禁

- **硬件分配**（单机 `8× RTX 6000D`，85.6 GiB HBM/卡）：
  - **Slot 0（Epoch 1 生产自托管服务）**：2× GPU（TP=2，`Qwen4-35B-A3B` MTP-3，`max_model_len=65536`）
  - **Slot 1（Epoch 2 蓝绿受控升级槽）**：2× GPU（TP=2，自动编译接受赢家 `COMMIT_SHA`、离线重建 `evokernels` wheel、执行灰度贪心 parity + 延迟门禁与切流）
  - **独立验证池（Screen + 3 轮交错 AB/BA/AB Verify）**：2× GPU（`sm120-2x6000d-tp2`）
- **严格可信门禁（全程未放宽）**：
  - `min_geomean_gain=0.03`（3.0%）、`max_tier_throughput_regression=0.03`、`min_paired_se_z=2.0`、`repeats=3`（交错 AB/BA/AB）
  - 完整无损 `[Evolith-Parity-01/02/03]`：`all_matched=True`、`batched_vs_single_exact_match=True`、`chunked_vs_unchunked_exact_match=True`、`TRITON_RECOMPILATIONS=0`
  - PR #210 Dispatch Verifier（8,640 组 + `sm120_config.py` / `env_config.py`）
  - 受控升级门禁：`self_host_rollout_max_latency_regression=1.05` + 贪心 Canary 100% 一致性 + 切流后二次 Canary 复验

## 2. 接受赢家 `g0056-3baf036e`（+3.64% Verified Geomean）

在补充 SM120 101 KB/CTA 共享内存物理约束指引（`memory/directives.md`）后，自托管 `Qwen4-35B-A3B` 基于历史失败反馈（`g0049`/`g0051` 在 `rows=32` 上因 `64×64` 瓦片浪费导致 `c8` TPOT 退化）于 **Gen 56** 自主生成了仅改动 `qwen4_bi_linear.py` 的最小补丁（`rows>=32` 使用 `BLOCK_M=32, BLOCK_N=32, num_stages=2`，64 KB SMEM 落于 101 KB 上限内；`rows<32` 保留 `16×16 / num_stages=3`）：

| 档位（3 轮交错 Verify） | 吞吐增益 | TTFT（Candidate vs Baseline） | TPOT（Candidate vs Baseline） |
|---|---:|---:|---:|
| `in512_c1_v` | **+2.28%** | `121.8ms` vs `133.1ms` | `3.27ms` vs `3.28ms` |
| `in512_c8_v` | **+2.80%** | `268.9ms` vs `290.4ms` | `12.13ms` vs `12.26ms` |
| `in512_c16_v` | **+5.87%** | `357.1ms` vs `391.4ms` | `19.00ms` vs `20.00ms` |
| **Geomean（全档位）** | **+3.64%** | `net_gate=1.0364`, **`lcb_2se=+3.41%`** | 零退化、100% 无损 Parity |

- 自动同步本地隔离分支 `evolith/accepted-g0056-3baf036e`（`1d3522683ef9548cd12876b8b1e3923420952565`），并同步导出 [g0056-3baf036e.xengine.patch](g0056-3baf036e.xengine.patch) 与 [g0056-3baf036e.evokernels.patch](g0056-3baf036e.evokernels.patch)。

## 3. 无人值守蓝绿受控升级与双 Epoch 飞轮实测

`g0056-3baf036e` 准入后自动触发 `HttpCanaryCommandDriver` 蓝绿受控升级（[self-host-rollout-receipt.json](self-host-rollout-receipt.json)）：
- 引擎版本跃迁：`xengine@752e9119...`（Slot 0）→ **`xengine@1d352268...`**（Slot 1）
- 灰度与切流结果：`status="rolled_out"`、`canary_parity_rate=1.0`、`post_switch_parity_rate=1.0`、`rollback_count=0`；
  - 切流前 Canary（`canary_candidate` vs `canary_baseline`）：`canary_speedup_ratio=0.9859`（解码吞吐 `94.67` vs `96.03 tok/s`，**-1.41%**），平均延迟 `0.3583s` vs `0.3541s`（**+1.18%**，处于 `<= 1.05` 延迟门禁内）；
  - 切流后二次 Canary 复验（`canary_post_switch` vs `canary_baseline`）：解码吞吐 `97.81` vs `96.03 tok/s`（**+1.86%**），平均延迟 `0.3441s` vs `0.3541s`（**-2.84%**）。

80 代完整飞轮统计（[rsi-flywheel-metrics.json](rsi-flywheel-metrics.json) / [self-hosting-flywheel.json](self-hosting-flywheel.json)）：

| 指标 | Epoch 1 (`xengine@752e9119`) | Epoch 2 (`xengine@1d352268`) | 合计 |
|---|---:|---:|---:|
| 代数 / 认证自托管会话 | 56 / 56（100%） | 24 / 24（100%，全继承 `g0056`） | **80 / 80（100.0%）** |
| 会话执行结果（成功 / 失败） | 50 / 6（89.3%） | 20 / 4（83.3%） | **70 / 10（87.5%）** |
| 有效 3 轮 GPU Verify | 25 次（44.6%） | 15 次（62.5%） | **40 次** |
| 接受赢家 / 成功蓝绿 Rollout | 1 / 1 | 0 / 0 | **1 / 1** |
| 累计 GPU 时 | 14.22 GPU-h | 9.22 GPU-h | **23.43 GPU-h** |
| 中位单流 Proposer 解码速度 | 89.11 tok/s | 88.10 tok/s | ratio `0.9886` |
| 实验吞吐（`exp/h`） | 6.58 exp/h | 4.59 exp/h | ratio `0.6972` |

> 注：80 次会话全部通过自托管引擎端点认证（`verified_self_hosted_sessions=80/80`，零外部 API 混入）；其中 `failed_sessions=10`（Epoch 1 占 6 次，Epoch 2 占 4 次）均为自托管模型生成补丁时的格式/匹配错误（`search_block_mismatch`: 6、`missing_file_header`: 2、`git_apply_corrupt_patch`: 1、`missing_unified_diff`: 1），并非端点认证失败。完整 80 条逐代脱敏记录与 10 条失败明细见 [proposer-sessions-audit.json](proposer-sessions-audit.json)，全流程分阶段状态与耗时统计见 [stage-costs-summary.json](stage-costs-summary.json)（`accepted: 1`、`verify_rejected: 39`、`screen_rejected: 9`、`local_rejected: 25`、`formal_inconclusive: 3`、`failed: 3`）。

## 4. 能力边界与客观结论

- **已完整闭合**：Evolith 已在真实 GPU 上无人值守跑通完整端到端自托管 RSI 闭环（`Propose → Local/Formal/RedTeam/Dispatch Gate → Screen → 3-Round AB/BA/AB Verify → Accept → Build & EvoKernels Wheel → Blue-Green Deploy → Canary Parity/Latency Gate → Traffic Switch → Epoch 2 继承赢家继续演化`），认证自托管率 **100%（80/80，其中 70 次成功生成有效补丁、10 次补丁格式失败）**，零外部 API 混入。
- **如实边界**：
  1. `g0056` 针对 `rows>=32`（Prefill 与高并发批处理），刻意保留 `rows<32` 单流 Decode 原路径，因此高并发吞吐提升 `+5.87%`，但短 prompt 单流 Canary（切流前解码吞吐 `-1.41%`、平均延迟 `+1.18%`，切流后延迟 `-2.84%`）与单流 Proposer 解码速率整体基本持平（`ratio=0.9886`）；Epoch 2 的 `exp/h` 较低是因为进入重度 3 轮 GPU Verify 的候选占比由 `44.6%` 升至 `62.5%` 且上下文增长至 ~36k tokens。
  2. `g0056` 优化的 `qwen4_bi_linear.py` 属于本地 TP=2 无损 batch-invariant 基线算子，尚未合入上游 `XEngine` / `EvoKernels`，因此本归档仅记录 Evolith 闭环实证，不直接作为上游 `XEngine` 合并补丁。

## 5. 归档文件清单

- [rsi-flywheel-metrics.json](rsi-flywheel-metrics.json) — 80 代双 Epoch 飞轮指标回执
- [self-hosting-flywheel.json](self-hosting-flywheel.json) — 自托管认证汇总回执
- [proposer-sessions-audit.json](proposer-sessions-audit.json) — 从 `archive.sqlite3` 导出的 80 条逐代脱敏会话审计明细（含分 Epoch 统计、候选分阶段状态分布及 10 条失败会话完整错误原文）
- [stage-costs-summary.json](stage-costs-summary.json) — 80 代全流程分阶段耗时占比与状态汇总回执
- [self-host-rollout-receipt.json](self-host-rollout-receipt.json) — `g0056-3baf036e` 蓝绿部署、灰度校验与切流回执
- [g0056-3baf036e.decision.json](g0056-3baf036e.decision.json) — 3 轮交错 AB/BA/AB 准入决策回执
- [g0056-3baf036e.dispatch-verification.json](g0056-3baf036e.dispatch-verification.json) — PR #210 Dispatch Verifier（8,640 组）回执
- [g0056-3baf036e.xengine.patch](g0056-3baf036e.xengine.patch) / [g0056-3baf036e.evokernels.patch](g0056-3baf036e.evokernels.patch) — 接受赢家补丁与自动翻译的 EvoKernels 补丁

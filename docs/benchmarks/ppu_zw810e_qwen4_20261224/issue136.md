# PPU-ZW810E Qwen4-35B-A3B BF16 TP=8 MTP-3 — Nebula Issue #136 验证报告

- **基准基线**：`Nebula v1.7.7-zw810e-n787b2e7-xe1f2711`（独立二次复测 `nebula-v3`）
- **候选分支**：`XEngine` 隔离分支 `evolith/accepted-nebula-136`（补丁见 `issue136.xengine.patch`）
- **硬件与配置**：8× PPU-ZW810E（TP=8 / EP=8, BF16, MTP-3, `max_model_len=131072`, `kv_page_limit=20480`, `enable_prefix_caching=true`）
- **测试脚本**：官方 `bench_ppu_formal.py`（19 档 × 3 轮 = 183 请求，`max_tokens=512`, `temperature=0`, `stream=True`, `ignore_eos=True`）+ 连续 20 轮 `60K-c8` warm（160 请求）+ 连续 20 轮 `60K-c1` warm（20 请求）

## 1. 核心改动

1. **空缓存冷启动预热补齐（解决观察 1）**：
   - 基于 `cache-nebula-v3` 逐文件编译时间戳取证，定位出全部 11 项运行期触发编译的 Triton 特化（混步 `HAS_AUX_SAVE_STATES=True` GDN/PLE、多并发 `w_nseq=2/3` APC 保存、MoE `num_pairs > 65536` 下 `BM=64` 与非 16 整除对齐路径、`9..15` token 尾块稀疏 prefill），在 `qwen4_exp_sail.py::_warmup_prefill_kernels()` 全部预编译。
2. **分词缓存前缀不变切分 + APC 突发合并（解决观察 2）**：
   - `crates/xe-tokenizer/src/lib.rs`：`split_parallel_plain_ranges` 原先使用 `bytes.len().div_ceil(128).next_power_of_two()`，在 **`256 KiB`（恰好对应 60K token）** 存在 2× 步长跳变悬崖——当正式请求比 `prewarm` 多 25 字节跨越 `256 KiB` 时，`PlainSegmentCache` 命中率瞬间归零，引发 8 条 60K 请求同时从零 BPE 分词并形成 `227 / 340×5 / 446×2` 或 `378–875 ms` 阶梯分裂（也是 `60K-c1` r2 `233.4 ms` 的根因）。改为仅依赖字节偏移 `pos` 的前缀不变步长 `prefix_stable_chunk_step(pos, min_bytes)`，并将缓存上限扩至 `1024` 条 / `16 MiB`。
   - `crates/xe-scheduler/src/serve_loop.rs`：允许文本 APC 前缀命中请求在 `c=1` prewarm 后仍启用 4 ms 自适应突发合并窗口，消除 `1+7` 拆批。
3. **零额外显存 GPU / H2D 路径优化（收敛缺口 1）**：
   - `qwen4_exp_ops.py`：
     - 融合 `MoE shared_down + combine` 单 kernel（`16 < rows <= 32`, `BLOCK_COL=128, num_warps=8`），单层 `13.18 us -> 8.97 us`（-32%）。
     - 升级 backbone 稀疏 verify GQA（预缩放 `Q` + `tl.math.exp2` + `BN_TOK=32` + `num_stages=2`），单层 `33.95 us -> 24.00 us`（-29.3%）。
     - 放开 MTP 稀疏 decode 分组 Tensor-Core 路径至 `n_q_heads >= 2`（覆盖 Qwen4-35B-A3B TP=8 `n_q_heads=2`）并应用 `BN_TOK=32` + `exp2`，单层 `52.53 us -> 27.39 us`（-47.9%）。
     - 融合 verify 阶段独立的 `qsa_idx_compress_prefill` 与 `qsa_idx_tile_q_prefill` 为单 kernel `_qwen4_qsa_idx_compress_and_tile_q_verify_kernel`（每步减少 11 次 kernel launch）。
   - `qwen4_exp_sail.py` & `qwen4_mtp_sail.py`：verify 与 MTP 稳态长上下文解码启用带 `np.array_equal` 严格前缀校验的增量尾列 `block_table` H2D 同步。

## 2. 实测对比汇总

### 2.1 空缓存冷启动 r1 TTFT（观察 1 & 观察 3）

| 指标 | 基线 `nebula-v3`（空缓存） | 本次修复（空缓存） | 变化 |
|---|---:|---:|---|
| 运行期新增 Triton 编译数（rank 0） | 11 项 | **0 项** | 完全消除 |
| `1K-c4` cold r1 TTFT | 2,670.2 ms | **168.9 ms**（r2 167.1 ms） | **-93.7%** |
| `4K-c8` cold r1 TTFT | 1,605.9 ms | **575.9 ms**（r2 581.0 ms） | **-64.1%** |
| `8K-c8` cold r1 TTFT | 2,174.1 ms | **935.9 ms**（r2 953.9 ms） | **-57.0%** |
| `32K-c1` cold r1 TTFT | 1,515.8 ms | **720.7 ms**（r2 772.8 ms） | **-52.5%** |
| 空缓存冷启动就绪时间 | 342.18 s | 373.64 s | +31.5 s（换取全矩阵首轮 0 JIT） |
| 暖缓存重启就绪时间 | 未测 | **61.26 s** | 符合 50–65 s 预期 |

### 2.2 19 档 × 3 轮正式矩阵（`issue136-formal.json`，183/183 成功）

| 档位 | 基线 `v3` TPOT | 本次 TPOT（中位） | 基线 `v3` Out | 本次 Out（中位） | 本次 TTFT（中位） | 本次 E2E（中位） |
|---|---:|---:|---:|---:|---:|---:|
| `1K-c1` cold | 3.57 ms | **3.59 ms** | 279.7 | 278.6 tok/s | 91.6 ms | 265.4 tok/s |
| `4K-c1` cold | 3.66 ms | **3.78 ms** | 273.2 | 264.6 tok/s | 115.9 ms | 250.9 tok/s |
| `8K-c1` cold | 3.94 ms | **3.78 ms** | 254.0 | 264.3 tok/s | 200.0 ms | 240.1 tok/s |
| `16K-c1` cold | 3.93 ms | **3.83 ms** | 254.6 | 261.1 tok/s | 391.1 ms | 218.0 tok/s |
| `32K-c1` cold | 3.92 ms | **3.79 ms** | 255.3 | 263.5 tok/s | 721.2 ms | 192.4 tok/s |
| `60K-c1` cold | 4.17 ms | **3.98 ms** | 239.8 | 251.1 tok/s | 1,360.8 ms | 148.8 tok/s |
| `120K-c1` cold | 4.30 ms | **4.03 ms** | 232.8 | 248.3 tok/s | 2,736.8 ms | 106.2 tok/s |
| `16K-c8` warm | 5.58 ms | **5.60 ms** | 1,440.2 | **1,431.0 tok/s** | 186.6 ms（r2 140.9） | 1,271.9 tok/s |
| **`60K-c8` warm** | 5.98 ms | **5.78 ms**（-3.3%） | 1,339.4 | **1,386.1 tok/s**（+3.5%） | **142.4 ms**（-30.1%） | **1,240.3 tok/s**（+6.3%） |

- 请求成功率：**183/183（100%）**
- `120K / 8K` cold TPOT 比值：**`4.03 / 3.78 = 1.07`（≤ 2）**
- 冷启动 `c1` TPOT 无 >5% 回退，且 `8K–120K` 全面提速 `2.5%–6.3%`。
- 单卡显存峰值（1.5s 采样）：**`31,687 MiB`（`30.94 GiB ≤ 31 GiB`）**。

### 2.3 连续 20 轮稳定性复测（`issue136-stability.json`，#133 缺陷 3 & 观察 2）

| 档位 | 成功率 | TTFT 中位 / 范围 / 单请求最慢 | TPOT 中位 / 范围 | Out 中位 / 范围 | E2E 中位 / 范围 | 异常日志 |
|---|---:|---|---|---|---|---|
| `60K-c8` warm（20 轮） | **20/20 轮（160/160）** | **163.6 ms** / 137.8–204.3 ms / 最慢 **222.5 ms** | **5.85 ms** / 5.66–6.02 ms | **1,370.2 tok/s** / 1,330.6–1,414.5 | **1,234.3 tok/s** / 1,177.3–1,295.7 | **0 withdrew / 0 异常注册 / 0 报错** |
| `60K-c1` warm（20 轮） | **20/20 轮（20/20）** | **99.8 ms** / 98.8–107.5 ms / 最慢 **107.5 ms** | **4.12 ms** / 3.72–4.30 ms | **242.9 tok/s** / 232.8–268.6 | **232.2 tok/s** / 222.3–255.7 | **0 withdrew / 0 异常注册 / 0 报错** |

- 显存峰值：**`31,679 MiB`（`30.94 GiB ≤ 31 GiB`）**。
- 连续 20 轮 `60K-c8` warm 中单请求最慢 TTFT 为 `222.5 ms`，**0 次出现 `352–875 ms` 阶梯分裂**；连续 20 轮 `60K-c1` warm 最慢 TTFT 为 `107.5 ms`，**0 次出现 `233 ms` 尖峰**。

## 3. 能力边界透明说明

- `60K-c8` warm `Out` 距离 `1,400 tok/s` 门槛的差距已从 `-4.3%`（`1,339.4 tok/s`）收窄至正式 3 轮中位 **`-1.0%`（`1,386.1 tok/s`）** / 20 轮中位 **`-2.1%`（`1,370.2 tok/s`，峰值 `1,414.5 tok/s`）**，同时 `TPOT`（正式 `5.78 ms ≤ 5.82 ms`）、`E2E`（`1,240.3 tok/s ≥ 1,000 tok/s`）、`TTFT`（`142.4 ms`）、显存（`30.94 GiB ≤ 31 GiB`）均达标。
- 剩余约 `~20–30 tok/s`（相对 `16K-c8` `1,431 tok/s` 差 `~0.18 ms/step`）受限于 `131072` 长上下文 CUDA Graph 档位固定扫描 `eff_score_cols = 32,768`（`16K` 档为 `4,096`），且当前每卡仅余 `57 MiB` 显存余量，不能在 `≤ 31 GiB` 约束下新增 `65536` CUDA Graph 档位。

## 4. 本地 Linux CI 证据

`./scripts/ci_linux.sh --local --quiet` 全项通过（`1m25s`）：
- `cargo fmt --all --check`：PASS
- `cargo clippy --workspace --all-targets -- -D warnings`：PASS
- `cargo test --workspace --quiet`：PASS（含 `apc_prefix_hit_coalesces_after_isolated_prewarm` 与 `256 KiB` 边界前缀不变回归测试）
- `evokernels==0.2.10` / `ruff check worker/` / `pytest`：PASS

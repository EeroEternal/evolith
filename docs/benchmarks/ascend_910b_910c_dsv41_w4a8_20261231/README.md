# Ascend 910B4-1 & 910C · DeepSeek-V4.1-Flash W4A8 (1214 & 1017) · Graph + DSpark K=5

- **Date**: 2026-12-30 / 2026-12-31
- **XEngine PR**: [`EeroEternal/XEngine#174`](https://github.com/EeroEternal/XEngine/pull/174) — **Benchmark commit**: `41a1930` (pre-`6d4ae70`; PR merge commit: `230143b`). All measurements below cover `41a1930` only and do not re-benchmark post-`6d4ae70` / `230143b` routing capacity or padded Engram layout fixes.
- **Structured Data**: [`results.json`](results.json)

## Headline Results (128-Token Chinese QA, `qalong`, greedy, no prefix cache)

| Platform & Model | Topology | `c=1` XE / vLLM | `c=8` XE / vLLM | `c=1` TTFT (ms) | `c=1` TPOT (ms) | DSpark K=5 Accept (QA / Cnt / All) | Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8× Ascend 910B4-1 · `1214-w4a8`** | TP8/EP8 · CPU Engram | **101.22** / 70.73 (**1.43×**) | **423.09** / 319.83 (**1.32×**) | **127.4** / 323.0 | **8.95** / 11.71 | 27.2% / 98.7% / 52.9% | **252/252** |
| **8× Ascend 910B4-1 · `1017-w4a8`** | TP8/EP8 · CPU Engram | **93.77** / 65.00 (**1.44×**) | **421.84** / 362.12 (**1.16×**) | **122.6** / 318.7 | **9.78** / 12.99 | 27.6% / 98.6% / 52.9% | **252/252** |
| **8-Die Ascend 910C · `1017-w4a8`** | TP8/EP8 · CPU Engram | **111.02** / 70.00 (**1.59×**) | **470.99** / 366.08 (**1.29×**) | **68.3** / 221.4 | **8.54** / 12.65 | — / 98.5% / 53.0% | **120/120** |
| **16-Die Ascend 910C · `1017-w4a8`** | DP2×TP8/EP16 · HBM Engram | **107.94** / 71.78 (**1.50×**) | **609.55** / 455.32 (**1.34×**) | **41.0** / 244.7 | **9.01** / 12.11 | — / 98.4% / 52.9% | **120/120** |

## 910B4-1 `1214-w4a8` Additional Controls

- **XEngine Graph-On / DSpark-Off (`xgraph1214_off`)**: `qalong` `c=1` **62.96 tok/s** (`TPOT 15.02 ms`, `decode b=1 = 15.06 ms`), `c=8` **357.11 tok/s** (exceeds vLLM Graph+K5 `319.83 tok/s` even without speculation).
- **Eager Control (`xeager1214` vs `veager1214`, `qa2` 32t)**: `c=1` **8.19 vs 3.30 tok/s** (`2.48×`), `c=8` **61.53 vs 24.94 tok/s** (`2.47×`).
- **DSpark K=5 Per-Position Acceptance (`qa+qa2`)**: `pos 0: 62.9%`, `pos 1: 39.0%`, `pos 2: 19.9%`, `pos 3: 11.0%`, `pos 4: 6.6%` (`1214` tail positions `pos 3/4` improve over `1017`'s `8.3% / 3.0%`).

## Core Optimizations Landed in PR #174

1. **CPU-Engram NPUGraph Pre-Staging**: Pre-allocated static NPU + double-buffered pinned host staging buffers remove CPU-Engram as a blocker to ACLGraph replay.
2. **P0 (C Host Lookup + Async DSpark)**: Compiled C 1/8-shard-pruned CPU-Engram lookup with cached 128 KB BF16 product LUTs cuts 2-layer CPU Engram time from `3.40 ms` to `0.04 ms` (`rows=6`); `DEVICE_DRAFT_SENTINEL` overlaps DSpark draft execution against host scheduling.
3. **P1 (Single-Pass 48-Expert `dsv41_mix_w4a8_moe`)**: Raises `MAX_E_LOC` from 32 to 64 with strided AIV loops + `S_MTE2`/`MTE3_MTE2` hazard barriers and 1 MB routing workspace (`max_m_p2p=12`), eliminating the 2-pass split for `E_loc=48` on 8-card TP8/EP8.
4. **16-Die ModelSlim W4A8 HBM Engram**: Row-sharded Engram fits 100% in HBM (`20.72 GiB/die` free) on 16-die 910C, unlocking full Prefill NPUGraph (`41.0 ms` TTFT vs vLLM `244.7 ms`).

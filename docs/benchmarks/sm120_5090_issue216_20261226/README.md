# Evolith Issue #216 — SM120 RTX 5090 Performance Cliff Map, Shape Dispatch & HC Split-K Validation

**Evidence scope**: Diagnostic microbenchmarks and deterministic safety checks executed strictly on **1× NVIDIA GeForce RTX 5090** (`sm120`, 170 SMs, 32 GiB GDDR7) inside the offline `xengine:v1.7.7-agentic-sm120` container (`XEngine@ffa029c`, `PyTorch 2.14.0+cu132`, `CUDA 13.2`, `Triton 3.8.0`, `EvoKernels 0.2.9`, `FlashInfer 0.7.6.post1`, `nvidia-cutlass-dsl 4.8.0`).

- **No deployment approval**: Microbenchmark wins are candidate screening signals only (`deployment_approved=false`). No live serving container was modified.
- **No cross-SKU conflation**: **RTX 6000D** (`p2`) was actively occupied by other workloads during this run and was not probed. All numbers and generated diagnostic policies below apply **exclusively** to `NVIDIA GeForce RTX 5090` and fall back automatically on RTX 6000D.
- **Origin separation**: All row counts `M ∈ {1..128}` swept here are tagged `origin="diagnostic_probe"` (separate from `observed_real` production traffic shapes).
- **Machine-readable evidence**: [sm120_5090_cliff_and_hc_evidence.json](sm120_5090_cliff_and_hc_evidence.json).

## 1. Key Findings on RTX 5090 (`CUDA 13.2` + `PyTorch 2.14.0+cu132`)

### 1.1 LM Head `[248320, 2048]` BF16 — No `M=17..31` Cliff; Zero-Bias Rewrite Rejected

Upstream vLLM 0.36.0 (`PR #71869`) introduced a 1D zero-bias `F.linear` rewrite for `17 <= M < 128` to avoid a ~2.86× cuBLAS latency cliff at `M=17..31`. Direct measurement on **RTX 5090 + CUDA 13.2 + PyTorch 2.14.0** (both warm-L2 and 256 MiB cold-L2 clock-stabilized sweeps) found **zero confirmed cliffs** on `torch.matmul`:

| M (probe) | `torch.matmul` Cold-L2 µs (GB/s) | `F.linear(x,w,0)` nocopy µs (GB/s) | `F.linear(x,w,0)` + copy µs | Dispatched `torch.matmul` Kernel |
| ---: | ---: | ---: | ---: | --- |
| 1 | 658.78 (1545) | 661.31 (1539) | 664.10 | `internal::gemvx::kernel` |
| 16 | 651.01 (1575) | 652.22 (1572) | 660.90 | `cutlass_80_wmma_bf16_16x16_128x1` |
| 17 | 645.63 (1589) | 654.82 (1566) | 658.72 | `cutlass_80_wmma_bf16_32x32_128x2` |
| 24 | 653.95 (1574) | 655.62 (1570) | 665.57 | `cutlass_80_wmma_bf16_32x32_128x2` |
| 31 | 653.79 (1579) | 658.43 (1568) | 668.03 | `cutlass_80_wmma_bf16_32x32_128x2` |
| 32 | 654.50 (1579) | 657.09 (1572) | 671.74 | `cutlass_80_wmma_bf16_32x32_128x2` |
| 33 | 681.44 (1517) | 676.96 (1527) | 689.47 | `cutlass_80_tensorop_bf16_128x64_64x3` |
| 64 | 692.80 (1514) | **760.99 (1379)** | **781.25** | `cutlass_80_tensorop_bf16_128x64_64x3` |
| 128 | 703.81 (1536) | 716.19 (1510) | 762.88 | `cutlass_80_tensorop_bf16_128x64_64x3` |

**Decision**: `rtx5090_lm_head_zero_bias_m17_31_rejected` is archived as **REJECTED**. Blindly porting the upstream zero-bias workaround onto CUDA 13.2 + RTX 5090 regresses `M=64` by **-8.96%** (and increases max FP32 diff from `0.00780` to `0.01214`) because cuBLASLt selects `64x64_32x6` instead of `128x64_64x3`.

### 1.2 Real Confirmed SM120 RTX 5090 Cliffs Detected by `cliff_detector.py`

Running `evolith.xengine.cliff_detector` on the 256 MiB cold-L2 sweeps confirmed genuine library/kernel cliffs on two Qwen4 TP=1 projections:

1. **`attn_out_proj [2048, 4096]`**:
   - **Confirmed jump at `M=1→2`**: `30.75 → 50.53 µs` (**1.64×**, DRAM `546 → 333 GB/s`), attributed to `internal::gemvx::kernel` → `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2`.
   - **Confirmed drop at `M=48→64`**: `50.11 → 35.07 µs` (**0.70×**).
   - At `M=8` and `M=12`, EvoKernels `skinny_linear` beats `torch.matmul` cleanly in cold-L2 (`31.20 vs 42.08 µs`, **1.35×**; `25.73 vs 40.00 µs`, **1.55×**).
   - By contrast, on `qsa_qkv_indexer_proj [9856, 2048]` and `gdn_qkvz_proj [12288, 2048]`, `evokernels_skinny_linear` showed no cold-L2 gain over `torch.matmul`, confirming that per-`(N, K, M)` shape-aware dispatch beats coarse global `M <= 16` rules.
2. **`gdn_qkvz_proj [12288, 2048]`**:
   - **Confirmed drop at `M=1→2`**: `65.86 → 45.73 µs` (**0.69×**).
   - **Confirmed jump at `M=64→96`**: `47.26 → 66.08 µs` (**1.40×** cold-L2; **1.91×** warm-L2 `26.98 → 51.56 µs`, DRAM `1104 → 803 GB/s`).
   - At `M=96`, `F.linear(x, w, zero_bias)` (nocopy) improves cold-L2 to `61.02 µs` (**1.083×**; warm-L2 `38.01 µs`, **1.356×**), while regressing `M=31..64` (`53.95–54.56 vs 46.30–47.26 µs`).

## 2. HyperConnection Split-K Boundary Sweep & Live Safety Verification

### 2.1 Live GPU Negative Controls (All Passed)

1. **Workspace overflow (`down_n=260, split_k=16` on `8192`-BF16/row scratch)**: Rejected deterministically before kernel launch (`required_bf16=133,120 > available_bf16=131,072` for 16 rows, i.e., `8,320 > 8,192` BF16/row), matching `[Evolith-DecodeSafety-01]`.
2. **Non-contiguous `h_norm` (`[::2]`)**: Verified safe fallback in `evokernels.sm120.qwen4_ops.hc_mix_from_normed` without crash.
3. **Odd BF16 `storage_offset=1`**: Confirmed PyTorch `RuntimeError` when reinterpreting BF16 scratch as FP32 (`self.storage_offset() must be divisible by 2`), caught statically by `[Evolith-DecodeSafety-02]`.
4. **CUDA Graph replay determinism**: All tested legal configurations achieved `replay_max_abs_diff == 0.0`, `steady_alloc_delta_bytes == 0`, and `max_abs_diff_vs_fp32 <= 0.001`.

### 2.2 Cold-L2 Boundary Sweep (`4→5`, `16→17`, `32→33`) — Honest No-Gain Record

| Variant | M | `baseline_sk8` µs | `sk2_bm16_bn16` µs | `sk4_bm16_bn16` µs | `sk4_bm32_bn16` µs | `sk8_bm32_bn32` µs | `sk16_bm16_bn16` µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `down260_inject` | 4 | 29.50 | 30.72 | 29.09 | 29.63 | 29.76 | *rejected (overflow)* |
| `down260_inject` | 5 | 25.92 | 27.78 | 26.62 | 27.04 | 26.14 | *rejected (overflow)* |
| `down260_inject` | 16 | 47.39 | 47.14 | 47.23 | 46.53 | 47.14 | *rejected (overflow)* |
| `down260_inject` | 17 | 46.94 | 46.59 | 45.79 | 47.14 | 46.11 | *rejected (overflow)* |
| `down260_inject` | 32 | 46.98 | 47.04 | 46.82 | 46.56 | 48.16 | *rejected (overflow)* |
| `down260_inject` | 33 | 46.88 | 48.42 | 48.54 | 47.23 | 50.02 | *rejected (overflow)* |
| `down256_no_inject` | 16 | 46.78 | 50.62 | 51.14 | 51.26 | 50.56 | 50.98 |
| `down256_no_inject` | 17 | 43.65 | 44.16 | 43.33 | 43.90 | 46.43 | 46.43 |
| `down256_no_inject` | 32 | 43.30 | 42.85 | 43.17 | 42.85 | 43.14 | 42.88 |
| `down256_no_inject` | 33 | 43.20 | 46.34 | 44.10 | 43.07 | 42.50 | 42.82 |

**Decision**: Pure Split-K / `(BM, BN)` retuning of the existing 2-kernel Triton `_hc_down_splitk_kernel` + `_hc_down_splitk_reduce_silu_kernel` did **not** beat the 3% admission bar on RTX 5090 (archived as `rejected_below_threshold`). Both `M=15→16` (`24.90 → 47.39 µs`) and `M=31→32` (`29.92 → 46.98 µs`) show a structural step across all Split-K choices, pointing toward fused reduction or CuTeDSL/CUDA specialization if HC dominates real batched traces.

## 3. Reproducible Offline Replay & Safe Fallback Verification

- **Replay digest**: `cd86f4233fc58ff1f0597ec3333fd88acbec63a83891d7a7e179447d437f9911`
- **Generated diagnostic policy** (`sm120-rtx5090-issue216-diagnostic-v1`):
  - `attn_out_proj:2048x4096:m8_12` → `evokernels_skinny_linear`
  - `gdn_qkvz_proj:12288x2048:m96_96` → `f_linear_zero_bias_nocopy`
- **Verified safe fallbacks**:
  - `attn_out_proj` at `M=1` on RTX 5090 → falls back to `torch_matmul` (`uncovered_shape`).
  - `attn_out_proj` at `M=12` on **RTX 6000D** → falls back to `torch_matmul` (`hardware_mismatch`).
  - `lm_head` at `M=24` on RTX 5090 → remains on `torch_matmul` (rejected candidate excluded).

## 4. EvoKernels & XEngine Boundary Notes

- No XEngine or EvoKernels patch is promoted from microbenchmark screening alone (`docs/evokernels.md`); full-model multi-workload paired validation against the current approved XEngine incumbent is required before emitting `candidate.xengine.patch` / `candidate.evokernels.patch`.

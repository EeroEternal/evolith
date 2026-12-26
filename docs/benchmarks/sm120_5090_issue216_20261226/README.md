# Evolith Issue #216 — SM120 RTX 5090 Performance Cliff Map, Shape Dispatch & HC Split-K Validation

**Evidence scope**: Clock-stabilized, 256 MiB cold-L2 diagnostic microbenchmarks, targeted 15-round neighbor re-measurements, and deterministic safety checks executed strictly on **1× NVIDIA GeForce RTX 5090** (`sm120`, 170 SMs, 32 GiB GDDR7) inside the offline `xengine:v1.7.7-agentic-sm120` container (`XEngine@ffa029c`, `PyTorch 2.14.0+cu132`, `CUDA 13.2`, `Triton 3.8.0`, `EvoKernels 0.2.9`, `FlashInfer 0.7.6.post1`, `nvidia-cutlass-dsl 4.8.0`).

- **Pinned wheel provenance**:
  - `evokernels-0.2.9-py3-none-any.whl` SHA-256: `a5b3ebee3f74958200ad6834ea251d4680afc13b79a9edadbb525d37470eaa1c`
  - Installed `evokernels-0.2.9.dist-info/RECORD` SHA-256: `676b8f6fceb76bd83dfbce41dbc64c0b4837241e0e397181f7ea3764dd32e3b8`
- **Complete Section 7A probe grid**: Every one of the 7 Qwen4 TP=1 GEMM shapes covers all mandatory `M ∈ {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 128}` plus transition neighbors (`15, 18, 30, 33`) and targeted 15-round neighbor re-measurements around confirmed cliffs.
- **No deployment approval**: Microbenchmark wins are candidate screening signals only (`deployment_approved=false`). No live serving container was modified.
- **No cross-SKU conflation**: **RTX 6000D** (`p2`) was actively occupied by other workloads during this run and was not probed. All measurements and generated policies apply **exclusively** to `NVIDIA GeForce RTX 5090` and fall back automatically on RTX 6000D.
- **Origin separation**: All swept row counts are tagged `origin="diagnostic_probe"` (strictly separated from `observed_real` production traffic shapes).
- **Machine-readable, replayable evidence**: [sm120_5090_cliff_and_hc_evidence.json](sm120_5090_cliff_and_hc_evidence.json) (includes full `offline_replay_inputs` so `replay_digest_sha256` and `policy_sha256` regenerate identically offline).

## 1. Key Findings on RTX 5090 (`CUDA 13.2` + `PyTorch 2.14.0+cu132`)

### 1.1 LM Head `[248320, 2048]` BF16 — Zero `M=17..31` Cliff; Zero-Bias Rewrite Rejected

Upstream vLLM 0.36.0 (`PR #71869`) introduced a 1D zero-bias `F.linear` rewrite for `17 <= M < 128` to avoid a ~2.86× cuBLAS latency cliff at `M=17..31`. Complete 256 MiB cold-L2 sweeps across all mandatory `M` values on **RTX 5090 + CUDA 13.2 + PyTorch 2.14.0** found **zero confirmed cliffs** on `torch.matmul`:

| M (probe) | `torch.matmul` Cold-L2 µs (GB/s) | `F.linear(x,w,0)` nocopy µs | `F.linear(x,w,0)` + copy µs |
| ---: | ---: | ---: | ---: |
| 1 | 660.64 (1540.3) | 660.13 | 663.84 |
| 2 | 651.97 (1561.6) | 650.66 | 654.82 |
| 3 | 648.90 (1569.8) | 648.10 | 653.70 |
| 4 | 648.83 (1570.7) | 649.31 | 652.54 |
| 6 | 651.01 (1567.0) | 650.43 | 652.99 |
| 8 | 647.97 (1575.9) | 649.76 | 655.90 |
| 12 | 648.54 (1577.6) | 648.19 | 653.22 |
| 16 | 656.10 (1562.5) | 655.39 | 660.86 |
| 17 | 656.67 (1561.9) | 665.70 | 672.58 |
| 24 | 650.34 (1582.5) | 658.18 | 665.18 |
| 31 | 657.09 (1571.5) | 659.20 | 668.54 |
| 32 | 652.83 (1582.5) | 655.94 | 671.17 |
| 33 | 672.32 (1537.4) | 668.45 | 681.76 |
| 48 | 685.06 (1519.8) | 728.86 | 739.97 |
| 64 | 694.21 (1511.3) | **760.96** | **780.48** |
| 96 | 693.09 (1536.9) | 711.78 | 742.62 |
| 128 | 705.25 (1533.1) | 720.90 | 763.42 |

**Decision**: `rtx5090_lm_head_zero_bias_m17_31_rejected` is archived as **REJECTED**. Blindly porting the upstream zero-bias workaround onto CUDA 13.2 + RTX 5090 regresses `M=64` by **-8.77%** (`760.96 vs 694.21 µs`) and does not beat `torch.matmul` on `M=17..31`.

### 1.2 Confirmed Cliffs & Targeted 15-Round Neighbor Re-Measurements

Running `evolith.xengine.cliff_detector` followed by `reconcile_cliff_remeasurements` on targeted 15-round neighbor probes confirmed:

1. **`attn_out_proj [2048, 4096]`**:
   - Initial sweep confirmed cliffs at `M=1→2` (`32.67 → 49.60 µs`, `1.52×`), `M=16→17`, `M=17→18`, and `M=30→31`; targeted 15-round neighbor re-measurement (`M ∈ {1, 2, 3, 7, 8, 9, 11, 12, 13, 47, 48, 49, 63, 64, 65}`) also exposed `M=63→64` (`26.78 → 37.66 µs`, `1.41×`).
   - Paired 15-round cold-L2 comparison confirmed `evokernels_skinny_linear` beats `torch.matmul` above the 1.03× lower-bound bar with verified zero steady-state replay allocations strictly on **`verified_m_values = (2, 8, 9, 11, 12, 13)`** (e.g. `M=2: 22.43 vs 38.34 µs` `1.638×` LB; `M=8: 27.46 vs 40.74 µs` `1.402×` LB; `M=9: 22.27 vs 38.40 µs` `1.682×` LB; `M=12: 22.85 vs 39.10 µs` `1.624×` LB; `M=13: 22.50 vs 38.72 µs` `1.636×` LB), while unmeasured gap `M=10` and non-winning `M=3, 7` deterministically fall back to `torch_matmul`.
2. **`gdn_qkvz_proj [12288, 2048]`**:
   - Targeted neighbor probing pinpointed the exact cliff transition at **`M=64 → 65`**.
   - Paired 15-round comparison confirmed `f_linear_zero_bias_nocopy` beats `torch.matmul` with zero steady-state replay allocations strictly on **`verified_m_values = (95, 96, 97)`** (`M=95: 59.78 vs 64.54 µs` `1.065×` LB; `M=96: 60.70 vs 65.22 µs` `1.046×` LB; `M=97: 59.81 vs 64.67 µs` `1.048×` LB).

## 2. HyperConnection Split-K Boundary Sweep & Live Safety Verification

### 2.1 Live GPU Negative Controls (All Passed)

1. **Workspace overflow (`down_n=260, split_k=16` on `8192`-BF16/row scratch)**: Rejected deterministically before launch (`133,120 > 131,072` BF16 for 16 rows, i.e., `8,320 > 8,192` BF16/row), matching `[Evolith-DecodeSafety-01]`.
2. **Non-contiguous `h_norm` (`[::2]`)**: Verified safe fallback in `evokernels.sm120.qwen4_ops.hc_mix_from_normed` without crash.
3. **Odd BF16 `storage_offset=1`**: Confirmed PyTorch `RuntimeError` on FP32 view (`self.storage_offset() must be divisible by 2`), caught statically by `[Evolith-DecodeSafety-02]`.
4. **CUDA Graph replay determinism**: All tested legal configurations achieved `replay_max_abs_diff == 0.0`, `steady_alloc_delta_bytes == 0`, and `max_abs_diff_vs_fp32 <= 0.001`.

### 2.2 Cold-L2 Boundary Sweep (`4→5`, `16→17`, `32→33`) — Honest No-Gain Record

Pure Split-K / `(BM, BN)` retuning of the existing 2-kernel Triton `_hc_down_splitk_kernel` + `_hc_down_splitk_reduce_silu_kernel` across `M ∈ {1, 2, 3, 4, 5, 6, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64}` did **not** clear the 3% admission bar on RTX 5090 (archived as `rejected_below_threshold`).

## 3. Reproducible Offline Replay & Explicit-Coverage Fallback Verification

- **Replay digest**: `32c259a7ba37fc4aa1754fa27275c67c1064f66744db540e3a6b9e1614447b09` (reproducible directly from `offline_replay_inputs` in [sm120_5090_cliff_and_hc_evidence.json](sm120_5090_cliff_and_hc_evidence.json))
- **Policy SHA-256**: `451000e5774e2a33a1902bf55ed28e7aea498aece8cc6005edb9d80c6f98e89b`
- **Generated diagnostic policy** (`sm120-rtx5090-issue216-diagnostic-v3`):
  - `attn_out_proj:2048x4096:m2_13` (`verified_m_values=(2, 8, 9, 11, 12, 13)`) → `evokernels_skinny_linear`
  - `gdn_qkvz_proj:12288x2048:m95_97` (`verified_m_values=(95, 96, 97)`) → `f_linear_zero_bias_nocopy`
- **Pre-launch rejected unmeasured record**: `rtx5090_hc_down260_sk16_rejected_overflow` is archived with `measured=false`, `candidate_median_us=null`, `lower_bound_speedup=null`, `correctness_passed=false`, and `cuda_graph_verified=false` (zero fabricated metrics).
- **Verified exact-coverage & cross-SKU fallbacks**:
  - `attn_out_proj` at `M=8` on RTX 5090 → matches `evokernels_skinny_linear`.
  - `attn_out_proj` at unmeasured gap **`M=10`** inside `[2, 13]` on RTX 5090 → falls back to `torch_matmul` (`uncovered_shape`).
  - `attn_out_proj` at `M=8` on **RTX 6000D** → falls back to `torch_matmul` (`hardware_mismatch`).
  - `lm_head` at `M=24` on RTX 5090 → stays on `torch_matmul` (rejected candidate excluded).

## 4. EvoKernels & XEngine Boundary Notes

- No XEngine or EvoKernels patch is promoted from microbenchmark screening alone (`docs/evokernels.md`); full-model multi-workload paired validation against the current approved XEngine incumbent is required before emitting `candidate.xengine.patch` / `candidate.evokernels.patch`.

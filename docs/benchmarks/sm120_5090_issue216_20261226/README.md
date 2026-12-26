# Evolith Issue #216 — SM120 RTX 5090 Performance Cliff Map, Shape Dispatch & HC Split-K Validation

**Evidence scope**: Clock-stabilized, 256 MiB cold-L2 diagnostic microbenchmarks, targeted 15-round neighbor re-measurements, and deterministic safety checks executed strictly on **1× NVIDIA GeForce RTX 5090** (`sm120`, 170 SMs, 32 GiB GDDR7) inside the offline `xengine:v1.7.7-agentic-sm120` container (`XEngine@ffa029c`, `PyTorch 2.14.0+cu132`, `CUDA 13.2`, `Triton 3.8.0`, `EvoKernels 0.2.9`, `FlashInfer 0.7.6.post1`, `nvidia-cutlass-dsl 4.8.0`).

- **Pinned wheel provenance**:
  - `evokernels-0.2.9-py3-none-any.whl` SHA-256: `a5b3ebee3f74958200ad6834ea251d4680afc13b79a9edadbb525d37470eaa1c`
  - Installed `evokernels-0.2.9.dist-info/RECORD` SHA-256: `676b8f6fceb76bd83dfbce41dbc64c0b4837241e0e397181f7ea3764dd32e3b8`
- **Complete Section 7A probe grid**: Every one of the 7 Qwen4 TP=1 GEMM shapes covers all mandatory `M ∈ {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 31, 32, 48, 64, 96, 128}` plus transition neighbors (`15, 18, 30, 33`) and targeted 15-round neighbor re-measurements for two operators (attention output and GDN QKVZ). Every swept `M` is profiled (zero `unprofiled` / `unknown` attribution triggers).
- **No deployment approval**: Microbenchmark wins are candidate screening signals only (`deployment_approved=false`). No live serving container was modified.
- **No cross-SKU conflation**: **RTX 6000D** (`p2`) was actively occupied by other workloads during this run and was not probed. All measurements and generated policies apply **exclusively** to `NVIDIA GeForce RTX 5090` and fall back automatically on RTX 6000D.
- **Origin separation**: All swept row counts are tagged `origin="diagnostic_probe"` (strictly separated from `observed_real` production traffic shapes).
- **Machine-readable, replayable evidence**: [sm120_5090_cliff_and_hc_evidence.json](sm120_5090_cliff_and_hc_evidence.json) (includes full `offline_replay_inputs` so `replay_digest_sha256` and `policy_sha256` regenerate identically offline).

## 1. Key Findings on RTX 5090 (`CUDA 13.2` + `PyTorch 2.14.0+cu132`)

### 1.1 LM Head `[248320, 2048]` BF16 — Zero `M=17..31` Cliff; Zero-Bias Rewrite Rejected

Upstream vLLM 0.36.0 (`PR #71869`) introduced a 1D zero-bias `F.linear` rewrite for `17 <= M < 128` to avoid a ~2.86× cuBLAS latency cliff at `M=17..31`. Complete 256 MiB cold-L2 sweeps across all mandatory `M` values on **RTX 5090 + CUDA 13.2 + PyTorch 2.14.0** found **zero confirmed cliffs** on `torch.matmul` (`M=17..31` range: `649.63..664.70 µs`, `1543.0..1580.1 GB/s`):

| M (probe) | `torch.matmul` Cold-L2 µs (GB/s) | `F.linear(x,w,0)` nocopy µs | `F.linear(x,w,0)` + copy µs |
| ---: | ---: | ---: | ---: |
| 1 | 650.82 (1563.6) | 651.49 | 655.42 |
| 2 | 654.98 (1554.4) | 654.66 | 660.32 |
| 3 | 654.82 (1555.6) | 655.97 | 658.94 |
| 4 | 648.64 (1571.2) | 648.70 | 651.65 |
| 6 | 647.74 (1574.9) | 650.02 | 653.09 |
| 8 | 649.18 (1572.9) | 647.62 | 656.00 |
| 12 | 645.92 (1584.0) | 646.69 | 652.86 |
| 16 | 655.68 (1563.5) | 658.85 | 664.99 |
| 17 | 664.70 (1543.0) | 667.81 | 672.90 |
| 24 | 651.30 (1580.1) | 650.18 | 662.78 |
| 31 | 655.23 (1576.0) | 657.60 | 667.26 |
| 32 | 655.17 (1576.9) | 658.78 | 666.14 |
| 33 | 680.29 (1519.4) | 676.00 | 689.92 |
| 48 | 677.73 (1536.2) | 720.77 | 729.38 |
| 64 | 684.29 (1533.2) | **750.40** | **770.34** |
| 96 | 690.94 (1541.6) | 709.44 | 737.82 |
| 128 | 702.69 (1538.7) | 721.02 | 762.69 |

**Decision**: `rtx5090_lm_head_zero_bias_m17_31_rejected` is archived as **REJECTED**. Blindly porting the upstream zero-bias workaround onto CUDA 13.2 + RTX 5090 regresses `M=64` by **`-8.81%`** throughput (`+9.66%` latency: `750.40` vs `684.29 µs`) and does not beat `torch.matmul` on `M=17..31`.

### 1.2 Confirmed Cliffs & Targeted 15-Round Neighbor Re-Measurements

Running `evolith.xengine.cliff_detector` followed by `reconcile_cliff_remeasurements` on targeted 15-round neighbor probes confirmed:

1. **`attn_out_proj [2048, 4096]`**:
   - Initial sweep confirmed cliffs at `M=1→2` (32.22 → 48.70 µs, `1.51×`), `M=18→24` (50.43 → 34.43 µs, `0.68×`); reconciled 15-round neighbor re-measurement (`M ∈ {1, 2, 3, 7, 8, 9, 11, 12, 13, 47, 48, 49, 63, 64, 65}`) confirmed `M=18→24` (50.43 → 34.43 µs, `0.68×`), `M=47→48` (25.47 → 41.38 µs, `1.62×`), `M=49→63` (49.54 → 27.94 µs, `0.56×`).
   - Paired 15-round cold-L2 comparison confirmed `evokernels_skinny_linear` beats `torch.matmul` above the 1.03× lower-bound bar with verified zero steady-state replay allocations strictly on **`verified_m_values = (2, 8, 9, 11, 12, 13)`** (`M=2: 22.43 vs 38.34 µs` `1.638×` LB; `M=8: 27.46 vs 40.74 µs` `1.402×` LB; `M=9: 22.27 vs 38.40 µs` `1.682×` LB; `M=11: 23.04 vs 39.07 µs` `1.604×` LB; `M=12: 22.85 vs 39.10 µs` `1.624×` LB; `M=13: 22.50 vs 38.72 µs` `1.636×` LB), while unmeasured gap `M=10` and non-winning `M=3, 7` deterministically fall back to `torch_matmul`.
2. **`gdn_qkvz_proj [12288, 2048]`**:
   - Initial sweep confirmed `M=64→96` (46.02 → 66.78 µs, `1.45×`); reconciled 15-round neighbor probing pinpointed the exact cliff transition at `M=64→65` (52.51 → 80.03 µs, `1.52×`).
   - Paired 15-round comparison confirmed `f_linear_zero_bias_nocopy` beats `torch.matmul` with zero steady-state replay allocations strictly on **`verified_m_values = (95, 96, 97)`** (`M=95: 59.78 vs 64.54 µs` `1.065×` LB; `M=96: 60.70 vs 65.22 µs` `1.046×` LB; `M=97: 59.81 vs 64.67 µs` `1.048×` LB).

## 2. HyperConnection Split-K Boundary Sweep & Live Safety Verification

### 2.1 Live GPU Negative Controls & Numerical Accuracy (All Verified)

1. **Workspace overflow (`down_n=260, split_k=16` on `8192`-BF16/row scratch)**: Rejected deterministically before launch (`133,120 > 131,072` BF16 for 16 rows, i.e., `8,320 > 8,192` BF16/row), matching `[Evolith-DecodeSafety-01]`.
2. **Non-contiguous `h_norm` (`[::2]`)**: Verified safe fallback in `evokernels.sm120.qwen4_ops.hc_mix_from_normed` without crash.
3. **Odd BF16 `storage_offset=1`**: Confirmed PyTorch `RuntimeError` on FP32 view (`self.storage_offset() must be divisible by 2`), caught statically by `[Evolith-DecodeSafety-02]`.
4. **CUDA Graph replay determinism & BF16 numerical accuracy**: Across all `187` legal HC Split-K configurations (`down260_inject` and `down256_no_inject`), `replay_max_abs_diff == 0.0` and `steady_alloc_delta_bytes == 0`. Against the FP32 reference, `max_abs_diff_vs_fp32` ranged from `0.000455` to `0.001169` (`66/187` measurements exceeded `0.001`, peaking at `0.001169` at `M=32` identically on `baseline_sk8` and all legal Split-K candidates — within standard BF16 output rounding ULP / `atol=1e-2`).

### 2.2 Cold-L2 Boundary Sweep (`4→5`, `16→17`, `32→33`) — Honest No-Gain Record

Pure Split-K / `(BM, BN)` retuning of the existing 2-kernel Triton `_hc_down_splitk_kernel` + `_hc_down_splitk_reduce_silu_kernel` across `M ∈ {1, 2, 3, 4, 5, 6, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64}` did **not** consistently clear the 3% lower-bound admission bar on RTX 5090 (archived as `rejected_below_threshold`).

## 3. Reproducible Offline Replay & Explicit-Coverage Fallback Verification

The diagnostic replay uses the archived paired durations for each covered M. It checks both the reported lower bound and the minimum observed paired speedup against the strict 1.03 screening threshold. The minimum is a conservative diagnostic filter, not a confidence interval. The original measurements and reported bounds above remain unchanged. For attention output, the distribution-weighted saving is 0.18 × (40.736 − 27.456) + 0.15 × (39.104 − 22.848) = **4.8288 µs**.

The measurement digest binds the candidate record to the execution environment and incumbent backend. Workload weights can change for offline re-ranking. Digests detect inconsistent replay inputs and do not authenticate their producer. These results remain diagnostic and require fresh validation against the current approved incumbent before promotion.

- **Replay digest**: `da0367096190cbe5421d82828a0cd85716b62fa81ce4312eb3e226c283e2e2dd` (reproducible directly from `offline_replay_inputs` in [sm120_5090_cliff_and_hc_evidence.json](sm120_5090_cliff_and_hc_evidence.json))
- **Policy SHA-256**: `86e0df06c380f37e379dba1c1ae8d906c49c2e7e1d081cefa815605cf3f97500`
- **Generated diagnostic policy** (`sm120-rtx5090-issue216-diagnostic-v3`):
  - `attn_out_proj:2048x4096:m2_13` (`verified_m_values=(2, 8, 9, 11, 12, 13)`) → `evokernels_skinny_linear`
  - `gdn_qkvz_proj:12288x2048:m95_97` (`verified_m_values=(95, 96, 97)`) → `f_linear_zero_bias_nocopy`
- **Pre-launch rejected unmeasured record**: `rtx5090_hc_down260_sk16_rejected_overflow` is archived with `measured=false`, `candidate_median_us=null`, `lower_bound_speedup=null`, `correctness_passed=false`, `cuda_graph_verified=false`, and `extra_alloc_bytes=null` (zero fabricated metrics).
- **Verified exact-coverage & cross-SKU fallbacks**:
  - `attn_out_proj` at `M=8` on RTX 5090 → matches `evokernels_skinny_linear`.
  - `attn_out_proj` at unmeasured gap **`M=10`** inside `[2, 13]` on RTX 5090 → falls back to `torch_matmul` (`uncovered_shape`).
  - `attn_out_proj` at `M=8` on **RTX 6000D** → falls back to `torch_matmul` (`hardware_mismatch`).
  - `lm_head` at `M=24` on RTX 5090 → stays on `torch_matmul` (rejected candidate excluded).

## 4. EvoKernels & XEngine Boundary Notes

- No XEngine or EvoKernels patch is promoted from microbenchmark screening alone (`docs/evokernels.md`); full-model multi-workload paired validation against the current approved XEngine incumbent is required before emitting `candidate.xengine.patch` / `candidate.evokernels.patch`.

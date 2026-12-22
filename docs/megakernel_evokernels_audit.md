# Audit: Single-GPU SM120 Megakernel (`lab/qwen4_megakernel*`) vs EvoKernels L1 Reuse

This document completes **Issue #201 Task 4**: an evidence-backed assessment of
which SM120 CUDA operators in `src/evolith/lab/qwen4_megakernel_worker.py`
(3,704 LOC) and `src/evolith/lab/qwen4_megakernel.py` (1,127 LOC) are
self-contained L1 compute primitives eligible for future consolidation into
`EvoKernels` (`src/evokernels/sm120/`), and which components are L2
orchestration/measurement infrastructure that must remain in `Evolith`.

## Governing Boundary Criteria

Per `AGENTS.md` and Issue #201:
1. **L1 (`EvoKernels`)**: Self-contained tensor/kernel operators with zero
   runtime monkey-patching, zero scheduler/KV-ledger coupling, and deterministic
   single-operator parity tests.
2. **L2 / Coordinator (`Evolith` or `XEngine`)**: Runtime hook installation,
   POSIX IPC, workload observation, formal verification (`formal/megaverify.py`
   and `lab/megaverify.py`), statistical AB/BA gating, and lineage archiving.
3. **Authoritative Admission**: Extracting a kernel from `lab/` into
   `EvoKernels` does **not** by itself prove an XEngine serving speedup. Every
   candidate must pass independent cold-container XEngine AB/BA verification
   against the current approved incumbent before promotion.

---

## Component Inventory & Consolidation Decisions

| # | Kernel / Component | Source Location | Interface & Dependencies | Overlap with `EvoKernels/sm120` | Recommendation |
| --- | --- | --- | --- | --- | --- |
| 1 | `sm120_bf16_gemv_k2048_kernel`, `sm120_bf16_gemv_mlp8_k2048_kernel` (`run_gemv_k2048`, `run_qsa_index_gemv`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L792-L836, L1524-L1558, L1705-L1765) | Pure BF16 `K=2048` skinny GEMV (`x[1,2048] @ W[N,2048]^T`), CUDA BF16 + PyTorch tensor pointers + optional `hw_counter` | Partially overlaps Triton `_qwen4_projection8_kernel` (`qwen4_ops.py:155`, 8-row BF16 projection); `mlp8` CUDA kernel specializes `M=1, K=2048` decode | **Promote (Priority 1)** — strip mandatory `hw_counter` harness argument (make telemetry counter optional/null-safe), add `scripts/check_*` SM120 unit parity, then gate in XEngine via AB/BA |
| 2 | `sm120_gated_outproj_v2_kernel` (`run_gated_outproj`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L1423-L1522, L1731-L1750) | Fused Gated RMSNorm + BF16 `K=4096` output projection (`x, gate, norm_w, w_out -> out`); task-permission verified by `verify_sm120_gated_outproj_decomposition()` | No fused equivalent in `evokernels.sm120.qwen4_ops` (XEngine executes norm + projection separately) | **Promote (Priority 2)** — self-contained L1 tensor API; remove mandatory `hw_counter`, enforce explicit shape/batch guard (`M=1` or generalize `M >= 1`), and verify against incumbent in XEngine |
| 3 | `sm120_hc_combine_norm_mix_kernel`, `sm120_hc_2bar_kernel` (`run_hc_fused`, `run_hc_2bar`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L151-L440, L838-L1037, L1560-L1615) | Cooperative-grid persistent HyperConnection combine + grouped RMSNorm + down/up mix; requires caller-managed `cta_epochs` and `barriers` scratch buffers; verified by `verify_sm120_hc_2bar_decomposition()` | Overlaps existing `evokernels.sm120.qwen4_ops` (`hc_combine_and_grouped_rmsnorm`, `hc_mix_from_normed`) and CUDA `qwen4_hc_down_silu_split_gemv_kernel` / `qwen4_hc_up_gate_mean_gemv_kernel` (`qwen35_ops_kernels.cu:4022-4150`) | **Conditional (Priority 3)** — only migrate if head-to-head cold XEngine AB/BA beats existing `qwen4_ops` CUDA HC kernels and exposes a CUDA-Graph-safe workspace/barrier contract without mutating persistent epochs unsafely across replays |
| 4 | `sm120_qwen4_megamoe_kernel`, `sm120_qwen4_megamoe_asymmetric_kernel` (`run_megamoe`, `run_megamoe_asymmetric`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L442-L790, L1039-L1421, L1618-L1700) | Single-GPU persistent NVFP4 MoE (router + shared expert + routed NVFP4 GEMV + combine) with fixed single-card `cta_epochs`/`barriers` and `M=1` decode assumptions; verified by `verify_sm120_qwen4_megamoe_asymmetric_decomposition()` | Multi-GPU XEngine uses `b12x_w4a8_compact` / FlashInfer / `moe_router.py` with TP/EP sharding and batched `M >= 1` | **Keep Narrow / Opt-in TP=1 Only** — valuable for single-card RTX 5090 TP=1 `M=1` decode, not drop-in for multi-GPU TP/EP serving; if ever moved to `EvoKernels`, isolate in a dedicated module with explicit `M=1, TP=1` guards |
| 5 | `install_scheduler_hooks`, `IsolatedWorkerIPC`, `prepare_ro_model_view`, `setup_sitecustomize_env`, `cmd_prepare/observe/micro/abba` | `src/evolith/lab/qwen4_megakernel_worker.py` (L1767-L3704) | SGLang runtime hook injection, POSIX shared memory control plane, read-only model view, dispatch counters, isolated benchmark CLI | None (harness & engine-specific orchestration) | **Keep in `Evolith` (`lab/`)** — L2 test harness; never move to `EvoKernels` |
| 6 | `Qwen4MegakernelPolicy`, `Qwen4MegakernelEvolution`, `evaluate_micro_*`, `evaluate_full_model_abba` | `src/evolith/lab/qwen4_megakernel.py` (L59-L1127) | Search policy, micro/ABBA statistical admission (`decide()`), `RunStore` append-only lineage | None (Evolith coordinator infrastructure) | **Keep in `Evolith` (`lab/`)** — trusted measurement & admission authority stays in `Evolith` |
| 7 | `verify_sm120_*_decomposition` | `src/evolith/lab/megaverify.py` | SM120-specific task-permission formal specs built on `evolith.formal.megaverify` | Engine-agnostic verifier core already extracted to `src/evolith/formal/megaverify.py` (PR #203) | **Keep in `Evolith` (`lab/` + `formal/`)** — trusted formal verification stays in `Evolith` |

---

## Migration Prerequisites Before Any Kernel Enters `EvoKernels`

Before moving Priority 1 (`sm120_bf16_gemv_*`) or Priority 2 (`sm120_gated_outproj_v2_kernel`) into `EvoKernels/src/evokernels/sm120/`:

1. **Decouple harness telemetry**: Make `hw_counter` optional (nullable pointer / compile-time optional) so `EvoKernels` operators carry no mandatory dependency on `lab/qwen4_megakernel_worker.py` dispatch counters.
2. **Preserve formal specifications**: Keep `verify_sm120_*_decomposition` in `Evolith` and require passing formal checks before any future edits to promoted persistent kernels.
3. **Validate in offline SM120 container**:
   - Add deterministic CUDA parity regression script under `EvoKernels/scripts/` verifying exact BF16/FP32 tolerance and CUDA Graph replay invariance.
   - Verify end-to-end XEngine serving throughput (output TPS, TPOT, TTFT) and greedy token parity against the current approved XEngine incumbent via `evolith xengine-submit` before bumping the pinned `evokernels` wheel version.

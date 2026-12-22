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
3. **Interface Reuse vs Serving Performance**: Interface simplicity alone does
   not establish a serving speedup. Every candidate must be ranked separately by
   **measured full-model evidence** vs **interface reuse potential**, preserving
   rejected full-model trials alongside wins.

---

## Historical Single-GPU Measurement Evidence (RTX 6000D SM120)

Existing repository evidence separates microbenchmark wins from end-to-end
full-model outcomes:

| Operator / Policy | Measured Microbenchmark | Measured Full-Model AB/BA | Evidence Source |
| --- | --- | --- | --- |
| `sm120_gated_outproj_early4` (`sm120_gated_outproj_v2_kernel<4>`) | **+12.08%** (seed 73: `1.1208`, 99% LB `1.1205`) | Part of Gen3 combined promotion (**+4.07%** over Gen2) | [Gen3 Promotion](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion) (`20261220T120134Z-3648377a867b`) |
| `sm120_megamoe_packed` (`sm120_qwen4_megamoe_asymmetric_kernel`) | **+6.55%** (seed 73: `1.0655`, 99% LB `1.0652`) | Part of Gen3 combined promotion (**+4.07%** over Gen2) | [Gen3 Promotion](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion) |
| `sm120_gemv_cg_gdn` (`sm120_bf16_gemv_k2048_kernel`) | **+3.31%** (seed 73: `1.0331`, 99% LB `1.0329`) | Part of Gen3 combined promotion (**+4.07%** over Gen2) | [Gen3 Promotion](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion) |
| `sm120_hc_2bar_shared_mix` (`sm120_hc_2bar_kernel`) | **+3.15%** (seed 73: `1.0315`, 99% LB `1.0313`) | Part of Gen3 combined promotion (**+4.07%** over Gen2) | [Gen3 Promotion](qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion) |
| Joint `sm120_gemv_mlp8` (`sm120_bf16_gemv_mlp8_k2048_kernel`) | **+5.61%** (seed 73: `1.0561`, 99% LB `1.0503`; seed 31: `1.0562`) | **−1.21%** (`180.46` vs `182.63 tok/s`, paired `0.9879`, 99% LB `0.9872`) — **FAILED PROMOTION** (reduced stream overlap moved index prep behind joint projection) | [Gen4 Screen](qwen4-sm120-gen4-screen.md) (`20261220T132102Z-c69b6c46db0a`) |

---

## Component Inventory & Consolidation Decisions

| # | Kernel / Component | Source Location | Exact Current Interface & Constraints | Relation to Existing `EvoKernels/sm120` | Recommendation |
| --- | --- | --- | --- | --- | --- |
| 1 | `sm120_gated_outproj_v2_kernel` (`run_gated_outproj`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L1423-L1522, L1731-L1750) | `M=1, K=4096, N=2048` BF16 output projection with 3 `gate_mode` paths: `0` = grouped RMSNorm (group 128) + sigmoid gate, `1` = grouped RMSNorm + SiLU gate, **`2` = pure sigmoid gating (`x * sigmoid(gate)`) skipping RMSNorm completely** (QSA layers). `hw_counter` is currently a **mandatory** `uint32_t*` tensor argument (`atomicAdd(hw_counter, 1u)` unconditionally in `blockIdx.x==0 && tid==0`). Task-permission verified by `verify_sm120_gated_outproj_decomposition()`. | No fused equivalent in `evokernels.sm120.qwen4_ops` (XEngine runs norm/gating and projection separately) | **Promote — Top Performance + L1 Priority (P1)** — strongest confirmed component (+12.08% micro, part of +4.07% Gen3); refactor `hw_counter` to nullable/optional, preserve explicit `gate_mode ∈ {0,1,2}` contract (covering `gate_mode=2` RMSNorm skip), and gate in XEngine via cold AB/BA |
| 2 | `sm120_bf16_gemv_k2048_kernel`, `sm120_bf16_gemv_mlp8_k2048_kernel` (`run_gemv_k2048`, `run_qsa_index_gemv`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L792-L836, L1524-L1558, L1705-L1765) | Pure BF16 `M=1, K=2048` skinny decode GEMV (`x[1,2048] @ W[N,2048]^T`). `hw_counter` is currently a **mandatory** `uint32_t*` tensor executing `atomicAdd(hw_counter, 1u)`. | Distinct shapes from existing Triton `_qwen4_projection8_kernel` (`qwen4_ops.py:155-190`), which only dispatches `M=8` for `(K,N) ∈ {(256,8192), (512,2048)}` (HC up / TP8 attention output) | **Promote — High Interface Reuse, Evidence-Gated (P2)** — `sm120_gemv_cg_gdn` contributed to Gen3 (+3.31% micro), whereas joint `sm120_gemv_mlp8` **regressed −1.21% full-model** despite +5.61% micro win; strip mandatory `hw_counter` and require fresh XEngine stream-overlap AB/BA before enabling any GEMV schedule |
| 3 | `sm120_hc_combine_norm_mix_kernel`, `sm120_hc_2bar_kernel` (`run_hc_fused`, `run_hc_2bar`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L151-L440, L838-L1037, L1560-L1615) | Cooperative-grid persistent HyperConnection combine + grouped RMSNorm + down/up mix; requires caller-managed `cta_epochs` and `barriers` scratch buffers plus mandatory `hw_counter` (`atomicAdd`). Verified by `verify_sm120_hc_2bar_decomposition()`. | Directly competes with existing `evokernels.sm120.qwen4_ops` (`hc_combine_and_grouped_rmsnorm`, `hc_mix_from_normed`) and CUDA `qwen4_hc_down_silu_split_gemv_kernel` / `qwen4_hc_up_gate_mean_gemv_kernel` (`qwen35_ops_kernels.cu:4022-4150`) | **Conditional (P3)** — only migrate if head-to-head cold XEngine AB/BA beats existing `qwen4_ops` CUDA HC kernels and exposes a CUDA-Graph-safe workspace/barrier lifecycle without mandatory `hw_counter` |
| 4 | `sm120_qwen4_megamoe_kernel`, `sm120_qwen4_megamoe_asymmetric_kernel` (`run_megamoe`, `run_megamoe_asymmetric`) | `src/evolith/lab/qwen4_megakernel_worker.py` (L442-L790, L1039-L1421, L1618-L1700) | Single-GPU persistent NVFP4 MoE (router + shared expert + routed NVFP4 GEMV + combine) with fixed single-card `cta_epochs`/`barriers`, mandatory `hw_counter`, and `M=1` decode assumptions. Verified by `verify_sm120_qwen4_megamoe_asymmetric_decomposition()`. | Multi-GPU XEngine uses `b12x_w4a8_compact` / FlashInfer / `moe_router.py` with TP/EP sharding and batched `M >= 1` | **Keep Narrow / Opt-in TP=1 Only** — strong single-card result (+6.55% micro in Gen3), not drop-in for multi-GPU TP/EP serving; if ever moved to `EvoKernels`, isolate behind explicit `M=1, TP=1` guards |
| 5 | `install_scheduler_hooks`, `IsolatedWorkerIPC`, `prepare_ro_model_view`, `setup_sitecustomize_env`, `cmd_prepare/observe/micro/abba` | `src/evolith/lab/qwen4_megakernel_worker.py` (L1767-L3704) | SGLang runtime hook injection, POSIX shared memory control plane, read-only model view, dispatch counters, isolated benchmark CLI | None (harness & engine-specific orchestration) | **Keep in `Evolith` (`lab/`)** — L2 test harness; never move to `EvoKernels` |
| 6 | `Qwen4MegakernelPolicy`, `Qwen4MegakernelEvolution`, `evaluate_micro_*`, `evaluate_full_model_abba` | `src/evolith/lab/qwen4_megakernel.py` (L59-L1127) | Search policy, micro/ABBA statistical admission (`decide()`), `RunStore` append-only lineage | None (Evolith coordinator infrastructure) | **Keep in `Evolith` (`lab/`)** — trusted measurement & admission authority stays in `Evolith` |
| 7 | `verify_sm120_*_decomposition` | `src/evolith/lab/megaverify.py` | SM120-specific task-permission formal specs built on `evolith.formal.megaverify` | Engine-agnostic verifier core already extracted to `src/evolith/formal/megaverify.py` (PR #203) | **Keep in `Evolith` (`lab/` + `formal/`)** — trusted formal verification stays in `Evolith` |

---

## Migration Prerequisites Before Any Kernel Enters `EvoKernels`

Before moving `sm120_gated_outproj_v2_kernel` (P1) or `sm120_bf16_gemv_k2048_kernel` (P2) into `EvoKernels/src/evokernels/sm120/`:

1. **Remove mandatory `hw_counter` coupling**: All current `lab/qwen4_megakernel_worker.py` CUDA kernels unconditionally execute `atomicAdd(hw_counter, 1u)` on a required `uint32_t*` tensor. Production `EvoKernels` entrypoints must drop `hw_counter` (or accept a nullable optional pointer guarded by `if (hw_counter != nullptr)`).
2. **Preserve exact mode & shape contracts**:
   - `sm120_gated_outproj_v2_kernel`: test all three `gate_mode` branches (`0`: RMSNorm+sigmoid, `1`: RMSNorm+SiLU, `2`: sigmoid-only skipping RMSNorm) and enforce explicit `M=1, K=4096, N=2048` checks (or generalize batch size explicitly).
   - `sm120_bf16_gemv_*`: keep `M=1, K=2048` dispatch distinct from `qwen4_projection` (`M=8, (K,N) ∈ {(256,8192), (512,2048)}`).
3. **Preserve formal specifications & end-to-end AB/BA gating**:
   - Keep `verify_sm120_*_decomposition` in `Evolith` as a mandatory pre-execution gate for persistent kernel changes.
   - Add deterministic SM120 parity regression scripts under `EvoKernels/scripts/` covering BF16/FP32 reference accuracy and CUDA Graph replay invariance.
   - Require cold-container XEngine AB/BA serving verification (output TPS, TPOT, TTFT, exact greedy token match) against the current approved incumbent before pinning a new wheel version — microbenchmark wins alone (as demonstrated by Gen4 `sm120_gemv_mlp8`: +5.61% micro vs −1.21% full-model) do not authorize promotion.

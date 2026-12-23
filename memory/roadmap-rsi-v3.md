# Evolith Unified RSI Roadmap (EvolvingInfra × TKCC × Agent V)

本地持续演进主看板（整合 MIT **EvolvingInfra**、Together **TKCC** 与 Inferact **vLLM AIS / Agent V** 核心启发）。

---

## 一、 演进底座升级（Memory Ring & Multi-Agent Coordination）

- [x] **AV-1：本地零延迟复利记忆环（`memory/` + `memory_ring.py`）**
  - 按 `allowed_roots` 自动注入子系统实测事实卡（`knowledge_packs/*/facts.jsonl`）、活跃人工指引（`memory/directives.md`）与正交踏脚石提示（`memory/stepping-stones.md`），消除本地调研与后台 `xengine-evolve` 之间的上下文孤岛。
- [x] **AV-2：两阶段 `Scout -> Patch` 探针内生化**
  - 已在 [composer.py](src/evolith/xengine/composer.py)（`extract_and_validate_scout_probe` + `execute_stage1_scout_probe` + `ScoutProbeOutcome`）与 [loop.py](src/evolith/xengine/loop.py) 落地只读 AST 沙箱（拦截网络/子进程/动态 `eval`/`exec`/`__import__`/`getattr` 绕过）、可审计 `scout-probe-report.json` 回执、容错降级与工作树重置，支持在写正式源码补丁前自动调用 `xengine-probe` 将实测 JSON 结论回填给当前轮 Builder。
- [x] **AV-3：正交惜败踏脚石自动合体器（Orthogonal Stepping-Stone Composer）**
  - 已落地 [composer.py](src/evolith/xengine/composer.py)（`find_orthogonal_stepping_stone_pairs` + `select_and_compose_best_stepping_stone_pair`），自动筛选同一 `upstream_sha`/父节点下修改范围闭包正交、Verify 净增益处于 `+1.5% ~ +2.99%` 且 `100%` 贪婪对齐的候选对，跳过已尝试组合并在隔离临时工作树中 `git apply` 叠加送检。
- [x] **AV-4：单调收紧型元进化（Evening Gate Promoter）**
  - 已落地 [gate_promoter.py](src/evolith/xengine/gate_promoter.py)，按失败签名聚类远端 `Screen`/`Verify` 失败根因，并强制校验 `< 1s` 本地静态守卫满足“至少拦截 1 个历史远端失败 ∧ 对全部历史 `accepted` 补丁 0 误报”的单调收紧契约。
- [x] **AV-5：多角色沙箱预选赛（Explorer + Fixer Pre-Tournament / VibeSys Divide-and-Conquer）**
  - 已落地 [divide_conquer.py](src/evolith/xengine/divide_conquer.py) 与 `xengine-evolve --divide-and-conquer --fanout <N>`：基于 `StepPhaseMap` 按正交逻辑单元切片，并行派生隔离沙箱与独立干净上下文 Worker；对可恢复本地门控错误允许 1 轮轻量 Fixer 修复而不提前触发 2-Strike 熔断；经独立边界 Judge 审核与 `composer.py` N 路闭包正交合体后统一走整步门控验收（合体冲突自动回退至最优单阶段补丁）。

---

## 二、 测量吞吐与硬件保真度（Together Compiler / TKCC 借鉴）

- [x] **TKCC-1：真实权重路由快照夹具（Real-Routing Fixtures）**
  - 已在 RTX 6000D 真机基于真实 `DeepSeek-V4.1-Flash` 权重（`384` experts, `top_k=6`, Layers `[2, 8, 16, 24, 32, 39]`）采集导出 [sm120_dsv41_routing_fixture_v1.json](docs/benchmarks/sm120_dsv41_routing_fixture_v1.json) 并在 [routing_fixtures.py](src/evolith/xengine/routing_fixtures.py) 以 SHA-256 锁死（`M=32` 实测激活 `71–97` 专家，均匀随机过激活达 `+56% ~ +114%`）。
- [x] **TKCC-2：分层常驻快筛引擎（Tiered Persistent Pre-Screen）**
  - 已落地 [tier0_prescreen.py](src/evolith/xengine/tier0_prescreen.py)（`evaluate_tier0_eligibility` + `evaluate_tier0_ministack_decision`）：仅对纯 `worker/xengine_worker/` 补丁放行常驻权重 Tier-0 快筛，并在类型层强制 `cold_verify_required: Literal[True] = True`（最终 `Verify` 仍强制全新离线冷容器 3 轮交错测量）。
- [x] **TKCC-3：SM120 单流 `PDL`（Programmatic Dependent Launch）重叠战役与子图 Mini-Megakernel 支撑**
  - 已落地 [megakernel.py](src/evolith/xengine/megakernel.py)、`redteam.py` 的 `TKCC-3` `gdc_wait` 内存可见性/生产者 Fence/持久核死锁静态审计（含防注释绕过），以及 `t3-1-pdl-subgraph-fusion` / `t3-2-dspark-draft-megakernel` 战役蓝图与 Kineto Launch-Budget 门控；已在 RTX 5090 真机通过 `nvcc -arch=sm_120` 硬件 PDL 零误差执行与 8 层融合 Epilogue `4.69×` / `-93.3%` 发射次数实测。
- [x] **TKCC-4：Kineto / CUPTI 全引擎算子耗时与 Launch Gap 自动归因**
  - 已在 [profiling.py](src/evolith/xengine/profiling.py) 实现 `StepPhaseMap` / `parse_kineto_phase_profile` / `build_step_phase_map`，自动拆解 `collectives`、`moe_gemm`、`mla_swa_attn`、`epilogue_norm` 与 `launch_gap` 五类占比并按 Amdahl `>= 5%` 门控注入反射卡及分治调度器。

---

## 三、 在线自适应调度、拓扑与正确性（EvolvingInfra & Inferact AIS 借鉴）

- [x] **INF-1：并行拓扑种子评估与 Prefill `PP × TP` 探索**
  - 已在 [perf_model.py](src/evolith/xengine/perf_model.py) 落地 `TopologySpec`、`HardwareTopologyParams`、`evaluate_parallel_topology` 与 `rank_parallel_topology_seeds`，建模 PCIe/PXB 8 卡上的 `TP=8` vs `EP=2×TP=4` vs **Prefill `PP=2×TP=4`**（Copy-Engine 异步交接，单阶段同步 AllReduce 减半 `80→40` 并加倍 MoE 宽度 `I=288→576`）。
- [x] **INF-2：异构混合 Batch 不变性金丝雀（Batch-Composition Invariance Gate）**
  - 已在 [gates.py](src/evolith/xengine/gates.py) 落地 `evaluate_heterogeneous_batch_invariance`（`[Evolith-INF2-01]` 校验同批长缓存 APC 分块 + 短 Decode + 投机验证的零 Token 偏差与 Logit 漂移上限）及 `diagnose_parity_report`，并在 [cli_xengine.py](src/evolith/cli_xengine.py) 新增 `xengine-debug-parity` 精度排障命令。
- [x] **INF-3：`zs-kv` 锁步时钟（`LockstepClock`）+ 剩余空闲时间期望 $-m(\tau)$ 淘汰 + `TP=8` Host KV 单副本去重**
  - 已在 [agent_replay.py](src/evolith/xengine/agent_replay.py) 落地 `LockstepClock`、`mean_residual_idle_time`（`-m(τ)` 淘汰策略集成进 `BranchAwareBlockCache`）、`HostKvDedupRegistry`（`TP=8` Host KV 8× 单副本去重契约）以及 `validate_agent_replay_run` 的 `actual_output` + `stationary` 稳态预热切入校验。
- [x] **VS-1（`veriserve` 设计先行扼流点）：在启动 `T2-1 / T2-3 / T2-4` 前落地锁死版 `XeLedger`（原 `ZsLedger`）**
  - 已在引擎 KV 账本中落地 5 态（`Free / Private / Shared / Draining / Quarantined`）物理页状态机、双缓冲 `(slot, generation)` 栅栏、`restore_slot` 哨兵与生产级 `LedgerViolation` 前置条件检查；在 `evolith` 侧除 `TRACE_XE_LEDGER_CONFORMANCE` 实时轨迹回放与 `STATIC_RUST_LEDGER_WRITER_CENSUS` 静态审计外，已在 [task.py](src/evolith/xengine/task.py) 将账本核心源码加入默认全局 `pinned_spec_files` 锁死，仅允许演化循环修改账本外围调度与算子。
- [ ] **INF-4：线上影子流量校准 + `XEngine` ↔ `evolith.lab (vLLM)` 双轨回流 + 自托管飞轮（> 70% Sessions）**
  - 代码框架已落地：[shadow_calibration.py](src/evolith/xengine/shadow_calibration.py)（脱敏 `ShadowRequestSample`、`synthesize_agent_verify_tiers`、fail-closed `ProposerSessionAttestation` 与 `evaluate_self_hosting_flywheel` 严禁将外部 `openai` 误判为自托管、`build_vllm_backport_manifest`）、[self_host_rollout.py](src/evolith/xengine/self_host_rollout.py)（受控 `ACCEPTED` 赢家灰度升级、金丝雀一致性/延迟门控与自动回滚）及 [meta_eval.py](src/evolith/xengine/meta_eval.py)（`build_rsi_flywheel_summary` 分代际统计实验吞吐/成本/成功率/Agent 推理加速比）。
  - 待真机实证：需在隔离 GPU 环境完成连续多代无人值守自托管实测并归档真实 `>= 70%` 已验真自托管会话及代际加速回执后方可勾选完成。

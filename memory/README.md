# Evolith Local Memory Ring (`memory/`) & Knowledge Packs (`knowledge_packs/`)

零网络延迟的本地人机—多 Agent 复利记忆与结构化知识胶囊架构（融合 Inferact **Agent V Memory Ring**、Together **TKCC** 与 MIT **EvolvingInfra**）。

所有战略指令与惜败踏脚石队列在 `memory/` 下维护，而跨代真机演化的硬件阈值、最优调度配方与静态预筛守卫统一以受 Linux CI 静态校验的结构化胶囊存储在 `<repo>/knowledge_packs/` 下（彻底废除手写 `memory/facts/*.md` 双轨制），由 `XEngineRSILoop`（`src/evolith/xengine/memory_ring.py`）在生成 Proposer Prompt 时按 `(hardware_arch, allowed_roots)` 确定性挂载。

## 目录结构与职责边界

```text
memory/
├── README.md                        # 本协议说明
├── milestone-sm120-dsv41.md         # 第一阶段 (8x RTX 6000D SM120 × DeepSeek-V4.1) 结项归档报告
├── playbook.md                      # 推理优化全流程实战十律（Core Laws 自动注入 Prompt 前缀）
├── directives.md                    # [人 -> Agent 控制面] 当前高优方向、待验证假设与禁飞区
├── roadmap-rsi-v3.md                # 本地架构演进总路线图
└── stepping-stones.md               # 正收益惜败踏脚石池（如 +2.8%~+2.9%）与正交合体候选队列

knowledge_packs/
├── nvidia_sm120/
│   ├── facts.jsonl                  # 按 fact_id 严格排序的 SM120 DistilledFact v2 结构化胶囊（带 SHA-256 证据锚点）
│   └── guards.json                  # 按 rule_id 排序的 SM120 DeclarativeGuardSpec 静态拦截契约（自带正反自测）
└── sail_ppu/
    └── facts.jsonl                  # PPU-ZW810E (SAIL) 结构化胶囊
```

## 安全与不可变门控原则（遵循 `AGENTS.md`）

1. **只读隔离与防降级**：未受信 Proposer 运行在项目根目录之外的临时沙箱（`isolated_proposer_sandbox`），无法篡改 `memory/` 或 `knowledge_packs/`；本地 `.evolith/` 规则不得覆盖仓库内同名 `guards.json` 规则。
2. **APC 前缀 100% 确定性**：`knowledge_packs/*/facts.jsonl` 不渲染墙钟时间或递增纪元号，保住自托管推理端点的自动前缀缓存（APC）命中率，同时预留尾部配额保证 `directives.md` 不被截断。
3. **快速查看与导出**：
   - 预览当前 Campaign 注入内容：`evolith xengine-memory --campaign t1-3 --arch sm120`（加 `--markdown` 可导出纯 Markdown 阅读视图）；
   - 将本地 `.evolith` 蒸馏成果脱敏晋升入库：`evolith xengine-distill --state-dir <dir> --export-pack knowledge_packs/nvidia_sm120`。

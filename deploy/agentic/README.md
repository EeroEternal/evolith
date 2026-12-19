# XEngine 与 Nebula 单机部署

本配置适用于带 NVIDIA Container Toolkit 的 Linux 主机、完整 SM120 XEngine 镜像和支持 `nebula up --xengine-url` 的 Nebula 镜像。使用 Docker Compose v2.30 或更新版本。部署包内的 `manifest.json` 列出两个镜像摘要和配置文件校验值。源码目录下的通用模板则需在 `.env` 填入两个镜像引用。

1. 在当前目录执行 `cp .env.example .env`。将 `MODEL_DIR` 设为包含模型权重、配置和 tokenizer 的绝对目录。将 `MODEL_UID` 设为不超过 63 个字符的短名称，仅使用小写字母、数字和短横线，首字符须为小写字母或数字。将 `WORLD_SIZE` 设为模型支持的并行 GPU 数量。
2. 根据可用显存选择 `MAX_MODEL_LEN`，默认 32768。上下文预算包括输入和输出。不同权重、显存和并发设置需要分别实测。
3. `NEBULA_ROLE` 默认 `viewer`（只读推理）。需要调用 `/platform/v1` 部署/扩缩/停止等写入 API 时改为 `operator` 或 `admin`。DeepSeek-V4.1-Flash 模型设置 `NEBULA_XENGINE_TOKENIZER_MODE=deepseek_v41`。XEngine 默认 drained 30 秒，`DRAIN_TIMEOUT_SECS` 必须小于 `stop_grace_period`（45 秒）。
4. 在同一个 shell 中运行以下命令。请将生成的令牌保存在自己的密钥管理工具中，后续 Compose 操作需使用同一个令牌。请勿分享包含展开环境变量的 Compose 输出。

```sh
export NEBULA_TOKEN="$(openssl rand -hex 32)"
docker compose config --quiet
docker compose up -d --wait --wait-timeout 2100
docker compose ps
curl -fsS -H "Authorization: Bearer $NEBULA_TOKEN" http://127.0.0.1:8081/v1/models
```

若修改了 `GATEWAY_PORT`，请同步调整地址。使用返回的模型 ID 请求 `/v1/chat/completions`，可传入 `X-Agent-Session-Id` 和 `X-Agent-Branch-Id`。仅网关端口绑定宿主机回环地址。XEngine 在内部网络接受来自 Nebula 的请求。挂载的权重只读，编译缓存放在独立卷中。

Nebula 检查引擎就绪状态和模型身份，实例不可用时撤销路由，恢复后重新注册。引擎启用本地自动前缀缓存。该配置只运行一个推理实例，元数据仅保存在内存中，不启动共享 KV 管理器、跨机传输或 PD 分离。服务重启后需要重新预热。

执行 `docker compose down` 停止当前项目并保留缓存卷。更换版本时请保留上一个部署包，先验证目标硬件上的正确性和实际负载，再切换流量。

## Evolith profile 打包

`bundle.py` 可接收 `evolith export-nebula` 生成的 `nebula-deployment.json`，把 profile 的 `extra_args`（页大小、prefill chunk、投机解码等）和 `env` 写入包内的 `compose.override.yaml`。Docker Compose 会自动加载该 override，无需修改 `compose.yaml`：

```sh
python3 deploy/agentic/bundle.py \
  --xengine "$XENGINE_DIGEST_REF" --nebula "$NEBULA_DIGEST_REF" \
  --deployment dist/nebula/nebula-deployment.json \
  --output dist/agentic-sm120.zip
```

profile 包会自动把 `MODEL_UID`、`WORLD_SIZE` 和 DeepSeek-V4.1 的 `NEBULA_XENGINE_TOKENIZER_MODE` 填入 `.env.example`，仍须设置 `MODEL_DIR` 和 `NEBULA_TOKEN`。单机 compose 只接受 `replicas=1` 且不含 `topology` 的 xengine profile；多副本或 PD 分离会 fail-closed 拒绝打包。

## GPU 指标（可选）

默认不启动 GPU exporter。需要 GPU 利用率/显存与模型归属时启用 `gpu-metrics` profile；它按抓取请求现场调用 `nvidia-smi`，不保存历史：

```sh
docker compose --profile gpu-metrics up -d --wait --wait-timeout 2100
curl -fsS http://127.0.0.1:${GPU_METRICS_PORT:-9101}/metrics
```

输出 `nebula_node_gpu_utilization`、`nebula_node_gpu_memory_used_mb`、`nebula_node_gpu_memory_total_mb`、`nebula_node_gpu_temperature`，并用 `nebula_node_gpu_engine_info{gpu_index,model_uid,replica_id}` 关联当前模型。仅监听宿主机回环地址。

## Agent 分支与工具暂停

在同一轮工具调用中保持模型、租户、`X-Agent-Session-Id` 和 `X-Agent-Branch-Id` 不变。没有分支名时使用 `main`。若同时传入 `X-Session-Id`，网关优先使用它。模型返回 `finish_reason=tool_calls` 后，将原始助手消息和带匹配 `tool_call_id` 的工具结果追加到历史。嵌入式路由器为该分支的下一次请求保留一次恢复机会，默认有效期为 60 秒，可设置 `TOOL_PAUSE_TTL_MS`。同分支内请串行请求。

结束时在最后一次请求加上 `X-Agent-Branch-Finish: true`，在路由前清除该分支的恢复租约、前缀记录和副本亲和性。路由状态过期或清除后，XEngine 仍可复用驻留的相同前缀。网关不保证显存驻留，也不会按分支擦除共享 KV。

在独占的 131072 token 测试实例上，从 Evolith 源码目录执行 `python3 scripts/verify_agentic.py --model "$MODEL_UID" --check-branch --boundary`。另用 `--pause 62 --expect-expired` 验证默认租约过期。测试读取网关全局计数，需要无其他流量。边界测试按 DeepSeek-V4.1-Flash 分词校准。输入采用重复填充和随机检索键，结果仅覆盖该任务。

## 独立的 KV 压力验证

以下参数用于无网络、权重只读的单机测试容器。常规双容器 Compose 未配置 KV 事件订阅或管理接口访问。不要为测试开放管理端口。此流程要求独占测试实例，脚本读取全局指标并故意制造缓存驱逐。

在测试容器中让 XEngine 监听回环地址，使用 DeepSeek-V4.1-Flash-1214、8 张 SM120 卡、131072 上下文和 128 token 页。启用 `--enable-prefix-caching --num-kv-pages 1280 --max-seqs 8 --apc-eviction-policy recency-soft-pin --kv-events-endpoint tcp://127.0.0.1:5999 --speculative-method none`。不启用 DRAM 层。在 `$TOKENIZER_ROOT/$MODEL_UID` 提供同一份只读 tokenizer.json、tokenizer_config.json 和 chat_template.jinja。

```sh
export NEBULA_ROUTER_TOKENIZER_DIR="$TOKENIZER_ROOT"
export NEBULA_XENGINE_TOKENIZER_MODE=deepseek_v41
export NEBULA_SESSION_ID_HEADERS=x-agent-session-id
export NEBULA_ROUTER_KV_EVENTS_BIND=tcp://127.0.0.1:5999
export NEBULA_AGENT_RETENTION_SYNC=1
nebula up --auth-disabled --gateway-port 8091 --xengine-url http://127.0.0.1:8000 --xengine-model "$MODEL_UID"
```

仅在上述隔离环境使用免鉴权模式。模型注册后，从同一容器的另一终端按顺序执行。需要挂载源码中的 scripts 目录。

```sh
python3 scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync
python3 scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync --pressure
python3 scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync --pressure --agents 8
python3 scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync --agents 1 --padding 130500
python3 scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync --agents 1 --padding 130500 --pressure
```

压力组在各分支暂停期间分别执行两个约 90K token 的无关请求。检查工具结果、恢复次数、驱逐、引擎引用及其释放。只有模型模板、分块大小和目标副本的事件哈希匹配时才能确认同步。保留引用只影响驱逐优先级。比较实际复用量请看每个分支的 `warm.cached`，不能根据恢复次数推算。

### HBM 与主机 DRAM 分层对照

在同一独占测试机上分两次启动上一节的隔离实例。两次都保持相同的 HBM 页数、模型、路由策略和 KV 事件配置，关闭共享 L2。第一组使用 `--dram-kv-blocks 4096 --kv-loading-area-ratio 0.15`，第二组使用 `--dram-kv-blocks 0`。每次启动 Nebula 前，在同一容器中执行以下命令，需安装 pyzmq 和 msgpack。

```sh
python3 scripts/agentic_kv_events.py &
export NEBULA_ROUTER_KV_EVENTS_PUSH_TO=tcp://127.0.0.1:6001
```

在验证终端设置对应的 `TIER=dram` 或 `TIER=hbm`，等网关注册完成后运行。将日志放入可写结果卷，两个实例各运行一次，保留同名试验标识用于配对。新一批次采用新结果目录。

```bash
set -eo pipefail
for trial in alpha beta duo; do
  agents=1
  padding=130500
  if [[ "$trial" == duo ]]; then agents=2; padding=62000; fi
  python3 -u scripts/verify_agentic_pressure.py --model "$MODEL_UID" --sync --pressure \
    --tier "$TIER" --trial "$trial" --agents "$agents" --padding "$padding" \
    | tee "$RESULTS/$TIER-$trial.log"
done
```

完成两组后，执行 `python3 scripts/compare_agentic_tiers.py "$RESULTS/hbm-alpha.log" "$RESULTS/dram-alpha.log"`，其余标识同理。比较器复核首轮和干扰请求摘要、恢复输入长度、路由计数与分层证据，另报恢复请求体是否完全一致。单个标识只能在同一缓存实例上使用一次，否则冷启动检查会失败。

事件转发尽力而为，观察到的 L2 移除还可能包含驱逐。回载量取恢复期间 `/admin/step-stats` 的 `prefill_restored_tokens_total` 增量，不能把移除块数直接当回载量。该计数包含共享 L2，因此验证时必须关闭共享层。开启 DRAM 仅提供额外缓存容量，不保证每种压力负载都触发回载。`--tier dram --pressure` 要求实测到卸载和回载，适用于本节的强制驱逐场景。

#!/usr/bin/env bash
# evolith#51 P0: one serving arm = launch xengine serve (docker) -> wait ready ->
# replay frozen traces serially -> collect metrics/logs -> stop.
#
# Required env (host-specific, never committed):
#   XENGINE_IMAGE   docker image tag of the approved / candidate xengine build
#   MODEL_DIR     DeepSeek-V4.1-Flash weights directory on the host
#   CACHE_DIR     persistent JIT cache directory (mounted at /cache)
#   OUT_DIR       results directory for this arm
#   TRACES        space-separated trace JSONL paths (replayed in order)
# Arm knobs (defaults reproduce xengine docs/18 100K cold DSpark K=5 row):
#   SPEC=dspark|none  K=5  CHUNK=8192  STEP_TOKENS=8192  MAX_MODEL_LEN=131072
#   MAX_SEQS=64  PORT=18000  EXTRA_ARGS=""  EXTRA_ENV="" (space-separated K=V)
#   GPUS=all  ROUNDS=1
set -euo pipefail

: "${XENGINE_IMAGE:?}" "${MODEL_DIR:?}" "${CACHE_DIR:?}" "${OUT_DIR:?}" "${TRACES:?}"
SPEC="${SPEC:-dspark}"; K="${K:-5}"; CHUNK="${CHUNK:-8192}"; STEP_TOKENS="${STEP_TOKENS:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"; MAX_SEQS="${MAX_SEQS:-64}"; PORT="${PORT:-18000}"
GPUS="${GPUS:-all}"; ROUNDS="${ROUNDS:-1}"; EXTRA_ARGS="${EXTRA_ARGS:-}"; EXTRA_ENV="${EXTRA_ENV:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="evo51-arm-$$"
mkdir -p "$OUT_DIR"

SPEC_ARGS=(--speculative-method "$SPEC")
[ "$SPEC" != "none" ] && SPEC_ARGS+=(--num-speculative-tokens "$K")
ENV_ARGS=(-e XENGINE_EXEC_AUDIT_PATH=/out/exec_audit.json -e XENGINE_STEP_TRACE_PATH=/out/step_trace.jsonl
  -e HF_HOME=/cache/huggingface -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton
  -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor -e TORCH_EXTENSIONS_DIR=/cache/torch_extensions
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer)
for kv in $EXTRA_ENV; do ENV_ARGS+=(-e "$kv"); done
MOUNT_ARGS=()
# WORKER_OVERRIDE: host path of a xengine worker/ tree mounted over /opt/xengine/worker
# (prepended to PYTHONPATH by xe-server) so a Python-only candidate reuses the
# exact same xe-server binary and base image as the incumbent.
WORKER_SHA="image"
if [ -n "${WORKER_OVERRIDE:-}" ]; then
  MOUNT_ARGS+=(-v "$WORKER_OVERRIDE":/opt/xengine/worker:ro)
  WORKER_SHA="$(cd "$WORKER_OVERRIDE" && find . -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)"
fi
if [ -n "${POLICY_FILE:-}" ]; then
  MOUNT_ARGS+=(-v "$POLICY_FILE":/policy/policy.json:ro)
  ENV_ARGS+=(-e XENGINE_SM120_POLICY_PATH=/policy/policy.json)
fi

cat > "$OUT_DIR/arm.json" <<EOF
{"image": "$XENGINE_IMAGE", "image_id": "$(docker image inspect -f '{{.Id}}' "$XENGINE_IMAGE")",
 "spec": "$SPEC", "k": $K, "chunk": $CHUNK, "step_tokens": $STEP_TOKENS,
 "max_model_len": $MAX_MODEL_LEN, "max_seqs": $MAX_SEQS, "extra_args": "$EXTRA_ARGS",
 "extra_env": "$EXTRA_ENV", "rounds": $ROUNDS, "worker_override_sha": "$WORKER_SHA", "policy_file": "$(basename "${POLICY_FILE:-none}")", "host": "$(hostname)", "started": "$(date -u +%FT%TZ)"}
EOF
nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv > "$OUT_DIR/gpu_before.csv"

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

T_LAUNCH=$(date +%s.%N)
# shellcheck disable=SC2086
docker run -d --name "$NAME" --gpus "$GPUS" --ipc=host --network host --shm-size 64g \
  --ulimit memlock=-1 -v "$MODEL_DIR":/model:ro -v "$CACHE_DIR":/cache -v "$OUT_DIR":/out \
  "${ENV_ARGS[@]}" "${MOUNT_ARGS[@]}" "$XENGINE_IMAGE" serve \
  --model-dir /model --served-model-name DeepSeek-V4.1-Flash --host 0.0.0.0 --port "$PORT" \
  --world-size 8 --gpu-memory-utilization 0.95 --max-model-len "$MAX_MODEL_LEN" \
  --max-seqs "$MAX_SEQS" --max-step-tokens "$STEP_TOKENS" --max-prefill-chunk "$CHUNK" \
  --no-enable-prefix-caching "${SPEC_ARGS[@]}" $EXTRA_ARGS >/dev/null

for _ in $(seq 1 1800); do
  if curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1; then break; fi
  if ! docker ps -q -f name="$NAME" | grep -q .; then
    docker logs "$NAME" > "$OUT_DIR/server.log" 2>&1 || true
    echo "server exited before ready" >&2; exit 1
  fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null
T_READY=$(date +%s.%N)
python3 - "$T_LAUNCH" "$T_READY" > "$OUT_DIR/remote-stage-timings-startup.json" <<'PY'
import json, sys
print(json.dumps({"load_and_capture_s": float(sys.argv[2]) - float(sys.argv[1]),
                  "note": "launch->/ready wall time; load and graph capture not separable from client side"}))
PY

curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT_DIR/metrics_before.prom" || true
# Container client: the serving image ships python3 + aiohttp.
for r in $(seq 1 "$ROUNDS"); do
  for t in $TRACES; do
    base="$(basename "$t" .jsonl)"
    docker run --rm --network host -v "$HERE":/tools:ro -v "$(dirname "$t")":/traces:ro -v "$OUT_DIR":/out \
      --entrypoint python3 "$XENGINE_IMAGE" /tools/stream_replay.py --trace "/traces/$(basename "$t")" \
      --base-url "http://127.0.0.1:$PORT" --out "/out/${base}.r${r}.json" --label "${base}.r${r}" \
      | tee "$OUT_DIR/${base}.r${r}.summary.json"
    curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT_DIR/metrics_after_${base}.r${r}.prom" || true
  done
done

nvidia-smi --query-gpu=index,memory.used,memory.total,temperature.gpu --format=csv > "$OUT_DIR/gpu_loaded.csv"
docker stop -t 60 "$NAME" >/dev/null 2>&1 || true
docker logs "$NAME" > "$OUT_DIR/server.log" 2>&1 || true
nvidia-smi --query-gpu=index,memory.used --format=csv > "$OUT_DIR/gpu_after.csv"
echo "ARM_DONE $OUT_DIR"

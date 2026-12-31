#!/usr/bin/env bash
# Run on 2, 4 or 8 idle RTX 6000D devices after checking nvidia-smi.
set -euo pipefail
: "${IMAGE:?local SM120 XEngine image}" "${MODEL:?checkpoint directory}" "${DEVICES:?ordered GPU indices}" "${RESULTS:?absolute output directory}"
[[ "$DEVICES" =~ ^[0-7](,[0-7])+$ && "$RESULTS" = /* && "$MODEL" = /* ]]
tp=$(tr ',' '\n' <<<"$DEVICES" | wc -l)
[[ "$tp" =~ ^(2|4|8)$ && $(tr ',' '\n' <<<"$DEVICES" | sort -u | wc -l) -eq "$tp" ]]
docker_cmd=(docker)
if [[ "${USE_SUDO:-0}" = 1 ]]; then docker_cmd=(sudo -n docker); fi
case "${1:-}" in
  8|16) blocks=$1 ;;
  *) echo "Expected block count 8 or 16" >&2; exit 2 ;;
esac
mkdir -p "$RESULTS"
out=$(mktemp -d "$RESULTS/tp$tp-blocks-$blocks.XXXXXXXX")
echo "$out"
printf '%s\n' "$DEVICES" > "$out/devices.txt"
"${docker_cmd[@]}" image inspect "$IMAGE" --format '{{.Id}}' > "$out/image.txt"
nvidia-smi -i "$DEVICES" --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F, -v tp="$tp" '$1 !~ /RTX 6000D/ || $2+0 > 64 || $3+0 != 0 {exit 1} END {if (NR!=tp) exit 1}'
cache=()
if [[ -n "${FI_CACHE:-}" ]]; then
  [[ "$FI_CACHE" = /* && -d "$FI_CACHE" && -O "$FI_CACHE" ]]
  if [[ -f "$FI_CACHE/image.txt" ]]; then
    cmp "$out/image.txt" "$FI_CACHE/image.txt"
  elif [[ -z "$(ls -A "$FI_CACHE")" ]]; then
    cp "$out/image.txt" "$FI_CACHE/image.txt"
  else
    echo "Use an empty private cache or one initialized by this script" >&2
    exit 1
  fi
  cache_target=/model/.cache/flashinfer
  if [[ -n "${XE_ROOT:-}" ]]; then cache_target=/root/.cache/flashinfer; fi
  cache=(-v "$FI_CACHE:$cache_target")
fi
server=xe-server
worker=/opt/xengine/worker
python=/usr/bin/python3
if [[ -n "${XE_ROOT:-}" ]]; then
  [[ "$XE_ROOT" = /* && -x "$XE_ROOT/xe-server" && -d "$XE_ROOT/worker" && -d "$XE_ROOT/evokernels" ]]
  cache+=(-v "$XE_ROOT:/xe:ro" -e PYTHONPATH=/xe -e XENGINE_BACKEND=cuda)
  server=/xe/xe-server
  worker=/xe/worker
  python=/opt/sglang/bin/python3
  (cd "$XE_ROOT" && sha256sum xe-server worker/xengine_worker/models/qwen4_sm120.py evokernels/sm120/qwen35_ops.py) > "$out/source.txt"
fi
"${docker_cmd[@]}" run "${cache[@]}" --rm --network=none --hostname localhost --ipc=private --shm-size=8g \
  --gpus "\"device=$DEVICES\"" -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e MAX_JOBS=4 \
  -v "$MODEL:/weights:ro" -v "$RESULTS:/results" -e TORCH_EXTENSIONS_DIR=/results/extensions \
  --entrypoint timeout "$IMAGE" 900 "$server" run --model-dir /weights --world-size "$tp" \
  --python "$python" --worker-root "$worker" --num-kv-pages 1024 \
  --max-seqs 16 --max-step-tokens 1024 --max-decoder-rows 1024 --max-prefill-chunk 512 \
  --allreduce-blocks "$blocks" --allreduce-threads 256 --speculative-method none \
  --prompt-ids 9707,11,1879,525,498,30 --max-new-tokens 64 \
  --bench-tiers "c1:1:3:128:64;c8:8:16:128:64" --warmup-prompts 2 --repeats "${REPEATS:-3}" \
  --metrics-output "/results/$(basename "$out")/metrics.json" > "$out/run.log" 2>&1
grep '^GENERATED_IDS=' "$out/run.log" > "$out/greedy.txt"

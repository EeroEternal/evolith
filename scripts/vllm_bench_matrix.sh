#!/usr/bin/env bash
set -euo pipefail

# Lightweight vllm bench serve matrix sweep (Context Length x Concurrency).
# See docs/benchmarks/vllm-bench-matrix-standard.md for the evaluation standard.

BASE_URL="http://127.0.0.1:8000"
MODEL=""
BACKEND="openai-chat"
DATASET="random"
DATASET_PATH=""
OUTPUT_LEN=512
NUM_PROMPTS=200
MAX_MODEL_LEN=131072
OUTPUT_DIR="./results/vllm_bench_matrix_$(date +%Y%m%d_%H%M%S)"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/vllm_bench_matrix.sh --model <model_name> [options]

Options:
  --base-url <url>        OpenAI-compatible server base URL (default: http://127.0.0.1:8000)
  --model <name>          Served model name (required)
  --backend <name>        vllm bench serve backend (default: openai-chat)
  --dataset-name <name>   Dataset name: random | sharegpt (default: random)
  --dataset-path <path>   Dataset file path (required if --dataset-name sharegpt)
  --output-len <int>      Fixed random output length (default: 512)
  --num-prompts <int>     Prompts per cell (default: 200; auto-capped for >=64K if unchanged)
  --max-model-len <int>   Skip cells with input_len + output_len > max_model_len (default: 131072)
  --output-dir <dir>      Directory to store per-cell JSON & Markdown summary
  --dry-run               Print commands without executing
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --dataset-name) DATASET="$2"; shift 2 ;;
    --dataset-path) DATASET_PATH="$2"; shift 2 ;;
    --output-len) OUTPUT_LEN="$2"; shift 2 ;;
    --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Error: --model is required." >&2
  usage
  exit 2
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${OUTPUT_DIR}"
fi

# Standard matrix: "<input_len>:<space-separated concurrencies>"
MATRIX=(
  "1024:1 4 16 32 64 128"
  "4096:1 4 16 32 64 128"
  "8192:1 4 8 16 32 64"
  "16384:1 4 8 16 32 64"
  "32768:1 4 8 16 32"
  "65536:1 2 4 8 16"
  "131072:1 2 4 8 16"
)

for row in "${MATRIX[@]}"; do
  INPUT_LEN="${row%%:*}"
  CONCS="${row#*:}"

  if (( INPUT_LEN + OUTPUT_LEN > MAX_MODEL_LEN )); then
    echo "[skip] input_len=${INPUT_LEN} + output_len=${OUTPUT_LEN} > max_model_len=${MAX_MODEL_LEN}"
    continue
  fi

  for CONC in ${CONCS}; do
    RES_FILE="in${INPUT_LEN}_out${OUTPUT_LEN}_c${CONC}.json"
    CMD=(
      vllm bench serve
      --backend "${BACKEND}"
      --base-url "${BASE_URL}"
      --model "${MODEL}"
      --dataset-name "${DATASET}"
      --num-prompts "${NUM_PROMPTS}"
      --max-concurrency "${CONC}"
      --percentile-metrics ttft,tpot,itl,e2el
      --metric-percentiles 50,99
      --save-result
      --result-dir "${OUTPUT_DIR}"
      --result-filename "${RES_FILE}"
    )

    if [[ "${DATASET}" == "random" ]]; then
      CMD+=(--random-input-len "${INPUT_LEN}" --random-output-len "${OUTPUT_LEN}")
    elif [[ -n "${DATASET_PATH}" ]]; then
      CMD+=(--dataset-path "${DATASET_PATH}")
    fi

    echo "=== [in=${INPUT_LEN}, out=${OUTPUT_LEN}, c=${CONC}] ==="
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      printf '%q ' "${CMD[@]}"
      echo
    else
      "${CMD[@]}"
    fi
  done
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  SUMMARY_MD="${OUTPUT_DIR}/summary.md"
  python3 - "${OUTPUT_DIR}" "${SUMMARY_MD}" <<'PY'
import glob, json, os, re, sys

out_dir, md_path = sys.argv[1], sys.argv[2]
rows = []
for path in sorted(glob.glob(os.path.join(out_dir, "in*_out*_c*.json"))):
    m = re.search(r"in(\d+)_out(\d+)_c(\d+)\.json$", os.path.basename(path))
    if not m:
        continue
    in_len, out_len, conc = int(m.group(1)), int(m.group(2)), int(m.group(3))
    data = json.load(open(path, "r", encoding="utf-8"))
    rows.append((in_len, conc, data))

rows.sort(key=lambda r: (r[0], r[1]))
lines = [
    "# vLLM Bench Matrix Summary",
    "",
    "| Context | Concurrency | Output tok/s | TTFT P50 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | TPOT P99 (ms) |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for in_len, conc, d in rows:
    out_tps = d.get("output_throughput", 0.0)
    ttft_50 = d.get("median_ttft_ms", d.get("p50_ttft_ms", 0.0))
    ttft_99 = d.get("p99_ttft_ms", 0.0)
    tpot_50 = d.get("median_tpot_ms", d.get("p50_tpot_ms", 0.0))
    tpot_99 = d.get("p99_tpot_ms", 0.0)
    lines.append(
        f"| {in_len} | {conc} | {out_tps:.2f} | {ttft_50:.2f} | {ttft_99:.2f} | {tpot_50:.2f} | {tpot_99:.2f} |"
    )

text = "\n".join(lines) + "\n"
with open(md_path, "w", encoding="utf-8") as f:
    f.write(text)
print(text)
PY
  echo "Saved summary to ${SUMMARY_MD}"
fi

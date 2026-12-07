#!/usr/bin/env bash
set -euo pipefail

# Serving benchmark entrypoint:
# - Default mode: lightweight `vllm bench serve` Context Length x Concurrency matrix
#   (up to 256K-class context, P50/P90/P99 latency percentiles, optional P90 SLA check).
# - Suite mode (`--suite standard|quick|matrix` or `--suite-file <path>`): delegates to
#   `evolith serve-bench` for multi-turn agent trajectories, controlled prefix-cache
#   reuse / cross-step isolation / zero-hit nonce injection, long-output generation,
#   and weighted multi-scenario SLA reporting.
# See docs/benchmarks/vllm-bench-matrix-standard.md for the evaluation standard.

BASE_URL="http://127.0.0.1:8000"
MODEL=""
BACKEND="openai-chat"
DATASET="random"
DATASET_PATH=""
OUTPUT_LEN=512
NUM_PROMPTS=200
MAX_MODEL_LEN=262144
TTFT_P90_SLA_MS=""
TPOT_P90_SLA_MS=""
SUITE=""
SUITE_FILE=""
OUTPUT_DIR="./results/vllm_bench_matrix_$(date +%Y%m%d_%H%M%S)"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/vllm_bench_matrix.sh --model <model_name> [options]

Options:
  --base-url <url>          OpenAI-compatible server base URL (default: http://127.0.0.1:8000)
  --model <name>            Served model name (required)
  --suite <preset>          Delegate to `evolith serve-bench` preset: standard | quick | matrix
  --suite-file <path>       Delegate to `evolith serve-bench` with a custom suite JSON file
  --backend <name>          vllm bench serve backend (default: openai-chat)
  --dataset-name <name>     Dataset name for matrix mode: random | sharegpt (default: random)
  --dataset-path <path>     Optional dataset path (JSONL for suite mode; ShareGPT for matrix mode)
  --output-len <int>        Fixed random output length in matrix mode (default: 512)
  --num-prompts <int>       Prompts per cell in matrix mode (default: 200)
  --max-model-len <int>     Skip cells exceeding max_model_len (default: 262144)
  --ttft-p90-sla-ms <float> Optional TTFT P90 SLA threshold in ms for matrix summary
  --tpot-p90-sla-ms <float> Optional TPOT P90 SLA threshold in ms for matrix summary
  --output-dir <dir>        Directory to store per-cell JSON & Markdown summary
  --dry-run                 Print commands / execution plan without sending requests
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --suite-file) SUITE_FILE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --dataset-name) DATASET="$2"; shift 2 ;;
    --dataset-path) DATASET_PATH="$2"; shift 2 ;;
    --output-len) OUTPUT_LEN="$2"; shift 2 ;;
    --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --ttft-p90-sla-ms) TTFT_P90_SLA_MS="$2"; shift 2 ;;
    --tpot-p90-sla-ms) TPOT_P90_SLA_MS="$2"; shift 2 ;;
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

if [[ -n "${SUITE}" || -n "${SUITE_FILE}" ]]; then
  SUITE_CMD=(
    python3 -m evolith.cli serve-bench
    --model "${MODEL}"
    --base-url "${BASE_URL}"
    --max-model-len "${MAX_MODEL_LEN}"
  )
  if [[ -n "${SUITE_FILE}" ]]; then
    SUITE_CMD+=(--suite-file "${SUITE_FILE}")
  else
    SUITE_CMD+=(--suite "${SUITE}")
  fi
  if [[ -n "${DATASET_PATH}" ]]; then
    SUITE_CMD+=(--dataset-path "${DATASET_PATH}")
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    SUITE_CMD+=(--dry-run)
  else
    SUITE_CMD+=(--output-dir "${OUTPUT_DIR}")
  fi
  exec "${SUITE_CMD[@]}"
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
  "32768:1 4 8 16 32 64"
  "65536:1 2 4 8 16 32"
  "131072:1 2 4 8 16"
  "245760:1 2 4 8"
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
      --metric-percentiles 50,90,99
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
  python3 - "${OUTPUT_DIR}" "${SUMMARY_MD}" "${TTFT_P90_SLA_MS}" "${TPOT_P90_SLA_MS}" <<'PY'
import glob, json, os, re, sys

out_dir, md_path, ttft_sla_raw, tpot_sla_raw = sys.argv[1:5]
ttft_sla = float(ttft_sla_raw) if ttft_sla_raw else None
tpot_sla = float(tpot_sla_raw) if tpot_sla_raw else None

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
    "| Context | Concurrency | Output tok/s | TTFT P50/P90/P99 (ms) | TPOT P50/P90/P99 (ms) | SLA (P90) |",
    "|---:|---:|---:|---|---|---|",
]
for in_len, conc, d in rows:
    out_tps = d.get("output_throughput", 0.0)
    ttft_50 = d.get("median_ttft_ms", d.get("p50_ttft_ms", 0.0))
    ttft_90 = d.get("p90_ttft_ms", 0.0)
    ttft_99 = d.get("p99_ttft_ms", 0.0)
    tpot_50 = d.get("median_tpot_ms", d.get("p50_tpot_ms", 0.0))
    tpot_90 = d.get("p90_tpot_ms", 0.0)
    tpot_99 = d.get("p99_tpot_ms", 0.0)

    sla_notes = []
    if ttft_sla is not None and ttft_90 > ttft_sla:
        sla_notes.append(f"TTFT.P90>{ttft_sla:.0f}ms")
    if tpot_sla is not None and tpot_90 > tpot_sla:
        sla_notes.append(f"TPOT.P90>{tpot_sla:.0f}ms")
    if ttft_sla is None and tpot_sla is None:
        sla_str = "n/a"
    elif not sla_notes:
        sla_str = "PASS"
    else:
        sla_str = "FAIL (" + ", ".join(sla_notes) + ")"

    lines.append(
        f"| {in_len} | {conc} | {out_tps:.2f} "
        f"| {ttft_50:.1f} / {ttft_90:.1f} / {ttft_99:.1f} "
        f"| {tpot_50:.2f} / {tpot_90:.2f} / {tpot_99:.2f} | {sla_str} |"
    )

text = "\n".join(lines) + "\n"
with open(md_path, "w", encoding="utf-8") as f:
    f.write(text)
print(text)
PY
  echo "Saved summary to ${SUMMARY_MD}"
fi

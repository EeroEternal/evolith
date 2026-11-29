# Serving Evaluation Standard: `vllm bench serve` + Matrix Sweep

This document defines Evolith's lightweight, reproducible serving benchmark
standard based on **`vllm bench serve`** with a **Context Length × Concurrency**
matrix sweep.

## 1. Core Methodology

Use `vllm bench serve` with fixed input/output lengths and sweep two primary
dimensions:

- **Context length (`--random-input-len`)**: `1K / 4K / 8K / 16K / 32K / 64K / 128K`
- **Concurrency (`--max-concurrency`)**: `1 / 4 / 8 / 16 / 32 / 64 / 128`

For each `(context_length, concurrency)` cell, record **TTFT**, **TPOT**,
**Output tok/s**, and **P50 / P99** tail latencies.

### Reference Command

```bash
# Example: 32K context, concurrency 16
vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --model your-model \
  --dataset-name random \
  --random-input-len 32768 \
  --random-output-len 512 \
  --num-prompts 200 \
  --max-concurrency 16 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,99
```

A ready-to-run matrix runner is provided in
[`scripts/vllm_bench_matrix.sh`](../../scripts/vllm_bench_matrix.sh):

```bash
bash scripts/vllm_bench_matrix.sh \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash \
  --output-dir ./results/vllm_matrix
```

## 2. Standard Scan Matrix

| Context Length | Input Tokens | Recommended Concurrency (`--max-concurrency`) |
|---|---:|---|
| 1K–4K | `1024`, `4096` | `1, 4, 16, 32, 64, 128` |
| 8K–16K | `8192`, `16384` | `1, 4, 8, 16, 32, 64` |
| 32K | `32768` | `1, 4, 8, 16, 32` |
| 64K–128K | `65536`, `131072` | `1, 2, 4, 8, 16` |

Cells exceeding a server's configured `--max-model-len` are skipped automatically
by `scripts/vllm_bench_matrix.sh` (pass `--max-model-len` to cap the sweep).

## 3. Core Metrics

| Metric | Meaning | Typical Long-Context Behavior |
|---|---|---|
| **TTFT** | Time to First Token (prefill + queueing) | Scales rapidly with context length and concurrency |
| **TPOT** | Time Per Output Token (decode latency) | Driven by concurrency, memory bandwidth, and KV cache |
| **Output tok/s** | Aggregate output token throughput | Drops substantially at long context or KV pressure |
| **P99 TTFT / TPOT / ITL** | Tail latency | Reflects real user experience better than mean latency |

## 4. Capability Boundary: Random vs. Speculative Decoding

- **`--dataset-name random` (default matrix)**: Isolates prefill compute, KV
  cache capacity/bandwidth, scheduler batching, and decode graph scaling with
  zero external dataset dependencies.
- **Speculative decoding (`DSpark` / `DFly2` / MTP)**: Uniform random token IDs
  have near-maximal entropy, which collapses any drafter's mean acceptance
  length (`τ`) toward `~1.0` and does **not** measure real speculative speedup.
  When evaluating speculative decoding candidates against an incumbent, pair the
  `random` capacity matrix with a real-text dataset (`--dataset-name sharegpt`
  or real code/chat prompts) under the same concurrency levels and report server-side
  `τ` alongside `TTFT`, `TPOT`, `P99`, and `Output tok/s`.

## 5. Companion Lightweight Tools

- **GuideLLM**: Automated concurrency sweep for SLO boundary discovery.
- **Matrix bench scripts** (e.g., `scripts/vllm_bench_matrix.sh` or community
  matrix runners): Emit a `Context × Concurrency` Markdown table directly from
  per-cell `vllm bench serve --save-result` JSON outputs.

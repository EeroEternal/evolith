# Serving Evaluation Standard v2: Multi-Workload Suite + Matrix Sweep

This document defines Evolith's vendor- and dataset-agnostic serving benchmark
standard. It supersedes the earlier single-turn `random`-only matrix by adding
orthogonal workload primitives for **multi-turn agents**, **ultra-long context
prefix reuse (up to 256K)**, **decode-heavy long generation**, **cold prefill
stability**, and **P50/P90/P99 SLA-gated scoring**.

## 1. Two Complementary Modes

1. **Four-Quadrant Serving Suite (`evolith serve-bench`, recommended)**:
   Implemented in [`src/evolith/core/serving_bench.py`](../../src/evolith/core/serving_bench.py)
   and [`src/evolith/lab/serving_bench_runner.py`](../../src/evolith/lab/serving_bench_runner.py).
   Evaluates realistic production operating regimes against any OpenAI-compatible
   `/v1/chat/completions` endpoint with explicit prefix-cache control, stateful
   multi-turn replay, reference-concurrency scaling ($C_{\text{ref}}$), and
   weighted SLA reporting.
2. **Lightweight `vllm bench serve` Matrix Sweep (`scripts/vllm_bench_matrix.sh`)**:
   Single-turn `Context Length × Concurrency` sweep up to `245,760` input tokens
   (256K class, default `--max-model-len 262144`) with `50,90,99` latency
   percentiles and optional P90 SLA checks. Also forwards `--suite` / `--suite-file`
   directly to `evolith serve-bench`.

### Quick Start

```bash
# Dry-run the 4-quadrant standard suite (prints all scenarios, steps, cache modes, and SLAs)
evolith serve-bench --model your-model --suite standard --dry-run

# Run the standard 4-quadrant suite and archive report.json + summary.md
evolith serve-bench \
  --base-url http://127.0.0.1:8000 \
  --model your-model \
  --suite standard \
  --output-dir ./results/serving_standard

# Plug in any external JSONL dataset (single-turn or multi-turn) without code changes
evolith serve-bench \
  --base-url http://127.0.0.1:8000 \
  --model your-model \
  --suite standard \
  --dataset-path /path/to/workload.jsonl \
  --output-dir ./results/serving_custom_ds

# Or invoke via the unified script wrapper
bash scripts/vllm_bench_matrix.sh \
  --base-url http://127.0.0.1:8000 \
  --model your-model \
  --suite standard \
  --output-dir ./results/serving_standard
```

## 2. Standard Four-Quadrant Workload Suite (`--suite standard`)

Rather than overfitting to a single customer dataset or fixed short shape,
`standard` evaluates four orthogonal serving quadrants across concurrency
ladders up to `C=120` with a fixed reference tier (`C_ref = 20`):

| Scenario ID | Mode | Length Envelope (ISL → OSL) | Prefix Cache Control | Concurrency Ladder | Default SLA Gate (P90) | Weight |
|---|---|---|---|---|---|---:|
| `agent_multiturn` | `multi_turn` (4–8 turns) | Mean `62.5K` → `1K` (Max `245K`) | `shared_prefix` (`70%`), `step_isolated`, `warmup=4` | `20, 40, 60, 80, 120` | `TTFT.P90 <= 15000 ms`, `TPOT.P90 <= 75 ms` | 30% |
| `long_context_prefix_reuse` | `single_turn` | Mean `124.4K` → `2K` (Max `245K`) | `shared_prefix` (`90%`), `step_isolated`, `warmup=4` | `20, 40, 60, 80, 120` | `TTFT.P90 <= 15000 ms`, `TPOT.P90 <= 75 ms` | 30% |
| `long_generation_zero_hit` | `single_turn` | Mean `1K` → `8K` | `zero_hit` (unique first-block nonce), `step_isolated`, `warmup=2` | `20, 40, 60, 80, 120` | `TTFT.P90 <= 10000 ms`, `TPOT.P90 <= 75 ms` | 25% |
| `high_pressure_cold_prefill` | `single_turn` | Mean `38K` → `1K` | `zero_hit` (unique first-block nonce), `step_isolated`, `warmup=2` | `20, 40, 80, 120` | `TTFT.P90 <= 20000 ms`, `TPOT.P90 <= 75 ms` | 15% |

Custom suites can be loaded from any JSON file matching `ServingBenchSuite` via
`--suite-file`. A scaled-down smoke preset (`--suite quick`) is also provided
for rapid functional verification.

## 3. Prefix Cache Modeling & Isolation Rules

- **Keep server-side Automatic Prefix Caching (APC) enabled** throughout all
  four scenarios so measurements reflect the real production code path.
- **`step_isolated` cross-tier isolation**: Each concurrency step injects a
  deterministic step-unique salt (`[EVOLITH_STEP_SALT:<hash>]`) into the first
  prompt block so KV blocks warmed during `C=20` never leak into `C=40..120`.
- **Per-step warmup (`warmup_requests`)**: Warmup requests execute inside the
  same step prefix namespace before timing begins and are excluded from metrics.
- **`zero_hit` nonce injection**: For cold-prefill and decode-heavy zero-cache
  scenarios, every request receives a unique first-block nonce
  (`[EVOLITH_ZERO_HIT_NONCE:<hash>]`) instead of disabling APC on the server.
  This guarantees 0% cache hits while still exercising real APC hashing, lookup,
  and eviction overhead.

## 4. Generic External Dataset Contract (`--dataset-path`)

Any UTF-8 JSONL file is accepted with zero customer-specific adapters. Each line
may use one of three standard shapes:

- `{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, ...]}`
- `{"turns": ["turn 1 prompt", "turn 2 prompt", ...]}`
- `{"prompt": "single-turn prompt"}`

Optional `id` and `max_tokens` fields are honored when present. Configured
`step_isolated` salts and `zero_hit` nonces are applied automatically at the
prompt boundary.

## 5. Core Metrics & SLA Admission

For every concurrency tier, the runner records:

- **Latency percentiles**: `P50 / P90 / P99` for `TTFT`, `TPOT`, `ITL`, and `E2EL`.
- **Throughput & reliability**: `Output tok/s`, `Total tok/s`, `Req/s`, and
  `completion_rate` (default gate `>= 0.99`).
- **Observed cache efficiency**: `prefix_cache_hit_rate` computed directly from
  server-reported `usage.prompt_tokens_details.cached_tokens`.
- **Reference scaling (`C_ref`)**: Per-tier `Output tok/s`, `TTFT.P90`, and
  `TPOT.P90` ratios relative to the scenario's fixed reference tier.
- **Weighted suite aggregation**: Per-scenario `max_sla_concurrency`,
  `max_sla_output_tok_s`, `sla_pass_rate`, and normalized-weight suite totals.

## 6. Capability Boundary: Synthetic Structured Text vs. Speculative Decoding

- Built-in synthetic workloads use structured natural/code prose segments rather
  than uniform random token IDs, preventing artificial collapse of speculative
  drafter acceptance (`τ`).
- Nevertheless, final deployment approval for speculative decoding (`DSpark` /
  `DFly2` / MTP) should always pair synthetic capacity sweeps with real-domain
  JSONL corpora via `--dataset-path` and report server-side `τ` alongside `P90`
  SLA compliance.

## 7. Matrix Mode (`scripts/vllm_bench_matrix.sh`)

When invoked without `--suite` / `--suite-file`, `scripts/vllm_bench_matrix.sh`
runs `vllm bench serve` across `1K` to `245K` context lengths (`--max-model-len`
defaults to `262144` so `128K` and `245K` cells are not silently skipped) and
records `P50 / P90 / P99` latencies:

| Context Length | Input Tokens | Recommended Concurrency (`--max-concurrency`) |
|---|---:|---|
| 1K–4K | `1024`, `4096` | `1, 4, 16, 32, 64, 128` |
| 8K–16K | `8192`, `16384` | `1, 4, 8, 16, 32, 64` |
| 32K | `32768` | `1, 4, 8, 16, 32, 64` |
| 64K | `65536` | `1, 2, 4, 8, 16, 32` |
| 128K | `131072` | `1, 2, 4, 8, 16` |
| 256K-class | `245760` | `1, 2, 4, 8` |

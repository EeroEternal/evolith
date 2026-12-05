# Issue #51 — Week 2: 100K greedy parity diagnosis, DSpark verify graph fix, SWA identity & TBO dual-memory cost

Tracking issue: [EeroEternal/evolith#51](https://github.com/EeroEternal/evolith/issues/51).
All GPU measurements below ran serially on the same `8 × NVIDIA RTX 6000D`
(`SM120`, `TP=8`, `DeepSeek-V4.1-Flash`) host with `0` failed requests, `0`
preemptions, and `0 MiB` idle VRAM between arms.

## 1. `sm120_candidate_mqa` 100K greedy parity diagnosis

Using [`check_candidate_mqa_parity.py`](../tools/issue51/check_candidate_mqa_parity.py)
with `temperature=0`, `logprobs=True, top_logprobs=5` comparing policy-ON
(`evo51-sm120-candidate-mqa-v1`, Regime A `dense_mqa` + Regime B
`candidate_mqa_v2`) against baseline (`candidate_mqa_v2` only):

| Prompt | Prompt tokens | Baseline output (Top-1 / Top-2 / margin) | Policy-ON output (Top-1 / Top-2 / margin) | Verdict |
|---|---:|---|---|---|
| Structured deterministic long prompt | `53,431` | `'42'` (`'42'` / `'I'` / `11.125`) | `'42'` (`'42'` / `'I'` / `11.25`) | **Byte-for-byte identical** |
| Random-token `hist_100k_p10[0]` | `100,004` | `'I can see...'` (`'I'` / `'抱歉'` / **`0.125`**) | `'抱歉，我无法处理...'` (`'抱歉'` / `'对不起'` / `1.125`) | Near-tie (`0.125` margin) refusal flip |

Conclusion: both exact backends agree byte-for-byte on deterministic long
context; the week-1 mismatch on random gibberish was a `0.125` Top-1/Top-2
margin flip between English and Chinese refusal tokens rather than a kernel bug.

## 2. Mixed-workload DSpark verify Eager fallback fix (`vg64`)

Root cause: `deepseek_v41.py` (`max_verify_rows`) and `deepseek_v41_dspark.py`
(`max_draft_rows`) hardcoded a `256`-row cap, excluding `bucket=48` (`288` rows)
and `bucket=64` (`384` rows) at `K=5`. Raising both caps to
`min(max(256, min(max_graph_bucket, 64) * width), max_step_tokens)` captures
short and long verify/draft graphs up to `64` sequences:

| Mixed trace (`mix_100k_p10_s120`: 10×100K + 120×1K) | Before (`DSpark K=5, 8K`) | **After (`vg64`)** | Delta |
|---|---:|---:|---:|
| `spec_verify_eager_seqs_{34..64}` fallbacks | `120+` | **`0`** | **-100%** |
| Decode/verify GPU step `max / P99` | `1133.3 / 92.4 ms` | **`90.2 / 52.0 ms`** | **-92.0% / -43.7%** |
| Short requests stalled (`>= 1000 ms`) | `94/120` (`78.3%`) | **`20/120` (`16.7%`)** | **-61.6 pp** |
| Short P99 client gap | `1189.4 ms` | **`587.2 ms`** | **-50.6%** |
| Long P50 / P95 TTFT | `50.08 / 80.54 s` | **`42.46 / 71.75 s`** | **-15.2% / -10.9%** |
| Total output throughput | `276.2 tok/s` | **`317.1 tok/s`** | **+14.8%** |

On `hist_100k_p10`, throughput also rose (`145.2 -> 146.6 tok/s`) and max gap
dropped (`3121.8 -> 1548.4 ms`).

## 3. TBO dual-memory cost & current-baseline 100K Prefill latency

Controlled `ZSTEP_PREFILL_TBO_MIN_TOKENS=6144` (ON) vs `999999` (OFF) on
`hist_100k_p10` (`Non-Spec, CHUNK=8192`):

| Metric | **TBO=ON (`6144`)** | `TBO=OFF (999999)` | Delta |
|---|---:|---:|---:|
| TBO hits (`exec_audit`, rank 0) | **`121 / 121`** (`100%`) | `0 / 121` (`0%`) | — |
| 8K Prefill GPU step (`P50 / P95 / max`) | **`501.1 / 530.9 / 547.9 ms`** | `858.5 / 890.6 / 895.2 ms` | **-41.6% / -40.4% / -38.8%** |
| End-to-end `P50 / P95 TTFT` | **`34.32 / 59.02 s`** | `58.62 / 100.37 s` | **-41.5% / -41.2%** |
| `Mean TPOT / P99 client gap` | **`37.29 / 526.9 ms`** | `56.33 / 882.4 ms` | **-33.8% / -40.3%** |
| Output throughput | **`139.2 tok/s`** | `87.0 tok/s` | **+60.0%** |
| Active VRAM `max_used / min_free` | **`68,449 / 16,594 MiB`** | `68,939 / 16,104 MiB` | **`-490 MiB` VRAM** |
| Host `VmRSS` (sum across 8 workers + master) | `227.18 GiB` | `207.12 GiB` | `+20.06 GiB` RSS |

Notes:
- Current `main` 100K 8K-chunk prefill step (`P95=530.9 ms, max=547.9 ms`) aligns
  with the `docs/18` §4 post-P2 reference (`542.0 ms`, zero regression).
- CUDA `cudaHostAlloc` pinned host memory (including the `8 × 11.80 GiB = 94.4 GiB`
  Engram table) is not accounted in Linux `/proc/<pid>/status` `VmLck` (`0.0 GiB`).

## 4. SWA page identity safety (P1)

Added reverse mapping `_swa_to_mla`, `observed_max_pinned_per_seq`, and
`assert_identity_invariants()` to `_SwaPagePool` in `deepseek_v41.py`, plus CPU
regression suite `worker/tests/test_swa_page_identity.py` covering speculative
cross-page straddling (confirming worst-case 3 pinned pages/seq matching
`serve.rs:2171`'s `3 * max_seqs` bound), partial acceptance, cancellation,
slot/page reuse, and fail-closed read-only prefix miss.

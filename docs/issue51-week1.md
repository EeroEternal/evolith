# Issue #51 — Week 1: frozen gates, execution evidence and stall baseline

Tracking issue: [EeroEternal/evolith#51](https://github.com/EeroEternal/evolith/issues/51).
This page records what was frozen **before** any incumbent-vs-candidate measurement,
the trusted evidence rules, and the week-1 baseline observations. It does not
approve any candidate.

## 1. Pre-registered gates (frozen)

Committed contract: [`issue51_preregistered_gates.json`](../src/evolith/zstep/contracts/issue51_preregistered_gates.json)
(canonical SHA-256 stored in the file and re-verified by
`evolith.zstep.stall_gate.load_preregistered_contract`; any post-hoc edit raises).

| Gate | Value | Kind |
|---|---|---|
| Visible stall | client gap between consecutive streamed chunks (after first token) `>= 1000 ms` | definition |
| Short interactive request | `input_tokens <= 4096` | definition |
| Stalled short-request ratio | candidate may exceed incumbent by at most `+1.0 pp` (pooled over rounds) | **promotion gate** |
| P99 client output gap | candidate `<= incumbent × 1.05`, short-only **and** all requests | **promotion gate** |
| Failed requests | `0` | promotion gate |
| Sample floor | `>= 3` alternating rounds per arm; per round `>= 100` short, `>= 10` long requests, `>= 5000` short-request gaps | below floor ⇒ `insufficient_evidence`, not promotable |
| Hot-screen tier kept only if | `>= 10` paired candidates, hot-screen winners confirmed by cold verification `>= 80%`, `0` correctness disagreements | P1 keep/drop rule |

The historical goodput (`ttft:2000 tpot:50`), the 39-cell matrix and the existing
`max_{ttft,tpot,p99_itl}_regression = 0.05` remain in force. The new rows are
additional gates, not replacements: a candidate that passes goodput but regresses
tail stalls is rejected (the `g0007` pattern, `p99_itl +6.97%`).

Client gaps are not device per-token times. With speculative decoding one SSE
chunk can carry several accepted tokens; the gate speaks only about what a user
sees.

## 2. Policy execution evidence (trusted, fail-closed)

`evolith.zstep.execution_evidence.evaluate_policy_execution_evidence` consumes a
cross-rank merged `zstep.exec_audit.merged.v2` report and returns
`verified/promotable` only if **all** hold:

* merge covers ranks `0..world_size-1` exactly (zstep now raises
  `RankCoverageError` otherwise; legacy rank-0-only merges are rejected);
* every rank reports the same applied policy (`policy_audit_by_rank`);
* serving-stage policy resolutions exist for the target op on every rank;
* at least one serving resolution is policy-specific (`rule_matched`,
  `resolved != default`, `executed == resolved`);
* no resolved-but-not-executed record, no serving-stage cross-rank divergence on
  a target op, and every pre-declared regime executed its expected backend.

Negative controls (each yields `unverified`, not promotable, and never touches
the serving instance): `zero_target_requests`, `missing_participating_rank`,
`baseline_audit_only`.

Lifecycle stages are recorded separately in zstep (`init_registration`,
`warmup`, `graph_capture`, `serving`, `unspecified`); only `serving` counts.

### Selected real operator

`sm120_candidate_mqa` (DeepSeek-V4.1 FP8 candidate-masked indexer prefill):
`candidate_mqa_v2` (incumbent) vs stock `dense_mqa`. Both are exact — PR
zstep#97 verified 100% Top-K parity — so per-regime selection cannot change
outputs, and greedy byte-identity is a valid alignment check. The dispatch point
is the patched `sparse_attn_indexer` plus the `b12x_dsv41` mixed-prefill loop;
both consult `resolve_piecewise_backend` through a CPU-only hook and record
every decision with the executing rank and stage.

## 3. Replayable workload and measurement harness

* `tools/issue51/make_mixed_trace.py` freezes prompt text, token length, output
  budget and arrival offset into JSONL (sha256 recorded per run). Long prompts are
  identical across the historical and mixed traces.
* `tools/issue51/stream_replay.py` replays a trace and records per-chunk arrival
  times (`--save-detailed`-compatible `input_lens/itls/ttfts/errors`).
* `tools/issue51/run_arm.sh` runs one serving arm (docker image, spec on/off,
  prefill chunk) end to end; host paths come from env vars only.

Traces used in week 1:

| Trace | Requests | Shape |
|---|---|---|
| `hist_100k_p10` | 10 long | 100,000 in / 1,000 out, burst at t=0 (docs/18 P10 row) |
| `mix_100k_p10_s120` | 10 long + 120 short | same longs + 1,024 in / 128 out Poisson 2/s from t=0 |

## 4. Experiment stage costs (P1)

`evolith.zstep.stage_costs.StageCostLedger` writes `stage-costs.json` per
candidate (propose, build/local gates, preflight, GPU smoke, hot prescreen,
baseline screen, screen, cold verify) and `summarize_stage_costs` reports
*valid verifications per GPU hour*. Load / graph capture / replay are inside the
remote runs and are reported only from `remote-stage-timings*.json`; otherwise
they are listed under `unmeasured_substages` as an explicit capability gap.

## 5. Week-1 measured results (`8 × NVIDIA RTX 6000D`, TP=8, `DeepSeek-V4.1-Flash`)

All runs below executed serially on the same 8-GPU SM120 host with identical
frozen JSONL traces (`hist_100k_p10` sha256 `7a9978bb0492e2b8...`,
`mix_100k_p10_s120` sha256 `7682dec22b5f5d01...`), `0` preemptions, and idle
VRAM returned to `0 MiB` between arms.

### 5.1 Incumbent baseline failure & root cause

On `zstep v1.3.0` (`bbd8acc`):

* `hist_100k_p10` (`DSpark K=5, CHUNK=8192`): 10/10 completed, `133.7 tok/s`,
  Mean TPOT `33.97 ms`, P95 TTFT `62.47 s`, 4/10 requests with client gap
  `>= 1000 ms` (max `1640.7 ms`).
* `mix_100k_p10_s120` (`DSpark K=5, CHUNK=8192`): **engine faulted** (`77/130`
  requests failed) with `deepseek_v41_dspark.py:809`:
  `ValueError: could not broadcast input array from shape (53,) into shape (48,)`.
  The pinned/device draft buffers were sized for `max_draft_batch = 48`
  (`256 // 5` bucket) while mixed traffic admitted `> 48` eligible sequences.
  Fixed via `_draft_batch_capped` slicing in `deepseek_v41_dspark.py`.

### 5.2 Controlled-variable streaming stall comparison (candidate worker, 0 failed)

| Mixed trace (`mix_100k_p10_s120`: 10×100K + 120×1K) | `DSpark K=5, 8K` | `Non-Spec, 8K` | `DSpark K=5, 2K` |
|---|---:|---:|---:|
| Short requests stalled (`>= 1000 ms`) | `94/120` (`78.3%`) | `11/120` (`9.2%`) | **`6/120` (`5.0%`)** |
| Short P99 client gap | `1189.4 ms` | **`542.7 ms`** | `571.4 ms` |
| Short max client gap | `4051.0 ms` | `1556.2 ms` | `1624.8 ms` |
| Short Mean TPOT | `193.9 ms` | `192.7 ms` | **`117.6 ms`** |
| Short P50 / P95 TTFT | **`3.98 s / 8.34 s`** | `4.27 s / 6.72 s` | `14.79 s / 23.95 s` |
| Long P50 / P95 TTFT | `50.08 s / 80.54 s` | **`40.73 s / 69.43 s`** | `61.46 s / 80.71 s` |
| Total output throughput | `276.2 tok/s` | **`309.8 tok/s`** | `291.8 tok/s` |

`ZSTEP_STEP_TRACE_PATH` + `exec_audit` on `DSpark K=5, 8K` isolated two
distinct stall mechanisms:

1. **8K prefill blocking**: `prefill` steps took `p50=492.0 ms / max=549.7 ms`
   (`~620 ms` wall gap between decode steps). Shrinking chunk to `2K` cut short
   stalled ratio to `5.0%` and short TPOT to `117.6 ms`, at the cost of higher
   short TTFT (`14.79 s`).
2. **Mixed-traffic DSpark verify Eager fallback**: when `seqs=34..64` included
   `100K` contexts, verify exceeded `long_verify_graphs` buckets and fell back
   to Eager Python (`spec_verify_eager_seqs_{34..64}_max_seq_100xxx`), with 3
   steps taking `1024–1133 ms` each. Disabling DSpark (`Non-Spec, 8K`) cut
   short stalls by `-69.1 pp`, cut short P99 gap by `-54.4%`, and raised total
   throughput by `+12.2%`.

Warm startup (`launch -> /ready`) on 8×6000D was `225.7 s` (vs `428.4 s` with
cold JIT cache), recorded in `remote-stage-timings-startup.json`.

### 5.3 P0 joint piecewise policy execution proof (`sm120_candidate_mqa`, 8 ranks)

Fingerprinted `zstep.policy.v1` artifact (`evo51-sm120-candidate-mqa-v1`) with
two rules (`seq_len=32768, tok[2049,8192] -> dense_mqa`;
`seq_len=98304, tok[2049,8192] -> candidate_mqa_v2`) and unmatched remainder
fallback (`tok <= 2048 -> candidate_mqa_v2`):

* **Positive proof (`100K` request, all 8 ranks)**: `verdict="verified"`,
  `promotable=true`; `672` serving calls (`84` per rank across ranks `0..7`,
  `0` divergence); Regime A hit `dense_mqa`, Regime B hit `candidate_mqa_v2`,
  unmatched tail chunk (`norule:seq<=131072`) fell back to `candidate_mqa_v2`.
* **Negative control 1 (`zero_target_requests`)**: same policy loaded, 4 short
  (`1024`-tok) requests → `verdict="unverified"`, `promotable=false`,
  `negative_controls_triggered=["zero_target_requests"]`.
* **Negative control 2 (`missing_participating_rank`)**: dropping rank 7 raised
  `RankCoverageError` in strict merge and returned `verdict="unverified"`,
  `promotable=false`, `negative_controls_triggered=["missing_participating_rank"]`
  in partial mode.
* **Negative control 3 (`baseline_audit_only`)**: no-policy `100K` run (`672`
  serving calls) → `verdict="unverified"`, `promotable=false`,
  `negative_controls_triggered=["baseline_audit_only"]`.
* **Open alignment finding (`greedy_output_aligned=false`)**: on the `100K`
  random-token prompt (`temperature=0`), policy-ON and baseline both produced
  refusal text, but diverged at token 1 (Chinese vs English refusal). This
  remains an open verification item (needs Top-1/Top-2 margin & deterministic
  non-random `100K` prompt check before any promotion).

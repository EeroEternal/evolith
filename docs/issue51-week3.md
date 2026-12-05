# Issue #51 — Week 3: 3-round alternating ABABAB held-out cold validation, stage cost & capability boundaries

Tracking issue: [EeroEternal/evolith#51](https://github.com/EeroEternal/evolith/issues/51).
Evaluated against the frozen pre-registered contract
[`issue51_preregistered_gates.json`](../src/evolith/zstep/contracts/issue51_preregistered_gates.json)
(SHA-256 verified by [`eval_week3_cold_validation.py`](../tools/issue51/eval_week3_cold_validation.py))
on `8 × NVIDIA RTX 6000D` (`SM120`, `TP=8`, `DeepSeek-V4.1-Flash`).

## 1. Held-out 3-round alternating `ABABAB` cold validation

* **Held-out trace** (never used during tuning): `holdout_mix_100k_p10_s120.jsonl`
  (`seed=20261205`, sha256 `55480f4f95c7d3d49f03d698598565accf2aa335e0032a48bac2f44106d19c5c`,
  10×100K→1K burst + 120×1K→128 Poisson 2 req/s, last arrival `62.87 s`).
* **Arms**: `A` = incumbent (`zstep dd80fcc`, PR #151, `max_verify_rows=256`),
  `B` = candidate (`zstep 991f96a`, PR #154, `vg64` verify/draft graphs up to 64 seqs),
  both `DSpark K=5, CHUNK=8192`, cold container restart per round, `0` failed requests.

| Metric (3 rounds pooled, `360` short / `30` long per arm) | Incumbent (`A1..A3`) | Candidate (`B1..B3`, `vg64`) | Delta |
|---|---:|---:|---:|
| Output throughput (`mean` / per round) | `293.7` (`287.0 / 297.4 / 296.6`) tok/s | **`311.0`** (`314.4 / 302.8 / 315.7`) tok/s | **`+5.9%`** |
| Short P99 client gap (pooled) | `625.1 ms` (`625.9 / 626.4 / 624.6`) | **`587.5 ms`** (`590.2 / 588.4 / 586.6`) | **`-6.0%`** |
| All-request P99 client gap (pooled) | `624.4 ms` | **`585.9 ms`** | **`-6.2%`** |
| Long P50 / P95 TTFT (`mean`) | `41.72 / 75.49 s` | **`40.08 / 71.32 s`** | **`-3.9% / -5.5%`** |
| Short P50 TTFT (`mean`) | `4.78 s` | **`4.26 s`** | **`-10.9%`** |
| Short requests stalled (`>= 1000 ms`, pooled) | **`68/360` (`18.89%`)** (`23 / 20 / 25`) | `76/360` (`21.11%`) (`22 / 21 / 33`) | **`+2.22 pp`** |

### Official pre-registered `stall_gate` verdict

* **`verdict = "fail"`, `promotable = false`**
* **Reason**: `stalled short-request ratio 0.2111 vs incumbent 0.1889 (+2.22 pp > 1.00 pp)`
* Per `AGENTS.md`, the negative gate outcome is archived verbatim and no threshold is relaxed.

### Root cause of residual `>= 1000 ms` client gaps

Inspecting `step_trace.jsonl` on `w3_B1` / `w3_B3` shows `dec_max_gpu_ms = 53.8–54.6 ms`
and **`0` global decode-step wall gaps `>= 1000 ms`** (vs `101.9 ms` max decode on `A3`).
The residual `~20%` short-request `>= 1000 ms` client gaps therefore occur when a
single request's SSE chunk emission spans **two `~530 ms` 8K prefill steps** (e.g.,
multi-byte UTF-8 token buffering across two decode steps). Reducing `stalled_short_ratio`
below `5%` requires pairing `vg64` with a smaller prefill chunk (`A+B` ablation in Week 4).

## 2. Experiment stage cost & GPU-hour efficiency (P1 Evolith)

Across the 6 cold validation runs (`8 × RTX 6000D`, `world_size = 8`):

| Stage | Wall time (6 runs) | Share |
|---|---:|---:|
| `load_and_capture_s` (`launch -> /ready`, warm JIT cache) | `1,345.2 s` (`~224.2 s`/run) | **`72.75%`** |
| `replay_s` (`holdout_mix_100k_p10_s120`) | `503.9 s` (`~84.0 s`/run) | `27.25%` |
| **Total** | **`1,849.1 s`** (`4.1091` GPU-hours) | `100%` |

* **Effective validation efficiency**: **`0.2434` valid verifications / GPU-hour**.
* Because `load_and_capture` accounts for **`72.75%`** of total GPU time, the P1
  precondition for evaluating an isolated-replica hot-screen tier is empirically met
  (subject to the pre-registered `>= 80%` winner agreement and `0` correctness
  disagreements gate before retention).

## 3. P2 hardware validation status (explicit capability gaps)

* **`PPU-ZW810E`**: **Capability gap (hardware unavailable)** — no 810E host is
  attached to this testbed; 6000D results are not substituted.
* **`Ascend 910C`**: **Capability gap (hardware unavailable)** — 16-die topology /
  real-weight alignment / online load evidence cannot be collected without 910C
  hardware.

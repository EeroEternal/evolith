# Issue #51 — Week 4 & Four-Week Closeout Report

Tracking issue: [EeroEternal/evolith#51](https://github.com/EeroEternal/evolith/issues/51).
This report archives the Week-4 `A+B` (`vg64 + CHUNK=4096`) 3-round alternating
cold validation verdict and summarizes the full 4-week outcomes across approved,
rejected, and capability-gap items.

## 1. Week-4 `A+B` (`vg64 + CHUNK=4096`) 3-round alternating cold validation (`BABABA`)

* **Host / Model**: `8 × NVIDIA RTX 6000D` (`SM120`, `TP=8`, `DeepSeek-V4.1-Flash`),
  cold container restart per round, `0` failed requests, `0` preemptions.
* **Held-out trace**: `holdout_mix_100k_p10_s120.jsonl` (`seed=20261205`,
  sha256 `55480f4f95c7d3d49f03d698598565accf2aa335e0032a48bac2f44106d19c5c`).
* **Pre-registered contract**: `src/evolith/zstep/contracts/issue51_preregistered_gates.json`
  (contract SHA-256 `399ee66ebab77e2bd156fe0355dc3ec94cdab9284ae72a6d04e2e7135aff6b7d`).

| Metric (3 rounds pooled, `360` short / `30` long per arm) | Incumbent (`A1..A3`, `dd80fcc + 8K`) | **`A+B` (`B1..B3`, `vg64 + 4K`)** | Delta | Gate |
|---|---:|---:|---:|:---:|
| **Short requests stalled (`>= 1000 ms`)** | `81/360` (`22.50%`, `26/26/29`) | **`60/360` (`16.67%`, `17/22/21`)** | **`-5.83 pp`** | **PASS** (`<= +1.0 pp`) |
| **Short P99 client gap (pooled)** | `625.4 ms` (`626.0/625.3/625.4`) | **`586.7 ms`** (`587.4/588.9/585.3`) | **`-6.2%`** | **PASS** (`<= +5.0%`) |
| **All-request P99 client gap (pooled)** | `623.9 ms` | **`579.1 ms`** | **`-7.2%`** | **PASS** (`<= +5.0%`) |
| **Output throughput (`mean` / per round)** | `290.3` (`296.9/281.7/292.3`) tok/s | **`305.7`** (`308.3/310.1/298.9`) tok/s | **`+5.3%`** | **PASS** |
| **Long P95 TTFT (`mean`)** | `75.53 s` | **`72.13 s`** | **`-4.5%`** | **PASS** |
| **Failed requests** | `0` | **`0`** | — | **PASS** (`= 0`) |
| *Trade-off recorded: Short P50 TTFT* | `4.75 s` | `6.74 s` | `+1.99 s` | — |

* **Official verdict**: **`verdict = "pass"`, `promotable = true`, `reasons = []`**.
* **Stage cost (6 cold runs)**: `load_and_capture_s = 1,351.7 s` (**`72.56%`**) vs
  `replay_s = 511.1 s` (`27.44%`), total `4.1396` GPU-hours → **`0.2416` valid
  verifications / GPU-hour**.

## 2. Four-week archive of decisions (approved / rejected / capability gap)

| Workstream | Item | Status / Verdict | Evidence |
|---|---|---|---|
| **P0 · ZStep** | DSpark `_draft_batch_capped` mixed-workload crash fix (`zstep#151`) | **Approved & merged** | Fixed `77/130` failure (`53 > 48` broadcast crash) on `mix_100k_p10_s120` → `0` failed |
| **P0 · ZStep** | `vg64` alone (`CHUNK=8192`, `zstep#154`) on held-out `ABABAB` | **Rejected by stall gate (`fail`)** | Throughput `+5.9%`, P99 `-6.0%`, `0` Eager verify fallbacks, but `stalled_short_ratio` `+2.22 pp > +1.00 pp` (archived in `docs/issue51-week3.md`) |
| **P0 · ZStep** | **`A+B` (`vg64 + CHUNK=4096`)** on held-out `BABABA` | **Approved (`pass`, `promotable=true`)** | Stalled ratio **`-5.83 pp`**, short P99 **`-6.2%`**, throughput **`+5.3%`**, long P95 TTFT **`-4.5%`**, `0` failed |
| **P0 · Joint** | Cross-rank `exec_audit.merged.v2` + 4-stage counts + `sm120_candidate_mqa` piecewise dispatch + 3 negative controls (`zstep#151`, `evolith#55`) | **Verified (`promotable=true`)** | Full 8-rank coverage (`84` serving calls/rank, `0` divergence); all 3 negative controls fail closed; deterministic `53.4K` prompt byte-identical (`docs/issue51-week2.md`) |
| **P1 · ZStep** | Current-baseline 100K Prefill & TBO dual-memory A/B (`docs/issue51-week2.md`) | **Measured (no regression)** | `TBO=ON` `501.1/530.9/547.9 ms` (`100%` hit, `+60.0%` tok/s, `-490 MiB` VRAM, `+20.1 GiB` host RSS vs `TBO=OFF`); aligned with `docs/18` §4 `542.0 ms` |
| **P1 · ZStep** | SWA page identity safety (`zstep#154`) | **Verified** | `_swa_to_mla` reverse map + `assert_identity_invariants()` + `test_swa_page_identity.py` (worst-case 3 pinned pages/seq matches `serve.rs:2171`) |
| **P1 · Evolith** | Stage cost ledger + GPU-hour efficiency (`evolith#55`, `docs/issue51-week3.md`) | **Measured** | `load_and_capture` = **`72.6%–72.8%`** of cold validation GPU time (`0.242–0.243` valid verifications/GPU-h); isolated-replica hot-screen agreement gate pre-registered (`>= 80%`, `0` correctness disagreements) |
| **P2 · Joint** | `PPU-ZW810E` policy replay & `Ascend 910C` 16-die / real-weight / online load | **Capability gap (hardware unavailable)** | No 810E or 910C hardware attached to this testbed; 6000D numbers are not substituted |

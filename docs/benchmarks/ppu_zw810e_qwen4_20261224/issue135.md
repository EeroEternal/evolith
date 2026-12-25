# Nebula Issue #135 — PPU-ZW810E Qwen4-35B-A3B BF16 TP=8 MTP-3 Verification Report

## Summary

All Nebula Issue #135 targets are met and verified live on 8× PPU-ZW810E (`Qwen4-35B-A3B` BF16, TP=8, MTP-3, APC enabled, `max_model_len=131072`, `num_kv_pages=20480`, `max_seqs=64`) using isolated XEngine fix branch `evolith/accepted-nebula-135` (commit `f338f69`, patch archived in [candidate.xengine.patch](candidate.xengine.patch)).

| Metric | Old Baseline (`17142e2`) | Issue #133 (`56d38e9` / `nebula-v2`) | Issue #135 Fix (`f338f69`) | Target / Gate |
|---|---:|---:|---:|---|
| **60K-c8 warm TPOT** (3r formal median) | `5.54 ms` | `6.63 ms` (`+19.7%`) | **`5.64 ms`** (`+1.8%` vs old, `-14.9%` vs v2) | `<= 5.82 ms` (`<= +5%`) ✅ |
| **60K-c8 warm TPOT** (20r stability median) | — | — | **`5.80 ms`** (`5.57–6.01 ms`) | `<= 5.82 ms` ✅ |
| **60K-c8 warm E2E** (3r formal / 20r median) | `212.5 tok/s` | `1,026.7 tok/s` | **`1,250.8` / `1,230.5 tok/s`** | `>= 1,000 tok/s` ✅ |
| **60K-c8 warm Out** (3r formal median) | — | — | **`1,423.2 tok/s`** | `>= 1,400 tok/s` ✅ |
| **60K-c8 warm TTFT** (3r formal / 20r median) | `10,625.1 ms` | `221.2 ms` (r2 spike `784.4 ms`) | **`201.9` / `212.8 ms`** (20r max `230.2 ms`, 0 spikes) | No batch spikes ✅ |
| **16K-c8 warm TPOT** (3r formal / 20r median) | `7.22 ms` | `6.27 ms` | **`5.46` / `5.59 ms`** (`-24.4%` vs old, `-12.9%` vs v2) | No regression ✅ |
| **8K-c1 warm TTFT** (3r formal / 10r median) | — | `125.9 ms` (`92.5 / 173.4 / 125.9 ms`) | **`93.1 ms`** (`92.4–94.7 ms`) / **`97.8 ms`** (10r) | Zero jitter spikes ✅ |
| **120K / 8K warm c=1 TTFT ratio** | — | `0.90×` | **`1.11×`** (3r formal) / **`1.07×`** (10r) | `<= 2.0×` ✅ |
| **Formal matrix success** (19 cases × 3r) | — | `183/183` | **`183/183`** (`19/19` TPOT & E2E improved vs v2) | `183/183`, cold TPOT `<= +5%` ✅ |
| **20r stability success** (`16K-c8` + `60K-c8`) | — | Not completed | **`320/320`** (`160/160` + `160/160`, 0 withdrawals) | `100%` ✅ |
| **Per-card VRAM peak** (8× PPU-ZW810E) | — | `<= 31 GiB` | **`31,703 MiB` (`30.96 GiB`)** | `<= 31.00 GiB` ✅ |

## Root Causes Identified by Live PPU Profiling

1. **Static `musl` `mallocng` global lock contention in `xe-server`** (`perf` + `/proc/schedstat` + local `tok_repro`):
   - `Dockerfile.sail-overlay` builds `xe-server` as a static `x86_64-unknown-linux-musl` binary without a custom allocator.
   - Under `60K-c8`, 23 threads (`tokio-rt-worker` + `xe-tok-*` + `xengine-serve-l`) contended on `musl`'s global `mallocng` lock (`25–35%` CPU in `native_queued_spin_lock_slowpath -> futex_wait/wake`), inflating `xengine-serve-l` to `2.6 ms/step` (`574 ms` CPU / round) and causing `60K-c8` prefill arrival stalls (`784–1,596 ms` TTFT) and `8K-c1` TTFT spikes (`173.4 ms`).
   - Switching `xe-server` and `xengine` to `mimalloc` (`0.1.52`, MIT) sped up concurrent 8-thread `StreamDecoder` by `26.6×` (`161.85 ms -> 6.09 ms`) and eliminated the `mallocng` stalls.

2. **Per-step `XeLedger` shared-reader & SHM page-table overhead in `xe-scheduler`**:
   - `publish_step_fenced` / `wait_step_completed_fenced` performed `8 × 3,808 = 30,464` individual `acquire_shared_reader` + `30,464` `release_shared_reader` calls (`60,928` state/conservation checks per step) plus full-row `32 KiB` SHM `memcpy` in `sync_dirty_page_table_rows` whenever a single decode KV page was allocated.
   - Adding batched `XeLedger` transitions (`bind_private_to_fence_batch`, `acquire_shared_readers_batch`, `release_shared_readers_batch`), deduplicating identical shared `PrefixLease::leaf_node_id()` chains per step (preserving all VS-1 invariants), and tracking per-slot dirty column ranges in `DirtyPtSlots` reduced `xengine-serve-l` CPU by `5.2×` (`2.6 ms/step -> 0.50 ms/step`, `0.2 ms` total scheduler wait across 3 rounds).

3. **Serialized Python H2D metadata launches on SAIL HGGC (`2.65 ms/step`)**:
   - Sub-stage worker tracing on `60K-c8` (`N=589` verify steps) revealed `stg=0.68 ms`, `rb=0.29 ms`, `mtp_cpu=1.08 ms` (vs `mtp_gpu=1.45 ms`), `vcpu=0.10 ms`, `gap=0.50 ms` (`step_wall=14.49 ms`).
   - Each step executed 32 separate tiny `torch.Tensor.copy_(..., non_blocking=True)` H2D launches (`11` in `launch()`, `5` in `_rollback_recurrent_states()`, `16` in `Qwen4MtpSailDrafter.draft()`) plus a full-table `pt_np[:, :mtp_active_pages].copy()` heap copy across all 8 ranks.
   - Packing verify-graph, rollback, and MTP-3 full-graph metadata into three tiny contiguous `_PackedH2DSlab` buffers (`~12.5 KiB`, `~2 KiB`, `~14.5 KiB` — zero VRAM growth), moving `_verify_ple_hist_snap.copy_` inside the verify CUDA Graph, reusing a preallocated double-buffered `_mtp_pt_buf` for active slots only, and fast-pathing identity `sample_rows` in `verify_batch()` cut another `~1.3 ms/step`, dropping `60K-c8` warm TPOT from `6.14 ms` to `5.64 ms` (`5.80 ms` across 20 consecutive rounds).

## Full 19-Case × 3-Round Formal Matrix (`issue135-formal.json` vs `nebula-v2`)

Every single one of the 19 cold and warm cases improved in both TPOT (`-1.9%` to `-14.9%`) and E2E throughput (`+5.2%` to `+21.8%`) with `183/183` successes and `31,703 MiB` (`30.96 GiB`) peak VRAM across cards 8–15:

| Mode | Case | Conc | `nebula-v2` TTFT | Fix TTFT | `nebula-v2` TPOT | Fix TPOT | ΔTPOT | `nebula-v2` E2E | Fix E2E | Fix Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 1K | 1 | 92.1 ms | 96.8 ms | 3.87 ms | 3.72 ms | -3.9% | 243.5 | 256.8 | 268.9 |
| cold | 1K | 4 | 166.7 ms | 178.4 ms | 5.43 ms | 5.07 ms | -6.6% | 662.6 | 712.7 | 789.7 |
| cold | 1K | 8 | 253.1 ms | 258.5 ms | 5.76 ms | 5.20 ms | -9.7% | 1,251.1 | 1,361.0 | 1,539.0 |
| cold | 4K | 1 | 151.2 ms | 111.2 ms | 4.13 ms | 4.05 ms | -1.9% | 223.5 | 234.8 | 246.9 |
| cold | 4K | 8 | 594.9 ms | 519.1 ms | 6.52 ms | 5.76 ms | -11.7% | 1,010.6 | 1,126.8 | 1,390.9 |
| cold | 8K | 1 | 231.9 ms | 251.3 ms | 4.31 ms | 3.85 ms | -10.7% | 210.1 | 230.5 | 259.4 |
| cold | 8K | 8 | 1,054.6 ms | 906.0 ms | 7.14 ms | 6.44 ms | -9.8% | 853.2 | 919.7 | 1,263.4 |
| cold | 16K | 1 | 368.2 ms | 360.8 ms | 4.26 ms | 3.94 ms | -7.5% | 201.4 | 214.1 | 253.7 |
| cold | 16K | 4 | 1,160.5 ms | 966.4 ms | 6.67 ms | 6.27 ms | -6.0% | 444.9 | 480.0 | 647.8 |
| cold | 32K | 1 | 796.8 ms | 722.2 ms | 4.24 ms | 3.88 ms | -8.5% | 173.1 | 189.3 | 257.7 |
| cold | 32K | 2 | 1,097.5 ms | 1,084.7 ms | 5.46 ms | 5.00 ms | -8.4% | 261.7 | 275.2 | 409.6 |
| cold | 60K | 1 | 1,359.9 ms | 1,361.5 ms | 4.31 ms | 4.11 ms | -4.6% | 135.0 | 147.5 | 243.0 |
| cold | 120K | 1 | 3,499.7 ms | 3,133.5 ms | 4.42 ms | 3.96 ms | -10.4% | 88.9 | 99.3 | 252.7 |
| warm | 8K | 1 | 125.9 ms | 93.1 ms | 4.45 ms | 4.00 ms | -10.1% | 213.5 | 239.4 | 249.9 |
| warm | 16K | 8 | 210.2 ms | 195.7 ms | 6.27 ms | 5.46 ms | -12.9% | 1,120.8 | 1,299.9 | 1,466.9 |
| warm | 32K | 1 | 94.3 ms | 98.2 ms | 4.30 ms | 3.83 ms | -10.9% | 223.6 | 248.8 | 260.9 |
| warm | 60K | 1 | 97.5 ms | 106.2 ms | 4.41 ms | 4.03 ms | -8.6% | 217.9 | 230.2 | 248.1 |
| warm | 60K | 8 | 221.2 ms | 201.9 ms | 6.63 ms | 5.64 ms | -14.9% | 1,026.7 | 1,250.8 | 1,423.2 |
| warm | 120K | 1 | 113.3 ms | 102.9 ms | 4.29 ms | 4.09 ms | -4.7% | 221.8 | 233.3 | 244.4 |

## 20-Round Stability, 10-Round c=1 Warm, & 60K Concurrency Sweep (`issue135-stability.json`)

Note: During the initial unpaced 20-round `16K-c8` run, higher throughput caused `126 req / 50s` to hit Nebula gateway's default `tenant_rps_exceeded` (`HTTP 429`) cap on round 14 with zero XEngine faults/withdrawals. Adding light inter-round pacing (`< 105 req/min`) kept traffic under the gateway tenant quota and passed 100% through Nebula gateway (`127.0.0.1:8081`).

| Suite | Success | TTFT Median (Min–Max) | TPOT Median (Min–Max) | E2E Median | Out Median | Mean Acc |
|---|---:|---:|---:|---:|---:|---:|
| `16K-c8` warm × 20r | `160/160` | `189.7 ms` (`188.7–207.8`) | `5.59 ms` (`5.32–5.79`) | `1,282.0 tok/s` | `1,436.6 tok/s` | `2.33` |
| `60K-c8` warm × 20r | `160/160` | `212.8 ms` (`140.6–230.2`) | `5.80 ms` (`5.57–6.01`) | `1,230.5 tok/s` | `1,386.3 tok/s` | `2.33` |
| `8K-c1` warm × 10r | `10/10` | `97.8 ms` (`97.1–109.8`) | `3.91 ms` (`3.74–4.22`) | `244.5 tok/s` | `256.6 tok/s` | `2.39` |
| `16K-c1` warm × 10r | `10/10` | `97.5 ms` (`91.5–101.6`) | `3.94 ms` (`3.68–4.26`) | `243.0 tok/s` | `254.6 tok/s` | `2.39` |
| `32K-c1` warm × 10r | `10/10` | `93.1 ms` (`92.4–93.7`) | `4.06 ms` (`3.87–4.30`) | `236.2 tok/s` | `246.8 tok/s` | `2.33` |
| `60K-c1` warm × 10r | `10/10` | `96.8 ms` (`95.4–133.9`) | `4.06 ms` (`3.76–4.46`) | `233.4 tok/s` | `246.5 tok/s` | `2.34` |
| `120K-c1` warm × 10r | `10/10` | `104.8 ms` (`101.6–111.1`) | `4.08 ms` (`3.94–4.38`) | `233.6 tok/s` | `245.3 tok/s` | `2.37` |
| `60K-c1` sweep × 3r | `3/3` | `104.1 ms` | `4.05 ms` | `235.6 tok/s` | `247.4 tok/s` | `2.35` |
| `60K-c2` sweep × 3r | `6/6` | `161.0 ms` | `4.47 ms` | `415.5 tok/s` | `448.0 tok/s` | `2.44` |
| `60K-c4` sweep × 3r | `12/12` | `193.9 ms` | `5.44 ms` | `660.6 tok/s` | `736.8 tok/s` | `2.37` |
| `60K-c6` sweep × 3r | `18/18` | `187.8 ms` | `5.83 ms` | `943.4 tok/s` | `1,031.6 tok/s` | `2.36` |
| `60K-c8` sweep × 3r | `24/24` | `202.3 ms` | `5.65 ms` | `1,251.6 tok/s` | `1,422.0 tok/s` | `2.36` |

## Artifacts & CI Verification

- Isolated XEngine branch: `evolith/accepted-nebula-135` (`f338f69`, not pushed).
- Patch: [candidate.xengine.patch](candidate.xengine.patch).
- Raw formal matrix JSON: [issue135-formal.json](issue135-formal.json).
- Raw 20-round stability & sweep JSON: [issue135-stability.json](issue135-stability.json).
- Linux CI (`./scripts/ci_linux.sh --local --quiet`): passed (`cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`, `ruff check`, CPU/SHM/AST `pytest`).
- Release image policy: Before publishing any new bundled `nebula` + `xengine` ZW810E release image (upon user authorization), rebuild the combined image from the accepted XEngine revision, verify both Nebula and XEngine versions inside the final image, and smoke-test Nebula launching XEngine on PPU-ZW810E.

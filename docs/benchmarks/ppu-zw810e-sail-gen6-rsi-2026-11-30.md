# PPU-ZW810E SAIL Gen-6 RSI Evolution Report (`DeepSeek-V4.1-Flash-1017`, `TP=8`)

- **Date**: 2026-11-30
- **Hardware**: `8 × PPU-ZW810E` (`96 GiB` HBM/PPU, `TP=8`, `SAIL SDK 2.2.1` / `HGGC 13.3`)
- **Companion `zstep` PR**: https://github.com/EeroEternal/zstep/pull/98
- **Approved Policy**: `docs/benchmarks/approved-sail-policy-gen6.json`

## 1. Promoted vs Rejected Candidates (Lineage Preserved)

| Candidate | Target Bottleneck | Microbench & Parity | E2E Result (vs Gen-5 Incumbent) | Decision |
| :--- | :--- | :---: | :---: | :---: |
| `qkv_fusion_mode="fused_epilogue_exact"` + `fill_layer_swa_topk` | `attn_qkv_o_proj` (`31.3%` std / `12.1%` longctx) | Bit-exact (`0.0`); `fused_qr` `2.03x`, `fused_kv` `6.46x`, `swa_topk` `5.50x` | `attn_qkv_o_proj` share `12.1% -> 7.94%` (`1.26x`), `1344/1344` bit-exact | **Promoted** |
| `longctx_graphs=2` (`c<=64` @ `tier<=10240`, `c<=32` @ `tier<=32768`) | Eager fallback for `c>16` at `>2K` ctx | `+0.04 GiB` HBM (`17.72 GiB` free @ 135K) | `ctx4k_c32` throughput **`+15.22%`**, TPOT **`+27.99%`** | **Promoted** |
| `indexer_paged_score_tc` (`BLOCK_M=64, BLOCK_C=128, nw=8`) | `engram_compressor_indexer` (`30.45%` longctx) | `1.26x–1.27x` at 32K/64K, `1.02x` at 128K | Combined with 11-bit topk: `64K` TTFT **`+5.54%`**, `128K` TTFT **`+3.41%`** | **Promoted** |
| 11-bit + 11-bit + conditional 10-bit early-exit radix `topk512` | 4-pass HBM radix scan in `topk512` | Bit-exact (random & ties); `1.35x` at 64K/128K | `8K/16K` TPOT **`+6.81%–+7.05%`**, `32K–128K` TTFT **`+3.06%–+5.54%`** | **Promoted** |
| `sparse_attn_backend="triton_splitk_fast"` | `sparse_attn_tp8` (`9.0%`) | Bit-exact, but `0.55x–0.66x` slower in prefill | Branch broke HGGC Triton pipelining | **Rejected** |
| `indexer_candidate_sparse=1` | Downstream 4 indexer layers | `1.55x` on synthetic sparse mask | `-3.4% / -1.0%` TTFT regression at 64K/128K due to dense tile unions | **Rejected** |

## 2. Same-Container Paired Results (Gen-5 Incumbent vs Gen-6 R2)

- **Greedy Parity (`single + batched + chunked`)**: **`1344 / 1344` tokens exact (`diff = 0`)**
- **Stability**: `TRITON_RECOMPILATIONS = 0 (WATCHED_KERNELS = 9)`, `0` new Xid errors

### Long-Context `8K–128K` (`repeats=2`, `max_model_len=135168`)

| Tier | Gen-5 Total (`tok/s`) | Gen-6 R2 Total (`tok/s`) | Gain | Gen-5 -> Gen-6 TTFT (`ms`) | Gen-5 -> Gen-6 TPOT (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pf8k_c1` | `3,915.7` | **`4,016.6`** | **`+2.58%`** | `1,654.4 -> 1,631.5` (`+1.40%`) | `14.34 -> 13.39` (**`+7.05%`**) |
| `pf16k_c1` | `4,217.9` | **`4,331.7`** | **`+2.70%`** | `3,415.6 -> 3,354.5` (`+1.82%`) | `14.91 -> 13.96` (**`+6.81%`**) |
| `pf32k_c1` | `4,200.3` | **`4,324.6`** | **`+2.96%`** | `7,347.2 -> 7,129.3` (**`+3.06%`**) | `14.78 -> 14.58` (`+1.37%`) |
| `pf64k_c1` | `3,727.5` | **`3,930.1`** | **`+5.44%`** | `17,126.1 -> 16,227.0` (**`+5.54%`**) | `14.86 -> 14.66` (`+1.33%`) |
| `pf128k_c1` | `2,543.0` | **`2,629.1`** | **`+3.39%`** | `51,084.7 -> 49,399.0` (**`+3.41%`**) | `15.02 -> 14.81` (`+1.38%`) |
| `ctx4k_c32` | `3,759.7` | **`4,331.8`** | **`+15.22%`** | `14,338.8 -> 14,096.4` (`+1.72%`) | `159.73 -> 124.80` (**`+27.99%`**) |
| `ctx16k_c8` | `3,943.4` | **`4,015.0`** | **`+1.82%`** | `15,711.0 -> 15,463.4` (`+1.60%`) | `84.53 -> 82.56` (`+2.38%`) |

### Standard 5-Tier (`512 -> 128`, `repeats=3`) & `DSpark K=5`

| Tier | Gen-5 Out (`tok/s`) | Gen-6 R2 Out (`tok/s`) | Gain | Gen-5 -> Gen-6 TTFT (`ms`) | Gen-5 -> Gen-6 TPOT (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `c1` | `71.03` | **`72.38`** | **`+1.90%`** | `213.4 -> 210.6` | `12.51 -> 12.26` (`+2.04%`) |
| `c8` | `321.46` | **`327.37`** | **`+1.84%`** | `797.1 -> 788.9` | `18.80 -> 18.41` (`+2.12%`) |
| `c16` | `435.48` | **`441.57`** | **`+1.40%`** | `797.4 -> 790.3` | `30.58 -> 30.12` (`+1.53%`) |
| `c32` | `552.55` | **`559.41`** | **`+1.24%`** | `1,356.0 -> 1,346.4` | `49.87 -> 49.23` (`+1.30%`) |
| `c64` | `617.71` | **`623.93`** | **`+1.01%`** | `1,438.1 -> 1,427.5` | `91.87 -> 90.96` (`+1.00%`) |
| `dspark_c1` | — | **`123.45`** | — | `214.0` | **`4.19`** |
| `dspark_c8` | — | **`277.31`** | — | `349.9` | **`21.43`** |

# DeepSeek-V4.1-Flash-1214 on 8× Huawei Ascend 950PR — Wave 30 / 30C Evalith & AB/BA Verification Report (`zstep` vs `vllm-ascend`)

> [!IMPORTANT]
> **Wave 30 / 30C Verdict (`DeepSeek-V4.1-Flash-1214`, `lossless`, `DP2×TP4+EP8` on 8× Ascend 950PR)**:
> - **100% Gate Integrity (`7/7 PASS` across all 8 `zstep` AB/BA legs)**: Both pre-registered 4-leg interleaved `A1-B1-B2-A2` experiments (`wave30-1214-abba` and `wave30c-1214-abba`) passed all **7/7** Evalith correctness & APC gates (greedy math/factual, 4K cold/warm APC, 32K cold/warm APC, misaligned concurrent APC) with `HBM free = 5.28 GiB` and `TRITON_RECOMPILATIONS = 0`.
> - **Elimination of Ragged Per-Row KV Gather JIT TTFT Spikes (`Wave 30C`)**: Startup `_warmup_per_row_kv_gather_kernels()` across `rpp in (1, 4, 16, 32)` and `(copy_mla, write_valid)` removed the `+140 ms` `C64` TTFT spike (`532.1 / 552.2 ms → 389.6 / 388.4 ms`) and `L4K` TTFT spike (`1,442.6 ms → 1,309.3 / 1,312.6 ms`), while cutting steady-state NPU step latency across `graph:verify:t512:b1` (`16.07–16.13 ms → 15.81–15.86 ms`), `graph:verify:t512:b5` (`25.11–25.14 ms → 24.72–24.77 ms`), and `graph:verify:t32768:b1` (`19.09–19.21 ms → 18.43–18.49 ms`).
> - **Honest Ledger Governance (`[Evolith-KDG-12]` / `[Evolith-KDG-14]`)**: Because `evalith` benchmark scenarios exhibit stochastic `DSpark K=4` acceptance-rate variance across single-request `B1` (`256` tokens) and `C64`/`L32K` runs, both `wave30-1214-abba` and `wave30c-1214-abba` were adjudicated **`REJECTED` (`MULTI_REGIME_TRADEOFF`)** against incumbent `zstep_wave30_1214_abba_a1_main31c` (`668f14836b`). Per `AGENTS.md`, admission thresholds were **not** weakened; `668f14836b` remains `is_incumbent = true` in `knowledge_packs/ascend_950pr_dsv41_1214/`, and all 9 raw receipts (including `vllm-ascend` fail-stop witness `ea92807936`) are preserved in append-only lineage.
> - **54K Long-Context Cold/Warm APC Recall (`PASS`, `48.1×` Warm Speedup)**: `zstep` Wave 30C recalled the needle across **`54,280` tokens** in **`8.9708 s` cold** (`8,948.0 ms` TTFT) and **`0.1865 s` warm APC** (`54,144 / 54,280 = 99.75%` cached, **`166.52 ms` TTFT**, **`48.1×` speedup**).
> - **`DeepSeek-V4.1-Flash` (`0324`) Wave 30 Cross-Check (`7210d4ed9f`, `7/7 PASS`)**: Reached `C10 = 853.3 tok/s`, `C32 = 1,790.1 tok/s`, `C64 = 2,596.2 tok/s`, **`L4K = 299.2 tok/s`**, and **`L32K APC90 = 201.6 tok/s`**.
> - **`vllm-ascend` (`v0.30.0-a5-at625x2`) on `1214` (Capability/Stability Boundary)**: Failed **3/7** Evalith APC gates on `1214` (`ea92807936`: `cached_tokens = 0` on 4K warm `1.332 s`, 32K warm `7.035 s`, and misaligned concurrent APC `1.367 s`), and repeatedly hit `DP2×TP4+EP8` shared-memory broadcast deadlocks (`No available shared memory broadcast block found in 60 seconds`) on sequential `1214` coldgates runs even in clean containers with 4-way symmetric short warmup.

---

## 1. Environment & Scope (Sanitized)

| Item | Specification |
|---|---|
| **Hardware** | 8× Huawei Ascend 950PR (`Ascend950PR_957c`), 80 GiB HBM/die (640 GiB total), 28 AIC / 56 AIV cores |
| **Interconnect & Topology** | `hccs_8npu` (`DP=2 × TP=4 + EP=8`, `dp2_tp4_ep8`) |
| **Software Stack** | CANN `9.2.1`, PyTorch + `torch_npu`, Triton-Ascend, `evalith 0.4.0` |
| **Model** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40 layers, `hidden_size=5120`, 384 routed experts `top_k=6` W4A8-MXFP4 + 3L DSpark `K=4`, MLA C2/C4 + SWA-128, 2-layer Engram) |
| **Engine Changes (`zstep` ↔ `XEngine` 1:1)** | 1214 DSML control-token / grounding / namespace / `<tool_result>` / `chat_template_kwargs.thinking` parity (`zs-tokenizer`/`xe-tokenizer`, `zs-server`/`xe-server`) + Ascend 950PR Wave 30C kernels (`rows>=1` `DP2_RS+TP4_AR`, `triton_per_row_swa_mla_kv_gather` + `_warmup_per_row_kv_gather_kernels()`, `triton_mtp3_kv_norm_rope_scatter`, `triton_mhc_mean4_bf16`) |
| **Knowledge Pack** | `knowledge_packs/ascend_950pr_dsv41_1214/` (model-scoped alongside `knowledge_packs/ascend_950pr/`) |

---

## 2. Four-Leg Interleaved `A1-B1-B2-A2` Results (`DeepSeek-V4.1-Flash-1214`, `lossless`)

Every row corresponds to one standalone raw `evalith` receipt archived in `knowledge_packs/ascend_950pr_dsv41_1214/receipts/`. All 8 `zstep` legs passed **7/7** correctness & APC gates.

| Experiment / Leg | Run ID | Gates | B1 TPS (`TTFT`/`TPOT`) | C10 TPS | C32 TPS | C64 TPS (`TTFT`) | L4K TPS (`TTFT`) | L32K APC90 TPS (`TTFT`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Wave 30 A1 (Incumbent, `main @ 31c910b`)** | `668f14836b` | 7/7 | `154.9` (`46.6ms` / `6.30ms`) | `740.7` | `1679.7` | `2396.2` (`389.2ms`) | `261.9` (`1303.0ms`) | `193.0` (`675.1ms`) |
| Wave 30 B1 (pre-warmup) | `d1e137fe21` | 7/7 | `152.8` (`47.4ms` / `6.38ms`) | `749.9` | `1839.0` | `2650.9` (`532.1ms`) | `279.0` (`1442.6ms`) | `181.4` (`676.6ms`) |
| Wave 30 B2 (pre-warmup) | `1a7e976930` | 7/7 | `180.9` (`47.5ms` / `5.36ms`) | `814.2` | `1719.1` | `2769.0` (`552.2ms`) | `269.3` (`1312.0ms`) | `185.1` (`675.4ms`) |
| Wave 30 A2 (`main @ 31c910b`) | `43d9136746` | 7/7 | `155.6` (`46.6ms` / `6.27ms`) | `826.7` | `1742.6` | `2713.1` (`387.3ms`) | `274.9` (`1316.9ms`) | `186.8` (`678.8ms`) |
| Wave 30C A1 (`main @ 31c910b`) | `05bbc1cf5b` | 7/7 | `168.4` (`46.4ms` / `5.78ms`) | `809.6` | `1675.2` | `2698.8` (`389.5ms`) | `246.4` (`1313.7ms`) | `149.5` (`677.0ms`) |
| **Wave 30C B1 (+ startup KV-gather warmup)** | `53b292c67c` | 7/7 | `151.3` (`47.6ms` / `6.45ms`) | `871.9` | `1811.4` | `2491.9` (`389.6ms`) | `247.2` (`1309.3ms`) | `135.4` (`678.1ms`) |
| **Wave 30C B2 (+ startup KV-gather warmup)** | `e48c064bde` | 7/7 | `136.6` (`47.4ms` / `7.16ms`) | `828.4` | `1672.6` | `2580.4` (`388.4ms`) | `262.3` (`1312.6ms`) | `189.0` (`675.4ms`) |
| Wave 30C A2 (`main @ 31c910b`) | `fd9c6c06b3` | 7/7 | `163.9` (`46.5ms` / `5.94ms`) | `807.2` | `1683.4` | `2777.8` (`545.2ms`) | `279.2` (`1324.2ms`) | `142.2` (`674.6ms`) |
| `vllm-ascend` `v0.30.0-a5` (`1214` fail-stop) | `ea92807936` | **4/7 FAIL** | *Aborted (3/7 APC fail)* | — | — | — | — | — |
| `vllm-ascend` `v0.30.0-a5` (`0324` ref) | `d83c366207` | 4/4 non-APC | `109.0` (`137.8ms` / `8.67ms`) | `674.6` | `1590.3` | `2179.8` (`926.0ms`) | `228.8` (`1920.6ms`) | `49.4` (`7464.2ms`, 0% APC) |

### Steady-State NPU Phase Latency (`zstep_obs_*.json` Mean Step Time)

| Leg | `eager:prefill` | `graph:verify:t512:b1` | `graph:verify:t512:b5` | `graph:verify:t512:b16` | `graph:verify:t512:b32` | `graph:verify:t32768:b1` |
|---|---:|---:|---:|---:|---:|---:|
| Wave 30C A1 (`05bbc1cf5b`) | `432.45 ms` | `16.07 ms` | `25.14 ms` | `36.38 ms` | `46.01 ms` | `19.09 ms` |
| **Wave 30C B1 (`53b292c67c`)** | `441.76 ms` | **`15.81 ms`** | **`24.77 ms`** | **`36.22 ms`** | `46.30 ms` | **`18.49 ms`** |
| **Wave 30C B2 (`e48c064bde`)** | `442.59 ms` | **`15.86 ms`** | **`24.72 ms`** | `37.01 ms` | `47.33 ms` | **`18.43 ms`** |
| Wave 30C A2 (`fd9c6c06b3`) | `443.69 ms` | `16.13 ms` | `25.11 ms` | `37.75 ms` | `46.84 ms` | `19.21 ms` |

---

## 3. Long-Context 54K APC Recall & Open DSML Observation

- **54K (`54,280`-token) Cold & Warm APC Recall (`0bd0eb9f...9dc5`)**:
  - Cold: **PASS** (`8.9708 s` wall, `8,948.0 ms` TTFT).
  - Warm APC: **PASS** (`0.1865 s` wall, `166.52 ms` TTFT, `54,144 / 54,280 = 99.75%` cached, **`48.1×` speedup**).
- **20-Turn DSML Agent Stress & Open Capability Observation**:
  - Multi-turn APC hit rate reached `76.36%` (`95.2%–97.5%` on turns 3–19, `129.45 ms` P50 TTFT, `TRITON_RECOMPILATIONS = 0`), while `zs-tokenizer` / `xe-tokenizer` passed all 45 unit tests (including `1214` DSML special-token boundaries, 8 grounding tokens, namespaces, and `<tool_result>` blocks).
  - However, live `1214` model generations on DSML tool-call prompts exhibited subword repetition/truncation inside tool names (e.g., `read_refile`, `functions.read_rerepo_file`, `0/19` parsed `tool_calls`). Ablation with `--speculative-method none` reproduced identical output (ruling out DSpark K=4 verification). Cross-engine confirmation against `vllm-ascend:v0.30.0-a5-at625x2` was blocked by `vllm-ascend`'s `DP2×TP4+EP8` collective hang on `1214` and remains an explicit open item for follow-up investigation.

---

## 4. Raw Receipt SHA-256 Anchors

- `zstep_wave30_1214_abba_a1_main31c` (`668f14836b`, **Incumbent**): `7f0e356df2ef9728ac10c6c756b936624424153de7eb25e6f989d71aec180505`
- `zstep_wave30_1214_abba_b1_wave30` (`d1e137fe21`): `e174d20df86ff6bd0fb48a5e7fe716e2898846a6ec1c794eb301505b82d43611`
- `zstep_wave30_1214_abba_b2_wave30` (`1a7e976930`): `eb86a9141918c2b451f8cdb65469f6554942e537f8893d343e2143e752950975`
- `zstep_wave30_1214_abba_a2_main31c` (`43d9136746`): `ed940993b4798dd97c2f096d2a92d4a0cf94362c531b82e7e3dd4fa95be4fbc2`
- `vllm_ascend_1214_fullgates_apc_failed` (`ea92807936`, fail-stop witness): `7122f734425780855532fe0d34b6f5a85e81e8ac0eaab5301939ce351b1b2f17`
- `zstep_wave30c_1214_abba_a1_main31c` (`05bbc1cf5b`): `66b290b33919bb2d89967fc66916ef0dd5fd119201764a49cde1c484aeccd367`
- `zstep_wave30c_1214_abba_b1_wave30c` (`53b292c67c`): `f617da1b981796aec5e37e0323107e330a607360a19a19c8e6222d0b552fb746`
- `zstep_wave30c_1214_abba_b2_wave30c` (`e48c064bde`): `01ac10f4bb688a48da09a9f28fac93c0e301c2fffbfffbf02b621bdf905558ce`
- `zstep_wave30c_1214_abba_a2_main31c` (`fd9c6c06b3`): `cab78d705405e14b98a59027de08fcb72acadcaa4f1dd492ff7fb483fc56d0f6`
- `zstep_wave30c_1214_agent_dsml` (54K APC + 20-turn DSML): `0bd0eb9fcd1e94ffdc49ba5c7362eb62ef731f8167fd642efc8230f049489dc5`
- `zstep` `0324` Wave 30A (`ae1a7b7981`): `8075df2a47e45de150cecb74d4c12e8f0693f3ac0dbb4c87b0fe5648e0e5b919`
- `zstep` `0324` Wave 30B (`7210d4ed9f`): `9f2aa4b082563a1db8e5506d4a86a3f2b6b08987e227636594beb1066b5b629d`

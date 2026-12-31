# Evolith

**Measurement-first GPU inference optimization.** Evolith searches bounded
parameter and scoped source-mutation spaces, verifies candidates against
independent references, and measures them against the current approved incumbent
before considering a runtime replacement. It does not claim recursive
self-improvement from synthetic speedups.

The governing principle is **self-directed improvement**, not a permanent,
human-chosen hotspot: observe the workload, choose a supported target, propose
changes, independently verify, retain only an approved successor, and repeat.
Correctness and measurement gates are not evolvable rewards. See
[AGENTS.md](AGENTS.md).

## Related Repositories & Archives

- **Self-Evolving Optimizer (this repo)**: [`EeroEternal/evolith`](https://github.com/EeroEternal/evolith)
- **Independent Evaluator & `Receipt v1` Judge**: [`EeroEternal/evalith`](https://github.com/EeroEternal/evalith)
- **Serving engine** [`EeroEternal/XEngine`](https://github.com/EeroEternal/XEngine)
- **Serving router** [Starport observation loop](docs/starport.md)
- **Evolith RSI Evidence Archive (Google Drive)**: https://drive.google.com/drive/folders/1iKYeTEqklUeSbzb6sitYEpdDwwg1CO_0
- **Evalith Full Benchmark Archive (Google Drive)**: https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO

See [research and experiment feedback](docs/research-feedback.md) for offline
technique search, public screen calibration and cross-rank diagnostics.

## Implemented scope

- **L0:** separate candidate worker processes with timeouts, strict parameter
  schemas, immutable inputs, NaN/Inf rejection, padded/prime shapes, independent
  float64 reference, randomized paired CUDA-event timings and raw samples.
- **L1:** BF16, zero-centered RMSNorm with optional residual addition, matching
  Qwen3.5/Gemma semantics. Residual addition rounds to BF16 before normalization.
  Search varies warps and rows per program, not arbitrary generated source.
- **Promotion:** a fresh-seed confirmation is mandatory. Exact shape contracts
  are eligible only when the one-sided 99% paired-bootstrap lower bound exceeds
  a 3% gain and timing CV is at most 10%. This is an exploratory gate, not a
  multiple-testing or independent replication guarantee.
- **Actual model regression:** an opt-in vLLM worker adapter, frozen weights,
  deterministic generated-token/logprob comparison, repeated AB/BA trials,
  observed fallback counters, and a separate end-to-end deployment gate.
- **Model-guided iteration:** the local model can propose strict parameter JSON
  for another search round. Model-generated Python is never executed in the
  coordinator process.
- **Autonomous controller:** `autoevolve` re-observes the running workload,
  chooses an exact contract by sampled cumulative cost and archived experience,
  avoids repeated configurations within a session, and continues within fixed
  time/evaluation/cycle budgets. A successor must beat the current approved
  incumbent, not merely the original native implementation.
- **xengine multi-GPU RSI engine (`evolith.xengine` & `evolith.workbench`):** an
  isolated source-evolution loop for [`xengine`](https://github.com/EeroEternal/XEngine)
  across `8× NVIDIA RTX 6000D` / `RTX 5090` (`SM120`, `PP=2×TP=4` and `TP=8`)
  and `8× PPU-ZW810E` (`SAIL`), featuring:
  - **Ring-0 Immutable Verification & Cold Court:** SHA-256 spec-pinning, AST +
    declarative Red-Team guards, cross-language Python/Rust/CUDA Z3 formal
    verification (`formal_verifier.py`), client-side streaming stall gates
    (`stall_gate.py`), execution-path counter receipts (`execution_evidence.py`),
    multi-regime non-regression guards (`MultiRegimeLedger`), strict
    `LOSSLESS` vs `CALIBRATED_LOSSY` track isolation, `TRITON_RECOMPILATIONS == 0`,
    and 3-round cold-container interleaved `AB/BA` verification against the
    Frozen Approved Incumbent.
  - **Resident Tier-0 Inner Screen (`evolith.workbench` + `tier0_prescreen.py`):**
    transactional `hot_apply` / `inner_screen` / `rollback` over resident model
    weights with `sleep`/`wake` handoff around cold court runs and a fail-closed
    `HotScreenAgreementLedger` (`>= 80%` cold-court agreement, zero parity
    disagreement).
  - **Explicit 3-Branch Tree Search (`tree_search.py`) & Phase Fanout:**
    zero-token closure-orthogonal `Auto-Compose` (`composer.py`), bounded
    Playbook Law-10 `Surgical Repair` (`[Evolith-Tree-01]`), and `StepPhaseMap`
    divide-and-conquer exploration (`divide_conquer.py`).
  - **Controlled Second-Order Knowledge Distillation (Rings 1–2):**
    schema-validated, zero-`exec()` `DeclarativeGuardSpec` (`guard_dsl.py`),
    4-gate monotonic `gate_promoter.py` (`0%` false-positive rate over all
    historical `ACCEPTED` patches), causal `FactLedger` with
    `InvalidationFingerprint` staleness downgrade (`knowledge.py`), APC-aligned
    dual-watermark `memory_ring.py`, GPU-hour-normalized campaign ROI scheduling,
    and `CapabilityUnlockRFC` synthesis (`evolith xengine-distill`).
- **Package topology (`tests/test_architecture_boundaries.py`):** strict acyclic
  DAG (`core -> {hardware, model_families} -> lab -> targets`, plus `workbench`
  and `xengine -> cli_*`), mechanically isolated from the pedagogical NumPy
  prototype under `evolith.demo` (`[Evolith-Arch-01..04]`).
- **History:** unique run IDs, atomic JSON reports, per-stage GPU-hour cost
  ledgers (`stage_costs.py`), source/environment metadata, and append-only
  SQLite records (`candidate_events`, `incumbents`). No result is silently
  replaced by a later run.

Supported real-hardware targets include **Qwen3.5-27B BF16** (vLLM L0/L1
adapter) and **DeepSeek-V4.1-Flash / Qwen4-35B-A3B / GLM-5.1** through the `xengine-*`
multi-regime source adapter (`SM120` and `PPU-ZW810E SAIL`). Shadow-traffic
tier calibration (`xengine-calibrate-shadow`), offline topology ranking
(`xengine-rank-topologies`), and deterministic KV replay validation
(`agent_replay.py`) complement — and never replace — live cold-container GPU
verification.

## Self-hosted proposal traffic

With lineage memory enabled (the default), XEngine RSI uses completed builder
and surgical repair calls to guide the next proposal. Each candidate's
`self-host-traffic.json` records the decision without request text, endpoint
or replica identifiers. Only verified self-hosted sessions contribute. Changes
in recorded serving identity or task scope restart the window. Legacy rows
without a scope stay in the archive and cannot seed a recommendation.

The last eight calls need positive input and output token counts and elapsed
time. A failed proposal still consumes time. Group calls by the next power of
two for each length and rank groups by total request time. If the leading
group occurs at least twice, the prompt suggests profiling a recorded length
pair from it. With sixteen samples, it also reports how much time the previous
window's leading group accounts for now. Operator selection still needs phase
evidence. Verification tiers, admission, and rollout stay independent.

Replay a sanitized audit in chronological order, resetting at each engine epoch.
Use a fresh output path for each run.

```bash
evolith xengine-replay-self-host-traffic \
  --audit docs/benchmarks/sm120_6000d_qwen4_dual_epoch_rsi_20261225/proposer-sessions-audit.json \
  --out traffic-replay.json
```

`next_request_coverage` scores each recommendation against the subsequent
measured request. Its wall share measures workload coverage. Measuring speedup
requires an independent comparison with the approved incumbent.

## Intranet Linux CI & CPU tests

All CI runs on intranet Linux via `./scripts/ci_linux.sh` (GitHub Actions is
intentionally disabled; do not run CI locally on macOS workstations):

```bash
./scripts/ci_linux.sh --local --quiet
```

On a Linux dev environment, the underlying checks are:

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -q -n 8 --dist worksteal
```

GPU tests skip without CUDA/Triton. The pedagogical NumPy prototype is isolated
under `src/evolith/demo/` and exposed only through `demo-evolve`,
`demo-verify-kernel`, `demo-dream-sim` and `demo-archive`. Its inferred
hardware counters, synthetic goodput and ignition estimates are **not measured
results** and cannot authorize any GPU adapter (`[Evolith-Arch-02]`).

## GPU runtime

Use a CUDA runtime supporting RTX 5090 / RTX 6000D (SM120), PyTorch 2.10,
Triton 3.6 and vLLM 0.19 on Linux Python 3.10–3.13 (tested: 3.12). Install into
an isolated environment with `uv sync --extra gpu --python 3.12`, or use the
container helper. The helper requires an existing compatible image and complete
local model weights. It intentionally disables networking and downloads.

```bash
export EVOLITH_IMAGE=vllm/vllm-openai:v0.19.0
export EVOLITH_MODEL=/data/models/Qwen3.5-27B
export EVOLITH_GPUS=2

bash scripts/container.sh doctor --model-path /models/qwen
```

### Autonomous evolution

No manually selected row counts or hotspot are required:

```bash
export EVOLITH_GPUS=0,1,2,3
export EVOLITH_MEMORY=192g
export EVOLITH_CPUS=24
export EVOLITH_TIMEOUT=1900
bash scripts/container.sh autoevolve \
  --model-path /models/qwen --output /results \
  --cycles 3 --evaluation-budget 32 --time-budget 1800
```

The result identifies the session report, stop reason and optional approved
manifest. A budget stop with no approved artifact is a valid result; the native
engine remains unchanged. Nothing is installed into a persistent service.
Use `--workload /workspace/workloads/local.json` with a local
`{"prompts":["Your representative request"]}` file to change the workload.
The file is data, never executable code. Keep private workloads in the ignored
`workloads/` directory.

The initial observation capability covers GemmaRMSNorm only. It estimates
per-contract cost from capped CUDA-event samples; **it is not a whole-engine
profiler or arbitrary source evolution**. See
[controller design and limits](docs/autonomous-evolution.md).

### XEngine remote source adapter

XEngine is the sole evolution target. The default source is `../XEngine`.
Use `EVOLITH_XENGINE_*` for remote settings and `xengine-*` for CLI commands.
At first use each workspace resolves `--baseline-sha` (commit, tag, or default
`HEAD`) against the configured source and pins the resulting commit for that
workspace. Use separate project roots for simultaneous runs targeting different
releases, since the upstream checkout is shared within a project. Supply a
resolvable upstream commit for receipt imports. Missing revisions stop branch
creation and never fall back to the current main branch.

Start a fresh XEngine campaign and keep historical receipts under their original
engine identity. Routine RSI and Evalith receipt ingestion use the XEngine
checkout as a read-only source. Accepted source changes produce
`candidate.xengine.patch`. With a configured source, automatic branches
(`evolith/accepted-<id>`) live in `accepted-xengine.git` beside the archive
database. Set `EVOLITH_AUTO_SYNC_ENGINES=0` for patches only. Existing branches
stay where they are. The sync receipt records the actual repository path.

Inspect a candidate with `git -C <state-dir>/accepted-xengine.git show evolith/accepted-<id>`.
Only explicit `evolith ops-promote` creates a review branch in the source checkout.
Opt-in self-host deployment hooks should read the candidate commit from
`EVOLITH_ROLLOUT_REPO`. This is a bare Git repository. Use `git archive` or
clone into a separate directory before building. Acceptance alone does not authorize deployment.

The Docker publisher builds XEngine alone. The optional [two-service Compose deployment](deploy/agentic/README.md)
pairs it with Nebula. [Bundle both image digests](docs/gcp-mobile-ops-and-release-workflow.md#xengine-and-nebula-deployment-bundle)
for a reproducible SM120 deployment.
See [EvoKernels integration](docs/evokernels.md) for pinned SM120 wheels and candidate source verification.


`xengine-submit`, `xengine-evolve`, `xengine-resume`, `xengine-status`,
`xengine-campaigns`, `xengine-evidence`, `xengine-distill`, `xengine-calibrate-shadow`,
and `xengine-rank-topologies` evaluate scoped Rust/CUDA/Python patches against
[`xengine`](https://github.com/EeroEternal/XEngine) (`DeepSeek-V4.1-Flash`,
`Qwen4-35B-A3B`, and `GLM-5.1` on `8× NVIDIA RTX 6000D` / `RTX 5090` SM120 and
`8× PPU-ZW810E` SAIL, container `vllm/vllm-openai:v0.31.0` with
`--network=none --shm-size=32g`). Benchmark harnesses, wire structs, overlays,
and reference fixtures are SHA-256 pinned (`spec-pins.json`) and excluded from
`allowed_roots`.

```bash
uv run evolith xengine-submit \
  --source ../XEngine \
  --host gpu-server --user ubuntu \
  --model-dir /models/DeepSeek-V4.1-Flash \
  --baseline-sha "$(git -C ../XEngine rev-parse HEAD)" --gpu-smoke \
  --patch path/to/candidate.patch \
  --niche-key "(plane=l1_kernel,focus=pxb_2slot_dualgrid)" \
  --hypothesis "..." --summary "..."
```

Two recorded 8× RTX 6000D evaluation campaigns (3-round round-major interleaved
medians, `max_tier_cv <= 0.10`, `prime_squares_table` `128/128` greedy parity at
`chunk=24`, `triton_recompilations = 0`, no automatic upstream deployment):

- **`g0008-67b2dd20` vs `zstep@596d4ef`** (non-P2P baseline, `182` LOC):
  `+5.67%` 4-tier geomean (`net_gate = 1.0563`; `in512_c16 +7.37%`,
  `in512_c128 +5.05%`, `in1024_c32 +6.01%`, `in1024_c128 +4.27%`).
- **`g0003-b96b840f` vs `zstep@2bea5a1`** (CX8 PXB P2P baseline, `112` LOC,
  ported in [`zstep#32`](https://github.com/EeroEternal/zstep/pull/32)):
  `+3.72%` 4-tier geomean (`net_gate = 1.0372`; `in512_c16 +0.15%`,
  `in1024_c32 +2.05%`, `in512_c128 +6.20%`, `in1024_c128 +6.64%`, `c32`/`c128`
  median TTFT and P99 ITL `-11.4% ~ -11.7%`, per-tier CV `0.14%–1.03%`).

- **Multi-regime SM120 & PPU-ZW810E SAIL campaigns:** see
  [SM120 multi-regime RSI report](docs/multi-regime-rsi-sm120-2026-11-27.md)
  (DSpark dual-graph async chaining `+34.57%` / P99 ITL `-90.9%`, THP Engram
  host offload `-94.3 GiB` VRAM, 8K cold-prefill TBO `+40.26%`),
  [PPU-ZW810E SAIL Gen-6 RSI report](docs/benchmarks/ppu-zw810e-sail-gen6-rsi-2026-11-30.md),
  and [Issue #51 streaming stall-gate closeout](docs/issue51-week4-closeout.md).

See [zstep session lessons](docs/zstep-session-lessons.md) for failure modes and
postmortems.

### Single-GPU SM120 Qwen4-35B-A3B megakernel evolution

`qwen4-megakernel-evolve` adds an offline-container (`--network=none`) single-GPU
`SM120` (`RTX 6000D` / `RTX 5090`) policy evolution loop for `Qwen4-35B-A3B`
(`modelopt_fp4` NVFP4, read-only checkpoint mount) with compositional
task-permission checking (`evolith.lab.megaverify`):

```bash
uv run evolith qwen4-megakernel-evolve \
  --remote user@sm120-server --gpu 0 \
  --model-dir /mnt/share_hdd_01/Qwen4-35B-A3B \
  --cycles 2 --evaluations 28 --model-evaluations 4 \
  --model-pairs 5 --time-budget 3600 --output results
```

Each cycle profiles pure-decode operator-family shares (`(N-tok - 1-tok)` CUDA
Graph differential trace) on the current approved incumbent, records unsupported
bottlenecks (`lm_head_projection`, `greedy_argmax`, `qsa_sparse_attn_indexer`,
`gdn_recurrence_conv`, `ple_ngram_lookup`, `other_runtime_ops`) as explicit
`capability_gaps`, verifies persistent megakernel decompositions via fractional
`give`/`take` permission transfers and monotonic grid-barrier / asymmetric
`SPLIT_JOIN` contracts before GPU execution, requires fresh-seed (`seed=73`)
DRAM-cold CUDA-Graph component confirmation, and gates promotion on five
alternating AB/BA 64-token CUDA-Graph pairs on frozen quantized weights with
hardware dispatch counters. Multi-generation runs resume from an archived
winner via `--initial-policy-path` and `--parent-run`.

The [December 17–20 SM120 megakernel lineage](docs/qwen4-sm120-megakernel-2026-12-17.md)
on one RTX 6000D first promoted Generation-1 (`20261217T121228Z-40e935e89d69`:
`sm120_megamoe_persistent` + `sm120_hc_fused_persistent`) from `139.32` to
`173.86 tok/s` (`1.249×`, 99% LB `1.244`), and then promoted Generation-2
(`20261218T003711Z-7fb1be400f43`, parent `20261217T121228Z-40e935e89d69`:
152-CTA asymmetric `sm120_megamoe_asymmetric` + 2-barrier
`sm120_hc_2bar_persistent` + fused `sm120_gated_outproj_v2`) against the
Generation-1 incumbent (`172.67` $\rightarrow$ `177.94 tok/s`, peak
`178.14 tok/s`, `1.0306×` vs Gen-1, 99% LB `1.0302`, `64/64` greedy tokens
identical across all five pairs; cumulative `~1.287×` over stock SGLang), while
catching and archiving an earlier shared-memory WAR race
(`20261217T154307Z-b39fecf97e76`) and rejecting `gdn_wide_inproj` /
`qsa_index_proj` candidates whose fresh-seed 99% lower bounds fell at or below
`1.0300`.

[Generation 3](docs/qwen4-sm120-megakernel-2026-12-17.md#generation-3-promotion)
(`20261220T120134Z-3648377a867b`) combined packed MoE routing, shared-memory
HC mixing, GDN-only CG weight loads and early gated output projection
loads. In five alternating single-request pairs on one RTX 6000D, median
decode throughput rose from 175.53 tok/s for Gen2 to 182.74 tok/s for
Gen3. The paired speedup was 1.0407× with a 99% lower bound of 1.0395.
All five 64-token greedy outputs matched. Each generation used a fresh
paired baseline.

[Generation 4 screening](docs/qwen4-sm120-gen4-screen.md) combined shared
expert L2 prefetch with GDN tiling and projection views. Against a fresh
Gen3 baseline, median throughput rose from 182.66 to 185.49 tok/s.
The paired speedup was 1.0161× with a 99% lower bound of 1.0147, below
the required 1.0300. Gen3 remains the approved incumbent.

### Individual experimental stages

For manual diagnosis or reproduction of one measured stage:

```bash
export EVOLITH_GPUS=2
bash scripts/container.sh evolve \
  --model-path /models/qwen --output /results --rows 1,4,16,64
```

The final JSON names the run's `/results/<run-id>/manifest.json`. No CPU or
synthetic fallback is used when GPU requirements fail. No winner is also a
valid experimental outcome.

Verify a measured artifact on four GPUs. Two 32 GB cards held the weights but
did not leave enough profiled workspace/KV-cache headroom in the tested runtime:

```bash
export EVOLITH_GPUS=0,1,2,3
export EVOLITH_MEMORY=128g
export EVOLITH_CPUS=24
bash scripts/container.sh verify-model \
  --model-path /models/qwen \
  --manifest /results/<run-id>/manifest.json \
  --output /results \
  --tensor-parallel 4 \
  --proposals /results/next-proposals.json
```

An end-to-end run refuses an empty manifest, a different model/runtime, or a
changed kernel source. Successful correctness checks do **not** automatically
approve deployment: `deployment_approved` additionally requires a passing
end-to-end timing gate. Reports retain the native fallback reasons and counts.
The adapter is removed when verification ends.
Worker integration uses string-named RPCs with JSON arguments; it does not
enable vLLM's insecure callable/pickle serialization.

If no candidate passes confirmation, use `verify-model --baseline-only` with the
same manifest to measure the unmodified model and generate next-round proposals.
This never installs a candidate or reports an optimization speedup.

Feed local-model proposals into the next measured round:

```bash
export EVOLITH_GPUS=2
bash scripts/container.sh evolve \
  --model-path /models/qwen --output /results \
  --proposals /results/next-proposals.json
```

The source and model mounts are read-only; only `results/` and `cache/` are
writable. The helper exposes no network port and does not stop other services.
Existing services can still create resource contention; use idle devices.
For GPU tests, install pytest and dependencies into `cache/testdeps` offline,
then run `bash scripts/container.sh test -q /workspace/tests`.

## Measurement boundaries

- The microbenchmark uses a warm ring of eight inputs, not a universal cache
  scrub. CUDA-event time includes device idle gaps from host launches.
- Padded tensors contain NaN/noise sentinels. This detects some erroneous reads
  but does not prove memory safety; use Compute Sanitizer for broader coverage.
- The reference explicitly checks output finiteness and bytewise input
  preservation. It does not establish model-wide quality equivalence.
- End-to-end tests currently cover six serialized, short deterministic text
  generations in eager mode, not production load, full logits, long contexts,
  SLO goodput or energy.
- In `evolith.xengine`, `repeats=3` interleaved medians with `max_tier_cv <= 0.10`
  bound run-to-run dispersion on idle GPUs (with paired per-round SE lower
  confidence bounds via `compute_paired_round_stats`), `agent_replay` and
  `perf_model` provide deterministic offline cache/NNLS step-time simulators
  that do not replace live GPU verification, and `accepted` promotes an archive
  parent rather than approving production deployment.
- Model fingerprints cover config, index and shard sizes, not full weight
  contents. Treat artifacts as local trusted records, not signed attestations.
- Worker processes isolate crashes/timeouts, **not hostile code**. The trusted
  kernel template is part of the reviewed codebase; JSON cannot add imports,
  functions or arbitrary launch dimensions.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the original research blueprint.
That blueprint is aspirational, not a list of implemented capabilities.

Actual first-machine results and reproduction commands:
[2026-11-04 validation](docs/validation-2026-11-04.md),
[zstep SM120 lessons](docs/zstep-session-lessons.md), and the
[vLLM bench matrix serving standard](docs/benchmarks/vllm-bench-matrix-standard.md)
([`scripts/vllm_bench_matrix.sh`](scripts/vllm_bench_matrix.sh)).

## Read production telemetry independently

Evolith can start after inference is already running. Configure the serving
process with `XENGINE_TRACE_EVERY=100` and the Nebula Node process with
`NEBULA_TELEMETRY_DIR` pointing to an absolute private directory. Use one
writer per node and a separate directory per cluster/node. Mount that directory
read-only on the optimizer under the same file owner. No credentials, prompt
text or token IDs are needed by the optimizer. Use a trusted volume and keep
the clocks synchronized. The hashed IDs are pseudonyms, not authentication.

Inspect one replica on demand or run the same command from a scheduler.
Set the variables below to the read-only mount, Nebula model UID and deployed
XEngine Git revision. Use a fresh output path on each run.

```bash
evolith xengine-read-telemetry --root "$READ_ONLY_MOUNT" \
  --model-uid "$MODEL_UID" --replica 0 --commit "$ENGINE_SHA" \
  --minutes 60 --shadow-out shapes.jsonl
evolith xengine-calibrate-shadow --shadow-jsonl shapes.jsonl
```

Omit `--shadow-out` for a metrics-only inspection. For offline analysis, copy
the minute files and set `--as-of-ms` to the collection end time in Unix
milliseconds. Up to 1,440 minute slots are available per source. The reader
rejects incompatible revisions, conflicting samples and unknown fields. It
deduplicates overlapping rings within the latest contiguous engine epoch.
A snapshot older than two minutes at the chosen end time is unavailable.

For continuous use, export `EVOLITH_TELEMETRY_DIR="$READ_ONLY_MOUNT"` and
`EVOLITH_TELEMETRY_REPLICA=0` before starting the usual `xengine-evolve` run.
By default the task model ID is the Nebula model UID. To bind a different
name, set `EVOLITH_TELEMETRY_MODEL_MAP='{"local-model":"deployment-uid"}'`.
Select the deployment matching the task hardware and topology. These fields
are not attested by the trace.

With lineage memory enabled, each builder or repair reads the last hour.
At least eight distinct measured completions are needed for a profiling
suggestion. The configured proposer receives numeric request lengths and
retirement concurrency for one sample near p95 elapsed time. Check that this
is appropriate for the configured provider. The evidence directory records
`production-telemetry.json`. When usable, this suggestion takes precedence
over self-host traffic. Missing or incompatible telemetry leaves self-host
feedback intact. Neither source changes verification tiers or admission.
The p95 TPOT is calculated across per-request decode averages, excluding
single-token outputs. Sampled latency alone cannot identify an operator.

# Starport observation loop

Starport routes requests across single-host Nebula and XEngine instances. Run
`starport observe --after 0` in the gateway working directory and pipe its
JSONL output to `scripts/starport-plan "$archive"` on an internal Linux host
with Bash, jq 1.6+, GNU coreutils and flock. Keep one private archive per
gateway database. Each page holds at most 10,000 rows. Resume with the last
plan’s `last_id` as the exclusive cursor. Do not commit observations.

The planner retains the input and plan in a new batch directory. It rejects
gaps, duplicates, empty batches and extra fields. The export omits user IDs,
prompts, answers, API keys and network addresses. Replica IDs must be opaque.
Use a new replica ID after a hardware, engine or policy change.

The largest total observed request time among eligible models determines the
next experiment. Within a model the planner compares p95 latency at matching
power-of-two input/output token buckets and concurrency. Each replica needs
30 observations in that stratum. A gap above 10% suggests testing a 5% relative
increase to the fastest replica’s routing weight. Keep weights in Starport’s
1–1000 range and all capacity limits unchanged.

This is offline hypothesis generation. Request mix, caching and routing bias
can affect observed latencies. The plan cannot promote a policy. Evaluate on
an independent matched holdout against the approved incumbent with quality,
errors, latency and resource budgets checked before any deployment.

For unattended collection, copy both scripts into the gateway working directory
and schedule `./starport-observe "$PWD"` there. It reads the archived cursor,
skips empty exports and serializes collection with a lock. It does not modify
the serving configuration. Keep the interval long enough to gather useful
samples. Each plan compares only rows in its own page.

## Workload quality

Use `scripts/starport-quality batch.jsonl` on a single Starport workload mode.
Keep trial databases and generated fixtures separate from the gateway archive.
The analyzer checks call counts, usage, completion reasons and unique seeds.
It prioritizes failing groups by total elapsed time, then the largest cost
when all checks pass. A failed exact answer is still a failure on HTTP 200.
Pairing requires both arms, successful outcomes, and matching cache-hit flags.
The result is a screen. Check first delta and end-to-end latency separately.
Run `bash tests/starport-quality.sh` for malformed and negative controls.

## Joint offline screen

Run `scripts/starport-wave ARCHIVE RECEIPT MAX_TTFT_P95_MS MIN_INTERACTIVITY_P50 MAX_COLD_P95_MS`
on an isolated starport-eval AgentX sweep. Supply TTFT in milliseconds and
interactivity in output tokens per second. Each receipt is archived once by
content digest with its budgets and decision, including failed sweeps. Keep
raw receipts private. Maintain a separate archive for each experiment lineage.

The upper layer selects the highest measured throughput within all three budgets.
Replay this many session lanes, never copy that value into a request semaphore.
For multiple replicas use the matched strata from starport-plan and compare
affinity credits independently of weight. Check the archive for rejected
experiments before scheduling a variant.

The lower layer consumes optional per-replica XEngine deltas. A mean of at
least one rejected token per round and acceptance below 50% suggest trying a shorter draft when
supported. This is a screening heuristic. Step time sums replica work and
cannot locate individual operators. Idle KV samples cannot measure peak use.
Collect execution traces, verify EvoKernels parity and use normal XEngine
admission for operator work. Keep the other layer fixed during each trial.
Retest with independent seeds in reverse order and run full quality gates.
No plan applies configuration, grants admission or approves deployment.

The collector drains at most four pages per invocation. Each page is a
zero-error window. Any non-200 response, including client cancellation,
blocks a weight proposal for that model on that page. Unreported cache
usage blocks paired quality comparisons. Linux CI requires jq and flock.

A sweep that misses replicas, or a selected point with idle engines, records
`partial_replica_coverage` and preserves measured throughput without proposing
a policy. Without engine telemetry, coverage is known only for the whole sweep.
Affinity is screened below 90% of the theoretical hit rate. Both thresholds
are experiment heuristics and do not change promotion requirements.

## Optional counters and sampled resources

XEngine may omit the entire speculative or APC counter group. Incomplete
groups fail validation. Missing speculative data suppresses draft advice.
Missing APC counters suppress affinity screening when telemetry is present.
Per-point request counts, when supplied, must sum to the measured turn count
and name only observed replicas. A point with partial coverage is descriptive.

Append the directory created by starport-eval's `scripts/sample-engine` as
the last argument to `scripts/starport-wave` to archive sampled GPU memory,
KV occupancy, queue depth and prefill/decode step counts. Use the same isolated
replicas in the same order. The planner checks each cumulative step duration
against the sum of the receipt deltas within 0.01 ms to detect interval mixups.
The aggregate samples describe the entire sweep. They cannot establish an
instantaneous peak or attribute work to an operator. Use a fresh archive
for replay with different sampler inputs or budgets.

## Propose a follow-up from paired measurements

Run `scripts/starport-next ARCHIVE CAMPAIGN.json` after archiving whole sweeps
with sampler data through `scripts/starport-wave`. Use the campaign emitted by
starport-eval's paired-agentx, or supply the equivalent object with an ascending
unique `steps` array of allowed token budgets and a `runs` array. Each run
contains `id` (the SHA256 of the exact receipt bytes) and `settings` with
positive integer `step` and `draft` plus boolean `pressure` for the gateway's
first-token pressure signal. These are operator-supplied labels, not runtime
attestations. Use only homogeneous replica settings, a common engine version,
and the same model, workload and budgets throughout a campaign.

The command replays the archive checks in temporary storage and requires at
least two shared seeds per configuration. Missing coverage, speculative
telemetry gaps, preemption or rejected windows block proposals. It ranks
configurations by worst selected Output TPS across seeds, then mean Output TPS
and lower mean cold P95. The selected concurrency may vary per seed. The
reference is a screening observation, not a replacement for the approved
incumbent. It suggests one untried neighbor, preferring a shorter draft when
every selected point requests it, then switching first-token pressure for
replicated models, then the nearest allowed step budget. A gap is returned
when these options are exhausted. The command never starts servers, modifies
lineage, changes admission rules or grants deployment approval. Test the
suggestion with independent seeds, quality checks and the approved incumbent.

### Batch-dependent draft width

An optional sorted, unique positive integer array `batch_thresholds` enables
screening a smaller draft at high batch sizes. A run can add
`"high_batch":{"threshold":6,"tokens":2}` to settings for a draft of 3.
The threshold must be in the grid and tokens must be positive and below the
base draft length. Map the pair to XEngine's `--spec-high-batch-threshold`
and `--spec-high-batch-tokens`. Hold speculative method and backend constant.

The planner starts with the largest untried threshold reached by at least one
replica in every reference sweep. The sampled running count is a proxy for
decode batch size. It includes prefill and may miss short bursts. Verify actual
draft counters before inferring any benefit. The planner tries a one-token
reduction for static references and preserves an existing reduced width when
varying thresholds. Without a grid it retains the original search order.

### Replica and concurrency screening

For a fixed per-replica backend, opt in with a campaign field such as

```json
{"capacity":{"hardware_per_replica":"TP2-6000D","replicas":[2,3,4],"lanes":[20,24,28]}}
```

Use sorted unique positive integers. Supply one concurrency per receipt and
the same whole number of sessions per lane. The planner derives each arm's
replicas and lanes from the receipt. Its hardware label must equal the replica
count followed by `x` and the specified hardware string. Give distinct backend
builds or network topologies distinct hardware families. Labels are operator
declarations. Keep gateway limits fixed. Lanes denote offered session
concurrency, independent of gateway slots. Total work and GPU cost can vary,
so use this mode for throughput screening only.

Each combination needs the same paired seeds. A rejected run blocks the
campaign. After batch-dependent candidates, the planner tries the nearest
unmeasured replica count and then lane count, changing one axis at a time
from the reference. Without this field the original identical-workload
requirement applies.

### Pending first-output ties

For an experimental gateway using `first_token_ties`, record
`"pressure":false,"pressure_ties":true` in that arm. Omit `pressure_ties`
for other modes. The planner rejects combinations with full pressure and
tries the ordinary policy before full pressure when comparing a tie-only
reference. This label describes operator configuration. Verify that the
gateway supports and enables the option for the tested model.

Set `pressure_thresholds` to a sorted unique grid of integer percentages
from 1 to 99. Only tie-mode settings can include `pressure_at_percent`
and the value must be in the grid. The planner tries unmeasured thresholds
nearest the reference value, starting at the lowest for an unconditional
reference. These percentages describe occupied slots across ready replicas
before placement. Session concurrency is an independent workload setting.

### Speculative mixed-step budgets

For backends supporting XEngine speculative mixed prefill, opt in with
`"spec_mixed_grid":[2048,4096]`. A run with `"spec_mixed_tokens":4096`
uses `--spec-mixed-prefill --max-mixed-step-tokens 4096`. Omit the field for
the explicitly disabled control. Verify backend defaults and hold the
prefill policy, maximum chunk, coalescing delay and speculative method fixed.

Grid entries are sorted unique positive integer token limits. The planner
tries the nearest untested limit that fits the current step budget, starting
at the smallest when disabled. It also considers disabling the option before
varying other settings. A smaller step budget must still fit the current
limit. Unknown campaign fields are rejected. These are operator-supplied
labels. Mixed wall time includes other mixed work and cannot prove which
scheduling path ran. Compare output, tail latency and independent quality
checks before considering any change.

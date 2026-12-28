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

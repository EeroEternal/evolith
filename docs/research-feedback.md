# Research and XEngine experiment feedback

The [LXE library](https://github.com/lxe/inference-optimization) provides hypotheses.
Only the existing independent XEngine gates can admit a successor. The research
commands never install a patch, start a GPU run, change a budget or edit a knowledge pack.

## Find techniques and track revisions

Run from the Evolith project root.

```sh
evolith research sync
evolith research search 'H200 straggler' --limit 5
evolith research search 'graph lifetime'
```

Sync reads the public GitHub tree for LXE main. It fetches a revision-specific ZIP
when documents are missing, checks each new Markdown file against its Git blob ID
in memory, and commits the documents and snapshot together to
`.evolith/research/catalog.sqlite3`. No files from the ZIP are executed or extracted.
The report lists added, changed and removed paths. Identical revisions reuse
stored content. A partial tree, conflicting revision or bad blob fails the import.
Use `--index PATH` to separate stores. For offline imports, supply the GitHub
recursive tree JSON with `--tree PATH` and the matching GitHub ZIP with
`--bundle PATH`. Tree alone indexes paths and reuses cached content. Use
trusted inputs. An object ID checks consistency with a supplied tree and cannot
authenticate its publisher.

For continuous tracking, run the following command in the foreground. Stop with
Ctrl+C. No daemon is installed. Each poll emits one JSON report and upstream
errors go to stderr. The minimum interval is 300 seconds.

```sh
evolith research sync --interval-seconds 86400
```

Offline search matches all query terms across paths, reviewed probe descriptions
and indexed Markdown. It favors titles and metadata. Inspect the linked source for
the hardware, model, tradeoffs and failed trials. Only the eight pinned cards in
`research_catalog.py` supply reviewed guidance. Updates to an external document
do not replace the reviewed version. The proposer receives no upstream prose.
It gets at most two matching phase-specific cards ranked by observed eligible
duration and filtered by backend. A phase hint is a prompt for investigation,
not a complete engine profile.

## Inspect a candidate

The coordinator captures public diagnostic inputs before proposal. The main
XEngine loop records the forecast before local gates in
`evidence/<candidate_id>/research-plan.json` under its state directory.
The plan includes a scope fingerprint covering the frozen incumbent, deployment,
model configuration, screen tiers, repetitions and worker settings. Keep paths
and image tags immutable within an experiment. The scope does not rehash remote
weight files or certify how observations were collected.

```sh
evolith research history "$SCOPE" --archive .evolith/xengine-rsi/archive.sqlite3
```

Use the plan's `scope` value. Hardware-isolated campaigns have their own state
directory. The history command opens the existing database read-only.
Forecasts are insert-only. Screen and failure observations are appended to
candidate events. A retry condition summarizes the likely mechanism of a
failure. Execution failures and inconclusive proofs produce no performance
feedback. Existing two-strike rules still apply.

* `expected_screen_gain` is the predicted fractional change in geometric mean
  output tokens/s across public screen tiers. A prediction of 0.05 and a
  measured change of 0.02 yield `error = -0.03`, or minus three percentage
  points. The proposer sees median errors by niche over the latest 32 scoped
  forecasts. Missing forecasts, incomplete pairs, incorrect outputs and effects
  within the observed A/A range do not calibrate that median. The feedback
  includes public screens rejected solely for throughput. No hidden tier
  measurements or raw failure text are added by this feature.
* `expected_cut_us` and `theoretical_floor_us` describe the local
  `target_segment`. A scoped CTA trace lets the existing critical-path checker
  audit the claim. Supply the usual `stamps`, optional `cross_rank_links`,
  `scope` and `origin="public_screen"` in
  `baseline-cache/<scope>-cta.json`. An audit checks plausibility only. The
  system does not infer local microseconds from serving TPS.
* The fixed-work probe asks if removing the entire largest eligible phase could
  meet the target under constant tokens per step and unchanged other work.
  For step time T and gain g, the necessary cut is T × g / (1 + g).
  This bound does not apply to a change in algorithmic token yield.

## Run offline counter-experiments

```sh
evolith research schema
evolith research diagnose observations.json
```

Provide public evidence from the coordinator. Each input has a scope,
an evidence SHA-256, a declared origin and at least one of these observations.
The tool checks structure and matching identifiers. The collector must check
raw file digests, clock alignment, reference comparability and trial independence.

| Field | Inputs and interpretation |
|---|---|
| `aa` | At least three ordered pairs of independent incumbent runs under the same scope. Use public screen geomean output TPS for each run. The largest absolute second/first change describes observed variation only. |
| `collective` | One matched collective, aligned entry and exit in ns for every rank, per-rank clock error bound, and a reference measured with the same payload, topology and operation. Compare arrival spread with excess time after the last arrival. Overlapping uncertainty ranges give an unresolved result. Neither duration alone proves communication or expert imbalance. |
| `sequential_speculation` | Measured serial draft and verify times in microseconds, ordinary decode cost per token and maximum tokens emitted. The ideal all-accepted cost is a bound at those costs. Overlapping execution requires a different model. |

To use observations in a subsequent generation, place the **input** file at
`baseline-cache/<scope>-diagnostics.json`. Use the scoped XEngine state directory.
Only matching public data can inform proposals. A mismatched rank count,
synthetic origin or invalid input produces a gap. Keep synthetic diagnostics
separate from real evidence. No command turns diagnostic results into admission.

### Replay low-cost counter-experiments

Run `evolith research diagnose observations.json --target-gain 0.03` for a
3% throughput target. Each public forecast also records applicable checks in
`research-plan.json` under `counter_experiments`. They use the task's current
target, the proposal's screen forecast when available and scoped observations.
They do not dispatch GPU work or change admission thresholds.

- **Arrival skew** compares aligned entry times. Moving the last arrival up
  to the runner-up bounds the entry cut from advancing one rank. The bounds
  include twice the per-clock error. A zero lower bound leaves the responsible
  rank unresolved. Earlier entry does not guarantee earlier step completion.
- **Post-arrival excess** compares the last exit minus the last entry with
  matched collective time. Inspect the last exit ranks separately. This
  cannot identify the network, a particular kernel or expert imbalance as
  the cause. Overlapping uncertainty intervals require better observations.
- **A/A variation** checks resolution against observed fluctuations. A
  forecast outside the observed range still needs independent paired runs.
- **Serial speculation and fixed work** test idealized cost ceilings. A
  below-target result applies only to the stated assumptions.

For an eight-rank DeepSeek-V4.1 run on RTX 6000D, supply eight aligned
windows from the same collective. A TPS table alone cannot identify a late
rank. Changing the image or the incumbent changes the evidence scope.

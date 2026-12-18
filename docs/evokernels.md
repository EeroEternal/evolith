# EvoKernels and SM120 source evolution

EvoKernels 0.2.1 hosts the SM120 operator sources from XEngine
`d25cfd58ebf1122b942fe3ec723d7cb0c1bf741c`. The wheel-enabled XEngine
revision is `455a710e7416ecedfbda634c6a268584efe4b2af`. SM120 workers
import `evokernels.sm120` from the offline wheel. The worker distribution
excludes the local SM120 sources, which remain available for static checks
and isolated source evolution.

Evolith checks the template wheel checksum and freezes the candidate
operators into a deterministic wheel with an updated RECORD and SHA-256.
The GPU container installs that artifact offline before execution. Operator
changes require a cold restart. Running services are unchanged.

## Verify a baseline

From an Evolith environment with sibling checkouts at matching revisions, run

```sh
evolith evokernels-check ../EvoKernels ../XEngine
```

The command compares file inventories, checks reversible engine naming and
prints per-file SHA-256 values for the normalized SM120 tree. A mismatch stops
the check. Scope excludes engine runtime policy, wheel-only helpers, JIT caches,
driver versions, third-party packages and GPU execution.

## Automatic campaigns

Use a clean library checkout matching the frozen upstream revision. Run from
the configured coordinator with the usual offline GPU runtime, workload and
resource budget settings. For an initial local proposal with no remote screen,
use

```sh
EVOLITH_EVOKERNELS_REPO="$(realpath ../EvoKernels)" \
  evolith xengine-evolve --source ../XEngine --baseline-sha 455a710e7416ecedfbda634c6a268584efe4b2af \
  --campaign auto --generations 1 --propose-only
```

For a measured campaign use the same environment variable with the normal
`xengine-evolve` invocation and a matching SM120 hardware profile. The coordinator
records `evokernels-baseline.json` with the base hashes and parent ID. A
mismatched backend or source tree stops the campaign before proposal.
Archived accepted patches are replayed on the frozen base. The current
incumbent, workload observations, acceptance rules and resource budgets still
govern the search. Keep the base checkout fixed during a campaign.

## Submit a library experiment

In a separate library worktree based on the current incumbent, edit existing
SM120 sources. Include all dependent edits. From Evolith, run

```sh
git -C ../EvoKernels-trial diff --full-index HEAD > trial.patch
evolith xengine-submit --source ../XEngine --baseline-sha 455a710e7416ecedfbda634c6a268584efe4b2af \
  --patch trial.patch --hypothesis "$HYPOTHESIS" --propose-only
```

Set `HYPOTHESIS` to the mechanism suggested by the measured bottleneck.
The proposer preserves the original diff as `submitted.evokernels.patch`,
checks each full preimage blob ID against the isolated candidate, translates
paths and identifiers, and runs the normal engine pipeline. Edits outside
the SM120 tree, renames, additions, deletions, binary patches and mode changes
are unsupported by the library bridge. Submit engine-dependent work through
the native xengine path. Never discard dependencies to make a change portable.

## Review an accepted result

The XEngine receipt is authoritative. For portable SM120 changes
the export also writes `candidate.evokernels.patch` and `evokernels.json`
with the patch digests and `review_required` status. For mixed or unsupported
changes it records the reason without exporting a partial library patch.
Apply successive patches in lineage order in an isolated library worktree
and rerun the parity check against the corresponding accepted engine branch.
The receipt alone does not authorize publication or deployment.

Run the library's intranet Linux CI, then the GPU smoke script inside the
compatible offline container. Verify the actual target workload separately,
including output TPS, TPOT and TTFT. Synthetic checks do not establish a
speedup or full operator coverage.

# EvoKernels and multi-backend operator source evolution

EvoKernels hosts self-contained L1 operator sources projected into isolated
XEngine workspaces across supported hardware backends (`sm120`, `sm90`,
`sm100`, `dcu`, `ascend`, `sail`):

- Library path: `src/evokernels/<backend>/`
- XEngine projection: `worker/xengine_worker/kernels_<backend>/`
- Wheel package: `evokernels/<backend>/`

EvoKernels 0.2.1 hosts the SM120 operator sources from XEngine
`d25cfd58ebf1122b942fe3ec723d7cb0c1bf741c`. The wheel-enabled XEngine
revision is `c8986c3d3b8a343c614e4dc2797624263cf97c19`. Workers import
`evokernels.<backend>` from the offline wheel when pinned.

Evolith checks the template wheel checksum and freezes the candidate
operators (including controlled new operator files under whitelisted paths)
into a deterministic wheel with an updated RECORD and SHA-256. The offline
container installs that artifact before execution on both NVIDIA and
non-NVIDIA backends whenever a pinned wheel is present. Operator changes
require a cold restart. Running services are unchanged.

## Verify a baseline

From an Evolith environment with sibling checkouts at matching revisions, run

```sh
evolith evokernels-check ../EvoKernels ../XEngine --backend sm120
# or verify all present backends at once:
evolith evokernels-check ../EvoKernels ../XEngine --backend auto
```

The command compares file inventories, checks reversible engine naming and
prints per-file SHA-256 values for the normalized backend tree(s). A mismatch
stops the check. Scope excludes engine runtime policy, wheel-only helpers, JIT
caches, driver versions, third-party packages and GPU execution.

### Identify the exact baseline artifacts

Use `evolith evokernels-check ../EvoKernels ../XEngine --backend sm120 --identity`
to include the library project version, both Git HEADs when available, the
verified template wheel SHA-256 and the SHA-256 of the wheel that freezing
the baseline would produce. This read-only operation also lists operator
entries added or replaced across the entire wheel, excluding generated RECORD
metadata. The selected backend limits the source parity check. The projection
covers all backends packaged in the wheel.

A library release and the pinned worker package can have different version
numbers even when selected sources match. Conversely, two wheels with the
same version can have different digests. Use the per-file hashes to identify
the inspected source and the projected digest to identify the baseline build.
Git HEAD alone does not identify uncommitted edits. A null wheel denotes a
source-only checkout. These fields do not certify installation, runtime
compatibility, or speedup. Verify the executed candidate separately.

### Trace a frozen candidate

The candidate evidence directory contains `frozen-run.json`. It links the
pinned XEngine commit, parent, patch, gate contract and both archive digests
to the SHA-256 of each embedded wheel. A null wheel entry denotes a source-only
archive. A null `evokernels` section means the workspace did not report wheel
identities. The model ID digest and configured hardware topology describe the
requested experiment. They do not attest model weights or observed hardware.

Resume checks the record against the candidate database and the active research
scope before remote work. Restore the original configuration if the scope has
changed (including host, devices, image or model directory), or start a new
candidate. Older rows without a record retain their existing resume checks.

## Automatic campaigns

Use a clean library checkout matching the frozen upstream revision. Run from
the configured coordinator with the usual offline GPU/NPU/DCU runtime, workload
and resource budget settings. For an initial local proposal with no remote
screen, use

```sh
EVOLITH_EVOKERNELS_REPO="$(realpath ../EvoKernels)" \
  evolith xengine-evolve --source ../XEngine --baseline-sha c8986c3d3b8a343c614e4dc2797624263cf97c19 \
  --campaign auto --generations 1 --propose-only
```

For a measured campaign use the same environment variable with the normal
`xengine-evolve` invocation and a matching hardware profile (`kernel_backend_dir`
determines the projected EvoKernels backend). The coordinator records
`evokernels-baseline.json` with these identities, the backend name, base hashes and parent ID. A
mismatched backend or source tree stops the campaign before proposal.
Archived accepted patches are replayed on the frozen base. The current
incumbent, workload observations, acceptance rules and resource budgets still
govern the search. Keep the base checkout fixed during a campaign.

## Submit a library experiment

In a separate library worktree based on the current incumbent, edit existing
backend operator sources or add self-contained new operator files under
whitelisted locations (backend root `<name>.py`, `primitives/<name>.py`, or
`csrc/<name>.<allowed_ext>`; SAIL also supports `csrc/kernels/<name>.<allowed_ext>`).
Include all dependent edits. If adding a new untracked operator file, register its
intent-to-add with `git add -N` before generating the diff so it is not omitted:

```sh
git -C ../EvoKernels-trial add -N -- src/evokernels/<backend>/<new_op>.py
git -C ../EvoKernels-trial diff --full-index HEAD > trial.patch
evolith xengine-submit --source ../XEngine --baseline-sha c8986c3d3b8a343c614e4dc2797624263cf97c19 \
  --hw-profile <profile> --patch trial.patch --hypothesis "$HYPOTHESIS" --propose-only
```

Set `HYPOTHESIS` to the mechanism suggested by the measured bottleneck.
The proposer preserves the original diff as `submitted.evokernels.patch`,
checks each full preimage blob ID (or non-existence for new files) against the
isolated candidate, translates paths and identifiers, and runs the normal
engine pipeline. Edits outside a single backend tree, deletions, renames,
copies, empty new files, binary patches and non-`100644` mode changes remain
unsupported by the library bridge. Submit engine-dependent work through the
native xengine path. Never discard dependencies to make a change portable.

## Review an accepted result

The XEngine receipt is authoritative. For portable single-backend operator
changes the export also writes `candidate.evokernels.patch` and
`evokernels.json` with the backend name, added files list, patch digests and
`review_required` status. For mixed or unsupported changes it records the
reason without exporting a partial library patch. Apply successive patches in
lineage order in an isolated library worktree and rerun the parity check
against the corresponding accepted engine branch. The receipt alone does not
authorize publication or deployment.

Run the library's intranet Linux CI, then the GPU smoke script inside the
compatible offline container. Verify the actual target workload separately,
including output TPS, TPOT and TTFT. Synthetic checks do not establish a
speedup or full operator coverage.

## Single-GPU SM120 Megakernel Reuse Audit

For the operator-by-operator L1/L2 boundary audit of `src/evolith/lab/qwen4_megakernel*`
and migration prerequisites into `EvoKernels`, see
[docs/megakernel_evokernels_audit.md](megakernel_evokernels_audit.md).

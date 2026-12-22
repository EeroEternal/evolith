# Evolith's governing principle

Evolith is intended to be a self-evolving inference optimizer, not a collection
of manually chosen kernel optimizations. Let measured workload observations
choose targets and let archived outcomes guide subsequent experiments. Do not
hardcode a currently frequent shape as the permanent optimization objective.

Correctness, independent measurement, admission rules, resource budgets and
fail-stop behavior are trusted infrastructure, not agent-editable rewards.
Never weaken them to obtain a winner. Microbenchmark wins are not deployment
approval. Compare a proposed successor against the current approved incumbent,
not just the original native implementation.

Keep capability boundaries explicit. An unsupported bottleneck is a capability
gap, not a successful optimization. Parameter search is not arbitrary source
evolution; partial operator observation is not a whole-engine profile.

Keep synthetic demos separate from real measurements. Preserve failed trials
and append-only lineage. Never cache outputs or mutate inputs to pass a gate.
Do not modify existing services or publish changes without user authorization.

All CI runs exclusively on intranet Linux via `./scripts/ci_linux.sh` (either
executed directly in-place on an intranet Linux machine, or dispatched over
`rsync + ssh` using `~/.config/evolith/ci_linux.env` or gitignored
`.ci_linux.env`; never commit private host IPs, ports, or filesystem paths). Do
not run CI locally on macOS, and never use, create, or enable GitHub Actions CI
(`.github/workflows/`, `gh workflow run`). GPU validation requires the
documented offline container and compatible hardware. Follow README measurement
limits.

## Default Engineering Ratchet (Agent-Native / pstack)

- **Correction → Deterministic Check**: When fixing a recurring bug or review
  finding, harden in strict priority order: (1) API/type signature making the
  illegal state unrepresentable → (2) `<1s` static/AST boundary guard with
  3-part actionable fix guidance (`[Rule-ID] rule | why | Fix: ...`) → (3)
  property/formal/runtime invariant test → (4) prose in `AGENTS.md` only as a
  last resort.
- **Paved Path & Gardening**: Keep one canonical implementation path per
  concern. Delete superseded tracks instead of leaving dual-track examples for
  agents to imitate; keep synthetic demos isolated from real-measurement
  packages (`tests/test_architecture_boundaries.py`).
- **Zero Escape Hatches & Zero Workaround Comments**: Never silence checks with
  `# noqa`, `# type: ignore`, `#[allow(...)]`, `.unwrap()`, or apologetic
  `# HACK` / `# WORKAROUND` comments. Reserve comments strictly for non-obvious
  hardware, ABI, or mathematical invariants.
- **Verify by Artifact**: Prove changes with deterministic verification outputs
  (`./scripts/ci_linux.sh --quiet`, Z3/PBT/execution-evidence receipts), not
  diff inspection alone. For complex refactors, gardening, or adversarial
  review, load `.agents/skills/pstack-engineering/SKILL.md`.
- **XEngine promotion**: Evolve only against XEngine. Emit candidate.xengine.patch
  for accepted changes and create an isolated evolith/accepted-<id> branch by
  default. EVOLITH_AUTO_SYNC_ENGINES=0 disables branch creation. Never push
  or publish without authorization.
- **EvoKernels operator strategy**: When optimizing compute, quantization, or
  collective operators, always evaluate `EvoKernels` as the canonical L1
  operator library rather than duplicating or drifting operator implementations
  inside `XEngine`. Keep self-contained L1 kernels in `EvoKernels` and
  engine-coupled scheduling, CUDA Graph, or KV-cache orchestration in `XEngine`
  (never drop required engine dependencies to force portability). Verify source
  parity with `evolith evokernels-check` and wire `EVOLITH_EVOKERNELS_REPO` on
  supported backends; admission remains authoritative in `Evolith` + `XEngine`,
  and accepted portable operator edits emit `candidate.evokernels.patch` for
  review before upstreaming into `EvoKernels` (see `docs/evokernels.md`).

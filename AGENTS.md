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
- **Dual-Engine Promotion (`zstep` ↔ `XEngine`)**: Evolith evolves against the
  canonical `zstep` engine, automatically emits paired `candidate.zstep.patch`
  and `candidate.xengine.patch` receipts for every `ACCEPTED` winner, and has
  `EVOLITH_AUTO_SYNC_ENGINES=1` **enabled by default** (auto-discovering sibling
  `../XEngine` or `EVOLITH_XENGINE_REPO`) to immediately create isolated
  `evolith/accepted-<id>` worktree branches in both repos without touching
  active working trees or `main` (opt out via `EVOLITH_AUTO_SYNC_ENGINES=0`).
  Use `evolith zstep-sync-engines` (`--mode promote-candidate`, `sync-rev`, or
  `check-drift`) to keep `zstep` and `XEngine` synchronized without drift.

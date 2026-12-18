---
name: pstack-engineering
description: >-
  Agent-Native engineering workflow adapted from Lauren Tan's pstack for Evolith.
  Use when designing APIs/module boundaries (/architect), assessing caller impact
  (/blast-radius), turning a bug or review comment into a deterministic check
  (/ratchet), pruning dual-track debt or apologetic comments (/garden, /no-comments),
  or running adversarial read-only review (/interrogate).
---

# Evolith Agent-Native Engineering Playbook (`pstack`)

Build trust into **codebase structure, types, static checks, and verification artifacts** — never rely on longer prose or manual discipline.

## 1. The Ratchet Loop (`/ratchet`: Correction → Deterministic Check)

Whenever a bug, candidate failure, or review finding occurs, climb **top-down** and stop at the highest layer that can enforce it deterministically:

1. **API / Type Signature**: Make the illegal state unrepresentable (strong Pydantic / dataclass contracts, frozen anchors, typed enums instead of loose `dict[str, Any]` or raw strings).
2. **`<1s` Static / AST Guard**: Encode the invariant in `tests/test_architecture_boundaries.py` or `src/evolith/xengine/redteam.py` using the mandatory 3-part actionable format:
   `[Rule-ID] <violated invariant> | <why it breaks correctness/perf> | Fix: <exact canonical API or module>`.
3. **Property / Formal / Runtime Invariant**: Add a Hypothesis PBT (`tests/test_xengine_hypothesis_pbt.py`), Z3 SMT proof (`src/evolith/xengine/formal_verifier.py`), or fail-closed gate with an explicit negative control.
4. **Prose (`AGENTS.md`)**: Last resort only, when none of layers 1–3 can express the constraint.

## 2. Design First (`/architect`) & Impact Map (`/blast-radius`)

Before writing implementation code:
- **Check Paved Path & Layering**:
  `core` → `{hardware, model_families}` → `lab` → `targets` → `cli*`
  `core` → `xengine` → `workbench` → `cli*`
  Synthetic demos (`controller`, `planes`, `verifiers`, `cli_demo`) are strictly isolated from production packages (`[Evolith-Arch-02]`).
- **Blast Radius**: Search all callers of modified contracts across `src/evolith/` and `tests/` before changing signatures. Preserve append-only lineage schemas and fail-closed admission gates (`AGENTS.md`).

## 3. Codebase Gardening & Comment Hygiene (`/garden` & `/no-comments`)

Because coding agents imitate existing repository patterns:
- **One Way to Do Things**: When introducing a cleaner abstraction, migrate or delete the superseded path in the same change (or immediately follow up) — never leave dual-track examples.
- **Zero Escape Hatches**: Never add `# noqa`, `# type: ignore`, `#[allow(...)]`, or `.unwrap()` to silence a check; fix the root cause.
- **Zero Apologetic Comments**: Never write `# HACK`, `# WORKAROUND`, `# temporary fix`, `# kludge`, or defensive essays rationalizing a shortcut (enforced by `[Evolith-Slop-01]` and `[RT-SLOP-01]`). Keep comments strictly for non-obvious hardware, ABI, or mathematical invariants.

## 4. Adversarial Read-Only Review (`/interrogate`)

Before finalizing non-trivial changes, adopt a read-only critic mindset (Generator != Critic):
- Audit the 7 cross-boundary classes: `indices_offsets`, `value_ranges`, `overwrite_war`, `execution_context`, `async_lifetime`, `aliases_views`, `initial_values`.
- Check for negative controls: prove that a synthetic violation *fails* your new gate/test, and historical accepted baselines still pass.

## 5. Verify by Artifact (`/verify-artifact`)

- **Intranet Linux CI Only**: Run `./scripts/ci_linux.sh --quiet` on intranet Linux (never run CI locally on macOS; never create or enable GitHub Actions).
- **Evidence Over Diffs**: Report concrete verification artifacts (CI pass summary, Z3/PBT verdicts, holdout cold-validation JSON receipts) and keep capability boundaries explicit.

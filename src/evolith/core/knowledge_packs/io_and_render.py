"""Git-Tracked Structured Knowledge Capsules (`knowledge_packs/`).

Provides the single canonical repository-resident store for verified Ring-2
`DistilledFact` capsules (`facts.jsonl`), Ring-1 `DeclarativeGuardSpec`
contracts (`guards.json`), and read-only generated `benchmark_priors.json`
derived strictly from SHA-256-verified raw `EvalithReceiptV1` files and the
append-only hash-chained Promotion Ledger (`ledger/promotions.jsonl`).

Core principle:
    Knowledge packs only *record* adjudication outcomes; they never *decide* them.
"""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Sequence
from pathlib import Path

from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    DistilledGuardRegistry,
    load_distilled_guards,
    save_distilled_guards,
)
from evolith.core.knowledge import (
    DistilledFact,
    InvalidationFingerprint,
    _canonical_arch_family,
    _format_fact_lines,
    _select_and_format_facts,
)
from evolith.core.knowledge_packs.priors import (
    _PACK_DIR_BY_CANONICAL_ARCH,
    BENCHMARK_PRIORS_FILENAME,
    FACTS_JSONL_FILENAME,
    GUARDS_JSON_FILENAME,
    KNOWLEDGE_PACKS_DIRNAME,
    BenchmarkPriorRun,
    HardwareBenchmarkPriors,
    rebuild_benchmark_priors,
)
from evolith.core.promotion_ledger import (
    PRIOR_SCENARIO_SPECS,
)


def resolve_pack_dir_name(gpu_arch: str) -> str:
    canon = _canonical_arch_family(gpu_arch)
    return _PACK_DIR_BY_CANONICAL_ARCH.get(canon, canon or "generic")


def discover_knowledge_pack_dirs(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[Path, ...]:
    """Return sorted `<project_root>/knowledge_packs/<pack_id>` directories matching `hardware_arch`."""
    root = project_root / KNOWLEDGE_PACKS_DIRNAME
    if not root.is_dir():
        return ()
    all_dirs = tuple(sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")))
    if not hardware_arch:
        return all_dirs
    target_canon = _canonical_arch_family(hardware_arch)
    matched: list[Path] = []
    for d in all_dirs:
        if d.name == "common" or _canonical_arch_family(d.name) == target_canon:
            matched.append(d)
    return tuple(matched)


def load_knowledge_pack_facts(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[DistilledFact, ...]:
    """Load all `DistilledFact` capsules from matching `knowledge_packs/*/facts.jsonl` files."""
    by_id: dict[str, DistilledFact] = {}
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        facts_path = pack_dir / FACTS_JSONL_FILENAME
        if not facts_path.is_file():
            continue
        for raw_line in facts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            fact = DistilledFact.model_validate_json(line)
            by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[k] for k in sorted(by_id))


def load_knowledge_pack_guards(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
) -> tuple[DeclarativeGuardSpec, ...]:
    """Load all `DeclarativeGuardSpec` contracts from matching `knowledge_packs/*/guards.json` files."""
    by_id: dict[str, DeclarativeGuardSpec] = {}
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        guards_path = pack_dir / GUARDS_JSON_FILENAME
        if not guards_path.is_file():
            continue
        reg = load_distilled_guards(guards_path)
        for guard in reg.guards:
            if guard.applies_to_arch(hardware_arch):
                by_id.setdefault(guard.rule_id, guard)
    return tuple(by_id[k] for k in sorted(by_id))


def _normalize_model_id(raw: str | None) -> str:
    clean = (raw or "").strip().lower()
    return clean.rsplit("/", 1)[-1] if clean else ""


def load_knowledge_pack_benchmark_priors(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    model_family: str | None = None,
    model: str | None = None,
) -> tuple[HardwareBenchmarkPriors, ...]:
    """Load and cryptographically verify `HardwareBenchmarkPriors` before runtime consumption."""
    priors_list: list[HardwareBenchmarkPriors] = []
    norm_mf = (model_family or "").strip().lower()
    norm_model = _normalize_model_id(model)
    for pack_dir in discover_knowledge_pack_dirs(project_root, hardware_arch=hardware_arch):
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        if not priors_path.is_file():
            continue
        verified_priors, errs = rebuild_benchmark_priors(pack_dir, check=True)
        if errs or verified_priors is None:
            raise ValueError(
                f"[Evolith-KDG-15] Refusing to consume unverified `{pack_dir.name}/{BENCHMARK_PRIORS_FILENAME}` "
                f"at runtime: {'; '.join(errs)}"
            )
        if (
            norm_mf
            and verified_priors.model_family.strip()
            and verified_priors.model_family.strip().lower() != norm_mf
        ):
            continue
        priors_list.append(verified_priors)
    if norm_model:
        exact = [p for p in priors_list if _normalize_model_id(p.model) == norm_model]
        if exact:
            return tuple(exact)
    return tuple(priors_list)


def _format_prior_run_metrics(metrics: dict[str, float | int]) -> str:
    parts: list[str] = []
    for prefix, _ in PRIOR_SCENARIO_SPECS:
        val = metrics.get(f"{prefix}_tps")
        if isinstance(val, (int, float)):
            parts.append(f"{prefix.upper()}={float(val):.1f}")
    if not parts:
        for key in sorted(metrics)[:6]:
            parts.append(f"{key}={metrics[key]}")
    return ", ".join(parts)


def _format_prior_run_parts(run: BenchmarkPriorRun) -> tuple[str, str]:
    role = (
        f"INCUMBENT|{run.approval_state.value}"
        if run.is_incumbent
        else (
            "EXTERNAL_REF" if run.engine not in {"xengine", "zstep"} else run.approval_state.value
        )
    )
    metric_str = _format_prior_run_metrics(run.metrics)
    core = (
        f"  * [{role}] `{run.run_key}` (`run_id={run.run_id}`, gates={run.gates_passed}): "
        f"{metric_str} tok/s"
    )
    cfg_tail = f" | {run.config_summary}" if run.config_summary else ""
    return core, cfg_tail


def render_benchmark_priors_section(
    project_root: Path,
    *,
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    model_family: str | None = None,
    model: str | None = None,
    max_chars: int = 1600,
) -> str:
    """Render APC-deterministic single-run benchmark priors for the RSI proposer prompt."""
    if max_chars <= 0:
        return ""
    priors_tuple = load_knowledge_pack_benchmark_priors(
        project_root,
        hardware_arch=hardware_arch,
        model_family=model_family,
        model=model,
    )
    if not priors_tuple:
        return ""

    title = "[Verified Single-Run Hardware Benchmark Priors (`knowledge_packs/*/benchmark_priors.json`)]"
    if len(title) > max_chars:
        return ""

    pack_specs: list[tuple[str, list[tuple[str, str]], list[tuple[str, str]]]] = []
    for priors in priors_tuple:
        topo_note = ""
        if active_fingerprint is not None:
            a_topo = active_fingerprint.topology_key.strip().lower()
            p_topo = priors.topology_key.strip().lower()
            if a_topo and p_topo and a_topo != p_topo:
                topo_note = f" [TOPOLOGY_NOTE: prior={p_topo}, active={a_topo}]"
        hdr = (
            f"- Target `{priors.gpu_arch}`"
            + (f" (`{priors.soc}`)" if priors.soc else "")
            + (f" topo=`{priors.topology_key}`" if priors.topology_key else "")
            + (
                f" model=`{priors.model or priors.model_family}`"
                if (priors.model or priors.model_family)
                else ""
            )
            + topo_note
        )
        ordered_runs = sorted(
            priors.runs,
            key=lambda r: (
                0 if r.is_incumbent else (1 if r.engine not in {"xengine", "zstep"} else 2)
            ),
        )
        essentials: list[tuple[str, str]] = []
        secondaries: list[tuple[str, str]] = []
        for run in ordered_runs:
            parts = _format_prior_run_parts(run)
            if run.is_incumbent or run.engine not in {"xengine", "zstep"}:
                essentials.append(parts)
            else:
                secondaries.append(parts)
        if not essentials and secondaries:
            essentials.append(secondaries.pop(0))
        pack_specs.append((hdr, essentials, secondaries))

    remaining_essential_bytes = sum(
        (len(hdr) + 1 + sum(len(core) + 1 for core, _ in essentials))
        for hdr, essentials, _ in pack_specs
        if essentials
    )

    used = len(title)
    pack_blocks: list[tuple[str, list[str], list[tuple[str, str]]]] = []
    for hdr, essentials, secondaries in pack_specs:
        if not essentials:
            continue
        remaining_essential_bytes -= len(hdr) + 1
        if used + len(hdr) + 1 > max_chars:
            break
        used += len(hdr) + 1
        rendered_bullets: list[str] = []
        for core, cfg_tail in essentials:
            remaining_essential_bytes -= len(core) + 1
            if used + len(core) + 1 > max_chars:
                break
            avail_tail = max_chars - (used + len(core) + 1) - max(0, remaining_essential_bytes)
            if cfg_tail and len(cfg_tail) <= avail_tail:
                bullet = core + cfg_tail
            elif cfg_tail and avail_tail >= 16:
                bullet = core + cfg_tail[: avail_tail - 3].rstrip() + "..."
            else:
                bullet = core
            rendered_bullets.append(bullet)
            used += len(bullet) + 1
        if rendered_bullets:
            pack_blocks.append((hdr, rendered_bullets, secondaries))
        else:
            used -= len(hdr) + 1

    # Pass 2: Append secondary historical trials with any remaining character budget.
    for _, rendered_bullets, secondaries in pack_blocks:
        for core, cfg_tail in secondaries:
            bullet = core + cfg_tail
            if used + len(bullet) + 1 > max_chars:
                break
            rendered_bullets.append(bullet)
            used += len(bullet) + 1

    if not pack_blocks:
        return ""
    lines = [title]
    for hdr, rendered_bullets, _ in pack_blocks:
        lines.append(hdr)
        lines.extend(rendered_bullets)
    return "\n".join(lines)


def render_knowledge_packs_with_ids(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 4500,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> tuple[str, tuple[str, ...]]:
    """Render APC-deterministic Git-tracked capsules and return `(rendered_text, injected_fact_ids)`."""
    if max_chars <= 0:
        return "", ()
    facts = load_knowledge_pack_facts(project_root, hardware_arch=hardware_arch)
    if not facts:
        return "", ()
    eff_fp = active_fingerprint
    if eff_fp is None and hardware_arch:
        eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
    header = "[Verified Hardware & Engine Knowledge Capsules (`knowledge_packs/`)]\n"
    bullet_budget = max_chars - len(header)
    if bullet_budget <= 0:
        return "", ()
    bullets, injected_ids = _select_and_format_facts(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=bullet_budget,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    if not bullets:
        return "", ()
    return (
        header + "\n".join(bullets),
        injected_ids,
    )


def render_knowledge_packs_section(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 4500,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> str:
    """Render APC-deterministic Git-tracked knowledge capsules scoped by `allowed_roots` & `hardware_arch`."""
    section, _ = render_knowledge_packs_with_ids(
        project_root,
        allowed_roots=allowed_roots,
        hardware_arch=hardware_arch,
        active_fingerprint=active_fingerprint,
        max_chars=max_chars,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    return section


def render_knowledge_packs_markdown(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
) -> str:
    """Render a human-readable Markdown view of `knowledge_packs/` on demand (`xengine-memory --markdown`)."""
    facts = load_knowledge_pack_facts(project_root, hardware_arch=hardware_arch)
    guards = load_knowledge_pack_guards(project_root, hardware_arch=hardware_arch)
    eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch) if hardware_arch else None
    bullets = _format_fact_lines(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=100_000,
    )
    lines: list[str] = ["# Evolith Verified Knowledge Capsules"]
    if bullets:
        lines.extend(["", "## Distilled Facts (`facts.jsonl`)", "", *bullets])
    if guards:
        lines.extend(["", "## Active Declarative Static Guards (`guards.json`)", ""])
        for g in guards:
            arch_tag = f" (`{g.gpu_arch}`)" if g.gpu_arch else ""
            lines.append(
                f"- **`{g.rule_id}`**{arch_tag} [{g.category}]: {g.violated_invariant} -> Fix: {g.canonical_fix}"
            )
    priors_md = render_benchmark_priors_section(
        project_root,
        hardware_arch=hardware_arch,
        active_fingerprint=eff_fp,
        max_chars=100_000,
    )
    if priors_md:
        lines.extend(
            ["", "## Single-Run Benchmark Priors (`benchmark_priors.json`)", "", priors_md]
        )
    return "\n".join(lines) + "\n"


def prune_superseded_facts_for_guards(
    facts: Sequence[DistilledFact],
    guards: Sequence[DeclarativeGuardSpec],
) -> tuple[list[DistilledFact], list[str]]:
    """Drop Ring-2 facts already enforced by promoted Ring-1 guards (`supersedes_fact_subjects`, exact or glob)."""
    superseded_ids = {g.rule_id for g in guards}
    superseded_patterns = tuple(
        subj.strip() for g in guards for subj in g.supersedes_fact_subjects if subj.strip()
    )
    kept: list[DistilledFact] = []
    pruned_ids: list[str] = []
    for fact in facts:
        subj = fact.subject_key.strip()
        if (fact.superseded_by_guard_id and fact.superseded_by_guard_id in superseded_ids) or any(
            fnmatch.fnmatchcase(subj, pat) for pat in superseded_patterns
        ):
            pruned_ids.append(fact.fact_id)
            continue
        kept.append(fact)
    return kept, pruned_ids


def export_facts_to_knowledge_pack(
    facts: Sequence[DistilledFact],
    pack_dir: Path,
    *,
    active_guards: Sequence[DeclarativeGuardSpec] = (),
    replace_existing: bool = False,
) -> Path:
    """Merge (or replace), apply subtractive guard GC, and atomically write `facts` sorted by `fact_id`."""
    facts_path = pack_dir / FACTS_JSONL_FILENAME
    by_id: dict[str, DistilledFact] = {}
    if not replace_existing and facts_path.is_file():
        for raw_line in facts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                existing = DistilledFact.model_validate_json(line)
                by_id[existing.fact_id] = existing
    for fact in facts:
        validated = DistilledFact.model_validate(fact.model_dump(mode="json"))
        by_id[validated.fact_id] = validated

    merged = [by_id[k] for k in sorted(by_id)]
    guards_to_apply: list[DeclarativeGuardSpec] = list(active_guards)
    local_guards_path = pack_dir / GUARDS_JSON_FILENAME
    if not guards_to_apply and local_guards_path.is_file():
        guards_to_apply = list(load_distilled_guards(local_guards_path).guards)
    if guards_to_apply:
        merged, _ = prune_superseded_facts_for_guards(merged, guards_to_apply)

    pack_dir.mkdir(parents=True, exist_ok=True)
    serialized_lines = [
        json.dumps(item.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for item in merged
    ]
    tmp_path = facts_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text(
        ("\n".join(serialized_lines) + "\n") if serialized_lines else "",
        encoding="utf-8",
    )
    tmp_path.replace(facts_path)
    return facts_path


def export_guards_to_knowledge_pack(
    guards: Sequence[DeclarativeGuardSpec],
    pack_dir: Path,
    *,
    replace_existing: bool = False,
) -> Path:
    """Merge (or replace) and atomically write `guards` sorted by `rule_id` into `<pack_dir>/guards.json`."""
    guards_path = pack_dir / GUARDS_JSON_FILENAME
    by_id: dict[str, DeclarativeGuardSpec] = {}
    if not replace_existing and guards_path.is_file():
        for g in load_distilled_guards(guards_path).guards:
            by_id[g.rule_id] = g
    for g in guards:
        by_id[g.rule_id] = g
    ordered = tuple(by_id[k] for k in sorted(by_id))
    save_distilled_guards(DistilledGuardRegistry(guards=ordered), guards_path)
    return guards_path

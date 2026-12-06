"""Git-Tracked Structured Knowledge Capsules (`knowledge_packs/`).

Provides the single canonical repository-resident store for verified Ring-2
`DistilledFact` capsules (`facts.jsonl`) and Ring-1 `DeclarativeGuardSpec`
contracts (`guards.json`), replacing handwritten `memory/facts/*.md` prose cards:

1. **APC-Deterministic Layout**: `facts.jsonl` stores one `DistilledFact` per line
   sorted strictly by `fact_id` (no wall-clock timestamps or monotonically incrementing
   epoch counters in rendered prompt text), ensuring 100% byte-identical prompt prefixes
   and conflict-free Git merges across parallel branches.
2. **CPU-Only `<1s` CI Verification**: Validates schema invariants, `[Evolith-Priv-01]`
   zero-leak hygiene, deterministic `fact_id` sort order, guard positive/negative
   self-tests, and optional Git-tracked `evidence_path` SHA-256 bindings.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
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
    compute_fact_id,
    scan_privacy_leaks,
)

KNOWLEDGE_PACKS_DIRNAME = "knowledge_packs"
FACTS_JSONL_FILENAME = "facts.jsonl"
GUARDS_JSON_FILENAME = "guards.json"

_PACK_DIR_BY_CANONICAL_ARCH: dict[str, str] = {
    "sm120": "nvidia_sm120",
    "sm100": "nvidia_sm100",
    "sm90": "nvidia_sm90",
    "sail_ppu": "sail_ppu",
    "ascend_910c": "ascend_910c",
    "rocm": "amd_rocm",
}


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


def render_knowledge_packs_section(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 4500,
) -> str:
    """Render APC-deterministic Git-tracked knowledge capsules scoped by `allowed_roots` & `hardware_arch`."""
    if max_chars <= 0:
        return ""
    facts = load_knowledge_pack_facts(project_root, hardware_arch=hardware_arch)
    if not facts:
        return ""
    eff_fp = active_fingerprint
    if eff_fp is None and hardware_arch:
        eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
    bullets = _format_fact_lines(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=max_chars,
    )
    if not bullets:
        return ""
    return (
        "[Verified Hardware & Engine Knowledge Capsules (`knowledge_packs/`)]\n"
        + "\n".join(bullets)
    )


def render_knowledge_packs_markdown(
    project_root: Path,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
) -> str:
    """Render a human-readable Markdown view of `knowledge_packs/` on demand (`zstep-memory --markdown`)."""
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
    return "\n".join(lines) + "\n"


def export_facts_to_knowledge_pack(
    facts: Sequence[DistilledFact],
    pack_dir: Path,
) -> Path:
    """Merge and atomically write `facts` sorted by `fact_id` into `<pack_dir>/facts.jsonl`."""
    facts_path = pack_dir / FACTS_JSONL_FILENAME
    by_id: dict[str, DistilledFact] = {}
    if facts_path.is_file():
        for raw_line in facts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                existing = DistilledFact.model_validate_json(line)
                by_id[existing.fact_id] = existing
    for fact in facts:
        validated = DistilledFact.model_validate(fact.model_dump(mode="json"))
        by_id[validated.fact_id] = validated

    pack_dir.mkdir(parents=True, exist_ok=True)
    ordered = [by_id[k] for k in sorted(by_id)]
    serialized_lines = [
        json.dumps(item.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for item in ordered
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
) -> Path:
    """Merge and atomically write `guards` sorted by `rule_id` into `<pack_dir>/guards.json`."""
    guards_path = pack_dir / GUARDS_JSON_FILENAME
    by_id: dict[str, DeclarativeGuardSpec] = {}
    if guards_path.is_file():
        for g in load_distilled_guards(guards_path).guards:
            by_id[g.rule_id] = g
    for g in guards:
        by_id[g.rule_id] = g
    ordered = tuple(by_id[k] for k in sorted(by_id))
    save_distilled_guards(DistilledGuardRegistry(guards=ordered), guards_path)
    return guards_path


def verify_repository_knowledge_packs(project_root: Path) -> list[str]:
    """Run `<1s` CPU-only CI verification over `<project_root>/knowledge_packs/`."""
    violations: list[str] = []
    legacy_facts_dir = project_root / "memory" / "facts"
    if legacy_facts_dir.is_dir():
        legacy_mds = sorted(p.name for p in legacy_facts_dir.glob("*.md") if p.is_file())
        if legacy_mds:
            violations.append(
                f"[Evolith-KDG-06] Legacy handwritten fact cards {legacy_mds} exist under `memory/facts/` | "
                "creates dual-track drift alongside structured `knowledge_packs/` capsules | "
                "Fix: migrate empirical facts into `knowledge_packs/<arch>/facts.jsonl` and remove `memory/facts/*.md`."
            )

    for pack_dir in discover_knowledge_pack_dirs(project_root):
        facts_path = pack_dir / FACTS_JSONL_FILENAME
        if facts_path.is_file():
            raw_text = facts_path.read_text(encoding="utf-8")
            rel_facts = facts_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_text, rel_facts))
            seen_ids: list[str] = []
            for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    fact = DistilledFact.model_validate_json(line)
                except Exception as exc:
                    violations.append(f"[Evolith-KDG-08] {rel_facts}:{lineno}: invalid DistilledFact ({exc})")
                    continue
                expected_id = compute_fact_id(
                    kind=fact.kind,
                    gpu_arch=fact.fingerprint.gpu_arch,
                    subject_key=fact.subject_key,
                    scope_roots=fact.scope_roots,
                    topology_key=fact.fingerprint.topology_key,
                )
                if fact.fact_id != expected_id:
                    violations.append(
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: `fact_id` `{fact.fact_id}` != canonical `{expected_id}` | "
                        "breaks deterministic capsule deduplication | "
                        "Fix: re-export via `export_facts_to_knowledge_pack`."
                    )
                seen_ids.append(fact.fact_id)
                if fact.minimized_witness and isinstance(
                    fact.minimized_witness.get("tracked_evidence_relpath"), str
                ):
                    ev_rel = fact.minimized_witness["tracked_evidence_relpath"]
                    ev_file = project_root / ev_rel
                    if not ev_file.is_file():
                        violations.append(
                            f"[Evolith-KDG-09] {rel_facts}:{lineno}: tracked evidence `{ev_rel}` not found"
                        )
                    else:
                        actual_sha = hashlib.sha256(ev_file.read_bytes()).hexdigest()
                        if actual_sha != fact.evidence_sha256:
                            violations.append(
                                f"[Evolith-KDG-09] {rel_facts}:{lineno}: `evidence_sha256` mismatch against `{ev_rel}` "
                                f"({fact.evidence_sha256[:12]} != {actual_sha[:12]})"
                            )
            if seen_ids != sorted(seen_ids) or len(seen_ids) != len(set(seen_ids)):
                violations.append(
                    f"[Evolith-KDG-08] {rel_facts}: lines must be deduplicated and strictly sorted by `fact_id` | "
                    "unsorted JSONL breaks APC prefix determinism and causes Git merge churn | "
                    "Fix: rewrite pack via `export_facts_to_knowledge_pack`."
                )

        guards_path = pack_dir / GUARDS_JSON_FILENAME
        if guards_path.is_file():
            raw_guards = guards_path.read_text(encoding="utf-8")
            rel_guards = guards_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_guards, rel_guards))
            try:
                reg = load_distilled_guards(guards_path)
                rule_ids = [g.rule_id for g in reg.guards]
                if rule_ids != sorted(rule_ids):
                    violations.append(
                        f"[Evolith-GuardDSL-12] {rel_guards}: guards must be sorted by `rule_id`"
                    )
            except Exception as exc:
                violations.append(f"[Evolith-GuardDSL-12] {rel_guards}: invalid guard registry ({exc})")

    return violations

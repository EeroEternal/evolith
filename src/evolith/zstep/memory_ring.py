"""Local Git-versioned Memory Ring & Dual-Watermark FactLedger loader for Evolith RSI loops.

Reads human/scout directives, scoped subsystem hardware facts, epoch-frozen distilled
`FactLedger` snapshots, and stepping-stone queues directly from ``<project_root>/memory/``
and ``<state_dir>/knowledge/`` with zero network latency, keeping static subsystem
knowledge 100% byte-deterministic for Automatic Prefix Caching (APC) while routing
intra-session discoveries to the prompt tail delta slot.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from evolith.core.knowledge import FactLedger, InvalidationFingerprint
from evolith.hardware.skill_packs import format_skill_pack_prompt, resolve_skill_pack

_ROOTS_COMMENT_RE = re.compile(r"^\s*<!--\s*roots\s*:\s*(.*?)\s*-->\s*$")
_ARCH_COMMENT_RE = re.compile(r"^\s*<!--\s*arch\s*:\s*(.*?)\s*-->\s*$")

_DEFAULT_WATCHED_STACK_FILES: tuple[str, ...] = (
    "scripts/prepare_sm120_overlay.sh",
    "worker/zstep_worker/p2p_probe.py",
    "worker/zstep_worker/kernels_sm120/shm_allreduce.py",
)


def _normalize_rel(path_str: str) -> str:
    return path_str.strip().strip("/")


def _roots_overlap(card_roots: tuple[str, ...], allowed_roots: tuple[str, ...]) -> bool:
    if not card_roots or not allowed_roots:
        return True
    norm_allowed = tuple(_normalize_rel(r) for r in allowed_roots if r.strip())
    if not norm_allowed:
        return True
    for c_root in card_roots:
        c_norm = _normalize_rel(c_root)
        if not c_norm:
            continue
        for a_norm in norm_allowed:
            if (
                a_norm == c_norm
                or a_norm.startswith(f"{c_norm}/")
                or c_norm.startswith(f"{a_norm}/")
            ):
                return True
    return False


def _parse_fact_card(path: Path) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    declared_roots: tuple[str, ...] = ()
    declared_arches: tuple[str, ...] = ()
    body_lines: list[str] = []
    for idx, line in enumerate(raw_lines):
        if idx < 4:
            match = _ROOTS_COMMENT_RE.match(line)
            if match:
                declared_roots = tuple(
                    item.strip() for item in match.group(1).split(",") if item.strip()
                )
                continue
            arch_match = _ARCH_COMMENT_RE.match(line)
            if arch_match:
                declared_arches = tuple(
                    item.strip().lower() for item in arch_match.group(1).split(",") if item.strip()
                )
                continue
        body_lines.append(line)
    return declared_roots, declared_arches, "\n".join(body_lines).strip()


def _arch_matches_fact(
    filename: str,
    declared_arches: tuple[str, ...],
    hardware_arch: str | None,
) -> bool:
    if not hardware_arch:
        return True
    active = hardware_arch.strip().lower().replace("-", "_")
    if declared_arches:
        return any(
            a == active or a in active or active in a for a in declared_arches
        )
    low_name = filename.lower()
    if low_name.startswith("sm120-") and "sm120" not in active and "sm_120" not in active:
        return False
    if (low_name.startswith("ppu-") or low_name.startswith("sail-")) and not (
        "ppu" in active or "sail" in active or "zw810" in active
    ):
        return False
    if low_name.startswith("rocm-") and not ("rocm" in active or "gfx" in active):
        return False
    if low_name.startswith("metal-") and not ("metal" in active or "apple" in active):
        return False
    if (low_name.startswith("ascend-") or low_name.startswith("910c-")) and not (
        "ascend" in active or "910c" in active or "cann" in active
    ):
        return False
    return True


def _extract_markdown_section(path: Path, heading_prefix: str) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    captured: list[str] = []
    in_section = False
    target = heading_prefix.strip().lower()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            if in_section:
                break
            if stripped[3:].strip().lower().startswith(target):
                in_section = True
            continue
        if in_section:
            if stripped.startswith(">"):
                continue
            captured.append(line)
    return "\n".join(captured).strip()


def build_zstep_invalidation_fingerprint(
    target_dir: Path | None,
    *,
    gpu_arch: str,
    interconnect: str = "",
    watched_files: tuple[str, ...] = _DEFAULT_WATCHED_STACK_FILES,
    runtime_tags: dict[str, str] | None = None,
) -> InvalidationFingerprint:
    """Build an `InvalidationFingerprint` hashing watched overlay/collective files on `target_dir`."""
    hashes: dict[str, str] = {}
    if target_dir is not None and target_dir.is_dir():
        for rel in sorted(set(watched_files)):
            clean_rel = _normalize_rel(rel)
            if not clean_rel:
                continue
            fp = target_dir / clean_rel
            if fp.is_file() and not fp.is_symlink():
                hashes[clean_rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return InvalidationFingerprint(
        gpu_arch=gpu_arch,
        interconnect=interconnect,
        watched_file_hashes=hashes,
        runtime_tags=dict(runtime_tags or {}),
    )


def load_memory_ring(
    project_root: Path,
    allowed_roots: tuple[str, ...] = (),
    *,
    hardware_arch: str | None = None,
    max_chars: int = 10000,
    knowledge_dir: Path | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
) -> str:
    """Load playbook laws, hardware skill pack, scoped facts, frozen FactLedger, stepping stones, and directives."""
    if max_chars <= 0:
        return ""

    sections: list[str] = []
    memory_dir = project_root / "memory"

    # 0. Universal 10-law inference optimization digest (100% static across all campaigns -> ideal APC prefix)
    if memory_dir.is_dir():
        playbook_digest = _extract_markdown_section(
            memory_dir / "playbook.md", "core laws"
        )
        if playbook_digest:
            sections.append(
                "[Full-Lifecycle Inference Optimization Laws (`memory/playbook.md`)]\n"
                + playbook_digest
            )

    # 0b. Pluggable Hardware Skill Pack (P2: built-in + optional `<project_root>/hardware_packs/`)
    if hardware_arch:
        pack = resolve_skill_pack(hardware_arch, project_root=project_root)
        if pack is not None:
            sections.append(format_skill_pack_prompt(pack))

    if memory_dir.is_dir():
        # 1. Static subsystem fact cards (arch-filtered & root-scoped for APC prefix reuse)
        facts_dir = memory_dir / "facts"
        if facts_dir.is_dir():
            matched_cards: list[str] = []
            for fact_file in sorted(facts_dir.glob("*.md")):
                if not fact_file.is_file():
                    continue
                card_roots, card_arches, card_body = _parse_fact_card(fact_file)
                if (
                    card_body
                    and _arch_matches_fact(fact_file.name, card_arches, hardware_arch)
                    and _roots_overlap(card_roots, allowed_roots)
                ):
                    matched_cards.append(card_body)
            if matched_cards:
                sections.append(
                    "[Compounding Hardware & Engine Facts (`memory/facts/`)]\n"
                    + "\n\n".join(matched_cards)
                )

    # 1b. Epoch-Frozen Distilled FactLedger Snapshot (100% byte-stable within an epoch for APC prefix hits)
    if knowledge_dir is not None:
        eff_fp = active_fingerprint
        if eff_fp is None and hardware_arch:
            eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
        frozen_section = FactLedger(knowledge_dir).render_frozen_prefix_section(
            allowed_roots=allowed_roots,
            active_fingerprint=eff_fp,
        )
        if frozen_section:
            sections.append(frozen_section)

    if memory_dir.is_dir():
        # 2. Near-miss positive stepping stones for orthogonal composition
        stepping_body = _extract_markdown_section(
            memory_dir / "stepping-stones.md", "2."
        ) or _extract_markdown_section(
            memory_dir / "stepping-stones.md", "near-miss"
        )
        if stepping_body:
            sections.append(
                "[Orthogonal Stepping-Stones Queue (`memory/stepping-stones.md`)]\n"
                + stepping_body
            )

        # 3. Active human / scout directives
        directives_body = _extract_markdown_section(
            memory_dir / "directives.md", "active directives"
        )
        if directives_body:
            sections.append(
                "[Active Human & Scout Directives (`memory/directives.md`)]\n"
                + directives_body
            )

    if not sections:
        return ""

    combined = "\n\n".join(sections)
    if len(combined) > max_chars:
        combined = combined[: max_chars - 24].rstrip() + "\n...[truncated]"
    return combined


def load_session_knowledge_delta(
    knowledge_dir: Path | None,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 2000,
) -> str:
    """Load intra-session newly distilled facts for the dynamic prompt tail (preserving APC prefix)."""
    if knowledge_dir is None or max_chars <= 0:
        return ""
    eff_fp = active_fingerprint
    if eff_fp is None and hardware_arch:
        eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
    return FactLedger(knowledge_dir).render_session_delta_section(
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=max_chars,
    )

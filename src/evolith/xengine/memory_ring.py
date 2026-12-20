"""Local Git-versioned Memory Ring & Knowledge-Capsule loader for Evolith RSI loops.

Reads human/scout directives, Git-tracked structured `knowledge_packs/` capsules,
epoch-frozen distilled `FactLedger` snapshots, and stepping-stone queues directly
from ``<project_root>/memory/``, ``<project_root>/knowledge_packs/``, and
``<state_dir>/knowledge/`` with zero network latency, keeping static subsystem
knowledge 100% byte-deterministic for Automatic Prefix Caching (APC) while
routing intra-session discoveries to the prompt tail delta slot and reserving
headroom so active directives are never truncated off the tail.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from evolith.core.knowledge import FactLedger, InvalidationFingerprint
from evolith.core.knowledge_packs import (
    render_benchmark_priors_section,
    render_knowledge_packs_with_ids,
)
from evolith.hardware.skill_packs import format_skill_pack_prompt, resolve_skill_pack

_DEFAULT_WATCHED_STACK_FILES: tuple[str, ...] = (
    "scripts/prepare_sm120_overlay.sh",
    "worker/xengine_worker/p2p_probe.py",
    "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
)


def _normalize_rel(path_str: str) -> str:
    return path_str.strip().strip("/")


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


_VLLM_TAG_RE = re.compile(r"vllm[^:]*:v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_TRITON_TAG_RE = re.compile(r"triton[-_:]?v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)


def infer_runtime_tags_from_task(
    image: str = "",
    *,
    gpu_arch: str = "",
    extra_tags: dict[str, str] | None = None,
) -> dict[str, str]:
    """Infer stack version `runtime_tags` (`vllm`, `triton`, `backend`) from container image / arch."""
    tags: dict[str, str] = {}
    if image:
        m_vllm = _VLLM_TAG_RE.search(image)
        if m_vllm is not None:
            tags["vllm"] = m_vllm.group(1)
        m_triton = _TRITON_TAG_RE.search(image)
        if m_triton is not None:
            tags["triton"] = m_triton.group(1)
    low_arch = gpu_arch.strip().lower()
    if "sail" in low_arch or "ppu" in low_arch:
        tags["backend"] = "sail"
    elif "ascend" in low_arch or "950pr" in low_arch or "910c" in low_arch:
        tags["backend"] = "ascend"
    if extra_tags:
        for k, v in extra_tags.items():
            if k.strip() and v.strip():
                tags[k.strip()] = v.strip()
    return tags


def build_xengine_invalidation_fingerprint(
    target_dir: Path | None,
    *,
    gpu_arch: str,
    interconnect: str = "",
    topology_key: str = "",
    watched_files: tuple[str, ...] = _DEFAULT_WATCHED_STACK_FILES,
    runtime_tags: dict[str, str] | None = None,
) -> InvalidationFingerprint:
    """Build an `InvalidationFingerprint` hashing watched overlay/collective files on `target_dir`."""
    hashes: dict[str, str] = {}
    tags = dict(runtime_tags or {})
    if target_dir is not None and target_dir.is_dir():
        tags.setdefault("target_tree_scanned", "1")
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
        topology_key=topology_key,
        watched_file_hashes=hashes,
        runtime_tags=tags,
    )


def load_memory_ring_with_ids(
    project_root: Path,
    allowed_roots: tuple[str, ...] = (),
    *,
    hardware_arch: str | None = None,
    max_chars: int = 18000,
    knowledge_dir: Path | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    model_family: str | None = None,
    model: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> tuple[str, tuple[str, ...]]:
    """Load memory ring sections and return `(rendered_text, injected_pack_fact_ids)`."""
    if max_chars <= 0:
        return "", ()

    memory_dir = project_root / "memory"
    header_sections: list[str] = []
    tail_sections: list[str] = []

    # Pre-extract high-priority tail sections (`stepping-stones.md` & `directives.md`) first so we
    # reserve guaranteed budget and never silently clip human directives off the prompt tail.
    if memory_dir.is_dir():
        stepping_body = _extract_markdown_section(
            memory_dir / "stepping-stones.md", "2."
        ) or _extract_markdown_section(memory_dir / "stepping-stones.md", "near-miss")
        if stepping_body:
            tail_sections.append(
                "[Orthogonal Stepping-Stones Queue (`memory/stepping-stones.md`)]\n" + stepping_body
            )

        directives_body = _extract_markdown_section(
            memory_dir / "directives.md", "active directives"
        )
        if directives_body:
            tail_sections.append(
                "[Active Human & Scout Directives (`memory/directives.md`)]\n" + directives_body
            )

    # 0. Universal 10-law inference optimization digest (100% static across all campaigns -> ideal APC prefix)
    if memory_dir.is_dir():
        playbook_digest = _extract_markdown_section(memory_dir / "playbook.md", "core laws")
        if playbook_digest:
            header_sections.append(
                "[Full-Lifecycle Inference Optimization Laws (`memory/playbook.md`)]\n"
                + playbook_digest
            )

    # 0b. Pluggable Hardware Skill Pack (P2: built-in + optional `<project_root>/hardware_packs/`)
    if hardware_arch:
        pack = resolve_skill_pack(hardware_arch, project_root=project_root)
        if pack is not None:
            header_sections.append(format_skill_pack_prompt(pack))

    tail_text = "\n\n".join(tail_sections)
    tail_reserve = (len(tail_text) + 2) if tail_text else 0
    header_budget = max(0, max_chars - tail_reserve)
    fixed_header_chars = sum(len(s) + 2 for s in header_sections) if header_sections else 0
    fact_budget = max(0, header_budget - fixed_header_chars)

    # 1a. Reserve verified single-run hardware benchmark priors first so incumbent & external
    #     reference metrics are never starved as `facts.jsonl` accumulates new capsules.
    priors_reserve = (
        min(1200, max(700, fact_budget // 4)) if fact_budget >= 800 else max(0, fact_budget - 2)
    )
    priors_section = (
        render_benchmark_priors_section(
            project_root,
            hardware_arch=hardware_arch,
            active_fingerprint=active_fingerprint,
            model_family=model_family,
            model=model,
            max_chars=priors_reserve,
        )
        if priors_reserve > 0
        else ""
    )
    used_by_priors = len(priors_section) + 2 if priors_section else 0

    # 1. Canonical Git-tracked structured knowledge capsules (`knowledge_packs/*/facts.jsonl`)
    avail_after_priors = max(0, fact_budget - used_by_priors)
    frozen_ledger = FactLedger(knowledge_dir) if knowledge_dir is not None else None
    has_frozen_facts = bool(
        frozen_ledger is not None and frozen_ledger.load_frozen_snapshot().facts
    )
    raw_pack_budget = (
        avail_after_priors
        if not has_frozen_facts
        else min(avail_after_priors, max(0, int(avail_after_priors * 0.65)))
    )
    # Account for the 2-char "\n\n" section separator when appending capsules_section.
    pack_budget = max(0, raw_pack_budget - 2)
    capsules_section, injected_pack_ids = render_knowledge_packs_with_ids(
        project_root,
        allowed_roots=allowed_roots,
        hardware_arch=hardware_arch,
        active_fingerprint=active_fingerprint,
        max_chars=pack_budget,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    if capsules_section:
        header_sections.append(capsules_section)
    if priors_section:
        header_sections.append(priors_section)

    # 1b. Epoch-Frozen Distilled FactLedger Snapshot (100% byte-stable within an epoch for APC prefix hits)
    injected_frozen_ids: tuple[str, ...] = ()
    if frozen_ledger is not None and has_frozen_facts:
        eff_fp = active_fingerprint
        if eff_fp is None and hardware_arch:
            eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
        used_pack = (len(capsules_section) + 2 if capsules_section else 0) + used_by_priors
        rem_budget = max(0, fact_budget - used_pack - 2)
        frozen_section, injected_frozen_ids = frozen_ledger.render_frozen_prefix_section_with_ids(
            allowed_roots=allowed_roots,
            active_fingerprint=eff_fp,
            max_chars=rem_budget,
            model_family=model_family,
            primitive_ids=primitive_ids,
        )
        if frozen_section:
            header_sections.append(frozen_section)

    all_injected_ids = tuple(dict.fromkeys((*injected_pack_ids, *injected_frozen_ids)))

    if not header_sections and not tail_sections:
        return "", ()

    header_text = "\n\n".join(header_sections)
    if tail_text and len(tail_text) <= max_chars:
        if not header_text:
            return tail_text, all_injected_ids
        max_header = max_chars - len(tail_text) - 2
        if len(header_text) > max_header:
            if max_header > 24:
                header_text = header_text[: max_header - 16].rstrip() + "\n...[truncated]"
            else:
                header_text = ""
        combined = f"{header_text}\n\n{tail_text}" if header_text else tail_text
        return combined, all_injected_ids

    combined = "\n\n".join([*header_sections, *tail_sections])
    if len(combined) > max_chars:
        combined = combined[: max(0, max_chars - 16)].rstrip() + "\n...[truncated]"
    return combined, all_injected_ids


def load_memory_ring(
    project_root: Path,
    allowed_roots: tuple[str, ...] = (),
    *,
    hardware_arch: str | None = None,
    max_chars: int = 18000,
    knowledge_dir: Path | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    model_family: str | None = None,
    model: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> str:
    """Load playbook laws, hardware skill pack, Git-tracked knowledge_packs, frozen FactLedger, stepping stones, and directives."""
    rendered, _ = load_memory_ring_with_ids(
        project_root,
        allowed_roots=allowed_roots,
        hardware_arch=hardware_arch,
        max_chars=max_chars,
        knowledge_dir=knowledge_dir,
        active_fingerprint=active_fingerprint,
        model_family=model_family,
        model=model,
        primitive_ids=primitive_ids,
    )
    return rendered


def load_session_knowledge_delta_with_ids(
    knowledge_dir: Path | None,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 2000,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> tuple[str, tuple[str, ...]]:
    """Load intra-session newly distilled facts and return `(section_text, injected_fact_ids)`."""
    if knowledge_dir is None or max_chars <= 0:
        return "", ()
    eff_fp = active_fingerprint
    if eff_fp is None and hardware_arch:
        eff_fp = InvalidationFingerprint(gpu_arch=hardware_arch)
    return FactLedger(knowledge_dir).render_session_delta_section_with_ids(
        allowed_roots=allowed_roots,
        active_fingerprint=eff_fp,
        max_chars=max_chars,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )


def load_session_knowledge_delta(
    knowledge_dir: Path | None,
    *,
    allowed_roots: tuple[str, ...] = (),
    hardware_arch: str | None = None,
    active_fingerprint: InvalidationFingerprint | None = None,
    max_chars: int = 2000,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> str:
    """Load intra-session newly distilled facts for the dynamic prompt tail (preserving APC prefix)."""
    rendered, _ = load_session_knowledge_delta_with_ids(
        knowledge_dir,
        allowed_roots=allowed_roots,
        hardware_arch=hardware_arch,
        active_fingerprint=active_fingerprint,
        max_chars=max_chars,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    return rendered

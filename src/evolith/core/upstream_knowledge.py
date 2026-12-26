"""Structured Upstream Research Knowledge Packs (`knowledge_packs/upstream/<source>/<version>/`).

Converts external release research (e.g. vLLM 0.36.0) into structured, version-pinned,
privacy-verified knowledge entries that Evolith can inspect during candidate generation
and offline replay without treating upstream claims as deployment approval or permanent
optimization targets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evolith.core.knowledge import scan_privacy_leaks

UPSTREAM_PACKS_RELDIR = "knowledge_packs/upstream"
UPSTREAM_MANIFEST_FILENAME = "manifest.json"
UPSTREAM_ENTRY_SCHEMA_VERSION = "evolith.upstream_research_entry.v1"
UPSTREAM_MANIFEST_SCHEMA_VERSION = "evolith.upstream_research_manifest.v1"


class UpstreamReference(BaseModel):
    """Upstream pull request, commit, or source reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pr: int | None = Field(default=None, ge=1)
    commit: str = ""
    url: str = Field(min_length=1)
    files: tuple[str, ...] = ()
    note: str = ""


class ProjectExperimentOutcome(BaseModel):
    """Archived Evolith/XEngine outcome linked to an upstream research entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str = Field(min_length=1)
    hardware_name: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    status: Literal[
        "accepted",
        "rejected_below_threshold",
        "rejected_regression",
        "rejected_safety",
        "diagnostic_only",
        "untested",
        "capability_gap",
    ]
    summary: str = Field(min_length=1)
    evidence_relpath: str = ""
    retest_only_if: str = ""


class UpstreamResearchEntry(BaseModel):
    """One reusable upstream optimization knowledge entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.upstream_research_entry.v1"] = (
        "evolith.upstream_research_entry.v1"
    )
    entry_id: str = Field(pattern=r"^[a-z0-9_]+$")
    source: str = Field(min_length=1)
    version: str = Field(min_length=1)
    title: str = Field(min_length=1)
    upstream_refs: tuple[UpstreamReference, ...] = Field(min_length=1)
    optimization_principle: str = Field(min_length=1)
    hardware_constraints: dict[str, object] = Field(min_length=1)
    shape_constraints: dict[str, object] = Field(min_length=1)
    failure_conditions: tuple[str, ...] = Field(min_length=1)
    candidate_generation_rules: dict[str, object] = Field(min_length=1)
    verification_recipes: tuple[str, ...] = Field(min_length=1)
    evokernels_boundary: str = Field(min_length=1)
    project_outcomes: tuple[ProjectExperimentOutcome, ...] = ()


class UpstreamResearchManifest(BaseModel):
    """Version manifest for `knowledge_packs/upstream/<source>/<version>/manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["evolith.upstream_research_manifest.v1"] = (
        "evolith.upstream_research_manifest.v1"
    )
    source: str = Field(min_length=1)
    version: str = Field(min_length=1)
    release_commit: str = Field(min_length=7)
    release_date: str = Field(min_length=1)
    baseline_version: str = ""
    baseline_commit: str = ""
    evidence_scope_note: str = Field(min_length=1)
    entries: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_sorted_unique_entries(self) -> UpstreamResearchManifest:
        if list(self.entries) != sorted(set(self.entries)):
            raise ValueError(
                "[Evolith-Upstream-01] manifest `entries` must be deduplicated and sorted ascending"
            )
        return self


def discover_upstream_pack_dirs(project_root: Path) -> tuple[Path, ...]:
    """Discover sorted `<project_root>/knowledge_packs/upstream/<source>/<version>` directories."""
    root = project_root / UPSTREAM_PACKS_RELDIR
    if not root.is_dir():
        return ()
    found: list[Path] = []
    for source_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for ver_dir in sorted(
            p for p in source_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ):
            if (ver_dir / UPSTREAM_MANIFEST_FILENAME).is_file():
                found.append(ver_dir)
    return tuple(found)


def load_upstream_research_entries(
    project_root: Path,
    *,
    source: str | None = None,
    version: str | None = None,
) -> tuple[UpstreamResearchEntry, ...]:
    """Load and validate all structured upstream research entries."""
    entries: list[UpstreamResearchEntry] = []
    for pack_dir in discover_upstream_pack_dirs(project_root):
        manifest = UpstreamResearchManifest.model_validate_json(
            (pack_dir / UPSTREAM_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        if source is not None and manifest.source != source:
            continue
        if version is not None and manifest.version != version:
            continue
        for entry_id in manifest.entries:
            entry_path = pack_dir / f"{entry_id}.json"
            entry = UpstreamResearchEntry.model_validate_json(
                entry_path.read_text(encoding="utf-8")
            )
            entries.append(entry)
    return tuple(entries)


def verify_upstream_research_packs(project_root: Path) -> list[str]:
    """Validate schema, manifest completeness, evidence links, and privacy cleanliness."""
    violations: list[str] = []
    root = project_root / UPSTREAM_PACKS_RELDIR
    if not root.is_dir():
        return violations

    for pack_dir in discover_upstream_pack_dirs(project_root):
        manifest_path = pack_dir / UPSTREAM_MANIFEST_FILENAME
        rel_manifest = manifest_path.relative_to(project_root).as_posix()
        raw_manifest = manifest_path.read_text(encoding="utf-8")
        violations.extend(scan_privacy_leaks(raw_manifest, rel_manifest))
        try:
            manifest = UpstreamResearchManifest.model_validate_json(raw_manifest)
        except Exception as exc:
            violations.append(
                f"[Evolith-Upstream-01] {rel_manifest}: invalid manifest ({exc}) | "
                "upstream research pack manifests must conform to `evolith.upstream_research_manifest.v1` | "
                "Fix: repair manifest JSON fields and sorted `entries` list."
            )
            continue

        expected_source = pack_dir.parent.name
        expected_version = pack_dir.name
        if manifest.source != expected_source or manifest.version != expected_version:
            violations.append(
                f"[Evolith-Upstream-01] {rel_manifest}: source/version "
                f"`{manifest.source}/{manifest.version}` != path `{expected_source}/{expected_version}` | "
                "Fix: align manifest source and version with directory path."
            )

        json_stems = sorted(
            p.stem for p in pack_dir.glob("*.json") if p.name != UPSTREAM_MANIFEST_FILENAME
        )
        if list(manifest.entries) != json_stems:
            violations.append(
                f"[Evolith-Upstream-01] {rel_manifest}: manifest entries {list(manifest.entries)} "
                f"!= on-disk JSON files {json_stems} | "
                "Fix: register every entry JSON in `manifest.json` in sorted order."
            )

        for entry_id in manifest.entries:
            entry_path = pack_dir / f"{entry_id}.json"
            rel_entry = entry_path.relative_to(project_root).as_posix()
            if not entry_path.is_file():
                violations.append(
                    f"[Evolith-Upstream-01] {rel_entry}: declared in manifest but missing on disk"
                )
                continue
            raw_entry = entry_path.read_text(encoding="utf-8")
            violations.extend(scan_privacy_leaks(raw_entry, rel_entry))
            try:
                entry = UpstreamResearchEntry.model_validate_json(raw_entry)
            except Exception as exc:
                violations.append(
                    f"[Evolith-Upstream-01] {rel_entry}: invalid entry ({exc})"
                )
                continue
            if entry.entry_id != entry_id:
                violations.append(
                    f"[Evolith-Upstream-01] {rel_entry}: entry_id `{entry.entry_id}` != filename `{entry_id}`"
                )
            if entry.source != manifest.source or entry.version != manifest.version:
                violations.append(
                    f"[Evolith-Upstream-01] {rel_entry}: source/version mismatch vs manifest"
                )
            for outcome in entry.project_outcomes:
                if outcome.evidence_relpath:
                    ev_file = project_root / outcome.evidence_relpath
                    if not ev_file.is_file():
                        violations.append(
                            f"[Evolith-Upstream-02] {rel_entry}: linked evidence "
                            f"`{outcome.evidence_relpath}` does not exist on disk"
                        )
    return violations


__all__ = [
    "ProjectExperimentOutcome",
    "UPSTREAM_ENTRY_SCHEMA_VERSION",
    "UPSTREAM_MANIFEST_FILENAME",
    "UPSTREAM_MANIFEST_SCHEMA_VERSION",
    "UPSTREAM_PACKS_RELDIR",
    "UpstreamReference",
    "UpstreamResearchEntry",
    "UpstreamResearchManifest",
    "discover_upstream_pack_dirs",
    "load_upstream_research_entries",
    "verify_upstream_research_packs",
]

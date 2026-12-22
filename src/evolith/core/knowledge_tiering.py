"""Hot/cold receipt tiering manifest & repository size-budget contract for `knowledge_packs/`.

Scope boundary:
- Audits Git hot-tier footprint against configurable size/count budgets.
- Validates `cold_archive_manifest.json` schema, canonical sorting, privacy cleanliness,
  and non-overlap with active `runs_registry.json` receipts (preserving `[Evolith-KDG-11]`
  local verification strength without weakening it).
- When `cold_archive_root` is supplied (read-only local/mounted mirror of the cold archive),
  verifies actual byte size and SHA-256 content of every offloaded blob and marks
  `cold_content_verified=True`; otherwise explicitly reports `cold_content_verified=False`
  whenever cold entries are present.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evolith.core.knowledge import scan_privacy_leaks

COLD_ARCHIVE_MANIFEST_FILENAME = "cold_archive_manifest.json"
DEFAULT_HOT_PACK_BUDGET_BYTES = 2 * 1024 * 1024  # 2 MiB default hot-tier ceiling per pack
DEFAULT_HOT_RAW_RECEIPT_LIMIT = 128


class ColdArchiveReceiptEntry(BaseModel):
    """One offloaded raw receipt pinned by SHA-256 and read-only archive pointer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    receipt_relpath: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_size: int = Field(gt=0)
    archive_uri: str = Field(min_length=1)
    summary_seal_sha256: str = Field(default="", pattern=r"^(?:|[0-9a-f]{64})$")

    @field_validator("receipt_relpath")
    @classmethod
    def _validate_relpath(cls, value: str) -> str:
        clean = value.strip().replace("\\", "/")
        parts = [p for p in clean.split("/") if p]
        if (
            not parts
            or clean.startswith("/")
            or any(p in (".", "..") for p in parts)
            or parts[0] not in ("receipts", "evidence")
        ):
            raise ValueError(
                "receipt_relpath must be a safe relative path under `receipts/` or `evidence/`"
            )
        return "/".join(parts)

    @field_validator("archive_uri")
    @classmethod
    def _validate_archive_uri(cls, value: str) -> str:
        clean = value.strip()
        allowed_prefixes = ("https://", "evalith://", "gdrive://", "s3://", "gs://", "oci://")
        if not clean.startswith(allowed_prefixes):
            raise ValueError(
                f"archive_uri must start with one of {allowed_prefixes}, got `{clean}`"
            )
        return clean


class ColdArchiveManifest(BaseModel):
    """SHA-256 pinned manifest of raw receipts offloaded from Git hot tier to cold archive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.cold_archive_manifest.v1"] = "evolith.cold_archive_manifest.v1"
    pack_name: str = Field(min_length=1)
    entries: tuple[ColdArchiveReceiptEntry, ...] = ()

    def canonical_sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class KnowledgePackTierSummary(BaseModel):
    """Observed hot vs cold storage footprint for one knowledge pack directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pack_name: str
    hot_bytes: int = Field(ge=0)
    hot_file_count: int = Field(ge=0)
    hot_raw_receipt_count: int = Field(ge=0)
    hot_raw_receipt_bytes: int = Field(ge=0)
    cold_archived_count: int = Field(ge=0)
    cold_archived_bytes: int = Field(ge=0)
    cold_content_verified: bool | None = None
    exceeds_hot_budget: bool = False
    budget_warnings: tuple[str, ...] = ()


def _active_registry_protected_relpaths(pack_dir: Path) -> set[str]:
    """Return local `receipts/<run_id>.json` relpaths currently required by `[Evolith-KDG-11]`."""
    protected: set[str] = set()
    for src_path in (
        pack_dir / "experiments" / "runs_registry.json",
        pack_dir / "benchmark_priors.json",
    ):
        if not src_path.is_file():
            continue
        try:
            data = json.loads(src_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for run in data.get("runs") or ():
            if not isinstance(run, dict):
                continue
            rid = str(run.get("run_id") or "").strip()
            if rid:
                protected.add(f"receipts/{rid}.json")
    return protected


def audit_knowledge_pack_tiering(
    pack_dir: Path,
    *,
    max_hot_bytes: int = DEFAULT_HOT_PACK_BUDGET_BYTES,
    max_hot_raw_receipts: int = DEFAULT_HOT_RAW_RECEIPT_LIMIT,
    cold_archive_root: Path | None = None,
) -> tuple[KnowledgePackTierSummary, list[str]]:
    """Audit hot-tier footprint and validate any `cold_archive_manifest.json` in `pack_dir`."""
    violations: list[str] = []
    hot_bytes = 0
    hot_files = 0
    raw_receipt_count = 0
    raw_receipt_bytes = 0

    for path in sorted(pack_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(pack_dir).as_posix()
        size = path.stat().st_size
        hot_files += 1
        hot_bytes += size
        if rel.startswith(("receipts/", "evidence/")) and path.suffix == ".json":
            raw_receipt_count += 1
            raw_receipt_bytes += size

    cold_count = 0
    cold_bytes = 0
    cold_content_verified: bool | None = None
    protected_relpaths = _active_registry_protected_relpaths(pack_dir)
    manifest_path = pack_dir / COLD_ARCHIVE_MANIFEST_FILENAME
    if manifest_path.is_file():
        rel_manifest = f"knowledge_packs/{pack_dir.name}/{COLD_ARCHIVE_MANIFEST_FILENAME}"
        raw_text = manifest_path.read_text(encoding="utf-8")
        violations.extend(scan_privacy_leaks(raw_text, rel_manifest))
        try:
            manifest = ColdArchiveManifest.model_validate_json(raw_text)
        except ValueError as exc:
            violations.append(
                f"[Evolith-KDG-15] {rel_manifest}: malformed cold archive manifest ({exc}) | "
                "cold-tier offload manifest must conform to `evolith.cold_archive_manifest.v1` | "
                "Fix: validate entries with `evolith knowledge audit-tiering`."
            )
            manifest = None

        if manifest is not None:
            if manifest.pack_name != pack_dir.name:
                violations.append(
                    f"[Evolith-KDG-15] {rel_manifest}: `pack_name` `{manifest.pack_name}` != directory `{pack_dir.name}` | "
                    "manifest must match its enclosing pack directory | "
                    f"Fix: set `pack_name` to `{pack_dir.name}`."
                )
            run_ids = [e.run_id for e in manifest.entries]
            if run_ids != sorted(run_ids) or len(run_ids) != len(set(run_ids)):
                violations.append(
                    f"[Evolith-KDG-15] {rel_manifest}: entries must have unique `run_id` sorted ascending | "
                    "ensures deterministic diffs and zero duplicate cold pointers | "
                    "Fix: deduplicate and sort `entries` by `run_id`."
                )
            if manifest.entries:
                cold_content_verified = cold_archive_root is not None
            for entry in manifest.entries:
                cold_count += 1
                cold_bytes += entry.byte_size
                if entry.receipt_relpath in protected_relpaths:
                    violations.append(
                        f"[Evolith-KDG-15] {rel_manifest}: `{entry.receipt_relpath}` is actively protected by "
                        "`experiments/runs_registry.json` (`[Evolith-KDG-11]`) | active registry receipts "
                        "must remain locally verifiable until `rebuild_benchmark_priors` supports cold-archive reads | "
                        "Fix: keep active registry receipts in the hot tier and offload only non-registry raw evidence."
                    )
                hot_dup = pack_dir / entry.receipt_relpath
                if hot_dup.exists():
                    violations.append(
                        f"[Evolith-KDG-15] {rel_manifest}: offloaded receipt `{entry.receipt_relpath}` "
                        "still exists in the Git hot tier | dual hot+cold copies defeat tiering budget | "
                        f"Fix: remove `{pack_dir.name}/{entry.receipt_relpath}` after verifying archive SHA-256."
                    )
                if cold_archive_root is not None:
                    cold_blob = (cold_archive_root / pack_dir.name / entry.receipt_relpath).resolve()
                    expected_root = (cold_archive_root / pack_dir.name).resolve()
                    if not cold_blob.is_relative_to(expected_root) or not cold_blob.is_file():
                        cold_content_verified = False
                        violations.append(
                            f"[Evolith-KDG-15] {rel_manifest}: cold archive blob missing at "
                            f"`{pack_dir.name}/{entry.receipt_relpath}` under cold archive root | "
                            "cannot verify offloaded content integrity | "
                            "Fix: sync the read-only cold archive mirror before running content verification."
                        )
                    else:
                        raw_blob = cold_blob.read_bytes()
                        actual_sha = hashlib.sha256(raw_blob).hexdigest()
                        if len(raw_blob) != entry.byte_size or actual_sha != entry.sha256:
                            cold_content_verified = False
                            violations.append(
                                f"[Evolith-KDG-15] {rel_manifest}: cold archive blob `{entry.receipt_relpath}` "
                                f"content mismatch (bytes {len(raw_blob)} vs {entry.byte_size}, "
                                f"sha {actual_sha[:12]} vs {entry.sha256[:12]}) | "
                                "cold archive content drifted from pinned manifest | "
                                "Fix: restore the immutable receipt blob matching the pinned SHA-256."
                            )

    warnings: list[str] = []
    if max_hot_bytes > 0 and hot_bytes > max_hot_bytes:
        warnings.append(
            f"hot_bytes={hot_bytes} exceeds budget {max_hot_bytes} ({pack_dir.name}); "
            "offload older raw receipts via cold_archive_manifest.json"
        )
    if max_hot_raw_receipts > 0 and raw_receipt_count > max_hot_raw_receipts:
        warnings.append(
            f"hot_raw_receipt_count={raw_receipt_count} exceeds limit {max_hot_raw_receipts} ({pack_dir.name})"
        )

    summary = KnowledgePackTierSummary(
        pack_name=pack_dir.name,
        hot_bytes=hot_bytes,
        hot_file_count=hot_files,
        hot_raw_receipt_count=raw_receipt_count,
        hot_raw_receipt_bytes=raw_receipt_bytes,
        cold_archived_count=cold_count,
        cold_archived_bytes=cold_bytes,
        cold_content_verified=cold_content_verified,
        exceeds_hot_budget=bool(warnings),
        budget_warnings=tuple(warnings),
    )
    return summary, violations


__all__ = [
    "COLD_ARCHIVE_MANIFEST_FILENAME",
    "ColdArchiveManifest",
    "ColdArchiveReceiptEntry",
    "DEFAULT_HOT_PACK_BUDGET_BYTES",
    "DEFAULT_HOT_RAW_RECEIPT_LIMIT",
    "KnowledgePackTierSummary",
    "audit_knowledge_pack_tiering",
]

"""Hot/cold receipt tiering manifest & repository size-budget contract for `knowledge_packs/`.

Keeps Git-tracked knowledge packs compact (facts, declarative guards, generated
benchmark priors, and promotion ledgers in the hot tier) while allowing bulky
historical raw receipts to be offloaded to read-only external archives referenced
by a SHA-256 pinned, privacy-audited `cold_archive_manifest.json`.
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
    exceeds_hot_budget: bool = False
    budget_warnings: tuple[str, ...] = ()


def audit_knowledge_pack_tiering(
    pack_dir: Path,
    *,
    max_hot_bytes: int = DEFAULT_HOT_PACK_BUDGET_BYTES,
    max_hot_raw_receipts: int = DEFAULT_HOT_RAW_RECEIPT_LIMIT,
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
            for entry in manifest.entries:
                cold_count += 1
                cold_bytes += entry.byte_size
                hot_dup = pack_dir / entry.receipt_relpath
                if hot_dup.exists():
                    violations.append(
                        f"[Evolith-KDG-15] {rel_manifest}: offloaded receipt `{entry.receipt_relpath}` "
                        "still exists in the Git hot tier | dual hot+cold copies defeat tiering budget | "
                        f"Fix: remove `{pack_dir.name}/{entry.receipt_relpath}` after verifying archive SHA-256."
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

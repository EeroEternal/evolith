"""Evidence-Pinned Epistemic Knowledge Ledger & Causal Attribution Gate (Ring-2).

Implements Evolith's Controlled Second-Order Meta-Distillation substrate:
1. Strong causal admission (`[Evolith-KDG-01]`): forbids turning single confounded
   multi-line candidate failures into permanent `FALSIFIED_MECHANISM` superstitions;
   only controlled single-variable `ScoutProbe` telemetry, verified `MultiRegime`
   seesaws, or `>= 2` independent empirical niche strikes may enter `FactLedger`.
2. Environment invalidation fingerprints (`InvalidationFingerprint`): binds every
   fact to `(gpu_arch, interconnect, watched_file_hashes, runtime_tags)` so stack
   upgrades automatically downgrade old prohibitions to `STALE_NEEDS_REPROBE`.
3. APC-preserving dual-watermark storage (`frozen_snapshot.json` + `session_delta.jsonl`):
   keeps the static prompt prefix 100% byte-identical within an epoch while appending
   intra-session discoveries to the tail delta slot until epoch compaction.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIM_KEY_RE = re.compile(r"^([A-Za-z]+)\s*=\s*(\d+)$")


class FactKind(str, Enum):
    CROSSOVER_THRESHOLD = "crossover_threshold"
    RESOURCE_CEILING = "resource_ceiling"
    FALSIFIED_MECHANISM = "falsified_mechanism"
    ALIGNMENT_SWEET_SPOT = "alignment_sweet_spot"
    CONSTRUCTIVE_RECIPE = "constructive_recipe"
    MULTI_OP_CONTENTION = "multi_op_contention"


class CausalEvidenceKind(str, Enum):
    CONTROLLED_SCOUT_PROBE = "controlled_scout_probe"
    MULTI_REGIME_SEESAW = "multi_regime_seesaw"
    TWO_STRIKE_EMPIRICAL = "two_strike_empirical"
    PAIRED_REPEAT_WINNER = "paired_repeat_winner"
    VERIFIED_ABBA_WINNER = "verified_abba_winner"


class FactFreshness(str, Enum):
    ACTIVE = "active"
    STALE_NEEDS_REPROBE = "stale_needs_reprobe"
    ARCH_MISMATCH = "arch_mismatch"


class HardwareEvidenceAttribution(str, Enum):
    """Lachesis-style hardware vs compiler-SASS positive-control taxonomy (`hardware/INDEX.md`)."""

    UNSPECIFIED = "unspecified"
    HW_OBSERVED = "hw_observed"
    HW0_CALIBRATED_TWIN = "hw0_calibrated_twin"
    HW0_UNCALIBRATED = "hw0_uncalibrated"
    COMPILER_ORDERED_SASS = "compiler_ordered_sass"


def _canonical_arch_family(raw_arch: str) -> str:
    low = raw_arch.strip().lower().replace("-", "_")
    if "bw1000" in low or "hygon" in low or "gfx936" in low or low == "dcu":
        return "hygon_bw1000"
    if "gfx" in low or "rocm" in low:
        return "rocm"
    if "sm120" in low or "sm_120" in low or "rtx6000d" in low or "rtx5090" in low:
        return "sm120"
    if "sm100" in low or "sm_100" in low or "b200" in low or "gb200" in low:
        return "sm100"
    if "sm90" in low or "sm_90" in low or "h100" in low or "h200" in low:
        return "sm90"
    if "sail" in low or "ppu" in low or "zw810" in low:
        return "sail_ppu"
    if (
        "950pr" in low
        or "ascend950" in low
        or "ascend_950" in low
        or "arch35" in low
        or "dav_3510" in low
        or "atlas_a5" in low
    ):
        return "ascend_950pr"
    if "ascend" in low or "910c" in low or "cann" in low:
        return "ascend_910c"
    return low


def _roots_overlap(fact_roots: tuple[str, ...], allowed_roots: tuple[str, ...]) -> bool:
    if not fact_roots or not allowed_roots:
        return True
    norm_allowed = tuple(r.strip().strip("/") for r in allowed_roots if r.strip())
    if not norm_allowed:
        return True
    for fr in fact_roots:
        f_norm = fr.strip().strip("/")
        if f_norm.startswith("worker/zstep_worker/"):
            f_norm = f_norm.replace("worker/zstep_worker/", "worker/xengine_worker/", 1)
            f_norm = (
                f_norm.replace("/models/deepseek_v41.py", "/models/deepseek_v41_sm120.py")
                .replace("/models/deepseek_v41_dspark.py", "/models/deepseek_v41_sm120_dspark.py")
                .replace("/kernels_sm120/b12x_dsv41.py", "/kernels_sm120/dsv41_native_ops.py")
            )
        elif f_norm.startswith("crates/zs-"):
            f_norm = f_norm.replace("crates/zs-", "crates/xe-", 1)
        if not f_norm:
            continue
        for a_norm in norm_allowed:
            if (
                a_norm == f_norm
                or a_norm.startswith(f"{f_norm}/")
                or f_norm.startswith(f"{a_norm}/")
            ):
                return True
    return False


_PRIVATE_IPV4_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3})\b"
)
_USER_AT_HOST_RE = re.compile(
    r"\b[A-Za-z0-9._-]+@(?:10\.|172\.|192\.168\.|[A-Za-z0-9.-]*\.(?:local|lan|internal))\S*"
)
_SSH_PORT_FLAG_RE = re.compile(r"(?:^|\s)(?:-p|-P|--port)\s+\d{4,5}\b")
_HOST_ABS_PATH_RE = re.compile(
    r"(?:^|[\s'\"=:(])(/(?:Users|home|root|fast\d*|data\d*|mnt)/[^\s'\"):,]+)"
)


def sanitize_telemetry_text(text: str) -> str:
    """Scrub private host IPs, SSH targets/ports, and host filesystem paths from telemetry strings."""
    out = _USER_AT_HOST_RE.sub("<redacted_ssh_target>", text)
    out = _PRIVATE_IPV4_RE.sub("<redacted_private_ip>", out)
    out = _SSH_PORT_FLAG_RE.sub(" --port <redacted>", out)
    out = re.sub(
        r"/(?:Users|home|root|fast\d*|data\d*|mnt)/[^\s'\"):,]+",
        "<redacted_host_path>",
        out,
    )
    return out


def scan_privacy_leaks(text: str, context: str) -> list[str]:
    """Return `[Evolith-Priv-01]` violations if `text` contains private IPs, SSH ports, or host paths."""
    violations: list[str] = []
    if not text:
        return violations
    for label, pattern in (
        ("private IPv4 address", _PRIVATE_IPV4_RE),
        ("SSH user@host target", _USER_AT_HOST_RE),
        ("SSH port flag", _SSH_PORT_FLAG_RE),
        ("private host filesystem path", _HOST_ABS_PATH_RE),
    ):
        m = pattern.search(text)
        if m is not None:
            snippet = m.group(1) if m.lastindex else m.group(0).strip()
            violations.append(
                f"[Evolith-Priv-01] {context} contains {label} `{snippet}` | "
                "tracked knowledge capsules and guards must never leak intranet IPs, SSH ports, "
                "usernames, or host filesystem paths | "
                "Fix: scrub host-specific identifiers via `sanitize_telemetry_text()` or use repo-relative paths."
            )
    return violations


class InvalidationFingerprint(BaseModel):
    """Hardware, topology, and watched-source digest governing fact validity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpu_arch: str
    interconnect: str = ""
    topology_key: str = ""
    compiler_toolchain: str = ""
    evidence_attribution: HardwareEvidenceAttribution = HardwareEvidenceAttribution.UNSPECIFIED
    system_identity_digest: str = ""
    watched_file_hashes: dict[str, str] = Field(default_factory=dict)
    runtime_tags: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_arch(self) -> InvalidationFingerprint:
        if not self.gpu_arch.strip():
            raise ValueError(
                "[Evolith-KDG-02] `InvalidationFingerprint.gpu_arch` must be non-empty | "
                "hardware facts cannot float across incompatible accelerator architectures | "
                "Fix: pass the resolved accelerator arch (e.g. `sm120` or `sail_ppu`)."
            )
        return self


def compute_fact_id(
    *,
    kind: FactKind,
    gpu_arch: str,
    subject_key: str,
    scope_roots: Sequence[str] = (),
    topology_key: str = "",
) -> str:
    raw_obj: dict[str, Any] = {
        "kind": kind.value,
        "arch": _canonical_arch_family(gpu_arch),
        "subject": subject_key.strip(),
        "roots": sorted({r.strip().strip("/") for r in scope_roots if r.strip()}),
    }
    clean_topo = topology_key.strip().lower()
    if clean_topo:
        raw_obj["topology"] = clean_topo
    payload = json.dumps(
        raw_obj,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "fact-" + hashlib.sha256(payload).hexdigest()[:12]


class DistilledFact(BaseModel):
    """Evidence-pinned, staleness-aware empirical hardware or engine fact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.distilled_fact.v1", "evolith.distilled_fact.v2"] = (
        "evolith.distilled_fact.v2"
    )
    fact_id: str = ""
    kind: FactKind
    evidence_kind: CausalEvidenceKind
    subject_key: str
    co_resident_subjects: tuple[str, ...] = ()
    scope_roots: tuple[str, ...] = ()
    model_families: tuple[str, ...] = ()
    primitive_ids: tuple[str, ...] = ()
    summary: str
    actionable_rule: str
    evidence_sha256: str
    source_candidate_ids: tuple[str, ...] = ()
    fingerprint: InvalidationFingerprint
    minimized_witness: dict[str, Any] | None = None
    superseded_by_guard_id: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    @model_validator(mode="after")
    def _enforce_epistemic_hygiene(self) -> DistilledFact:
        if not self.subject_key.strip():
            raise ValueError("[Evolith-KDG-03] `subject_key` must be non-empty")
        if not self.summary.strip() or len(self.summary) > 360:
            raise ValueError("[Evolith-KDG-03] `summary` must be 1..360 chars")
        if not self.actionable_rule.strip() or len(self.actionable_rule) > 360:
            raise ValueError("[Evolith-KDG-03] `actionable_rule` must be 1..360 chars")
        if not _SHA256_RE.match(self.evidence_sha256):
            raise ValueError(
                f"[Evolith-KDG-04] Invalid `evidence_sha256` `{self.evidence_sha256}` | "
                "every distilled fact must anchor to a 64-hex SHA-256 telemetry receipt | "
                "Fix: compute `hashlib.sha256(receipt_bytes).hexdigest()`."
            )
        if self.kind == FactKind.MULTI_OP_CONTENTION and not any(
            s.strip() for s in self.co_resident_subjects
        ):
            raise ValueError(
                "[Evolith-KDG-05] `MULTI_OP_CONTENTION` requires non-empty `co_resident_subjects` | "
                "cross-stream or multi-operator contention facts must identify the contending peer operator(s) | "
                "Fix: populate `co_resident_subjects` (e.g. `('mhc_stream',)`)."
            )
        if self.minimized_witness is not None:
            witness_bytes = json.dumps(
                self.minimized_witness, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            if len(witness_bytes) > 2048:
                raise ValueError(
                    f"[Evolith-KDG-07] `minimized_witness` exceeds 2048 bytes ({len(witness_bytes)} B) | "
                    "tracked capsules must embed compact summaries rather than raw traces | "
                    "Fix: trim witness payload to essential scalar metrics and status fields."
                )

        priv_checks: list[tuple[str, str]] = [
            ("DistilledFact.subject_key", self.subject_key),
            ("DistilledFact.summary", self.summary),
            ("DistilledFact.actionable_rule", self.actionable_rule),
            ("InvalidationFingerprint.interconnect", self.fingerprint.interconnect),
            ("InvalidationFingerprint.compiler_toolchain", self.fingerprint.compiler_toolchain),
        ]
        for k, v in sorted(self.fingerprint.runtime_tags.items()):
            priv_checks.append((f"InvalidationFingerprint.runtime_tags[{k}]", f"{k}={v}"))
        if self.minimized_witness is not None:
            priv_checks.append(
                (
                    "DistilledFact.minimized_witness",
                    json.dumps(self.minimized_witness, sort_keys=True),
                )
            )
        for ctx, txt in priv_checks:
            leaks = scan_privacy_leaks(txt, ctx)
            if leaks:
                raise ValueError(leaks[0])

        attr = self.fingerprint.evidence_attribution
        if attr == HardwareEvidenceAttribution.HW0_UNCALIBRATED and self.kind in {
            FactKind.CONSTRUCTIVE_RECIPE,
            FactKind.FALSIFIED_MECHANISM,
        }:
            raise ValueError(
                f"[Evolith-KDG-16] `{self.kind.value}` cannot be admitted with `evidence_attribution=hw0_uncalibrated` | "
                "zero observed failures without a firing weakened-edge positive-control twin may reflect timing delay rather than hardware law (Lachesis HW0 uncal.) | "
                "Fix: calibrate with a positive-control twin (`hw0_calibrated_twin`) or record concrete silicon failure (`hw_observed`)."
            )
        if (
            attr == HardwareEvidenceAttribution.COMPILER_ORDERED_SASS
            and not self.fingerprint.compiler_toolchain.strip()
        ):
            raise ValueError(
                "[Evolith-KDG-16] `evidence_attribution=compiler_ordered_sass` requires non-empty `compiler_toolchain` | "
                "SASS-lowered compiler ordering (`CO`) can vanish across ptxas or driver-JIT versions | "
                "Fix: populate `InvalidationFingerprint.compiler_toolchain` (e.g. `ptxas_13.3`)."
            )

        distinct_cands = {c.strip() for c in self.source_candidate_ids if c.strip()}
        if self.kind == FactKind.FALSIFIED_MECHANISM:
            if (
                self.evidence_kind == CausalEvidenceKind.TWO_STRIKE_EMPIRICAL
                and len(distinct_cands) < 2
            ):
                raise ValueError(
                    "[Evolith-KDG-01] `FALSIFIED_MECHANISM` under `TWO_STRIKE_EMPIRICAL` requires "
                    f">= 2 distinct empirical candidate IDs, got {sorted(distinct_cands)} | "
                    "a single confounded multi-line patch failure may be an implementation bug rather than "
                    "a falsified physical mechanism | "
                    "Fix: keep single failures in short-term LineageMemory or verify via a Stage-1 ScoutProbe."
                )
            if self.evidence_kind == CausalEvidenceKind.MULTI_REGIME_SEESAW:
                raise ValueError(
                    "[Evolith-KDG-01] `MULTI_REGIME_SEESAW` cannot emit `FALSIFIED_MECHANISM` | "
                    "a mechanism that wins one regime and regresses another requires piecewise dispatch, not prohibition | "
                    "Fix: emit `FactKind.CROSSOVER_THRESHOLD`."
                )

        if not self.fact_id:
            computed = compute_fact_id(
                kind=self.kind,
                gpu_arch=self.fingerprint.gpu_arch,
                subject_key=self.subject_key,
                scope_roots=self.scope_roots,
                topology_key=self.fingerprint.topology_key,
            )
            object.__setattr__(self, "fact_id", computed)
        return self


def evaluate_fact_freshness(
    fact: DistilledFact,
    active_fingerprint: InvalidationFingerprint | None,
) -> tuple[FactFreshness, str]:
    """Check whether `fact` remains valid, stale (needs re-probe), or arch-mismatched."""
    if active_fingerprint is None:
        return FactFreshness.ACTIVE, "no active stack filter"

    fact_arch = _canonical_arch_family(fact.fingerprint.gpu_arch)
    if fact_arch in {"common", "all", "generic"}:
        return FactFreshness.ACTIVE, "arch-independent common capsule"
    active_arch = _canonical_arch_family(active_fingerprint.gpu_arch)
    if fact_arch != active_arch:
        return (
            FactFreshness.ARCH_MISMATCH,
            f"arch mismatch ({fact_arch} != {active_arch})",
        )

    f_ic = fact.fingerprint.interconnect.strip().lower()
    a_ic = active_fingerprint.interconnect.strip().lower()
    if f_ic and a_ic and f_ic != a_ic:
        return (
            FactFreshness.STALE_NEEDS_REPROBE,
            f"interconnect changed ({f_ic} -> {a_ic})",
        )

    f_topo = fact.fingerprint.topology_key.strip().lower()
    a_topo = active_fingerprint.topology_key.strip().lower()
    if f_topo and a_topo and f_topo != a_topo:
        return (
            FactFreshness.STALE_NEEDS_REPROBE,
            f"topology changed ({f_topo} -> {a_topo})",
        )

    f_sys = fact.fingerprint.system_identity_digest.strip().lower()
    a_sys = active_fingerprint.system_identity_digest.strip().lower()
    if f_sys and a_sys and f_sys != a_sys:
        return (
            FactFreshness.STALE_NEEDS_REPROBE,
            f"system identity changed ({f_sys[:8]} -> {a_sys[:8]})",
        )

    f_tc = fact.fingerprint.compiler_toolchain.strip().lower()
    a_tc = active_fingerprint.compiler_toolchain.strip().lower()
    if f_tc and a_tc and f_tc != a_tc:
        co_note = (
            " [compiler_ordered_sass CO]"
            if fact.fingerprint.evidence_attribution
            == HardwareEvidenceAttribution.COMPILER_ORDERED_SASS
            else ""
        )
        return (
            FactFreshness.STALE_NEEDS_REPROBE,
            f"compiler toolchain changed ({f_tc} -> {a_tc}){co_note}",
        )

    for tag_key in sorted(
        set(fact.fingerprint.runtime_tags) & set(active_fingerprint.runtime_tags)
    ):
        old_val = fact.fingerprint.runtime_tags[tag_key]
        new_val = active_fingerprint.runtime_tags[tag_key]
        if old_val != new_val:
            return (
                FactFreshness.STALE_NEEDS_REPROBE,
                f"runtime `{tag_key}` changed ({old_val} -> {new_val})",
            )

    tree_scanned = active_fingerprint.runtime_tags.get("target_tree_scanned") == "1"
    for rel_path in sorted(fact.fingerprint.watched_file_hashes):
        if rel_path not in active_fingerprint.watched_file_hashes:
            if tree_scanned:
                return (
                    FactFreshness.STALE_NEEDS_REPROBE,
                    f"watched file `{rel_path}` missing in target tree",
                )
            continue
        old_sha = fact.fingerprint.watched_file_hashes[rel_path]
        new_sha = active_fingerprint.watched_file_hashes[rel_path]
        if old_sha != new_sha:
            return (
                FactFreshness.STALE_NEEDS_REPROBE,
                f"watched file `{rel_path}` hash changed ({old_sha[:8]} -> {new_sha[:8]})",
            )

    return FactFreshness.ACTIVE, "verified on current stack"


def _normalize_unsupported_subject(path_tokens: tuple[str, ...]) -> str:
    cleaned = [t for t in path_tokens if not re.match(r"^chunk_\d+|^T=\d+|^M=\d+|^K=\d+", t)]
    return ".".join(cleaned[-2:] if len(cleaned) >= 2 else (cleaned or path_tokens))


def distill_facts_from_scout_telemetry(
    telemetry_payload: Mapping[str, Any],
    *,
    evidence_sha256: str,
    candidate_id: str,
    fingerprint: InvalidationFingerprint,
    scope_roots: tuple[str, ...] = (),
    min_crossover_margin: float = 0.025,
) -> list[DistilledFact]:
    """Deterministically extract `DistilledFact`s from Stage-1 GPU Scout JSON telemetry."""
    distilled_by_id: dict[str, DistilledFact] = {}
    cands = (candidate_id,) if candidate_id.strip() else ()

    def _add(fact: DistilledFact) -> None:
        distilled_by_id.setdefault(fact.fact_id, fact)

    # 1. Explicit canonical sections (`crossover_sweeps`, `resource_ceilings`, `alignment_sweet_spots`, `falsified_configs`)
    for item in telemetry_payload.get("resource_ceilings") or ():
        if isinstance(item, Mapping) and item.get("subject_key") and item.get("summary"):
            _add(
                DistilledFact(
                    kind=FactKind.RESOURCE_CEILING,
                    evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                    subject_key=str(item["subject_key"]),
                    scope_roots=scope_roots,
                    summary=str(item["summary"])[:350],
                    actionable_rule=str(item.get("actionable_rule") or item["summary"])[:350],
                    evidence_sha256=evidence_sha256,
                    source_candidate_ids=cands,
                    fingerprint=fingerprint,
                )
            )

    for item in telemetry_payload.get("alignment_sweet_spots") or ():
        if isinstance(item, Mapping) and item.get("subject_key") and item.get("summary"):
            _add(
                DistilledFact(
                    kind=FactKind.ALIGNMENT_SWEET_SPOT,
                    evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                    subject_key=str(item["subject_key"]),
                    scope_roots=scope_roots,
                    summary=str(item["summary"])[:350],
                    actionable_rule=str(item.get("actionable_rule") or item["summary"])[:350],
                    evidence_sha256=evidence_sha256,
                    source_candidate_ids=cands,
                    fingerprint=fingerprint,
                )
            )

    for item in telemetry_payload.get("constructive_recipes") or ():
        if isinstance(item, Mapping) and item.get("subject_key") and item.get("summary"):
            _add(
                DistilledFact(
                    kind=FactKind.CONSTRUCTIVE_RECIPE,
                    evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                    subject_key=str(item["subject_key"]),
                    scope_roots=scope_roots,
                    summary=sanitize_telemetry_text(str(item["summary"]))[:350],
                    actionable_rule=sanitize_telemetry_text(
                        str(item.get("actionable_rule") or item["summary"])
                    )[:350],
                    evidence_sha256=evidence_sha256,
                    source_candidate_ids=cands,
                    fingerprint=fingerprint,
                )
            )

    for item in telemetry_payload.get("multi_op_contentions") or ():
        if (
            isinstance(item, Mapping)
            and item.get("subject_key")
            and item.get("summary")
            and item.get("co_resident_subjects")
        ):
            peers = tuple(str(x) for x in item["co_resident_subjects"] if str(x).strip())
            if peers:
                _add(
                    DistilledFact(
                        kind=FactKind.MULTI_OP_CONTENTION,
                        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                        subject_key=str(item["subject_key"]),
                        co_resident_subjects=peers,
                        scope_roots=scope_roots,
                        summary=sanitize_telemetry_text(str(item["summary"]))[:350],
                        actionable_rule=sanitize_telemetry_text(
                            str(item.get("actionable_rule") or item["summary"])
                        )[:350],
                        evidence_sha256=evidence_sha256,
                        source_candidate_ids=cands,
                        fingerprint=fingerprint,
                    )
                )

    # 2. Recursive scan for unsupported/error hardware configurations (`{"supported": False, "error": ...}`)
    unsupported_groups: dict[str, str] = {}

    def _walk_errors(node: Any, path: tuple[str, ...]) -> None:
        if isinstance(node, Mapping):
            if node.get("supported") is False and "error" in node:
                subj = _normalize_unsupported_subject(path)
                err_txt = sanitize_telemetry_text(str(node.get("error") or "unsupported").strip())
                unsupported_groups.setdefault(subj, err_txt)
                return
            for k, v in node.items():
                _walk_errors(v, (*path, str(k)))

    _walk_errors(telemetry_payload, ())
    for subj, err_txt in sorted(unsupported_groups.items()):
        _add(
            DistilledFact(
                kind=FactKind.FALSIFIED_MECHANISM,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key=f"scout_unsupported.{subj}",
                scope_roots=scope_roots,
                summary=(
                    f"Hardware scout falsified `{subj}` on {fingerprint.gpu_arch}: "
                    f"supported=False ({err_txt[:120]})"
                )[:350],
                actionable_rule=(
                    f"Do not enable `{subj}` on {fingerprint.gpu_arch}; keep execution on "
                    "supported unpartitioned/validated paths."
                )[:350],
                evidence_sha256=evidence_sha256,
                source_candidate_ids=cands,
                fingerprint=fingerprint,
            )
        )

    # 3. Dimensional speedup sweep detector (e.g. `exp1_mla_prefill -> T=64..8192 -> full_cr1 -> speedup`)
    for top_key, top_val in sorted(telemetry_payload.items()):
        if not isinstance(top_val, Mapping):
            continue
        dim_points: list[tuple[str, int, Mapping[str, Any]]] = []
        for k, v in top_val.items():
            m = _DIM_KEY_RE.match(str(k))
            if m is not None and isinstance(v, Mapping):
                dim_points.append((m.group(1), int(m.group(2)), v))
        if len(dim_points) < 3:
            continue
        dim_name = dim_points[0][0]
        dim_points.sort(key=lambda item: item[1])

        # Collect series per sub-variant (or direct `speedup` at the dim point)
        series_by_sub: dict[str, list[tuple[int, float]]] = {}
        for _, dim_val, cell in dim_points:
            if isinstance(cell.get("speedup"), (int, float)):
                cos_ok = float(cell.get("cos_sim", 1.0)) >= 0.999
                if cos_ok:
                    series_by_sub.setdefault("default", []).append(
                        (dim_val, float(cell["speedup"]))
                    )
            for sub_k, sub_v in cell.items():
                if isinstance(sub_v, Mapping) and isinstance(sub_v.get("speedup"), (int, float)):
                    cos_ok = float(sub_v.get("cos_sim", 1.0)) >= 0.999
                    if cos_ok:
                        series_by_sub.setdefault(str(sub_k), []).append(
                            (dim_val, float(sub_v["speedup"]))
                        )

        for sub_name, pts in sorted(series_by_sub.items()):
            if len(pts) < 3:
                continue
            wins = [(d, s) for d, s in pts if s >= 1.0 + min_crossover_margin]
            losses = [(d, s) for d, s in pts if s <= 1.0 - min_crossover_margin]
            subj = f"{top_key}.{sub_name}" if sub_name != "default" else str(top_key)

            if wins and losses:
                first_win_dim = wins[0][0]
                all_above_win = all(s >= 1.0 for d, s in pts if d >= first_win_dim)
                if all_above_win:
                    min_loss = min(s for _, s in losses)
                    max_win = max(s for _, s in wins)
                    _add(
                        DistilledFact(
                            kind=FactKind.CROSSOVER_THRESHOLD,
                            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                            subject_key=subj,
                            scope_roots=scope_roots,
                            summary=(
                                f"`{subj}` crosses 1.0x at `{dim_name} >= {first_win_dim}` "
                                f"(peak {max_win:.3f}x vs {min_loss:.3f}x below threshold)"
                            )[:350],
                            actionable_rule=(
                                f"Dispatch `{subj}` strictly when `{dim_name} >= {first_win_dim}`; "
                                f"keep baseline kernel for `{dim_name} < {first_win_dim}`."
                            )[:350],
                            evidence_sha256=evidence_sha256,
                            source_candidate_ids=cands,
                            fingerprint=fingerprint,
                        )
                    )
            elif len(losses) == len(pts):
                lo_s = min(s for _, s in pts)
                hi_s = max(s for _, s in pts)
                _add(
                    DistilledFact(
                        kind=FactKind.FALSIFIED_MECHANISM,
                        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                        subject_key=subj,
                        scope_roots=scope_roots,
                        summary=(
                            f"`{subj}` regressed across all {len(pts)} measured `{dim_name}` points "
                            f"({lo_s:.3f}x..{hi_s:.3f}x < 1.0x)"
                        )[:350],
                        actionable_rule=(
                            f"Do not dispatch candidate kernel on `{subj}` across `{dim_name}={pts[0][0]}..{pts[-1][0]}`; "
                            "retain baseline implementation."
                        )[:350],
                        evidence_sha256=evidence_sha256,
                        source_candidate_ids=cands,
                        fingerprint=fingerprint,
                    )
                )

    return list(distilled_by_id.values())


def distill_fact_from_regime_seesaw(
    *,
    candidate_id: str,
    niche_key: str,
    primary_profile: str,
    primary_gain: float,
    regressed_profile: str,
    regressed_gain: float,
    evidence_sha256: str,
    fingerprint: InvalidationFingerprint,
    scope_roots: tuple[str, ...] = (),
    min_primary_win: float = 0.02,
    max_secondary_loss: float = -0.015,
) -> DistilledFact | None:
    """Extract a `CROSSOVER_THRESHOLD` fact when a parity-clean candidate wins one regime and loses another."""
    if primary_gain < min_primary_win or regressed_gain > max_secondary_loss:
        return None
    subj = f"regime_seesaw.{niche_key}:{primary_profile}_vs_{regressed_profile}"
    return DistilledFact(
        kind=FactKind.CROSSOVER_THRESHOLD,
        evidence_kind=CausalEvidenceKind.MULTI_REGIME_SEESAW,
        subject_key=subj,
        scope_roots=scope_roots,
        summary=(
            f"Regime seesaw on `{niche_key}` ({candidate_id}): `{primary_profile}` {primary_gain:+.2%} "
            f"vs `{regressed_profile}` {regressed_gain:+.2%}"
        )[:350],
        actionable_rule=(
            f"Isolate `{niche_key}` via piecewise batch/token/capture gating so `{primary_profile}` "
            f"activates the fast path while `{regressed_profile}` stays on the zero-regression path."
        )[:350],
        evidence_sha256=evidence_sha256,
        source_candidate_ids=(candidate_id,),
        fingerprint=fingerprint,
    )


def distill_facts_from_two_strike_niches(
    candidates: Sequence[Mapping[str, Any]],
    *,
    fingerprint: InvalidationFingerprint,
    scope_roots: tuple[str, ...] = (),
    max_flat_gain: float = 0.005,
) -> list[DistilledFact]:
    """Distill `TWO_STRIKE_EMPIRICAL` facts when >=2 independent non-crashing trials stall on the same niche."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in candidates:
        status = str(row.get("status") or "")
        if status not in {"screen_rejected", "verify_rejected"}:
            continue
        niche = str(row.get("niche_key") or "").strip()
        if not niche or niche == "(plane=auto,target=deepseek_v41)":
            continue
        reason = str(row.get("failure_reason") or "").lower()
        # Exclude hard crashes/OOMs (implementation bugs); only count clean low-gain measurements.
        if any(tok in reason for tok in ("error", "oom", "out of memory", "mismatch", "panic")):
            continue
        gain = max(
            float(row.get("geomean_gain") or 0.0),
            float(row.get("screen_gain") or 0.0),
        )
        if gain <= max_flat_gain:
            grouped.setdefault(niche, []).append(row)

    out: list[DistilledFact] = []
    for niche, rows in sorted(grouped.items()):
        cids = tuple(dict.fromkeys(str(r["candidate_id"]) for r in rows if r.get("candidate_id")))
        if len(cids) < 2:
            continue
        receipt_bytes = json.dumps(
            [
                {"id": str(r.get("candidate_id")), "reason": str(r.get("failure_reason"))}
                for r in rows
            ],
            sort_keys=True,
        ).encode("utf-8")
        ev_sha = hashlib.sha256(receipt_bytes).hexdigest()
        best = max(
            max(float(r.get("geomean_gain") or 0.0), float(r.get("screen_gain") or 0.0))
            for r in rows
        )
        out.append(
            DistilledFact(
                kind=FactKind.FALSIFIED_MECHANISM,
                evidence_kind=CausalEvidenceKind.TWO_STRIKE_EMPIRICAL,
                subject_key=f"low_roi_niche.{niche}",
                scope_roots=scope_roots,
                summary=(
                    f"Empirical 2-strike ceiling on `{niche}` across {len(cids)} clean trials "
                    f"({', '.join(cids[:3])}): best gain {best:+.2%} <= {max_flat_gain:+.2%}"
                )[:350],
                actionable_rule=(
                    f"Deprioritize standalone `{niche}` micro-tweaks on {fingerprint.gpu_arch}; "
                    "pivot to a higher-Amdahl phase."
                )[:350],
                evidence_sha256=ev_sha,
                source_candidate_ids=cids,
                fingerprint=fingerprint,
            )
        )
    return out


class FrozenFactSnapshot(BaseModel):
    """Epoch-frozen snapshot loaded in the APC-cached static prefix of Proposer prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.fact_snapshot.v1"] = "evolith.fact_snapshot.v1"
    epoch: int = 0
    facts: tuple[DistilledFact, ...] = ()


class EpochCompactionReport(BaseModel):
    """Receipt emitted when compacting `session_delta.jsonl` into `frozen_snapshot.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    new_epoch: int
    previous_frozen_count: int
    delta_ingested_count: int
    pruned_by_promoted_guards: int
    pruned_by_low_roi: int = 0
    deduplicated_count: int
    final_frozen_count: int
    snapshot_sha256: str


def distill_recipe_from_accepted_candidate(
    *,
    candidate_id: str,
    hypothesis: str,
    metric_delta: str,
    geomean_gain: float,
    changed_files: Sequence[str],
    evidence_sha256: str,
    fingerprint: InvalidationFingerprint,
    model_family: str | None = None,
    primitive_id: str | None = None,
    niche_key: str = "",
    abba_run_ids: Sequence[str] = (),
    evidence_kind: CausalEvidenceKind | None = None,
) -> DistilledFact:
    """Deterministically distill a `CONSTRUCTIVE_RECIPE` capsule from a verified `ACCEPTED` winner."""
    clean_abba_ids = [r.strip() for r in abba_run_ids if r.strip()]
    has_exact_4_abba = len(clean_abba_ids) == 4 and len(set(clean_abba_ids)) == 4
    resolved_evidence_kind = (
        evidence_kind
        if evidence_kind is not None
        else (
            CausalEvidenceKind.VERIFIED_ABBA_WINNER
            if has_exact_4_abba
            else CausalEvidenceKind.PAIRED_REPEAT_WINNER
        )
    )
    if resolved_evidence_kind == CausalEvidenceKind.VERIFIED_ABBA_WINNER and not has_exact_4_abba:
        raise ValueError(
            f"[Evolith-KDG-14] Candidate `{candidate_id}` cannot distill `evidence_kind='verified_abba_winner'` "
            f"with `abba_run_ids={clean_abba_ids!r}` | "
            "verified_abba_winner requires exact 4 distinct interleaved `[A1, B1, B2, A2]` run IDs | "
            "Fix: omit `evidence_kind` (defaults to `paired_repeat_winner`) or pass exact 4 distinct `abba_run_ids`."
        )
    clean_hyp = sanitize_telemetry_text(hypothesis.strip() or "Verified performance optimization")
    clean_delta = sanitize_telemetry_text(metric_delta.strip())
    scope_roots = tuple(sorted({f.strip().strip("/") for f in changed_files if f.strip()}))
    mf_tag = (model_family or "").strip()
    prim_tag = (primitive_id or "").strip()
    niche_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (niche_key or candidate_id).strip()).strip("_")
    subj = f"accepted_recipe.{prim_tag or mf_tag or 'engine'}.{niche_slug or candidate_id}"[:160]
    gain_str = f"{geomean_gain:+.2%}"
    summary = (
        f"Verified winner `{candidate_id}` ({gain_str}"
        + (f", {clean_delta}" if clean_delta else "")
        + f"): {clean_hyp}"
    )[:350]
    actionable = (
        f"Preserve and build upon `{candidate_id}` pattern ({clean_hyp})"
        + (f" on primitive `{prim_tag}`" if prim_tag else "")
        + (f" for `{mf_tag}`" if mf_tag else "")
        + "."
    )[:350]
    witness: dict[str, Any] = {
        "candidate_id": candidate_id,
        "geomean_gain": round(float(geomean_gain), 6),
        "changed_files": list(scope_roots[:8]),
    }
    if clean_abba_ids:
        witness["abba_run_ids"] = clean_abba_ids
    return DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=resolved_evidence_kind,
        subject_key=subj,
        scope_roots=scope_roots,
        model_families=(mf_tag,) if mf_tag else (),
        primitive_ids=(prim_tag,) if prim_tag else (),
        summary=summary,
        actionable_rule=actionable,
        evidence_sha256=evidence_sha256,
        source_candidate_ids=(candidate_id,),
        fingerprint=fingerprint,
        minimized_witness=witness,
    )


_KIND_PRIORITY_RANK: dict[FactKind, int] = {
    FactKind.RESOURCE_CEILING: 0,
    FactKind.CONSTRUCTIVE_RECIPE: 1,
    FactKind.CROSSOVER_THRESHOLD: 2,
    FactKind.ALIGNMENT_SWEET_SPOT: 3,
    FactKind.MULTI_OP_CONTENTION: 4,
    FactKind.FALSIFIED_MECHANISM: 5,
}


def _fact_matches_model_or_primitives(
    fact: DistilledFact,
    *,
    model_family: str | None,
    primitive_ids: tuple[str, ...],
) -> tuple[bool, bool]:
    """Return `(eligible, exact_scoped_match)` for `model_family` & `primitive_ids`."""
    req_mf = (model_family or "").strip().lower()
    req_prims = {p.strip() for p in primitive_ids if p.strip()}
    fact_mfs = {m.strip().lower() for m in fact.model_families if m.strip()}
    fact_prims = {p.strip() for p in fact.primitive_ids if p.strip()}

    mf_match = bool(req_mf and fact_mfs and req_mf in fact_mfs)
    prim_match = bool(req_prims and fact_prims and (req_prims & fact_prims))

    if req_mf and fact_mfs and not mf_match and not prim_match:
        return False, False
    return True, (mf_match or prim_match)


def _deterministic_fact_sort_key(
    fact: DistilledFact,
    *,
    exact_scoped_match: bool,
) -> tuple[int, int, str]:
    """APC-safe deterministic priority key: safety ceilings > scoped recipes/crossovers > general > falsified."""
    if fact.kind == FactKind.RESOURCE_CEILING:
        tier = 0
    elif exact_scoped_match and fact.kind in {
        FactKind.CONSTRUCTIVE_RECIPE,
        FactKind.CROSSOVER_THRESHOLD,
        FactKind.ALIGNMENT_SWEET_SPOT,
    }:
        tier = 1
    elif fact.kind in {
        FactKind.MULTI_OP_CONTENTION,
        FactKind.CONSTRUCTIVE_RECIPE,
        FactKind.CROSSOVER_THRESHOLD,
        FactKind.ALIGNMENT_SWEET_SPOT,
    }:
        tier = 2
    else:
        tier = 3
    return (tier, _KIND_PRIORITY_RANK.get(fact.kind, 9), fact.fact_id)


def _select_and_format_facts(
    facts: Sequence[DistilledFact],
    *,
    allowed_roots: tuple[str, ...],
    active_fingerprint: InvalidationFingerprint | None,
    max_chars: int,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> tuple[list[str], tuple[str, ...]]:
    """Filter, deterministically rank, and format facts within `max_chars`, returning `(bullets, injected_fact_ids)`."""
    eligible: list[tuple[tuple[int, int, str], DistilledFact, FactFreshness, str]] = []
    for fact in facts:
        if not _roots_overlap(fact.scope_roots, allowed_roots):
            continue
        ok_scope, exact_match = _fact_matches_model_or_primitives(
            fact, model_family=model_family, primitive_ids=primitive_ids
        )
        if not ok_scope:
            continue
        freshness, why = evaluate_fact_freshness(fact, active_fingerprint)
        if freshness == FactFreshness.ARCH_MISMATCH:
            continue
        eligible.append(
            (
                _deterministic_fact_sort_key(fact, exact_scoped_match=exact_match),
                fact,
                freshness,
                why,
            )
        )

    eligible.sort(key=lambda item: item[0])
    lines: list[str] = []
    injected_ids: list[str] = []
    used = 0
    for _, fact, freshness, why in eligible:
        if freshness == FactFreshness.STALE_NEEDS_REPROBE:
            bullet = (
                f"- [UNVERIFIED_ON_CURRENT_STACK: {why}] ({fact.kind.value}) "
                f"{fact.summary} — Re-verify with Stage-1 ScoutProbe before relying on this bound."
            )
        else:
            bullet = f"- [{fact.kind.value.upper()}] {fact.summary} -> {fact.actionable_rule}"
        if used + len(bullet) + 1 > max_chars:
            break
        lines.append(bullet)
        injected_ids.append(fact.fact_id)
        used += len(bullet) + 1
    return lines, tuple(injected_ids)


def _format_fact_lines(
    facts: Sequence[DistilledFact],
    *,
    allowed_roots: tuple[str, ...],
    active_fingerprint: InvalidationFingerprint | None,
    max_chars: int,
    model_family: str | None = None,
    primitive_ids: tuple[str, ...] = (),
) -> list[str]:
    lines, _ = _select_and_format_facts(
        facts,
        allowed_roots=allowed_roots,
        active_fingerprint=active_fingerprint,
        max_chars=max_chars,
        model_family=model_family,
        primitive_ids=primitive_ids,
    )
    return lines


class FactLedger:
    """APC-preserving Dual-Watermark Knowledge Store (`frozen_snapshot.json` + `session_delta.jsonl`)."""

    def __init__(self, knowledge_dir: Path) -> None:
        self.knowledge_dir = knowledge_dir
        self.snapshot_path = knowledge_dir / "frozen_snapshot.json"
        self.delta_path = knowledge_dir / "session_delta.jsonl"

    def load_frozen_snapshot(self) -> FrozenFactSnapshot:
        if not self.snapshot_path.is_file():
            return FrozenFactSnapshot()
        return FrozenFactSnapshot.model_validate_json(
            self.snapshot_path.read_text(encoding="utf-8")
        )

    def load_session_deltas(self) -> list[DistilledFact]:
        if not self.delta_path.is_file():
            return []
        out: list[DistilledFact] = []
        for raw_line in self.delta_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            out.append(DistilledFact.model_validate_json(line))
        return out

    def append_session_facts(self, facts: Sequence[DistilledFact]) -> list[DistilledFact]:
        """Append new causal facts to `session_delta.jsonl` without touching `frozen_snapshot.json`."""
        if not facts:
            return []
        frozen = self.load_frozen_snapshot()
        deltas = self.load_session_deltas()
        existing_ids = {f.fact_id for f in (*frozen.facts, *deltas)}
        accepted: list[DistilledFact] = []
        for f in facts:
            if f.fact_id not in existing_ids:
                accepted.append(f)
                existing_ids.add(f.fact_id)
        if not accepted:
            return []
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        with self.delta_path.open("a", encoding="utf-8") as fh:
            for f in accepted:
                fh.write(f.model_dump_json() + "\n")
        return accepted

    def render_frozen_prefix_section_with_ids(
        self,
        *,
        allowed_roots: tuple[str, ...] = (),
        active_fingerprint: InvalidationFingerprint | None = None,
        max_chars: int = 3500,
        model_family: str | None = None,
        primitive_ids: tuple[str, ...] = (),
    ) -> tuple[str, tuple[str, ...]]:
        """Render byte-stable epoch-frozen facts and return `(section_text, injected_fact_ids)`."""
        if max_chars <= 0:
            return "", ()
        snap = self.load_frozen_snapshot()
        if not snap.facts:
            return "", ()
        header = f"[Epoch-Frozen Distilled FactLedger (Epoch {snap.epoch})]\n"
        bullet_budget = max_chars - len(header)
        if bullet_budget <= 0:
            return "", ()
        bullets, injected_ids = _select_and_format_facts(
            snap.facts,
            allowed_roots=allowed_roots,
            active_fingerprint=active_fingerprint,
            max_chars=bullet_budget,
            model_family=model_family,
            primitive_ids=primitive_ids,
        )
        if not bullets:
            return "", ()
        return header + "\n".join(bullets), injected_ids

    def render_frozen_prefix_section(
        self,
        *,
        allowed_roots: tuple[str, ...] = (),
        active_fingerprint: InvalidationFingerprint | None = None,
        max_chars: int = 3500,
        model_family: str | None = None,
        primitive_ids: tuple[str, ...] = (),
    ) -> str:
        """Render byte-stable epoch-frozen facts for the APC-cached prompt prefix."""
        rendered, _ = self.render_frozen_prefix_section_with_ids(
            allowed_roots=allowed_roots,
            active_fingerprint=active_fingerprint,
            max_chars=max_chars,
            model_family=model_family,
            primitive_ids=primitive_ids,
        )
        return rendered

    def render_session_delta_section_with_ids(
        self,
        *,
        allowed_roots: tuple[str, ...] = (),
        active_fingerprint: InvalidationFingerprint | None = None,
        max_chars: int = 2000,
        model_family: str | None = None,
        primitive_ids: tuple[str, ...] = (),
    ) -> tuple[str, tuple[str, ...]]:
        """Render intra-session newly distilled facts and return `(section_text, injected_fact_ids)`."""
        if max_chars <= 0:
            return "", ()
        deltas = self.load_session_deltas()
        if not deltas:
            return "", ()
        header = "[Intra-Session Newly Distilled Hardware/Regime Facts (Tail Delta)]\n"
        bullet_budget = max_chars - len(header)
        if bullet_budget <= 0:
            return "", ()
        bullets, injected_ids = _select_and_format_facts(
            deltas,
            allowed_roots=allowed_roots,
            active_fingerprint=active_fingerprint,
            max_chars=bullet_budget,
            model_family=model_family,
            primitive_ids=primitive_ids,
        )
        if not bullets:
            return "", ()
        return header + "\n".join(bullets), injected_ids

    def render_session_delta_section(
        self,
        *,
        allowed_roots: tuple[str, ...] = (),
        active_fingerprint: InvalidationFingerprint | None = None,
        max_chars: int = 2000,
        model_family: str | None = None,
        primitive_ids: tuple[str, ...] = (),
    ) -> str:
        """Render intra-session newly distilled facts for the dynamic prompt tail (APC-safe)."""
        rendered, _ = self.render_session_delta_section_with_ids(
            allowed_roots=allowed_roots,
            active_fingerprint=active_fingerprint,
            max_chars=max_chars,
            model_family=model_family,
            primitive_ids=primitive_ids,
        )
        return rendered

    def compact_epoch(
        self,
        *,
        max_facts: int = 32,
        max_chars: int = 5000,
        promoted_guard_ids: Collection[str] = (),
        superseded_subjects: Collection[str] = (),
        dead_fact_ids: Collection[str] = (),
        fact_roi_scores: Mapping[str, float] | None = None,
    ) -> EpochCompactionReport:
        """Compact `session_delta.jsonl` into a new `frozen_snapshot.json` epoch with subtractive GC."""
        prev = self.load_frozen_snapshot()
        deltas = self.load_session_deltas()
        guard_set = set(promoted_guard_ids)
        subject_set = {s.strip() for s in superseded_subjects if s.strip()}
        dead_set = {fid.strip() for fid in dead_fact_ids if fid.strip()}
        roi_map = dict(fact_roi_scores) if fact_roi_scores else {}

        pruned_guards = 0
        pruned_low_roi = 0
        dedup_dropped = 0
        by_key: dict[tuple[str, str, str, str], DistilledFact] = {}

        for f in (*prev.facts, *deltas):
            if (f.superseded_by_guard_id and f.superseded_by_guard_id in guard_set) or any(
                fnmatch.fnmatchcase(f.subject_key.strip(), pat) for pat in subject_set
            ):
                pruned_guards += 1
                continue
            if f.fact_id in dead_set:
                pruned_low_roi += 1
                continue
            dedup_key = (
                f.kind.value,
                _canonical_arch_family(f.fingerprint.gpu_arch),
                f.fingerprint.topology_key.strip().lower(),
                f.subject_key,
            )
            if dedup_key in by_key:
                dedup_dropped += 1
            by_key[dedup_key] = f

        ordered = list(by_key.values())
        if roi_map:
            # Stable sort ascending by observed ROI; unobserved newly distilled facts default
            # to 1.0 (exploration priority) so fresh receipts are not evicted ahead of low-ROI
            # historical facts under `max_facts` / `max_chars`.
            ordered.sort(key=lambda f: roi_map.get(f.fact_id, 1.0))
        if len(ordered) > max_facts:
            ordered = ordered[-max_facts:]

        # Enforce total rendered character budget (keep newest / highest-ROI entries within `max_chars`)
        kept_rev: list[DistilledFact] = []
        char_used = 0
        for f in reversed(ordered):
            est_len = len(f.summary) + len(f.actionable_rule) + 36
            if char_used + est_len > max_chars and kept_rev:
                break
            kept_rev.append(f)
            char_used += est_len
        final_facts = tuple(reversed(kept_rev))

        new_snap = FrozenFactSnapshot(epoch=prev.epoch + 1, facts=final_facts)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        canonical_bytes = json.dumps(
            new_snap.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        snap_sha = hashlib.sha256(canonical_bytes).hexdigest()

        tmp_file = self.snapshot_path.with_suffix(".json.tmp")
        tmp_file.write_text(new_snap.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp_file.replace(self.snapshot_path)
        if self.delta_path.is_file():
            self.delta_path.write_text("", encoding="utf-8")

        return EpochCompactionReport(
            new_epoch=new_snap.epoch,
            previous_frozen_count=len(prev.facts),
            delta_ingested_count=len(deltas),
            pruned_by_promoted_guards=pruned_guards,
            pruned_by_low_roi=pruned_low_roi,
            deduplicated_count=dedup_dropped,
            final_frozen_count=len(final_facts),
            snapshot_sha256=snap_sha,
        )

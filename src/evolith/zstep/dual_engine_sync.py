"""Bidirectional `zstep` <-> `XEngine` dual-engine synchronization and promotion.

Single-Source Evolution + Dual-Target Promotion:
- `evolith` runs measured evolution against its canonical engine workspace (`zstep`).
- When a candidate is `ACCEPTED`, `export_dual_engine_patches` automatically emits
  both `candidate.zstep.patch` and the bijectively rewritten `candidate.xengine.patch`
  alongside a SHA-256 `dual-engine-sync-manifest.json` receipt.
- `promote_accepted_candidate_to_engines` (fail-closed on non-`ACCEPTED` candidates),
  `sync_git_revision_between_engines`, and `check_dual_engine_drift` keep `zstep` and
  `XEngine` synchronized with zero identifier or path drift.
"""

from __future__ import annotations

from enum import Enum
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.zstep.archive import ZStepArchive
from evolith.zstep.task import CandidateStatus

DUAL_ENGINE_SYNC_SCHEMA_VERSION = "evolith.dual_engine_sync.v1"


class SyncDirection(str, Enum):
    ZSTEP_TO_XENGINE = "zstep-to-xengine"
    XENGINE_TO_ZSTEP = "xengine-to-zstep"


EXACT_PATH_MAP_Z2X: dict[str, str] = {
    "crates/zs-server/src/bin/zstep.rs": "crates/xe-server/src/bin/xengine.rs",
    "crates/zs-server/src/bin/zs-server.rs": "crates/xe-server/src/bin/xe-server.rs",
    "docs/01-advisor-analysis.md": "docs/architecture/design-rationale.md",
    "docs/02-architecture.md": "docs/architecture/overview.md",
    "docs/03-shm-protocol.md": "docs/architecture/shm-protocol.md",
    "docs/10-rsi-evolution-lessons.md": "docs/architecture/invariants-and-lessons.md",
    "docs/09-online-serving-nebula-plan.md": "docs/guides/online-serving-and-nebula.md",
    "docs/19-support-matrix-and-dependencies.md": "docs/guides/support-matrix.md",
    "docs/20-operations-and-fault-recovery.md": "docs/guides/operations-and-recovery.md",
    "docs/21-release-reproducibility-and-licenses.md": "docs/guides/release-and-licenses.md",
    "docs/benchmark.md": "docs/benchmarks/overview.md",
    "docs/06-phase2-qwen35-benchmark.md": "docs/benchmarks/sm120/qwen35-35b-a3b.md",
    "docs/07-phase3-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-phase3.md",
    "docs/11-sm120-rsi-round1-round2-benchmark.md": (
        "docs/benchmarks/sm120/rsi-rounds/round1-round2.md"
    ),
    "docs/12-sm120-rsi-round5-fi076-benchmark.md": (
        "docs/benchmarks/sm120/rsi-rounds/round5-fi076.md"
    ),
    "docs/13-sm120-rsi-round6-engram-dspark-benchmark.md": (
        "docs/benchmarks/sm120/rsi-rounds/round6-engram-dspark.md"
    ),
    "docs/14-sm120-rsi-round7-cold-prefill-benchmark.md": (
        "docs/benchmarks/sm120/rsi-rounds/round7-cold-prefill.md"
    ),
    "docs/15-sm120-rsi-round8-rans-vmm-dp2tp4-benchmark.md": (
        "docs/benchmarks/sm120/rsi-rounds/round8-rans-vmm-dp2tp4.md"
    ),
    "docs/16-vllm-bench-serve-dsv41-6000d-benchmark.md": (
        "docs/benchmarks/sm120/dsv41-online-serving.md"
    ),
    "docs/17-vllm-matrix-standard-dsv41-6000d-benchmark.md": (
        "docs/benchmarks/sm120/dsv41-matrix-standard.md"
    ),
    "docs/18-xiyun-longctx-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-longctx.md",
    "docs/22-vllm-bench-serve-hy4-flash-6000d-benchmark.md": (
        "docs/benchmarks/sm120/hy4-flash-serving.md"
    ),
    "docs/25-vllm-bench-serve-dsv41-v160-6000d-benchmark.md": (
        "docs/benchmarks/sm120/dsv41-v160-serving.md"
    ),
    "docs/14-ppu-zw810e-sail-dsv41-benchmark.md": "docs/benchmarks/sail/dsv41-evolution.md",
    "docs/24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md": (
        "docs/benchmarks/sail/qwen4-mtp-highconc.md"
    ),
    "docs/23-ascend-910c-dsv41-vllm-ascend-benchmark.md": (
        "docs/benchmarks/ascend/910c-dsv41-vs-vllm-ascend.md"
    ),
    "docs/26-ascend-910c-dsv41-wave7-wave8-benchmark.md": (
        "docs/benchmarks/ascend/910c-dsv41-wave7-wave8.md"
    ),
    "docs/27-ascend-910c-qwen38-flash-next-benchmark.md": (
        "docs/benchmarks/ascend/910c-qwen38-flash-next.md"
    ),
    "docs/04-phase0-sm120-plan.md": "docs/history/phase0-sm120-plan.md",
    "docs/05-phase1-shm-engine.md": "docs/history/phase1-shm-engine.md",
    "docs/08-phase3-dsv41-optimization-plan.md": "docs/history/phase3-dsv41-optimization-plan.md",
}

EXACT_PATH_MAP_X2Z: dict[str, str] = {v: k for k, v in EXACT_PATH_MAP_Z2X.items()}

DIR_PREFIX_MAP_Z2X: tuple[tuple[str, str], ...] = (
    ("crates/zs-wire/", "crates/xe-wire/"),
    ("crates/zs-shm/", "crates/xe-shm/"),
    ("crates/zs-kv/", "crates/xe-kv/"),
    ("crates/zs-tokenizer/", "crates/xe-tokenizer/"),
    ("crates/zs-scheduler/", "crates/xe-scheduler/"),
    ("crates/zs-server/", "crates/xe-server/"),
    ("worker/zstep_worker/", "worker/xengine_worker/"),
)

DIR_PREFIX_MAP_X2Z: tuple[tuple[str, str], ...] = tuple(
    (x, z) for z, x in DIR_PREFIX_MAP_Z2X
)

REPO_SPECIFIC_PATHS: frozenset[str] = frozenset(
    {
        ".zstep-sync-sha",
        "README.md",
        "AGENTS.md",
        "scripts/auto_sync_from_zstep.sh",
        "scripts/ci_linux.sh",
        "scripts/sync_engine.py",
        "scripts/sync_engine.sh",
        "worker/tests/test_sync_engine.py",
        "docs/README.md",
    }
)

HISTORICAL_ARTIFACT_RE = re.compile(
    r"(?:phase\d+_(?:zstep|b12x)[A-Za-z0-9_]*\.(?:json|svg))"
)

BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".tar.xz",
        ".xz",
        ".gz",
        ".zip",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".pdf",
        ".so",
        ".o",
        ".a",
        ".bin",
        ".pyc",
    }
)

TEXT_RULES_Z2X: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"EeroEternal/zstep"), "EeroEternal/XEngine"),
    (re.compile(r"0x5A53_5445_505F_5631"), "0x5845_4E47_494E_4531"),
    (re.compile(r'"ZSTEP_V1"'), '"XENGINE1"'),
    (re.compile(r"ZSTEP"), "XENGINE"),
    (re.compile(r"ZStep"), "XEngine"),
    (re.compile(r"Zstep"), "Xengine"),
    (re.compile(r"zstep"), "xengine"),
    (re.compile(r"(?<![A-Za-z0-9])zs-"), "xe-"),
    (re.compile(r"(?<![A-Za-z0-9])zs_"), "xe_"),
    (re.compile(r"(?<![A-Za-z0-9])Zs(?=[A-Z])"), "Xe"),
    (re.compile(r"(?<![A-Za-z0-9])ZS_"), "XE_"),
)

TEXT_RULES_X2Z: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"EeroEternal/XEngine"), "EeroEternal/zstep"),
    (re.compile(r"0x5845_4E47_494E_4531"), "0x5A53_5445_505F_5631"),
    (re.compile(r'"XENGINE1"'), '"ZSTEP_V1"'),
    (re.compile(r"XENGINE"), "ZSTEP"),
    (re.compile(r"XEngine"), "ZStep"),
    (re.compile(r"Xengine"), "Zstep"),
    (re.compile(r"xengine"), "zstep"),
    (re.compile(r"(?<![A-Za-z0-9])xe-"), "zs-"),
    (re.compile(r"(?<![A-Za-z0-9])xe_"), "zs_"),
    (re.compile(r"(?<![A-Za-z0-9])Xe(?=[A-Z])"), "Zs"),
    (re.compile(r"(?<![A-Za-z0-9])XE_"), "ZS_"),
)

SERDE_ALIAS_MARKER = '#[serde(alias = "zstep_top2")]'


class DualEnginePatchBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal["evolith.dual_engine_sync.v1"] = DUAL_ENGINE_SYNC_SCHEMA_VERSION
    candidate_id: str
    zstep_patch_path: str
    zstep_patch_sha256: str
    xengine_patch_path: str
    xengine_patch_sha256: str
    changed_files_zstep: tuple[str, ...]
    changed_files_xengine: tuple[str, ...]


class SyncedFileEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: str
    src_path: str
    dst_path: str


class DualEngineSyncReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal["evolith.dual_engine_sync.v1"] = DUAL_ENGINE_SYNC_SCHEMA_VERSION
    mode: str
    direction: str
    dry_run: bool
    source_ref: str
    zstep_repo: str
    xengine_repo: str
    branch: str | None = None
    entries: tuple[SyncedFileEntry, ...] = Field(default_factory=tuple)


class DualEngineDriftReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal["evolith.dual_engine_sync.v1"] = DUAL_ENGINE_SYNC_SCHEMA_VERSION
    zstep_ref: str
    xengine_ref: str
    checked_files: int
    in_sync: bool
    missing_in_xengine: tuple[str, ...] = Field(default_factory=tuple)
    missing_in_zstep: tuple[str, ...] = Field(default_factory=tuple)
    drifted_files: tuple[str, ...] = Field(default_factory=tuple)


class AutoBranchSyncResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal["evolith.dual_engine_sync.v1"] = DUAL_ENGINE_SYNC_SCHEMA_VERSION
    candidate_id: str
    branch_name: str
    synced: bool
    zstep_repo: str
    zstep_commit_sha: str = ""
    xengine_repo: str
    xengine_commit_sha: str = ""
    error: str = ""


def is_binary_path(rel_path: str) -> bool:
    lower = rel_path.lower()
    return any(lower.endswith(suf) for suf in BINARY_SUFFIXES)


def is_immutable_benchmark_data(rel_path: str) -> bool:
    if not rel_path.startswith("docs/benchmarks/"):
        return False
    if rel_path.endswith(".md"):
        return False
    if rel_path == "docs/benchmarks/sail_zw810e_dsv41_approved_policy.json":
        return False
    return True


def map_engine_rel_path(rel_path: str, direction: SyncDirection) -> str:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if direction == SyncDirection.ZSTEP_TO_XENGINE:
        if norm in EXACT_PATH_MAP_Z2X:
            return EXACT_PATH_MAP_Z2X[norm]
        for src, dst in DIR_PREFIX_MAP_Z2X:
            if norm.startswith(src):
                return dst + norm[len(src) :]
        return norm
    if norm in EXACT_PATH_MAP_X2Z:
        return EXACT_PATH_MAP_X2Z[norm]
    for src, dst in DIR_PREFIX_MAP_X2Z:
        if norm.startswith(src):
            return dst + norm[len(src) :]
    return norm


def _apply_special_post_rules(text: str, direction: SyncDirection, dst_rel: str) -> str:
    work = text
    if direction == SyncDirection.XENGINE_TO_ZSTEP:
        work = re.sub(
            r'^[ \t]*#\[serde\(alias = "zstep_top2"\)\]\n',
            "",
            work,
            flags=re.MULTILINE,
        )
        work = work.replace(
            "use zs_kv::{KvCacheEvent, KvCacheEventSink};\n"
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};",
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};\n"
            "use zs_kv::{KvCacheEvent, KvCacheEventSink};",
        )
        work = work.replace(
            '"docs" / "guides" / "support-matrix.md"',
            '"docs" / "19-support-matrix-and-dependencies.md"',
        )
    else:
        work = work.replace(
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};\n"
            "use xe_kv::{KvCacheEvent, KvCacheEventSink};",
            "use xe_kv::{KvCacheEvent, KvCacheEventSink};\n"
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};",
        )
        work = work.replace(
            '"docs" / "19-support-matrix-and-dependencies.md"',
            '"docs" / "guides" / "support-matrix.md"',
        )
        for var, stem in (("dsv41_dir", "xengine_dsv41_cfg_"), ("qwen4_dir", "xengine_qwen4_apc_")):
            work = work.replace(
                f"    let {var} =\n"
                f'        TempModelDir(std::env::temp_dir().join(format!("{stem}{{}}", std::process::id())));',
                f"    let {var} = TempModelDir(\n"
                f'        std::env::temp_dir().join(format!("{stem}{{}}", std::process::id())),\n'
                f"    );",
            )
        work = work.replace(
            '        Err(err) => return Err(format!("invalid XENGINE_GIT_SHA environment variable: {err}")),',
            "        Err(err) => {\n"
            '            return Err(format!(\n'
            '                "invalid XENGINE_GIT_SHA environment variable: {err}"\n'
            "            ));\n"
            "        }",
        )
        if dst_rel == "docs/guides/support-matrix.md":
            work = work.replace("(../worker/", "(../../worker/")
        if (
            dst_rel == "crates/xe-server/src/lib.rs"
            and SERDE_ALIAS_MARKER not in work
            and "xengine_top2: XengineTop2StepReport," in work
        ):
            work = work.replace(
                "    xengine_top2: XengineTop2StepReport,",
                f"    {SERDE_ALIAS_MARKER}\n    xengine_top2: XengineTop2StepReport,",
                1,
            )
    return work


def transform_engine_text(text: str, direction: SyncDirection, rel_path: str = "") -> str:
    if is_immutable_benchmark_data(rel_path):
        return text

    placeholders: list[tuple[str, str]] = []

    def _stash(match: re.Match[str]) -> str:
        token = f"__SYNC_HOLD_{len(placeholders)}__"
        placeholders.append((token, match.group(0)))
        return token

    work = HISTORICAL_ARTIFACT_RE.sub(_stash, text)
    if SERDE_ALIAS_MARKER in work:
        token = f"__SYNC_HOLD_{len(placeholders)}__"
        placeholders.append((token, SERDE_ALIAS_MARKER))
        work = work.replace(SERDE_ALIAS_MARKER, token)

    rules = TEXT_RULES_Z2X if direction == SyncDirection.ZSTEP_TO_XENGINE else TEXT_RULES_X2Z
    for rx, repl in rules:
        work = rx.sub(repl, work)

    for token, original in placeholders:
        work = work.replace(token, original)

    dst_rel = map_engine_rel_path(rel_path, direction) if rel_path else ""
    if rel_path.endswith(".md") or rel_path in {
        "README.md",
        "AGENTS.md",
        "crates/zs-wire/src/lib.rs",
        "crates/xe-wire/src/lib.rs",
        "scripts/generate_release_manifest.py",
        "worker/tests/test_hotpath_ast_guards.py",
    }:
        doc_map = (
            EXACT_PATH_MAP_Z2X
            if direction == SyncDirection.ZSTEP_TO_XENGINE
            else EXACT_PATH_MAP_X2Z
        )
        for src_doc, dst_doc in doc_map.items():
            if src_doc.startswith("docs/") and dst_doc.startswith("docs/"):
                work = work.replace(src_doc, dst_doc)

    return _apply_special_post_rules(work, direction, dst_rel)


_GIT_DIFF_PREFIXES: tuple[str, ...] = ("a/", "b/", "i/", "w/", "c/", "o/", "1/", "2/")


def _split_diff_path_prefix(raw_path: str) -> tuple[str, str]:
    """Split a git diff header path into `(prefix, repo_rel_path)`.

    Handles default (`a/`/`b/`), `diff.mnemonicPrefix=true` (`i/`/`w/`/`c/`/`o/`),
    and `diff.noprefix=true` (empty prefix) headers while leaving `/dev/null` intact.
    """
    cleaned = raw_path.strip()
    if cleaned == "/dev/null":
        return ("", "/dev/null")
    for prefix in _GIT_DIFF_PREFIXES:
        if cleaned.startswith(prefix):
            return (prefix, cleaned[len(prefix) :])
    return ("", cleaned)


def _patch_uses_noprefix(patch_text: str) -> bool:
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line[len("diff --git ") :].split(" ", 1)
            if len(parts) == 2:
                left_pfx, _ = _split_diff_path_prefix(parts[0])
                right_pfx, _ = _split_diff_path_prefix(parts[1])
                return not left_pfx and not right_pfx
        if line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            pfx, _ = _split_diff_path_prefix(line[4:])
            return not pfx
    return False


def _extract_patch_files(patch_text: str) -> tuple[str, ...]:
    files: list[str] = []
    seen: set[str] = set()
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line[len("diff --git ") :].split(" ", 1)
            if len(parts) == 2:
                _, rel = _split_diff_path_prefix(parts[1])
                if rel and rel != "/dev/null" and rel not in seen:
                    seen.add(rel)
                    files.append(rel)
        elif line.startswith("+++ "):
            _, rel = _split_diff_path_prefix(line[4:])
            if rel and rel != "/dev/null" and rel not in seen:
                seen.add(rel)
                files.append(rel)
    return tuple(files)


def transform_unified_patch(patch_text: str, direction: SyncDirection) -> str:
    """Bijectively transform a unified `git diff` patch between `zstep` and `XEngine`."""
    out_lines: list[str] = []
    cur_rel = ""
    for raw_line in patch_text.splitlines(keepends=True):
        if raw_line.startswith("diff --git "):
            newline = "\n" if raw_line.endswith("\n") else ""
            body = raw_line[len("diff --git ") :].rstrip("\r\n")
            parts = body.split(" ", 1)
            if len(parts) == 2:
                a_pfx, a_rel = _split_diff_path_prefix(parts[0])
                b_pfx, b_rel = _split_diff_path_prefix(parts[1])
                cur_rel = b_rel
                a_mapped = map_engine_rel_path(a_rel, direction) if a_rel != "/dev/null" else a_rel
                b_mapped = map_engine_rel_path(b_rel, direction) if b_rel != "/dev/null" else b_rel
                out_lines.append(f"diff --git {a_pfx}{a_mapped} {b_pfx}{b_mapped}{newline}")
                continue
        if raw_line.startswith("--- "):
            newline = "\n" if raw_line.endswith("\n") else ""
            pfx, src = _split_diff_path_prefix(raw_line[4:].rstrip("\r\n"))
            if src == "/dev/null":
                out_lines.append(raw_line)
            else:
                out_lines.append(f"--- {pfx}{map_engine_rel_path(src, direction)}{newline}")
            continue
        if raw_line.startswith("+++ "):
            newline = "\n" if raw_line.endswith("\n") else ""
            pfx, src = _split_diff_path_prefix(raw_line[4:].rstrip("\r\n"))
            if src == "/dev/null":
                out_lines.append(raw_line)
            else:
                cur_rel = src
                out_lines.append(f"+++ {pfx}{map_engine_rel_path(src, direction)}{newline}")
            continue
        if raw_line.startswith("rename from "):
            newline = "\n" if raw_line.endswith("\n") else ""
            src = raw_line[12:].rstrip("\r\n")
            out_lines.append(f"rename from {map_engine_rel_path(src, direction)}{newline}")
            continue
        if raw_line.startswith("rename to "):
            newline = "\n" if raw_line.endswith("\n") else ""
            src = raw_line[10:].rstrip("\r\n")
            cur_rel = src
            out_lines.append(f"rename to {map_engine_rel_path(src, direction)}{newline}")
            continue
        if raw_line.startswith(("index ", "new file mode ", "deleted file mode ", "similarity ", "@@ ")):
            out_lines.append(raw_line)
            continue
        out_lines.append(transform_engine_text(raw_line, direction, rel_path=cur_rel))
    return "".join(out_lines)


def export_dual_engine_patches(
    candidate_id: str,
    zstep_patch: bytes,
    evidence_dir: Path,
) -> DualEnginePatchBundle:
    """Emit paired `zstep` and `XEngine` patches + manifest into `evidence_dir`."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    z_text = zstep_patch.decode("utf-8")
    x_text = transform_unified_patch(z_text, SyncDirection.ZSTEP_TO_XENGINE)
    x_bytes = x_text.encode("utf-8")

    z_path = evidence_dir / "candidate.zstep.patch"
    x_path = evidence_dir / "candidate.xengine.patch"
    z_path.write_bytes(zstep_patch)
    x_path.write_bytes(x_bytes)

    z_files = _extract_patch_files(z_text)
    x_files = tuple(
        map_engine_rel_path(f, SyncDirection.ZSTEP_TO_XENGINE) for f in z_files
    )
    bundle = DualEnginePatchBundle(
        candidate_id=candidate_id,
        zstep_patch_path=str(z_path),
        zstep_patch_sha256=hashlib.sha256(zstep_patch).hexdigest(),
        xengine_patch_path=str(x_path),
        xengine_patch_sha256=hashlib.sha256(x_bytes).hexdigest(),
        changed_files_zstep=z_files,
        changed_files_xengine=x_files,
    )
    (evidence_dir / "dual-engine-sync-manifest.json").write_text(
        bundle.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _git_bytes(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _git_apply_patch(repo: Path, patch_bytes: bytes, *, check_only: bool) -> None:
    strip_flag = "-p0" if _patch_uses_noprefix(patch_bytes.decode("utf-8", errors="replace")) else "-p1"
    with tempfile.NamedTemporaryFile(suffix=".patch", delete=False) as tmp:
        tmp.write(patch_bytes)
        tmp_path = Path(tmp.name)
    try:
        cmd = ["git", "-C", str(repo), "apply", strip_flag, "--3way"]
        if check_only:
            cmd = ["git", "-C", str(repo), "apply", strip_flag, "--check"]
        cmd.append(str(tmp_path))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(
                f"[Evolith-Sync-02] `git apply` failed in `{repo}`: {proc.stderr.strip()} "
                "| patch does not apply cleanly to target engine checkout "
                "| Fix: align target repo base revision or resolve conflict manually."
            )
    finally:
        tmp_path.unlink(missing_ok=True)


def promote_accepted_candidate_to_engines(
    archive: ZStepArchive,
    candidate_id: str,
    zstep_repo: Path,
    xengine_repo: Path,
    *,
    branch: str | None = None,
    dry_run: bool = False,
) -> DualEngineSyncReport:
    """Fail-closed dual-engine promotion of an `ACCEPTED` archive candidate."""
    try:
        row = archive.get_candidate(candidate_id)
    except KeyError as exc:
        raise ValueError(
            f"[Evolith-Sync-01] Candidate `{candidate_id}` not found in archive "
            "| cannot promote an unknown candidate "
            "| Fix: verify candidate ID with `evolith zstep-status`."
        ) from exc
    status_val = str(row.get("status") or "").strip().lower()
    if status_val != CandidateStatus.ACCEPTED.value:
        raise ValueError(
            f"[Evolith-Sync-01] Candidate `{candidate_id}` has status `{status_val}`, not `accepted` "
            "| dual-engine promotion is fail-closed and permits only cold-verified ACCEPTED winners "
            "| Fix: run full verification or select an ACCEPTED candidate."
        )
    raw_patch_obj = row.get("patch")
    if isinstance(raw_patch_obj, (bytes, bytearray, memoryview)):
        raw_patch = bytes(raw_patch_obj).decode("utf-8")
    elif isinstance(raw_patch_obj, str):
        raw_patch = raw_patch_obj
    else:
        raw_patch = ""
    if not raw_patch.strip():
        raise ValueError(
            f"[Evolith-Sync-01] Candidate `{candidate_id}` has empty `patch` in archive "
            "| cannot apply empty patch to target engines "
            "| Fix: verify archive integrity."
        )

    z_bytes = raw_patch.encode("utf-8")
    x_text = transform_unified_patch(raw_patch, SyncDirection.ZSTEP_TO_XENGINE)
    x_bytes = x_text.encode("utf-8")

    # Fail closed before mutating either repository.
    _git_apply_patch(zstep_repo, z_bytes, check_only=True)
    _git_apply_patch(xengine_repo, x_bytes, check_only=True)

    if not dry_run:
        if branch:
            _git(zstep_repo, "checkout", "-B", branch)
            _git(xengine_repo, "checkout", "-B", branch)
        _git_apply_patch(zstep_repo, z_bytes, check_only=False)
        _git_apply_patch(xengine_repo, x_bytes, check_only=False)

    z_files = _extract_patch_files(raw_patch)
    entries = tuple(
        SyncedFileEntry(
            action="PROMOTE" if not dry_run else "DRY-RUN-PROMOTE",
            src_path=f,
            dst_path=map_engine_rel_path(f, SyncDirection.ZSTEP_TO_XENGINE),
        )
        for f in z_files
    )
    return DualEngineSyncReport(
        mode="promote-candidate",
        direction=SyncDirection.ZSTEP_TO_XENGINE.value,
        dry_run=dry_run,
        source_ref=candidate_id,
        zstep_repo=str(zstep_repo.resolve()),
        xengine_repo=str(xengine_repo.resolve()),
        branch=branch,
        entries=entries,
    )


def _read_source_file(src_repo: Path, rel_path: str, source_commit: str | None) -> bytes | None:
    if source_commit is None:
        p = src_repo / rel_path
        return p.read_bytes() if p.is_file() else None
    proc = subprocess.run(
        ["git", "-C", str(src_repo), "show", f"{source_commit}:{rel_path}"],
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def sync_git_revision_between_engines(
    zstep_repo: Path,
    xengine_repo: Path,
    rev: str,
    direction: SyncDirection,
    *,
    dry_run: bool = False,
    include_repo_specific: bool = False,
) -> DualEngineSyncReport:
    """Sync files changed in a git commit, range (`a..b`), or `WORKTREE` between engines."""
    z_root = zstep_repo.resolve()
    x_root = xengine_repo.resolve()
    if direction == SyncDirection.ZSTEP_TO_XENGINE:
        src_repo, dst_repo = z_root, x_root
    else:
        src_repo, dst_repo = x_root, z_root

    source_commit: str | None
    if rev == "WORKTREE":
        source_commit = None
        raw_status = _git(src_repo, "status", "--porcelain")
        files: list[str] = []
        for line in raw_status.splitlines():
            if not line.strip():
                continue
            part = line[3:].strip()
            if " -> " in part:
                part = part.split(" -> ", 1)[1]
            files.append(part)
    elif ".." in rev:
        source_commit = rev.split("..", 1)[1] or "HEAD"
        files = [f.strip() for f in _git(src_repo, "diff", "--name-only", rev).splitlines() if f.strip()]
    else:
        source_commit = rev
        files = [
            f.strip()
            for f in _git(src_repo, "show", "--pretty=", "--name-only", rev).splitlines()
            if f.strip()
        ]

    entries: list[SyncedFileEntry] = []
    for rel in files:
        norm = rel.replace("\\", "/").lstrip("./")
        dst_rel = map_engine_rel_path(norm, direction)
        if norm in REPO_SPECIFIC_PATHS and not include_repo_specific:
            entries.append(SyncedFileEntry(action="SKIP", src_path=norm, dst_path=dst_rel))
            continue

        raw_bytes = _read_source_file(src_repo, norm, source_commit)
        dst_path = dst_repo / dst_rel

        if raw_bytes is None:
            if dst_path.exists():
                if not dry_run:
                    dst_path.unlink()
                entries.append(SyncedFileEntry(action="DELETE", src_path=norm, dst_path=dst_rel))
            else:
                entries.append(SyncedFileEntry(action="SKIP-ABSENT", src_path=norm, dst_path=dst_rel))
            continue

        if is_binary_path(norm) or is_immutable_benchmark_data(norm):
            if not dry_run:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                dst_path.write_bytes(raw_bytes)
                if source_commit is None and (src_repo / norm).exists():
                    shutil.copymode(src_repo / norm, dst_path)
            entries.append(SyncedFileEntry(action="COPY-BIN", src_path=norm, dst_path=dst_rel))
            continue

        transformed = transform_engine_text(raw_bytes.decode("utf-8"), direction, rel_path=norm)
        if dst_path.is_file() and dst_path.read_text(encoding="utf-8") == transformed:
            entries.append(SyncedFileEntry(action="UNCHANGED", src_path=norm, dst_path=dst_rel))
            continue

        if not dry_run:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_text(transformed, encoding="utf-8")
            if source_commit is None and (src_repo / norm).exists():
                shutil.copymode(src_repo / norm, dst_path)
        entries.append(SyncedFileEntry(action="SYNC", src_path=norm, dst_path=dst_rel))

    return DualEngineSyncReport(
        mode="sync-rev",
        direction=direction.value,
        dry_run=dry_run,
        source_ref=rev,
        zstep_repo=str(z_root),
        xengine_repo=str(x_root),
        entries=tuple(entries),
    )


def _list_tracked_code_files(repo: Path, ref: str) -> set[str]:
    out = _git(repo, "ls-tree", "-r", "--name-only", ref)
    kept: set[str] = set()
    for line in out.splitlines():
        rel = line.strip()
        if not rel or rel in REPO_SPECIFIC_PATHS or is_binary_path(rel):
            continue
        if rel.startswith(("crates/", "worker/", "scripts/", "deploy/")) or rel == "Cargo.toml":
            kept.add(rel)
    return kept


def check_dual_engine_drift(
    zstep_repo: Path,
    xengine_repo: Path,
    *,
    zstep_ref: str = "HEAD",
    xengine_ref: str = "HEAD",
) -> DualEngineDriftReport:
    """Compare tracked code/script/deploy trees between `zstep` and `XEngine`."""
    z_root = zstep_repo.resolve()
    x_root = xengine_repo.resolve()
    z_files = _list_tracked_code_files(z_root, zstep_ref)
    x_files = _list_tracked_code_files(x_root, xengine_ref)

    missing_in_x: list[str] = []
    drifted: list[str] = []
    mapped_from_z: set[str] = set()

    for z_rel in sorted(z_files):
        x_rel = map_engine_rel_path(z_rel, SyncDirection.ZSTEP_TO_XENGINE)
        mapped_from_z.add(x_rel)
        if x_rel not in x_files:
            missing_in_x.append(f"{z_rel} -> {x_rel}")
            continue
        z_raw = _git_bytes(z_root, "show", f"{zstep_ref}:{z_rel}")
        x_raw = _git_bytes(x_root, "show", f"{xengine_ref}:{x_rel}")
        try:
            expected_x = transform_engine_text(
                z_raw.decode("utf-8"),
                SyncDirection.ZSTEP_TO_XENGINE,
                rel_path=z_rel,
            )
            actual_x = x_raw.decode("utf-8")
        except UnicodeDecodeError:
            if z_raw != x_raw:
                drifted.append(f"{z_rel} <-> {x_rel}")
            continue
        if expected_x != actual_x:
            drifted.append(f"{z_rel} <-> {x_rel}")

    missing_in_z = sorted(
        f"{map_engine_rel_path(x_rel, SyncDirection.XENGINE_TO_ZSTEP)} <- {x_rel}"
        for x_rel in x_files - mapped_from_z
    )
    in_sync = not missing_in_x and not missing_in_z and not drifted
    return DualEngineDriftReport(
        zstep_ref=zstep_ref,
        xengine_ref=xengine_ref,
        checked_files=len(z_files),
        in_sync=in_sync,
        missing_in_xengine=tuple(sorted(missing_in_x)),
        missing_in_zstep=tuple(missing_in_z),
        drifted_files=tuple(sorted(drifted)),
    )


def _sanitize_branch_suffix(candidate_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate_id.strip()).strip("-.")
    return cleaned or "candidate"


def _resolve_base_ref(repo: Path, preferred: str = "main") -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", preferred],
        capture_output=True,
        text=True,
    )
    return preferred if proc.returncode == 0 else "HEAD"


def _branch_exists(repo: Path, branch_name: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", f"refs/heads/{branch_name}"],
        capture_output=True,
    )
    return proc.returncode == 0


def sync_accepted_patch_to_worktree_branches(
    *,
    candidate_id: str,
    zstep_patch: bytes,
    zstep_repo: Path,
    xengine_repo: Path,
    evidence_dir: Path,
    branch_prefix: str = "evolith/accepted-",
    zstep_base_ref: str = "main",
    xengine_base_ref: str = "main",
) -> AutoBranchSyncResult:
    """Atomically apply an ACCEPTED patch onto isolated worktree branches in both repos.

    Never modifies the user's checked-out working tree, never modifies `main`, and never pushes.
    Fail-closed: verifies `git apply --check` in both worktrees before creating commits; rolls
    back newly created branches on error and always cleans up temporary worktrees.
    """
    z_root = zstep_repo.resolve()
    x_root = xengine_repo.resolve()
    branch_name = f"{branch_prefix}{_sanitize_branch_suffix(candidate_id)}"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = evidence_dir / "dual-engine-branch-sync.json"

    def _finish(result: AutoBranchSyncResult) -> AutoBranchSyncResult:
        receipt_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return result

    if not (z_root / ".git").exists():
        return _finish(
            AutoBranchSyncResult(
                candidate_id=candidate_id,
                branch_name=branch_name,
                synced=False,
                zstep_repo=str(z_root),
                xengine_repo=str(x_root),
                error=f"[Evolith-Sync-03] zstep_repo is not a git repository: {z_root}",
            )
        )
    if not (x_root / ".git").exists():
        return _finish(
            AutoBranchSyncResult(
                candidate_id=candidate_id,
                branch_name=branch_name,
                synced=False,
                zstep_repo=str(z_root),
                xengine_repo=str(x_root),
                error=f"[Evolith-Sync-03] xengine_repo is not a git repository: {x_root}",
            )
        )

    z_text = zstep_patch.decode("utf-8")
    x_bytes = transform_unified_patch(z_text, SyncDirection.ZSTEP_TO_XENGINE).encode("utf-8")

    z_base = _resolve_base_ref(z_root, zstep_base_ref)
    x_base = _resolve_base_ref(x_root, xengine_base_ref)
    z_had_branch = _branch_exists(z_root, branch_name)
    x_had_branch = _branch_exists(x_root, branch_name)

    with tempfile.TemporaryDirectory(prefix="evolith-dual-wt-") as tmp_root:
        z_wt = Path(tmp_root) / "zstep-wt"
        x_wt = Path(tmp_root) / "xengine-wt"
        z_wt_added = False
        x_wt_added = False
        try:
            _git(z_root, "worktree", "add", "--detach", str(z_wt), z_base)
            z_wt_added = True
            _git(x_root, "worktree", "add", "--detach", str(x_wt), x_base)
            x_wt_added = True

            # Atomic pre-flight: both patches must apply cleanly before either repo commits.
            _git_apply_patch(z_wt, zstep_patch, check_only=True)
            _git_apply_patch(x_wt, x_bytes, check_only=True)

            _git(z_wt, "checkout", "-B", branch_name)
            _git_apply_patch(z_wt, zstep_patch, check_only=False)
            _git(z_wt, "add", "-A")
            _git(
                z_wt,
                "-c",
                "user.name=Evolith Coordinator",
                "-c",
                "user.email=evolith@local.invalid",
                "commit",
                "--no-gpg-sign",
                "-m",
                f"evolith: apply ACCEPTED candidate {candidate_id}",
            )
            z_sha = _git(z_wt, "rev-parse", "--short=7", "HEAD").strip()

            _git(x_wt, "checkout", "-B", branch_name)
            _git_apply_patch(x_wt, x_bytes, check_only=False)
            _git(x_wt, "add", "-A")
            _git(
                x_wt,
                "-c",
                "user.name=Evolith Coordinator",
                "-c",
                "user.email=evolith@local.invalid",
                "commit",
                "--no-gpg-sign",
                "-m",
                f"evolith: apply ACCEPTED candidate {candidate_id}",
            )
            x_sha = _git(x_wt, "rev-parse", "--short=7", "HEAD").strip()

            return _finish(
                AutoBranchSyncResult(
                    candidate_id=candidate_id,
                    branch_name=branch_name,
                    synced=True,
                    zstep_repo=str(z_root),
                    zstep_commit_sha=z_sha,
                    xengine_repo=str(x_root),
                    xengine_commit_sha=x_sha,
                )
            )
        except (ValueError, subprocess.CalledProcessError) as exc:
            err_msg = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                err_msg = f"{exc}: {exc.stderr.strip()}"
            return _finish(
                AutoBranchSyncResult(
                    candidate_id=candidate_id,
                    branch_name=branch_name,
                    synced=False,
                    zstep_repo=str(z_root),
                    xengine_repo=str(x_root),
                    error=err_msg,
                )
            )
        finally:
            if z_wt_added:
                subprocess.run(
                    ["git", "-C", str(z_root), "worktree", "remove", "--force", str(z_wt)],
                    capture_output=True,
                )
            if x_wt_added:
                subprocess.run(
                    ["git", "-C", str(x_root), "worktree", "remove", "--force", str(x_wt)],
                    capture_output=True,
                )
            # Clean up any half-created branch if the receipt recorded synced=False.
            if receipt_path.is_file() and '"synced": false' in receipt_path.read_text(encoding="utf-8"):
                if not z_had_branch and _branch_exists(z_root, branch_name):
                    subprocess.run(
                        ["git", "-C", str(z_root), "branch", "-D", branch_name],
                        capture_output=True,
                    )
                if not x_had_branch and _branch_exists(x_root, branch_name):
                    subprocess.run(
                        ["git", "-C", str(x_root), "branch", "-D", branch_name],
                        capture_output=True,
                    )


__all__ = [
    "AutoBranchSyncResult",
    "DUAL_ENGINE_SYNC_SCHEMA_VERSION",
    "DualEngineDriftReport",
    "DualEnginePatchBundle",
    "DualEngineSyncReport",
    "EXACT_PATH_MAP_X2Z",
    "EXACT_PATH_MAP_Z2X",
    "SyncDirection",
    "SyncedFileEntry",
    "check_dual_engine_drift",
    "export_dual_engine_patches",
    "map_engine_rel_path",
    "promote_accepted_candidate_to_engines",
    "sync_accepted_patch_to_worktree_branches",
    "sync_git_revision_between_engines",
    "transform_engine_text",
    "transform_unified_patch",
]
